"""并发、请求复用和结果缓存。缓存仅含结构化评分。"""
import asyncio
import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .matcher import (
    SYSTEM_PROMPT, Character, Verdict, build_sheets, build_user_prompt,
    fingerprint, load_characters, parse_verdict,
)


@dataclass(frozen=True)
class Library:
    chars: tuple[Character, ...]
    sheets: tuple[Path, ...]
    revision: str
    prompt: str


def prepare_library(refs: Path, cache: Path, per_char: int, faces: bool) -> Library:
    chars = load_characters(refs, per_char)
    if not chars:
        raise ValueError("没有可用的角色参考图")
    version = fingerprint(chars, faces, SYSTEM_PROMPT)
    sheets = build_sheets(chars, cache)
    if faces:
        sheets += build_sheets(chars, cache, faces=True)
    if not sheets or version != fingerprint(chars, faces, SYSTEM_PROMPT):
        raise ValueError("参考图正在变更，请稍后重载")
    return Library(tuple(chars), tuple(sheets), version, build_user_prompt(chars, len(sheets)))


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(131072), b""):
            h.update(block)
    return h.digest()


class Engine:
    def __init__(self, context, config):
        self.context = context
        self.cfg = config
        self.limit = asyncio.Semaphore(max(1, int(config.get("max_concurrency", 3))))
        self.cache = OrderedDict()
        self.pending = {}
        self.last_request = {}
        self.ttl = max(0, float(config.get("cache_hours", 24)) * 3600)
        self.capacity = max(0, int(config.get("cache_entries", 512)))
        self.timeout = max(1, float(config.get("model_timeout", 45)))
        self.retries = min(3, max(0, int(config.get("model_retries", 1))))
        self.closed = False
        self.revision = None

    def use_library(self, revision):
        if self.revision != revision:
            self.cache.clear()
            self.revision = revision

    async def judge(self, library, path, provider, room, manual=False) -> tuple[Verdict, str]:
        digest = await asyncio.to_thread(digest_file, path)
        if self.closed:
            raise asyncio.CancelledError
        key = (library.revision, provider, digest)
        entry = self.cache.get(key)
        if entry:
            if entry[0] > time.monotonic():
                self.cache.move_to_end(key)
                return entry[1], "缓存"
            del self.cache[key]
        task = self.pending.get(key)
        if task:
            return await asyncio.shield(task), "合并"
        task = asyncio.create_task(self._request(library, path, provider, room, key, manual))
        self.pending[key] = task
        task.add_done_callback(self._consume_exception)
        return await asyncio.shield(task), "模型"

    @staticmethod
    def _consume_exception(task):
        if not task.cancelled():
            task.exception()  # 调用方可能已取消，其他等待者仍可读取结果。

    async def _request(self, library, path, provider, room, key, manual):
        try:
            interval = max(0, float(self.cfg.get("min_check_interval", 10)))
            if not manual and room in self.last_request:
                delay = self.last_request[room] + interval - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            for attempt in range(self.retries + 1):
                try:
                    async with self.limit:
                        if not manual:
                            self.last_request[room] = time.monotonic()
                        resp = await asyncio.wait_for(self.context.llm_generate(
                            chat_provider_id=provider, system_prompt=SYSTEM_PROMPT,
                            prompt=library.prompt,
                            image_urls=[str(p) for p in library.sheets] + [str(path)],
                        ), timeout=self.timeout)
                    verdict = parse_verdict(getattr(resp, "completion_text", ""), library.chars)
                    break
                except (asyncio.TimeoutError, ConnectionError, ValueError, OSError):
                    if attempt >= self.retries:
                        raise
                    await asyncio.sleep(2 ** attempt)
            if self.ttl and self.capacity and self.revision == library.revision:
                self.cache[key] = (time.monotonic() + self.ttl, verdict)
                while len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
            return verdict
        finally:
            self.pending.pop(key, None)

    async def close(self):
        self.closed = True
        tasks = list(self.pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.pending.clear()
        self.cache.clear()
