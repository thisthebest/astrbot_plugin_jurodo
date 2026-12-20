"""Run from the plugin directory with python -m unittest discover -s tests."""
import asyncio
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


class FakeImage:
    def __init__(self, path):
        self.path = str(path)

    async def convert_to_file_path(self):
        return self.path


def decorator(*args, **kwargs):
    return lambda f: f


def command_group(*args):
    def register(f):
        f.command = decorator
        return f
    return register


def import_plugin():
    modules = {}
    for name in ("astrbot", "astrbot.api", "astrbot.api.message_components",
                 "astrbot.api.event", "astrbot.api.event.filter", "astrbot.api.star",
                 "astrbot.api.util", "jurodo_test_package"):
        mod = modules[name] = ModuleType(name)
        if "." in name:
            parent, key = name.rsplit(".", 1)
            setattr(modules[parent], key, mod)
    modules["jurodo_test_package"].__path__ = [str(ROOT)]
    modules["astrbot.api"].__dict__.update(logger=Mock(), AstrBotConfig=dict)
    modules["astrbot.api.star"].__dict__.update(Context=object, Star=MockStar)
    modules["astrbot.api.event"].__dict__.update(AstrMessageEvent=object, MessageChain=list)
    modules["astrbot.api.event.filter"].__dict__.update(
        CustomFilter=object, command_group=command_group, command=decorator,
        permission_type=decorator, PermissionType=NS(ADMIN=1), custom_filter=decorator)
    modules["astrbot.api.message_components"].__dict__.update(
        Image=FakeImage, Plain=str, Reply=NS)
    modules["astrbot.api.util"].get_astrbot_data_path = lambda: None
    with patch.dict(sys.modules, modules):
        return tuple(importlib.import_module("jurodo_test_package." + name)
                     for name in ("main", "matcher", "recognition"))


class MockStar:
    def __init__(self, context):
        self.context = context


m, mm, rec = import_plugin()


def row(cid=1, face=9, species=8, build=7, outfit=6):
    return dict(id=cid, face=face, species=species, build=build, outfit=outfit)


def result(**kw):
    return NS(completion_text=json.dumps(row(**kw)))


def event(path, gid="42", user="5", text=""):
    return NS(message_str=text, get_sender_id=lambda: user, get_self_id=lambda: "1",
              get_group_id=lambda: gid, get_messages=lambda: [FakeImage(path)],
              is_private_chat=lambda: False, message_obj=NS(message_id=None, raw_message={}),
              unified_msg_origin=f"bot:GroupMessage:{gid}", plain_result=str,
              get_sender_name=lambda: "test")


class Scoring(unittest.TestCase):
    chars = [mm.Character(x) for x in "ABCD"]

    def parse(self, obj):
        return mm.parse_verdict(json.dumps(obj), self.chars)

    def test_rank_dedupe_legacy(self):
        v = self.parse({"candidates": [row(1, 1), row(2), row(2, 2), row(3, 10),
                                       row(4, 6), row(99)]})
        self.assertEqual([x.name for x in v.candidates], ["C", "B", "D"])
        self.assertAlmostEqual(self.parse(row()).candidates[0].similarity, .8)
        self.assertFalse(self.parse({"id": None}).candidates)

    def test_invisible(self):
        v = self.parse(row(1, 7, 5, None, None))
        self.assertAlmostEqual(v.candidates[0].similarity, 43 / 70)

    def test_modes(self):
        v = self.parse(row(1, 8, 5, 8, 0))
        self.assertTrue(v.pick("宽松", .63))
        self.assertFalse(v.pick("严谨", .3))
        self.assertTrue(v.pick("疯狂碰瓷", .95))
        self.assertTrue(self.parse(row()).pick("严谨", .3))

    def test_no_outfit_only(self):
        for fields in (row(1, 0, 0, 10, 10), row(1, None, 4, None, None),
                       row(1, None, None, 10, 10)):
            for mode in mm.MODES:
                self.assertIsNone(self.parse(fields).pick(mode, .25))

    def test_bad_scores(self):
        for bad in (row(99), row(True), row(face=True), row(build=-1), row(outfit=11),
                    {"id": 1, "confidence": .99}, {"candidates": "error"}):
            with self.assertRaises(ValueError):
                self.parse(bad)


class Workflow(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ctx = NS(llm_generate=AsyncMock(return_value=result()),
                      send_message=AsyncMock(return_value=True))
        self.cfg = dict(vision_provider_id="stub", cooldown_seconds=0,
                        min_check_interval=0, reply_template="{character}", model_retries=0)
        with patch.object(m, "get_astrbot_data_path", return_value=self.root):
            self.p = m.JurodoPlugin(self.ctx, self.cfg)
        self.addAsyncCleanup(self.p.terminate)
        self.paths = []
        for i in range(5):
            path = self.root / f"{i}.png"
            Image.new("RGB", (100, 200), (i, 50, 60)).save(path)
            self.paths.append(path)
        for i, name in enumerate(("A", "B")):
            sub = self.p.refs_dir / name
            sub.mkdir(parents=True)
            (sub / "1.png").write_bytes(self.paths[i].read_bytes())
        (self.p.refs_dir / ".defaults_installed").touch()
        await self.p.initialize()
        self.room = self.p._room(event(self.paths[0]))

    async def send(self, *ids):
        for i in ids:
            await self.p.on_group_image(event(self.paths[i]))
        await asyncio.gather(*self.p.tasks)

    async def test_queue_fifo(self):
        await self.send(0, 1, 2)
        paths = [call.kwargs["image_urls"][-1] for call in self.ctx.llm_generate.await_args_list]
        self.assertEqual(paths, list(map(str, self.paths[:3])))
        self.assertFalse(self.p.queues)

    async def test_queue_bound(self):
        self.cfg["queue_size"] = 2
        await self.send(0, 1, 2, 3)
        self.assertEqual(self.ctx.llm_generate.await_count, 2)

    async def test_filtered_skip(self):
        self.cfg["min_check_interval"] = 60
        Image.new("RGB", (1, 1)).save(self.paths[0])
        await asyncio.wait_for(self.send(0, 1), 2)
        self.assertEqual(self.ctx.llm_generate.await_count, 1)

    async def test_cooldown(self):
        self.cfg["cooldown_seconds"] = 300
        self.ctx.send_message.side_effect = [False, RuntimeError(), True]
        await self.send(0, 1, 2, 3)
        self.assertEqual(self.ctx.send_message.await_count, 3)
        self.assertEqual(self.p.records.today(self.room), (3, 1, 0))

    async def test_cache_and_stats(self):
        await self.send(0, 0)
        self.assertEqual(self.ctx.llm_generate.await_count, 1)
        self.assertEqual(self.p.records.today(self.room), (2, 2, 1))
        self.assertEqual(self.p.records.ranks(self.room, "5"), [("A", 2)])
        self.assertEqual(self.p.records.ranks(self.room, "6"), [])
        self.assertEqual(self.p.records.ranks("another"), [])
        self.assertEqual(len(self.p.library.sheets), 2)

    async def test_ttl_and_eviction(self):
        self.p.engine.capacity = 1
        self.p.engine.ttl = .01
        await self.send(0, 1, 0)
        await asyncio.sleep(.03)
        await self.send(0)
        self.assertEqual(self.ctx.llm_generate.await_count, 4)
        self.assertEqual(len(self.p.engine.cache), 1)

    async def test_coalesce_and_concurrency(self):
        active = peak = 0
        async def model(**kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.08)
            active -= 1
            return result()
        self.ctx.llm_generate.side_effect = model
        await asyncio.gather(*(self.p._judge(str(path), event(path, str(i)))
                               for i, path in enumerate(self.paths + self.paths)))
        self.assertEqual(peak, 3)
        self.assertEqual(self.ctx.llm_generate.await_count, 5)

    async def test_retry_uncached_error(self):
        self.p.engine.retries = 1
        self.ctx.llm_generate.side_effect = [asyncio.TimeoutError(), result()]
        await self.send(0)
        self.assertEqual(self.ctx.llm_generate.await_count, 2)
        self.p.engine.retries = 0
        self.ctx.llm_generate.side_effect = [NS(completion_text="bad"), result()]
        await self.send(1, 1)
        self.assertEqual(self.ctx.llm_generate.await_count, 4)

    async def test_timeout(self):
        async def model(**kw):
            await asyncio.sleep(10)
        self.ctx.llm_generate.side_effect = model
        self.p.engine.timeout = .02
        await asyncio.wait_for(self.send(0), 2)
        self.assertFalse(self.p.engine.pending)
        self.assertFalse(self.p.last_reply)

    async def test_reload_failure_and_change(self):
        await self.send(0)
        old = self.p.library
        p = self.p.refs_dir / "A/1.png"
        p.write_bytes(b"bad")
        await self.p._reload_refs()
        self.assertIs(self.p.library, old)
        self.assertTrue(all(s.exists() for s in old.sheets))
        p.write_bytes(self.paths[2].read_bytes())
        await self.p._reload_refs()
        self.assertNotEqual(self.p.library.revision, old.revision)
        await self.send(0)
        self.assertEqual(self.ctx.llm_generate.await_count, 2)

    async def test_reload_during_call(self):
        async def model(**kwargs):
            (self.p.refs_dir / "A").rename(self.p.refs_dir / "Z")
            await self.p._reload_refs()
            return result()
        self.ctx.llm_generate.side_effect = model
        await self.send(0)
        self.assertEqual(self.p.records.ranks(self.room), [("A", 1)])
        self.assertFalse(self.p.engine.cache)

    async def test_allow_list(self):
        for allow, expected in [([], True), (["42"], True), ([self.room], True),
                                (["other:GroupMessage:42"], False), (["99"], False)]:
            self.cfg["group_whitelist"] = allow
            self.assertEqual(self.p._allowed(event(self.paths[0])), expected)

    async def test_commands(self):
        ev = event(self.paths[0], text="/认亲鉴定")
        await self.p.on_group_image(ev)
        self.assertFalse(self.p.tasks)
        text = await anext(self.p.identify(ev))
        self.assertIn("脸型神态", text)
        self.assertIn("间隔", await anext(self.p.identify(ev)))
        self.assertIn("缓存", await anext(self.p.cmd_test(ev)))
        self.assertEqual(self.p.records.today(self.room), (0, 0, 0))
        await anext(self.p.mode_command(ev, "严谨"))
        self.assertEqual(self.p._mode(self.room), "严谨")
        self.assertEqual(self.p._mode("other"), "宽松")
        self.assertIn("严谨", self.p.records.initialize().values())
        await self.send(0)
        for handler in (self.p.mine, self.p.ranking, self.p.stats, self.p.cmd_status):
            self.assertTrue(await anext(handler(ev)))


if __name__ == "__main__":
    unittest.main()
