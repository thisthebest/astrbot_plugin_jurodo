import asyncio
import inspect
import time
from pathlib import Path

import astrbot.api.message_components as Comp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.event.filter import CustomFilter
from astrbot.api.star import Context, Star

try:  # AstrBot >= 4.30
    from astrbot.api.util import get_astrbot_data_path
except ImportError:  # 旧版本
    from astrbot.core.utils.astrbot_path import get_astrbot_data_path

from .matcher import (
    SYSTEM_PROMPT,
    Character,
    build_sheets,
    build_user_prompt,
    ensure_refs_dir,
    inspect_image,
    install_default_refs,
    load_characters,
    parse_verdict,
    render_reply,
)

PLUGIN_NAME = "astrbot_plugin_jurodo"


class HasImage(CustomFilter):
    """只放行带图片的群消息，避免每条群消息都进到插件里。"""

    def filter(self, event: AstrMessageEvent, cfg) -> bool:
        if event.is_private_chat():
            return False
        return any(isinstance(c, Comp.Image) for c in event.get_messages())


def _raw_image_segments(event: AstrMessageEvent) -> list[dict]:
    """从 OneBot(QQ) 原始消息里取出 image 段的 data，用来识别表情包。

    其他平台拿不到时返回空列表，不影响主流程。
    """
    try:
        raw = event.message_obj.raw_message
        msg = raw.get("message") if hasattr(raw, "get") else None
        if not isinstance(msg, list):
            return []
        return [
            seg.get("data", {}) or {}
            for seg in msg
            if isinstance(seg, dict) and seg.get("type") == "image"
        ]
    except Exception:
        return []


def _looks_like_sticker(data: dict) -> bool:
    sub_type = str(data.get("sub_type", data.get("subType", "0")))
    summary = str(data.get("summary", ""))
    return sub_type not in ("0", "") or "表情" in summary


class JurodoPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.data_dir = Path(get_astrbot_data_path()) / "plugin_data" / PLUGIN_NAME
        self.refs_dir = self.data_dir / "refs"
        self.cache_dir = self.data_dir / "cache"
        self.chars: list[Character] = []
        self.sheets: list[Path] = []
        self.last_reply: dict[str, float] = {}  # 群 -> 上次回复时间
        self.last_check: dict[str, float] = {}  # 群 -> 上次识别时间
        self.busy: set[str] = set()  # 正在识别的群
        self.tasks: set[asyncio.Task] = set()

    async def initialize(self):
        ensure_refs_dir(self.refs_dir)
        n = install_default_refs(Path(__file__).parent / "default_refs", self.refs_dir)
        if n:
            logger.info(f"[jurodo] 已复制 {n} 个自带角色的参考图到 {self.refs_dir}")
        self._reload_refs()

    # ---------------- 参考图 ----------------

    def _reload_refs(self) -> str:
        per_char = int(self.config.get("refs_per_character", 3))
        self.chars = load_characters(self.refs_dir, per_char)
        self.sheets = []
        if not self.chars:
            msg = f"还没有参考图，请把图片放到 {self.refs_dir}/<角色名>/ 里"
            logger.warning(f"[jurodo] {msg}")
            return msg
        try:
            self.sheets = build_sheets(self.chars, self.cache_dir)
        except Exception as e:
            logger.error(f"[jurodo] 拼参考图失败：{e}")
            return f"拼参考图失败：{e}"
        names = "、".join(c.name for c in self.chars)
        msg = f"外貌认亲模式，已载入 {len(self.chars)} 个角色：{names}（{len(self.sheets)} 张总览图）"
        logger.info(f"[jurodo] {msg}")
        return msg

    # ---------------- 工具函数 ----------------

    async def _provider_id(self, umo: str) -> str | None:
        pid = str(self.config.get("vision_provider_id", "") or "").strip()
        if pid:
            return pid
        try:
            r = self.context.get_current_chat_provider_id(umo=umo)
            if inspect.isawaitable(r):
                r = await r
            if r:
                return r
        except Exception:
            pass
        try:  # 旧版本接口
            prov = self.context.get_using_provider(umo)
            return prov.meta().id if prov else None
        except Exception:
            return None

    def _group_allowed(self, gid: str) -> bool:
        wl = [str(x).strip() for x in self.config.get("group_whitelist", []) or []]
        wl = [x for x in wl if x]
        return not wl or gid in wl

    async def _usable_image(self, img: Comp.Image, seg: dict | None) -> str | None:
        """下载图片并做过滤，能用就返回本地路径。"""
        if self.config.get("skip_stickers", False) and seg and _looks_like_sticker(seg):
            return None
        try:
            path = await img.convert_to_file_path()
        except Exception as e:
            logger.debug(f"[jurodo] 图片下载失败：{e}")
            return None
        info = inspect_image(path)
        if info is None:
            return path  # 读不了尺寸就交给模型
        min_side = int(self.config.get("min_image_side", 64))
        if min(info.width, info.height) < min_side:
            return None
        if self.config.get("skip_gif", True) and info.fmt == "GIF" and info.animated:
            return None
        return path

    async def _judge(self, image_path: str, umo: str):
        pid = await self._provider_id(umo)
        if not pid:
            raise RuntimeError("没有可用的模型提供商，请在插件配置里选一个支持图片的模型")
        resp = await self.context.llm_generate(
            chat_provider_id=pid,
            system_prompt=SYSTEM_PROMPT,
            prompt=build_user_prompt(self.chars, len(self.sheets)),
            image_urls=[str(p) for p in self.sheets] + [image_path],
        )
        return parse_verdict(getattr(resp, "completion_text", "") or "", self.chars)

    def _reply_chain(self, event: AstrMessageEvent, character: str, conf: float):
        text = render_reply(
            self.config.get("reply_template", ""),
            character=character,
            confidence=f"{conf:.0%}",
            sender=event.get_sender_name(),
        )
        chain = []
        if self.config.get("quote_original", True) and event.message_obj.message_id:
            chain.append(Comp.Reply(id=event.message_obj.message_id))
        chain.append(Comp.Plain(text))
        return chain

    # ---------------- 自动识别 ----------------

    @filter.custom_filter(HasImage)
    async def on_group_image(self, event: AstrMessageEvent):
        if not self.config.get("enabled", True) or not self.chars:
            return
        text = (event.message_str or "").strip().lstrip("/")
        if text.lower().startswith("jurodo"):
            return  # 交给 /jurodo test
        if str(event.get_sender_id()) == str(event.get_self_id()):
            return
        gid = str(event.get_group_id() or "")
        if not gid or not self._group_allowed(gid):
            return
        now = time.time()
        if now - self.last_reply.get(gid, 0) < float(self.config.get("cooldown_seconds", 300)):
            return
        if now - self.last_check.get(gid, 0) < float(self.config.get("min_check_interval", 10)):
            return
        if gid in self.busy:
            return
        self.busy.add(gid)
        self.last_check[gid] = now
        # 识别要几秒，放到后台做，不卡住机器人其他功能
        task = asyncio.create_task(self._process(event, gid))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _process(self, event: AstrMessageEvent, gid: str):
        try:
            images = [c for c in event.get_messages() if isinstance(c, Comp.Image)]
            segs = _raw_image_segments(event)
            limit = max(1, int(self.config.get("max_images_per_message", 1)))
            threshold = float(self.config.get("confidence_threshold", 0.75))
            checked = 0
            for i, img in enumerate(images):
                if checked >= limit:
                    break
                seg = segs[i] if i < len(segs) else None
                path = await self._usable_image(img, seg)
                if not path:
                    continue
                checked += 1
                v = await self._judge(path, event.unified_msg_origin)
                if self.config.get("debug_log", False):
                    logger.info(
                        f"[jurodo] 群 {gid}: hit={v.should_reply(threshold)} 角色={v.character} "
                        f"外貌相似度={v.similarity:.2f} 理由={v.reason}"
                    )
                if v.should_reply(threshold):
                    self.last_reply[gid] = time.time()
                    await self.context.send_message(
                        event.unified_msg_origin,
                        MessageChain(self._reply_chain(event, v.character, v.similarity)),
                    )
                    return
        except Exception as e:
            logger.error(f"[jurodo] 识别出错：{e}")
        finally:
            self.busy.discard(gid)

    # ---------------- 管理指令 ----------------

    @filter.command_group("jurodo")
    def jurodo(self):
        """兽劳动识图插件"""

    @filter.permission_type(filter.PermissionType.ADMIN)
    @jurodo.command("reload")
    async def cmd_reload(self, event: AstrMessageEvent):
        """重新读取参考图"""
        yield event.plain_result(self._reload_refs())

    @jurodo.command("status")
    async def cmd_status(self, event: AstrMessageEvent):
        """查看插件状态"""
        gid = str(event.get_group_id() or "")
        lines = [
            f"开关：{'开' if self.config.get('enabled', True) else '关'}",
            f"角色：{'、'.join(c.name for c in self.chars) or '（还没有参考图）'}",
            f"本群：{'在范围内' if gid and self._group_allowed(gid) else '不在范围内'}",
            f"外貌相似度阈值：{self.config.get('confidence_threshold', 0.75)}",
            f"冷却：{self.config.get('cooldown_seconds', 300)} 秒",
        ]
        yield event.plain_result("\n".join(lines))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @jurodo.command("test")
    async def cmd_test(self, event: AstrMessageEvent):
        """测试识别：带一张图发送，或回复一张图发送。不受冷却限制。"""
        if not self.chars:
            yield event.plain_result(self._reload_refs())
            return
        images = [c for c in event.get_messages() if isinstance(c, Comp.Image)]
        if not images:
            for c in event.get_messages():
                if isinstance(c, Comp.Reply) and c.chain:
                    images = [x for x in c.chain if isinstance(x, Comp.Image)]
                    break
        if not images:
            yield event.plain_result("请带一张图发送 /jurodo test，或回复一张图发送。")
            return
        try:
            path = await images[0].convert_to_file_path()
            v = await self._judge(path, event.unified_msg_origin)
        except Exception as e:
            yield event.plain_result(f"识别出错：{e}")
            return
        threshold = float(self.config.get("confidence_threshold", 0.75))
        hit = v.should_reply(threshold)
        yield event.plain_result(
            f"结果：{'会回复' if hit else '不会回复'}\n"
            f"角色：{v.character or '无'}\n"
            f"外貌相似度：{v.similarity:.2f}（阈值 {threshold}）\n"
            f"理由：{v.reason or '（模型没给）'}"
        )

    async def terminate(self):
        for t in list(self.tasks):
            t.cancel()
