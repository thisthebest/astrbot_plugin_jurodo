import asyncio
import inspect
import time
from collections import deque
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
    MODES, ensure_refs_dir, inspect_image, install_default_refs, render_reply, threshold_for,
)
from .recognition import Engine, prepare_library
from .records import Records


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
        self.library = None
        self.engine = Engine(context, config)
        self.records = Records(self.data_dir / "records.sqlite3")
        self.modes = {}
        self.reload_lock = asyncio.Lock()
        self.last_reply = {}
        self.queues = {}
        self.tasks = set()
        self.manual_busy = set()
        self.manual_time = {}
        self.closed = False

    async def initialize(self):
        ensure_refs_dir(self.refs_dir)
        await asyncio.to_thread(
            install_default_refs, Path(__file__).parent / "default_refs", self.refs_dir
        )
        self.modes = await asyncio.to_thread(self.records.initialize)
        await self._reload_refs()

    async def _reload_refs(self):
        async with self.reload_lock:
            try:
                library = await asyncio.to_thread(
                    prepare_library, self.refs_dir, self.cache_dir,
                    int(self.config.get("refs_per_character", 3)),
                    bool(self.config.get("face_crops", True)),
                )
            except Exception as exc:
                state = "继续使用原参考库" if self.library else "暂停识别"
                logger.error(f"[jurodo] 重载失败，{state}：{exc}")
                return f"重载失败，{state}。请检查参考图和日志。"
            self.library = library
            self.engine.use_library(library.revision)
            msg = f"已载入 {len(library.chars)} 个角色，{len(library.sheets)} 张参考总览图"
            logger.info(f"[jurodo] v1.2.0 {msg}")
            return msg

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

    @staticmethod
    def _room(event):
        gid = str(event.get_group_id() or "")
        platform = str(event.unified_msg_origin).split(":", 1)[0]
        return f"{platform}:GroupMessage:{gid}" if gid else str(event.unified_msg_origin)

    def _allowed(self, event):
        gid = str(event.get_group_id() or "")
        if not gid or event.is_private_chat():
            return False
        wl = {str(x).strip() for x in self.config.get("group_whitelist", []) or []}
        wl.discard("")
        return not wl or gid in wl or self._room(event) in wl or event.unified_msg_origin in wl

    def _mode(self, room):
        return self.modes.get(self.records.key(room), self.config.get("default_mode", "宽松"))

    def _threshold(self):
        return float(self.config.get("confidence_threshold", 0.75))

    def _cooling(self, room):
        return room in self.last_reply and (
            time.monotonic() - self.last_reply[room] < float(self.config.get("cooldown_seconds", 300))
        )

    async def _usable_image(self, img: Comp.Image, seg: dict | None) -> str | None:
        """下载图片并做过滤，能用就返回本地路径。"""
        if self.config.get("skip_stickers", False) and seg and _looks_like_sticker(seg):
            return None
        try:
            path = await asyncio.wait_for(img.convert_to_file_path(), timeout=30)
        except Exception as e:
            logger.debug(f"[jurodo] 图片下载失败：{e}")
            return None
        info = await asyncio.to_thread(inspect_image, path)
        if info is None:
            return None
        min_side = int(self.config.get("min_image_side", 64))
        if min(info.width, info.height) < min_side:
            return None
        if self.config.get("skip_gif", True) and info.fmt == "GIF" and info.animated:
            return None
        return path

    async def _judge(self, path, event, manual=False):
        library = self.library
        if not library:
            raise RuntimeError("参考库未就绪")
        pid = await self._provider_id(event.unified_msg_origin)
        if not pid:
            raise RuntimeError("未配置识图模型")
        return await self.engine.judge(library, path, pid, self._room(event), manual)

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
        if self.closed or not self.config.get("enabled", True) or not self.library:
            return
        text = (event.message_str or "").strip().lstrip("/").lower()
        if text.startswith(("jurodo", "认亲鉴定", "认亲模式", "认亲排行", "认亲统计", "我的认亲")):
            return
        if str(event.get_sender_id()) == str(event.get_self_id()) or not self._allowed(event):
            return
        room = self._room(event)
        if self._cooling(room):
            return
        queue = self.queues.get(room)
        if queue is not None:
            if len(queue) >= max(1, int(self.config.get("queue_size", 8))):
                logger.warning("[jurodo] 群消息队列已满，跳过新消息")
                return
            queue.append(event)
            return
        self.queues[room] = deque([event])
        task = asyncio.create_task(self._worker(room))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _worker(self, room):
        queue = self.queues[room]
        try:
            while queue and not self.closed:
                event = queue.popleft()
                if self._cooling(room):
                    continue
                try:
                    await self._process(event, room)
                except Exception as exc:
                    logger.error(f"[jurodo] 消息处理失败：{type(exc).__name__}")
        finally:
            self.queues.pop(room, None)

    async def _process(self, event, room):
        images = [c for c in event.get_messages() if isinstance(c, Comp.Image)]
        segs = _raw_image_segments(event)
        limit = max(1, int(self.config.get("max_images_per_message", 1)))
        checked = 0
        for i, img in enumerate(images):
            if checked >= limit:
                break
            path = await self._usable_image(img, segs[i] if i < len(segs) else None)
            if not path:
                continue
            checked += 1
            try:
                verdict, source = await self._judge(path, event)
            except Exception as exc:
                logger.error(f"[jurodo] 识别失败：{type(exc).__name__}")
                continue
            mode = self._mode(room)
            chosen = verdict.pick(mode, self._threshold())
            if self.config.get("debug_log", False):
                best = verdict.candidates[0] if verdict.candidates else None
                logger.info(
                    f"[jurodo] {room} {mode} {source} 候选={best.name if best else '无'} "
                    f"相似度={best.similarity if best else 0:.2f} 命中={chosen.name if chosen else '无'}"
                )
            sent = None
            if chosen:
                try:
                    chain = self._reply_chain(event, chosen.name, chosen.similarity)
                    ok = await asyncio.wait_for(self.context.send_message(
                        event.unified_msg_origin, MessageChain(chain)
                    ), timeout=45)
                    if ok is False:
                        raise RuntimeError("发送返回失败")
                    self.last_reply[room] = time.monotonic()
                    sent = chosen.name
                except Exception as exc:
                    logger.error(f"[jurodo] 回复失败，未进入冷却：{type(exc).__name__}")
            try:
                await asyncio.to_thread(self.records.record, room, str(event.get_sender_id()),
                                        sent, source == "缓存")
            except Exception as exc:
                logger.error(f"[jurodo] 统计写入失败：{type(exc).__name__}")
            if sent:
                break

    @filter.command_group("jurodo")
    def jurodo(self):
        """兽劳动认亲"""

    @filter.permission_type(filter.PermissionType.ADMIN)
    @jurodo.command("reload")
    async def cmd_reload(self, event: AstrMessageEvent):
        """安全重载参考图"""
        yield event.plain_result(await self._reload_refs())

    @jurodo.command("status")
    async def cmd_status(self, event: AstrMessageEvent):
        """查看认亲设置和排队情况"""
        room = self._room(event)
        mode = self._mode(room)
        names = "、".join(c.name for c in self.library.chars) if self.library else "参考库未就绪"
        lines = [
            f"自动认亲：{'开' if self.config.get('enabled', True) else '关'}",
            f"本群：{'在范围内' if self._allowed(event) else '不在范围内'}",
            f"模式：{mode} · 外貌阈值 {threshold_for(mode, self._threshold()):.0%}",
            f"角色：{names}",
            f"冷却：{self.config.get('cooldown_seconds', 300)} 秒",
            f"本群排队：{len(self.queues.get(room, ()))} 条",
        ]
        yield event.plain_result("\n".join(lines))

    @filter.command("认亲模式")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def mode_command(self, event: AstrMessageEvent, mode: str = ""):
        """切换本群认亲模式"""
        if not self._allowed(event):
            yield event.plain_result("请在已启用的群里切换模式。")
            return
        room = self._room(event)
        mode = mode.strip()
        if mode not in MODES:
            yield event.plain_result(
                f"当前模式：{self._mode(room)}\n用法：/认亲模式 严谨、宽松 或 疯狂碰瓷"
            )
            return
        await asyncio.to_thread(self.records.set_mode, room, mode)
        self.modes[self.records.key(room)] = mode
        yield event.plain_result(
            f"本群已切换为{mode}模式，外貌阈值 {threshold_for(mode, self._threshold()):.0%}。"
        )

    @filter.command("认亲排行")
    async def ranking(self, event: AstrMessageEvent):
        """本群角色累计认亲排行"""
        if not self._allowed(event):
            return
        ranks = await asyncio.to_thread(self.records.ranks, self._room(event))
        rows = [f"{i}. {name} · {count} 次" for i, (name, count) in enumerate(ranks[:10], 1)]
        yield event.plain_result("本群认亲排行\n" + ("\n".join(rows) or "还没有认亲记录。"))

    @filter.command("我的认亲")
    async def mine(self, event: AstrMessageEvent):
        """查看自己在本群被认亲的次数"""
        if not self._allowed(event):
            return
        ranks = await asyncio.to_thread(
            self.records.ranks, self._room(event), str(event.get_sender_id())
        )
        count = sum(n for _, n in ranks)
        lines = [f"你在本群累计被认亲 {count} 次"]
        lines.extend(f"{name} · {n} 次" for name, n in ranks[:10])
        yield event.plain_result("\n".join(lines))

    @filter.command("认亲统计")
    async def stats(self, event: AstrMessageEvent):
        """今日自动识别、命中和缓存情况"""
        if not self._allowed(event):
            return
        total, hits, cached = await asyncio.to_thread(self.records.today, self._room(event))
        yield event.plain_result(
            f"本群今日自动识别 {total} 张\n"
            f"认亲 {hits} 次 · 命中率 {hits / max(total, 1):.1%}\n"
            f"缓存命中 {cached} 次 · 命中率 {cached / max(total, 1):.1%}"
        )

    @staticmethod
    def _details(verdict, mode, threshold, source):
        chosen = verdict.pick(mode, threshold)
        result = f"会回复 · {chosen.name}" if chosen else "不会回复"
        lines = [
            f"认亲鉴定 · {mode} · {source}",
            f"结果：{result}（阈值 {threshold_for(mode, threshold):.0%}）",
        ]
        if not verdict.candidates:
            return "\n".join(lines + [verdict.reason or "没有可比较的角色"])
        for i, candidate in enumerate(verdict.candidates, 1):
            note = "" if candidate.core_matches(mode) else " · 核心特征不足"
            lines.append(f"{i}. {candidate.name} {candidate.similarity:.1%}{note}")
        best = chosen or verdict.candidates[0]
        lines.append(f"分项 · {best.name}")
        for label, score in zip(("脸型神态", "物种毛色", "体型气质", "服装配饰"), best.scores):
            if score is None:
                lines.append(f"{label}  不可见")
            else:
                bar = "█" * round(score) + "░" * (10 - round(score))
                lines.append(f"{label}  {bar}  {score:g}/10")
        if best.reason:
            lines.append(best.reason)
        return "\n".join(lines)

    async def _manual(self, event, admin=False):
        if not self.library:
            return "参考库未就绪，请管理员检查参考图并重载。"
        chain = event.get_messages()
        image = next((c for c in chain if isinstance(c, Comp.Image)), None)
        if image is None:
            image = next((x for c in chain if isinstance(c, Comp.Reply)
                          for x in (c.chain or []) if isinstance(x, Comp.Image)), None)
        if image is None:
            return "请带图发送，或回复一张图片发送指令。"
        room = self._room(event)
        if not admin:
            interval = float(self.config.get("manual_interval", 10))
            if room in self.manual_busy or time.monotonic() - self.manual_time.get(room, -float("inf")) < interval:
                return "本群正在鉴定或间隔太短，请稍后再试。"
            self.manual_busy.add(room)
        try:
            path = await self._usable_image(image, None)
            if not path:
                return "此图无法读取、太小或属于已跳过的动图。"
            if not admin:
                self.manual_time[room] = time.monotonic()
            verdict, source = await self._judge(path, event, manual=True)
            return self._details(verdict, self._mode(room), self._threshold(), source)
        except Exception as exc:
            logger.error(f"[jurodo] 鉴定失败：{type(exc).__name__}")
            return "鉴定失败，请稍后再试，或请管理员检查识图模型和日志。"
        finally:
            if not admin:
                self.manual_busy.discard(room)

    @filter.command("认亲鉴定")
    async def identify(self, event: AstrMessageEvent):
        """带图或回复图片，查看相似角色和分数"""
        if self._allowed(event) and self.config.get("allow_manual", True):
            yield event.plain_result(await self._manual(event))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @jurodo.command("test")
    async def cmd_test(self, event: AstrMessageEvent):
        """管理员带图或回复图片，不受自动冷却限制"""
        yield event.plain_result(await self._manual(event, admin=True))

    async def terminate(self):
        self.closed = True
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.engine.close()
        self.queues.clear()
