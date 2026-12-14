"""与 AstrBot 无关的纯逻辑：读取参考图、拼参考图总览、解析模型回答。

单独放一个文件，方便脱离 AstrBot 测试。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    PIL_OK = True
except ImportError:  # AstrBot 自带 Pillow，这里只是兜底
    PIL_OK = False

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

REFS_README = """插件第一次加载时，已经把自带的 10 个角色复制到这里（来自官方介绍页的角色立绘）。
你也可以自己加图或加角色：一个角色一个文件夹，文件夹名就是回复里用的角色名。
文件夹里可以放一个 info.txt，写这个角色的外貌特征，识别时会一起发给模型。

例如：
  refs/
    トジロウ/
      1.png
      2.jpg
    另一个角色/
      a.png

每个角色放 2～3 张最能看出特征的图（正脸立绘、全身图）就够了。
文件夹名以 _ 或 . 开头的会被忽略。
放好后在群里发 /jurodo reload（管理员）或在 WebUI 重载插件。
"""


@dataclass
class Character:
    name: str
    images: list[Path] = field(default_factory=list)
    info: str = ""  # 角色文件夹里 info.txt 的外貌描述，可为空


def ensure_refs_dir(refs_dir: Path) -> None:
    refs_dir.mkdir(parents=True, exist_ok=True)
    readme = refs_dir / "_说明.txt"
    if not readme.exists():
        readme.write_text(REFS_README, encoding="utf-8")


def load_characters(refs_dir: Path, per_char: int) -> list[Character]:
    """每个子文件夹是一个角色；每个角色最多取 per_char 张图。"""
    chars: list[Character] = []
    if not refs_dir.is_dir():
        return chars
    for sub in sorted(refs_dir.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.name.startswith(("_", ".")):
            continue
        imgs = sorted(
            p
            for p in sub.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if imgs:
            info = ""
            info_file = sub / "info.txt"
            if info_file.is_file():
                info = " ".join(info_file.read_text(encoding="utf-8").split())[:300]
            chars.append(Character(sub.name, imgs[: max(1, per_char)], info))
    return chars


def install_default_refs(default_dir: Path, refs_dir: Path) -> int:
    """第一次加载时把插件自带的参考图复制到数据目录，之后不再覆盖。

    删掉 refs/.defaults_installed 再重载，就会把缺的角色补回来。
    """
    marker = refs_dir / ".defaults_installed"
    if marker.exists() or not default_dir.is_dir():
        return 0
    import shutil

    copied = 0
    for sub in sorted(default_dir.iterdir()):
        if not sub.is_dir() or (refs_dir / sub.name).exists():
            continue
        shutil.copytree(sub, refs_dir / sub.name)
        copied += 1
    marker.write_text("delete this file and reload to restore missing defaults\n")
    return copied


def _fingerprint(chars: list[Character], *params) -> str:
    h = hashlib.sha1("|".join(map(str, params)).encode())
    for c in chars:
        h.update(c.name.encode())
        for p in c.images:
            st = p.stat()
            h.update(f"{p.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()[:12]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _layout(chars: list[Character], cell_w: int, cell_h: int, max_w: int, max_h: int):
    """把角色按格子排进若干张图。每个角色占 len(images) 个格子，不跨行。

    返回 [ [ (角色序号, x, y), ... ], ... ]，每个内层列表是一张图。
    """
    sheets, cur, x, y = [], [], 0, 0
    for i, ch in enumerate(chars):
        w = cell_w * len(ch.images)
        if x and x + w > max_w:
            x, y = 0, y + cell_h
        if cur and y + cell_h > max_h:
            sheets.append(cur)
            cur, x, y = [], 0, 0
        cur.append((i, x, y))
        x += w
    if cur:
        sheets.append(cur)
    return sheets


def build_sheets(
    chars: list[Character],
    out_dir: Path,
    cell_w: int = 300,
    cell_h: int = 420,
    max_w: int = 1500,
    max_h: int = 1260,
) -> list[Path]:
    """把参考图拼成几张总览图。每个角色一个带框的区块，左上角写编号（1、2、3…）。

    模型只认编号，编号和角色名、外貌描述的对应关系写在提示词里，
    这样不用在图上画日文字，也省掉一张一张发参考图的开销。
    """
    if not PIL_OK:
        raise RuntimeError("缺少 Pillow，无法拼参考图")
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = _fingerprint(chars, cell_w, cell_h, max_w, max_h)
    plan = _layout(chars, cell_w, cell_h, max_w, max_h)
    cached = sorted(out_dir.glob(f"sheet_{fp}_*.jpg"))
    if cached and len(cached) == len(plan):
        return cached
    for old in out_dir.glob("sheet_*.jpg"):
        old.unlink(missing_ok=True)

    font = _font(cell_h // 9)
    pad = 6
    sheets: list[Path] = []
    for s, items in enumerate(plan):
        width = max(x + cell_w * len(chars[i].images) for i, x, _ in items)
        height = max(y for _, _, y in items) + cell_h
        sheet = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(sheet)
        for i, x, y in items:
            ch = chars[i]
            for k, path in enumerate(ch.images):
                try:
                    with Image.open(path) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((cell_w - 2 * pad, cell_h - 2 * pad))
                        cx = x + k * cell_w + (cell_w - im.width) // 2
                        cy = y + (cell_h - im.height) // 2
                        sheet.paste(im, (cx, cy))
                except Exception:
                    continue
            bw = cell_w * len(ch.images)
            draw.rectangle([x + 1, y + 1, x + bw - 2, y + cell_h - 2], outline=(20, 20, 20), width=3)
            label = str(i + 1)
            box = draw.textbbox((0, 0), label, font=font)
            lw, lh = box[2] - box[0] + 24, box[3] - box[1] + 20
            draw.rectangle([x + 3, y + 3, x + 3 + lw, y + 3 + lh], fill=(20, 20, 20))
            draw.text((x + 3 + lw // 2, y + 3 + lh // 2), label, fill="white", font=font, anchor="mm")
        path = out_dir / f"sheet_{fp}_{s:02d}.jpg"
        sheet.save(path, "JPEG", quality=88)
        sheets.append(path)
    return sheets


@dataclass
class ImageInfo:
    width: int
    height: int
    fmt: str
    animated: bool


def inspect_image(path: str | Path) -> ImageInfo | None:
    if not PIL_OK:
        return None
    try:
        with Image.open(path) as im:
            return ImageInfo(
                im.width,
                im.height,
                (im.format or "").upper(),
                bool(getattr(im, "is_animated", False)),
            )
    except Exception:
        return None


SYSTEM_PROMPT = """你是一个图片比对裁判，判断一张图里的角色是不是参考图里的某个角色。

参考总览图：每个黑框是一个角色，框左上角黑底白字的数字是这个角色的编号。
提示词里还给了每个角色的外貌文字描述，可以和参考图一起对照。
最后一张图是待判断的图片，可能是官方图、同人图、表情包或梗图，画风、构图和裁切都会不同，常常只有头部或半身，还可能配了文字。

判断依据：物种和脸型、毛色和花纹、发型、体型、标志性服装或配饰。
只是同为兽人、同为某种动物，不算同一个角色。
表情包和梗图里出现这些角色，同样算匹配。
图里根本没有角色（风景、纯文字、无关截图等）时，match 为 false。

只输出一个 JSON，不要输出别的内容：
{"match": true 或 false, "id": 角色编号或 null, "confidence": 0 到 1 的小数, "reason": "一句话理由"}"""


def build_user_prompt(chars: list[Character], n_sheets: int) -> str:
    lines = [
        f"{i}. {c.name}" + (f"：{c.info}" if c.info else "")
        for i, c in enumerate(chars, 1)
    ]
    return (
        f"前 {n_sheets} 张是参考总览图，最后 1 张是待判断的图片。\n"
        "编号对应的角色：\n" + "\n".join(lines) + "\n请按要求只输出 JSON。"
    )


@dataclass
class Verdict:
    match: bool
    character: str | None
    confidence: float
    reason: str
    raw: str


def parse_verdict(text: str, chars: list[Character]) -> Verdict:
    raw = text or ""
    m = re.search(r"\{.*\}", raw, re.S)
    data: dict = {}
    if m:
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            data = {}
    match = bool(data.get("match", False))
    try:
        conf = float(data.get("confidence", 0) or 0)
    except (TypeError, ValueError):
        conf = 0.0
    conf = min(max(conf, 0.0), 1.0)
    name = None
    cid = data.get("id")
    try:
        if cid is not None and 1 <= int(cid) <= len(chars):
            name = chars[int(cid) - 1].name
    except (TypeError, ValueError):
        name = None
    if name is None and isinstance(cid, str):
        for c in chars:  # 模型偶尔直接写名字
            if c.name == cid.strip():
                name = c.name
    if name is None:
        match = False
    return Verdict(match, name, conf, str(data.get("reason", ""))[:200], raw)


class SafeDict(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def render_reply(template: str, **values) -> str:
    return template.format_map(SafeDict(**values))
