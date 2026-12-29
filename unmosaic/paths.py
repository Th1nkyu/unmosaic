"""Workspace paths, Windows font resolution, and UTF-8 subprocess environment."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "bin"
ENGINES_DIR = ROOT / "engines"
CACHE_DIR = ROOT / ".cache"

UNPIXEL_DIR = ENGINES_DIR / "unpixel"
MOSAIC_LENS_DIR = ENGINES_DIR / "mosaic-lens"
WECHAT_MOSAIC_DIR = ENGINES_DIR / "wechat-mosaic"

UNPIXEL_BIN = BIN_DIR / "unpixel.exe"
UNPIXEL_MCP_BIN = BIN_DIR / "unpixel-mcp.exe"
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"

FONTS_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

ZH_FONT_FALLBACKS = (
    FONTS_DIR / "msyh.ttc",
    FONTS_DIR / "simhei.ttf",
    FONTS_DIR / "simsun.ttc",
)

EN_FONT_FALLBACKS = (
    FONTS_DIR / "consola.ttf",
    FONTS_DIR / "cour.ttf",
    FONTS_DIR / "arial.ttf",
)

_FONT_HINTS: dict[str, tuple[str, ...]] = {
    "microsoft yahei": ("msyh.ttc", "msyhbd.ttc"),
    "microsoft yahei ui": ("msyh.ttc",),
    "微软雅黑": ("msyh.ttc",),
    "msyh": ("msyh.ttc",),
    "yahei": ("msyh.ttc",),
    "simhei": ("simhei.ttf",),
    "黑体": ("simhei.ttf",),
    "simsun": ("simsun.ttc",),
    "宋体": ("simsun.ttc",),
    "dengxian": ("Deng.ttf",),
    "等线": ("Deng.ttf",),
    "kaiti": ("simkai.ttf",),
    "楷体": ("simkai.ttf",),
    "fangsong": ("simfang.ttf",),
    "仿宋": ("simfang.ttf",),
    "consolas": ("consola.ttf",),
    "consola": ("consola.ttf",),
    "courier": ("cour.ttf",),
    "arial": ("arial.ttf",),
    "segoe ui": ("segoeui.ttf",),
}


def resolve_font(
    lang: str = "zh",
    explicit: str | Path | None = None,
    family_hint: str | None = None,
) -> Path:
    """Resolve a local font file path from explicit path, family hint, or fallback chain."""
    if explicit is not None:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Font file not found: {p}")
        return p.resolve()

    if family_hint:
        key = family_hint.strip().lower()
        for hint_key, filenames in _FONT_HINTS.items():
            if hint_key in key:
                for fn in filenames:
                    cand = FONTS_DIR / fn
                    if cand.is_file():
                        return cand

    chain = EN_FONT_FALLBACKS if lang in ("en", "ascii", "numeric") else ZH_FONT_FALLBACKS
    for cand in chain:
        if cand.is_file():
            return cand

    raise FileNotFoundError(f"No suitable font found for lang={lang!r} in {FONTS_DIR}")


def utf8_env() -> dict[str, str]:
    """Return a copy of os.environ configured for UTF-8 stdio on Windows."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env
