"""Workspace paths, Windows font resolution, and UTF-8 subprocess environment."""

from __future__ import annotations

import os
from functools import lru_cache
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

LOCAL_FONTS_DIR = ROOT / "fonts"
USER_FONTS_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"


def _windows_fonts_dir() -> Path | None:
    """Locate the Windows font directory from the environment, not a fixed drive."""
    windows_dir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if not windows_dir:
        system_drive = os.environ.get("SystemDrive", "").rstrip(":\\/")
        windows_dir = f"{system_drive}:{os.sep}Windows" if system_drive else ""
    return Path(windows_dir) / "Fonts" if windows_dir else None


FONTS_DIR = _windows_fonts_dir() or LOCAL_FONTS_DIR

SYSTEM_COMMON_FONTS: tuple[str, ...] = (
    # CJK / East Asian
    "MiSans-Regular.otf",
    "msyh.ttc",
    "Deng.ttf",
    "simhei.ttf",
    "simsun.ttc",
    "msjh.ttc",
    "STXIHEI.TTF",
    "STSONG.TTF",
    "STKAITI.TTF",
    "STFANGSO.TTF",
    "simkai.ttf",
    "simfang.ttf",
    "YuGothR.ttc",
    "malgun.ttf",
    "msgothic.ttc",
    "PingFang.ttc",
    "Hiragino Sans GB.ttc",
    # Western UI / Office / Web
    "segoeui.ttf",
    "SegUIVar.ttf",
    "arial.ttf",
    "calibri.ttf",
    "tahoma.ttf",
    "verdana.ttf",
    "trebuc.ttf",
    "Candara.ttf",
    "corbel.ttf",
    "bahnschrift.ttf",
    "micross.ttf",
    "SansSerifCollection.ttf",
    "georgia.ttf",
    "times.ttf",
    "cambria.ttc",
    "pala.ttf",
    "GOTHIC.TTF",
    "framd.ttf",
    "constan.ttf",
    "ebrima.ttf",
    "Nirmala.ttf",
    "SFNS.ttf",
    "HelveticaNeue.ttc",
    "Helvetica.ttc",
    # System Mono / Dev
    "consola.ttf",
    "CascadiaMono.ttf",
    "CascadiaCode.ttf",
    "cour.ttf",
    "lucon.ttf",
    "SFNSMono.ttf",
    "Menlo.ttc",
)

_FONT_COVER_CACHE: dict[tuple[Path, str], bool] = {}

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
    "jhenghei": ("msjh.ttc",),
    "正黑": ("msjh.ttc",),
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
    "stxihei": ("STXIHEI.TTF",),
    "stsong": ("STSONG.TTF",),
    "yu gothic": ("YuGothR.ttc",),
    "malgun": ("malgun.ttf",),
    "msgothic": ("msgothic.ttc",),
    "pingfang sc": ("PingFangSC-Regular.otf", "PingFang.ttc"),
    "pingfang": ("PingFangSC-Regular.otf", "PingFang.ttc"),
    "苹方": ("PingFangSC-Regular.otf", "PingFang.ttc"),
    "wechat sans": ("WeChatSansStd-Regular.ttf",),
    "wechatsans": ("WeChatSansStd-Regular.ttf",),
    "微信": ("WeChatSansStd-Regular.ttf",),
    "harmonyos": ("HarmonyOS_Sans_Regular.ttf",),
    "harmony": ("HarmonyOS_Sans_Regular.ttf",),
    "鸿蒙": ("HarmonyOS_Sans_Regular.ttf",),
    "oppo sans 4": ("OPPOSans4-Regular.ttf",),
    "opposans4": ("OPPOSans4-Regular.ttf",),
    "oppo sans": ("OPPOSans-Regular.ttf", "OPPOSans4-Regular.ttf"),
    "opposans": ("OPPOSans-Regular.ttf", "OPPOSans4-Regular.ttf"),
    "oppo": ("OPPOSans-Regular.ttf", "OPPOSans4-Regular.ttf"),
    "vivo sans": ("vivoSans-Regular.ttf",),
    "vivosans": ("vivoSans-Regular.ttf",),
    "vivo": ("vivoSans-Regular.ttf",),
    "misans": ("MiSans-Regular.otf",),
    "mi sans": ("MiSans-Regular.otf",),
    "小米": ("MiSans-Regular.otf",),
    "alibaba": ("AlibabaPuHuiTi-3-55-Regular.ttf",),
    "puhuiti": ("AlibabaPuHuiTi-3-55-Regular.ttf",),
    "普惠体": ("AlibabaPuHuiTi-3-55-Regular.ttf",),
    "noto sans cjk": ("NotoSansCJKsc-Regular.otf",),
    "noto sans sc": ("NotoSansCJKsc-Regular.otf",),
    "notosc": ("NotoSansCJKsc-Regular.otf",),
    "source han": ("NotoSansCJKsc-Regular.otf",),
    "思源黑体": ("NotoSansCJKsc-Regular.otf",),
    "noto sans mono": ("NotoSansMono-Regular.ttf",),
    "noto sans": ("NotoSans-Regular.ttf",),
    "noto serif": ("NotoSerif-Regular.ttf",),
    "noto": ("NotoSans-Regular.ttf", "NotoSansCJKsc-Regular.otf"),
    "roboto mono": ("RobotoMono-Regular.ttf",),
    "roboto": ("Roboto-Regular.ttf",),
    "inter": ("Inter-Regular.ttf",),
    "open sans": ("OpenSans-Regular.ttf",),
    "opensans": ("OpenSans-Regular.ttf",),
    "lato": ("Lato-Regular.ttf",),
    "poppins": ("Poppins-Regular.ttf",),
    "montserrat": ("Montserrat-Regular.ttf",),
    "source sans": ("SourceSans3-Regular.ttf",),
    "sourcesans": ("SourceSans3-Regular.ttf",),
    "ibm plex": ("IBMPlexSans-Regular.ttf",),
    "ibmplex": ("IBMPlexSans-Regular.ttf",),
    "nunito": ("Nunito-Regular.ttf",),
    "dm sans": ("DMSans-Regular.ttf",),
    "dmsans": ("DMSans-Regular.ttf",),
    "work sans": ("WorkSans-Regular.ttf",),
    "worksans": ("WorkSans-Regular.ttf",),
    "ubuntu": ("Ubuntu-Regular.ttf",),
    "dejavu mono": ("DejaVuSansMono.ttf",),
    "dejavu sans mono": ("DejaVuSansMono.ttf",),
    "dejavu": ("DejaVuSans.ttf", "DejaVuSansMono.ttf"),
    "jetbrains": ("JetBrainsMono-Regular.ttf",),
    "fira code": ("FiraCode-Regular.ttf",),
    "firacode": ("FiraCode-Regular.ttf",),
    "source code": ("SourceCodePro-Regular.ttf",),
    "sourcecodepro": ("SourceCodePro-Regular.ttf",),
    "cascadia code": ("CascadiaCode.ttf",),
    "cascadia": ("CascadiaMono.ttf", "CascadiaCode.ttf"),
    "consolas": ("consola.ttf",),
    "consola": ("consola.ttf",),
    "courier": ("cour.ttf",),
    "lucida console": ("lucon.ttf",),
    "arial": ("arial.ttf",),
    "liberation": ("LiberationSans-Regular.ttf",),
    "segoe ui variable": ("SegUIVar.ttf",),
    "segoe ui": ("segoeui.ttf",),
    "sf pro": ("SFNS.ttf",),
    "helvetica": ("HelveticaNeue.ttc", "Helvetica.ttc"),
    "calibri": ("calibri.ttf",),
    "tahoma": ("tahoma.ttf",),
    "verdana": ("verdana.ttf",),
    "trebuchet": ("trebuc.ttf",),
    "candara": ("Candara.ttf",),
    "corbel": ("corbel.ttf",),
    "bahnschrift": ("bahnschrift.ttf",),
    "georgia": ("georgia.ttf",),
    "times": ("times.ttf",),
    "cambria": ("cambria.ttc",),
    "palatino": ("pala.ttf",),
    "century gothic": ("GOTHIC.TTF",),
}

_SKIP_USER_FONT_TOKENS = ("bold", "italic", "oblique", "symbol", "emoji", "ding", "icon", "bd.", "bi.")


def _font_search_dirs() -> tuple[Path, ...]:
    dirs = [LOCAL_FONTS_DIR, USER_FONTS_DIR, FONTS_DIR]
    return tuple(d for d in dirs if d and d.is_dir())


@lru_cache(maxsize=512)
def _resolve_path(raw: str) -> Path:
    return Path(raw).resolve()


def _find_by_hint(hint: str) -> Path | None:
    key = hint.strip().lower()
    if not key:
        return None
    dirs = _font_search_dirs() + (UNPIXEL_DIR / "fonts" / "embed",)
    for hint_key, filenames in _FONT_HINTS.items():
        if hint_key in key:
            for fn in filenames:
                for d in dirs:
                    cand = d / fn
                    if cand.is_file():
                        return _resolve_path(str(cand))
    for d in dirs:
        if not d.is_dir():
            continue
        for cand in sorted(d.iterdir()):
            if cand.is_file() and cand.suffix.lower() in (".ttf", ".otf", ".ttc"):
                if key in cand.stem.lower():
                    return _resolve_path(str(cand))
    return None


def _font_covers_charset(fp: Path, charset: str) -> bool:
    chars = "".join(dict.fromkeys(ch for ch in charset if not ch.isspace()))
    if not chars:
        return True
    rp = _resolve_path(str(fp))
    key = (rp, chars)
    cached = _FONT_COVER_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import freetype as ft

        face = ft.Face(str(rp))
        ok = all(face.get_char_index(ord(ch)) != 0 for ch in chars)
    except Exception:
        ok = False
    _FONT_COVER_CACHE[key] = ok
    return ok


def list_proportional_fonts(charset: str = "") -> list[Path]:
    """Return deduplicated local, system-common, and user-installed font files covering charset."""
    cands: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if not p.is_file() or p.suffix.lower() not in (".ttf", ".otf", ".ttc"):
            return
        rp = _resolve_path(str(p))
        if rp in seen:
            return
        if charset and not _font_covers_charset(rp, charset):
            return
        seen.add(rp)
        cands.append(rp)

    _add(UNPIXEL_DIR / "fonts" / "embed" / "LiberationSans-Regular.ttf")
    if LOCAL_FONTS_DIR.is_dir():
        for fp in sorted(LOCAL_FONTS_DIR.iterdir()):
            _add(fp)

    for sys_dir in (FONTS_DIR, Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path("/usr/share/fonts")):
        if not sys_dir.is_dir():
            continue
        for fn in SYSTEM_COMMON_FONTS:
            cand = sys_dir / fn
            if cand.is_file():
                _add(cand)

    if USER_FONTS_DIR.is_dir():
        for fp in sorted(USER_FONTS_DIR.iterdir()):
            low = fp.name.lower()
            if any(tok in low for tok in _SKIP_USER_FONT_TOKENS):
                continue
            _add(fp)

    if not cands:
        cands.append(resolve_font("zh"))
        cands.append(resolve_font("en"))
    return cands


def resolve_font(
    lang: str = "zh",
    explicit: str | Path | None = None,
    family_hint: str | None = None,
) -> Path:
    """Resolve a local font file path from explicit path/alias, family hint, or fallback chain."""
    if explicit is not None:
        raw = str(explicit)
        p = Path(explicit).expanduser()
        if p.is_file():
            return p.resolve()
        if "/" not in raw and "\\" not in raw and not raw.lower().endswith((".ttf", ".otf", ".ttc")):
            hit = _find_by_hint(raw)
            if hit is not None:
                return hit
        raise FileNotFoundError(f"Font file not found: {p}")

    if family_hint:
        hit = _find_by_hint(family_hint)
        if hit is not None:
            return hit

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
