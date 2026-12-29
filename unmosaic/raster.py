"""Unified rasterizer adapter (FreeType, Pillow, DirectWrite) + upstream alphabet delegation."""

from __future__ import annotations

import hashlib
import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Any

import freetype as ft
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unmosaic.paths import CACHE_DIR, MOSAIC_LENS_DIR, WECHAT_MOSAIC_DIR

_FULL_CJK = "".join(chr(cp) for cp in range(0x4E00, 0xA000))
_LOWER = "abcdefghijklmnopqrstuvwxyz "


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load upstream module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _alphabets_mod() -> Any:
    return _load_module("_mosaic_lens_alphabets", MOSAIC_LENS_DIR / "python" / "alphabets.py")


@lru_cache(maxsize=1)
def _dwrite_mod() -> Any:
    return _load_module("_wechat_mosaic_dwrite", WECHAT_MOSAIC_DIR / "scripts" / "dwrite.py")


def get_alphabet(name: str = "common", extra: str = "") -> str:
    """Return ordered search alphabet delegating directly to mosaic-lens."""
    mod = _alphabets_mod()
    if name == "common":
        chars = mod.COMMON
    elif name == "full":
        chars = _FULL_CJK
    elif name == "lower":
        chars = _LOWER
    elif name in mod.ALPHABETS:
        chars = mod.alphabet(name)
    else:
        raise ValueError(f"Unknown alphabet {name!r}; expected common, full, lower, or {mod.ALPHABETS}")
    if extra:
        chars = "".join(dict.fromkeys(chars + extra))
    return chars


def get_variants(text: str) -> list[dict[str, Any]]:
    """Return Unihan simplified/traditional mappings from mosaic-lens."""
    return _alphabets_mod().variants(text)


def _font_family_from_path(font_path: Path) -> str:
    stem = font_path.stem.lower()
    mapping = {
        "msyh": "Microsoft YaHei",
        "msyhbd": "Microsoft YaHei",
        "msyhl": "Microsoft YaHei",
        "simhei": "SimHei",
        "simsun": "SimSun",
        "deng": "DengXian",
        "simkai": "KaiTi",
        "simfang": "FangSong",
        "consola": "Consolas",
        "arial": "Arial",
        "cour": "Courier New",
    }
    return mapping.get(stem, "Microsoft YaHei")


def _render_freetype_line(
    text: str,
    face: ft.Face,
    size: int,
    width: int,
    height: int,
    x: float,
    baseline: float,
    advance: float | None,
    fg: int,
    bg: int,
) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=np.float32)
    face.set_pixel_sizes(0, int(size))
    pen_x = float(x)
    for ch in text:
        face.load_char(ch, ft.FT_LOAD_RENDER | ft.FT_LOAD_TARGET_NORMAL)
        glyph = face.glyph
        bmp = glyph.bitmap
        if bmp.rows > 0 and bmp.width > 0:
            buf = np.array(bmp.buffer, dtype=np.float32).reshape(bmp.rows, bmp.pitch)[:, : bmp.width] / 255.0
            gx = int(round(pen_x + glyph.bitmap_left))
            gy = int(round(baseline - glyph.bitmap_top))
            sx0, sy0 = max(0, -gx), max(0, -gy)
            dx0, dy0 = max(0, gx), max(0, gy)
            cw = min(bmp.width - sx0, width - dx0)
            ch_h = min(bmp.rows - sy0, height - dy0)
            if cw > 0 and ch_h > 0:
                canvas[dy0 : dy0 + ch_h, dx0 : dx0 + cw] = np.maximum(
                    canvas[dy0 : dy0 + ch_h, dx0 : dx0 + cw],
                    buf[sy0 : sy0 + ch_h, sx0 : sx0 + cw],
                )
        pen_x += float(advance) if advance is not None else float(glyph.advance.x) / 64.0
    return (float(bg) + (float(fg) - float(bg)) * canvas).astype(np.float32)


def _render_directwrite_line(
    text: str,
    font_path: Path,
    size: int,
    width: int,
    height: int,
    x: float,
    baseline: float,
    advance: float | None,
    fg: int,
    bg: int,
) -> np.ndarray:
    dw = _dwrite_mod()
    family = _font_family_from_path(font_path)
    clamped_size = max(10, min(42, int(size)))
    gh = clamped_size + (clamped_size + 2) // 3 + 2
    canvas = np.zeros((height, width), dtype=np.float32)
    raw = dw.subpixels(text, clamped_size, family, 400)
    stride = clamped_size * gh * 3
    pen_x = float(x)
    step = float(advance) if advance is not None else float(clamped_size)
    for i in range(len(text)):
        chunk = raw[i * stride : (i + 1) * stride]
        rgb = np.frombuffer(chunk, dtype=np.uint8).reshape(gh, clamped_size, 3).astype(np.float32) / 255.0
        alpha = rgb.mean(axis=2)
        gx = int(round(pen_x))
        gy = int(round(baseline - clamped_size))
        sx0, sy0 = max(0, -gx), max(0, -gy)
        dx0, dy0 = max(0, gx), max(0, gy)
        cw = min(clamped_size - sx0, width - dx0)
        ch_h = min(gh - sy0, height - dy0)
        if cw > 0 and ch_h > 0:
            canvas[dy0 : dy0 + ch_h, dx0 : dx0 + cw] = np.maximum(
                canvas[dy0 : dy0 + ch_h, dx0 : dx0 + cw],
                alpha[sy0 : sy0 + ch_h, sx0 : sx0 + cw],
            )
        pen_x += step
    return (float(bg) + (float(fg) - float(bg)) * canvas).astype(np.float32)


def render_line(
    text: str,
    font_path: Path,
    size: int,
    width: int,
    height: int,
    x: float = 0.0,
    baseline: float | None = None,
    advance: float | None = None,
    fg: int = 0,
    bg: int = 255,
    backend: str = "freetype",
    face_index: int = 0,
) -> np.ndarray:
    """Render a single text line onto (height, width) float32 [0, 255]."""
    font_path = Path(font_path)
    base = float(baseline) if baseline is not None else float(int(round(size * 0.92)))

    if backend == "freetype":
        face = ft.Face(str(font_path), index=face_index)
        return _render_freetype_line(text, face, size, width, height, x, base, advance, fg, bg)

    if backend == "directwrite":
        return _render_directwrite_line(text, font_path, size, width, height, x, base, advance, fg, bg)

    if backend == "pillow":
        img = Image.new("L", (int(width), int(height)), int(bg))
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype(str(font_path), int(size), index=face_index)
        if advance is None:
            draw.text((float(x), base), text, fill=int(fg), font=font, anchor="ls")
        else:
            pen_x = float(x)
            for ch in text:
                draw.text((pen_x, base), ch, fill=int(fg), font=font, anchor="ls")
                pen_x += float(advance)
        return np.asarray(img, dtype=np.float32)

    raise ValueError(f"Unknown raster backend: {backend!r}")


def _cache_key(
    chars: str,
    font_path: Path,
    size: int,
    cell_w: int,
    cell_h: int,
    x_off: float,
    baseline: float,
    backend: str,
    face_index: int,
) -> str:
    h = hashlib.sha256()
    st = font_path.stat()
    h.update(f"{font_path.name}|{st.st_size}|{face_index}|{size}|{cell_w}|{cell_h}|{x_off:.3f}|{baseline:.3f}|{backend}".encode("utf-8"))
    h.update(chars.encode("utf-8"))
    return h.hexdigest()[:24]


def build_glyph_bank(
    chars: str,
    font_path: Path,
    size: int,
    cell_w: int,
    cell_h: int,
    x_off: float,
    baseline: float,
    fg: int = 0,
    bg: int = 255,
    backend: str = "freetype",
    face_index: int = 0,
    use_cache: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Render each supported character into (N, cell_h, cell_w) float32 [0, 255].

    Local cache under .cache/glyphs stores ONLY font ink masks, never screenshots or guesses.
    """
    font_path = Path(font_path)
    cache_file = CACHE_DIR / "glyphs" / f"{_cache_key(chars, font_path, size, cell_w, cell_h, x_off, baseline, backend, face_index)}.npz"
    if use_cache and cache_file.is_file():
        data = np.load(cache_file, allow_pickle=False)
        kept = list(str(data["chars"].item()))
        alpha = data["alpha"].astype(np.float32) / 255.0
        imgs = (float(bg) + (float(fg) - float(bg)) * alpha).astype(np.float32)
        return kept, imgs

    kept_chars: list[str] = []
    alpha_list: list[np.ndarray] = []

    if backend == "freetype":
        face = ft.Face(str(font_path), index=face_index)
        face.set_pixel_sizes(0, int(size))
        for ch in chars:
            if ch != " " and not face.get_char_index(ord(ch)):
                continue
            face.load_char(ch, ft.FT_LOAD_RENDER | ft.FT_LOAD_TARGET_NORMAL)
            glyph = face.glyph
            bmp = glyph.bitmap
            mask = np.zeros((cell_h, cell_w), dtype=np.uint8)
            if bmp.rows > 0 and bmp.width > 0:
                buf = np.array(bmp.buffer, dtype=np.uint8).reshape(bmp.rows, bmp.pitch)[:, : bmp.width]
                gx = int(round(x_off + glyph.bitmap_left))
                gy = int(round(baseline - glyph.bitmap_top))
                sx0, sy0 = max(0, -gx), max(0, -gy)
                dx0, dy0 = max(0, gx), max(0, gy)
                cw = min(bmp.width - sx0, cell_w - dx0)
                ch_h = min(bmp.rows - sy0, cell_h - dy0)
                if cw > 0 and ch_h > 0:
                    mask[dy0 : dy0 + ch_h, dx0 : dx0 + cw] = buf[sy0 : sy0 + ch_h, sx0 : sx0 + cw]
            kept_chars.append(ch)
            alpha_list.append(mask)
    elif backend == "directwrite":
        dw = _dwrite_mod()
        family = _font_family_from_path(font_path)
        clamped_size = max(10, min(42, int(size)))
        gh = clamped_size + (clamped_size + 2) // 3 + 2
        stride = clamped_size * gh * 3
        for start in range(0, len(chars), 2048):
            chunk_str = chars[start : start + 2048]
            raw = dw.subpixels(chunk_str, clamped_size, family, 400)
            for i, ch in enumerate(chunk_str):
                rgb = np.frombuffer(raw[i * stride : (i + 1) * stride], dtype=np.uint8).reshape(gh, clamped_size, 3)
                g_u8 = np.round(rgb.mean(axis=2)).astype(np.uint8)
                mask = np.zeros((cell_h, cell_w), dtype=np.uint8)
                gx = int(round(x_off))
                gy = int(round(baseline - clamped_size))
                sx0, sy0 = max(0, -gx), max(0, -gy)
                dx0, dy0 = max(0, gx), max(0, gy)
                cw = min(clamped_size - sx0, cell_w - dx0)
                ch_h = min(gh - sy0, cell_h - dy0)
                if cw > 0 and ch_h > 0:
                    mask[dy0 : dy0 + ch_h, dx0 : dx0 + cw] = g_u8[sy0 : sy0 + ch_h, sx0 : sx0 + cw]
                kept_chars.append(ch)
                alpha_list.append(mask)
    else:
        font = ImageFont.truetype(str(font_path), int(size), index=face_index)
        for ch in chars:
            im = Image.new("L", (cell_w, cell_h), 0)
            ImageDraw.Draw(im).text((float(x_off), float(baseline)), ch, fill=255, font=font, anchor="ls")
            kept_chars.append(ch)
            alpha_list.append(np.asarray(im, dtype=np.uint8))

    alpha_u8 = np.stack(alpha_list, axis=0) if alpha_list else np.zeros((0, cell_h, cell_w), dtype=np.uint8)
    if use_cache and kept_chars:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, chars="".join(kept_chars), alpha=alpha_u8)

    alpha = alpha_u8.astype(np.float32) / 255.0
    imgs = (float(bg) + (float(fg) - float(bg)) * alpha).astype(np.float32)
    return kept_chars, imgs
