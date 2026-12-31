"""Unified rasterizer adapter (FreeType, Pillow, DirectWrite) + upstream alphabet delegation."""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from dataclasses import dataclass
import hashlib
import importlib.util
import math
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


_DWRITE_EXACT_FAMILIES: dict[str, str] = {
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


@dataclass(frozen=True)
class RenderParams:
    embolden: float = 0.0
    gamma: float = 1.0
    subpixel_dx: float = 0.0
    subpixel_dy: float = 0.0


def directwrite_family_exact(font_path: Path | str) -> str | None:
    """Return exact DirectWrite family name for known installed Windows fonts, else None."""
    return _DWRITE_EXACT_FAMILIES.get(Path(font_path).stem.lower())


def _font_family_from_path(font_path: Path) -> str:
    return directwrite_family_exact(font_path) or "Microsoft YaHei"


def _ft_bitmap_to_u8(glyph: Any) -> np.ndarray | None:
    """Read a FreeType glyph bitmap as contiguous (rows, width) uint8 [0, 255], unpacking 1-bit MONO."""
    raw_b = glyph._FT_GlyphSlot.contents.bitmap
    if raw_b.rows <= 0 or raw_b.width <= 0 or not raw_b.buffer:
        return None
    raw = np.ctypeslib.as_array(raw_b.buffer, shape=(raw_b.rows, abs(raw_b.pitch)))
    if raw_b.pitch < 0:
        raw = raw[::-1]
    if raw_b.pixel_mode == ft.FT_PIXEL_MODE_MONO:
        return (np.unpackbits(raw, axis=1)[:, : raw_b.width] * 255).astype(np.uint8)
    return np.ascontiguousarray(raw[:, : raw_b.width], dtype=np.uint8)


def _box_mean_2d(sprites: np.ndarray, bh: int, bw: int) -> np.ndarray:
    """2D box-average each sprite over a (bh, bw) window matching cell_boxes alignment."""
    bh, bw = max(1, int(bh)), max(1, int(bw))
    py0, py1 = bh // 2, bh - 1 - bh // 2
    px0, px1 = bw // 2, bw - 1 - bw // 2
    p = np.pad(sprites, ((0, 0), (py0 + 1, py1), (px0 + 1, px1)), mode="constant")
    cs = p.cumsum(axis=1).cumsum(axis=2)
    return (cs[:, bh:, bw:] - cs[:, :-bh, bw:] - cs[:, bh:, :-bw] + cs[:, :-bh, :-bw]) / float(bh * bw)


_SPRITE_BANK_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int]] = OrderedDict()
_SPRITE_BANK_CACHE_MAX = 32


def render_sprite_bank(
    font_path: Path | str,
    size: float,
    charset: str,
    *,
    no_hint: bool = False,
    backend: str = "freetype",
    params: RenderParams | None = None,
    box_mean: tuple[int, int] | None = None,
    blur_sigma: float = 0.0,
    compute_grad2: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int]:
    """Render alpha sprites for charset.

    Returns (sprites: (N, H, W), advances: (N,), grad2: (N, H, W) | None, H, W, base_y, x_pad).
    """
    fp = Path(font_path)
    p = params or RenderParams()
    sz_f = float(size)
    blur_s = max(0.0, float(blur_sigma))
    cache_key = (
        str(fp.resolve()),
        round(sz_f, 3),
        hashlib.blake2b(charset.encode("utf-8"), digest_size=12).digest(),
        bool(no_hint),
        backend,
        p,
        box_mean,
        round(blur_s, 3),
        bool(compute_grad2),
    )
    cached = _SPRITE_BANK_CACHE.get(cache_key)
    if cached is not None:
        _SPRITE_BANK_CACHE.move_to_end(cache_key)
        return cached

    sz_ceil = int(math.ceil(sz_f))
    bm_h, bm_w = (max(1, int(box_mean[0])), max(1, int(box_mean[1]))) if box_mean is not None else (0, 0)
    blur_pad = max(4, math.ceil(3.0 * blur_s) + 2) if blur_s > 1e-4 else 0
    x_pad = max(10, bm_w + 2, blur_pad)
    h_g = max(48, sz_ceil + 2 * max(bm_h, blur_pad) + 32)
    w_g = max(40, sz_ceil + x_pad + max(bm_w, blur_pad) + 14)
    base_y = int(round(h_g * 0.72))
    n = len(charset)
    sprites = np.zeros((n, h_g, w_g), dtype=np.float32)
    advances = np.zeros(n, dtype=np.float32)

    if backend == "directwrite":
        family = directwrite_family_exact(fp)
        clamped_size = int(round(sz_f))
        if family is None:
            raise ValueError(f"Font {fp.name!r} has no exact DirectWrite family mapping")
        if not (10 <= clamped_size <= 42):
            raise ValueError(f"DirectWrite size {clamped_size} outside supported range [10, 42]")
        dw = _dwrite_mod()
        gh = clamped_size + (clamped_size + 2) // 3 + 2
        stride = clamped_size * gh * 3
        for start in range(0, n, 2048):
            chunk = charset[start : start + 2048]
            raw = dw.subpixels(chunk, clamped_size, family, 400)
            for i in range(len(chunk)):
                idx = start + i
                advances[idx] = float(clamped_size)
                rgb = np.frombuffer(raw[i * stride : (i + 1) * stride], dtype=np.uint8).reshape(gh, clamped_size, 3)
                alpha = rgb.astype(np.float32).mean(axis=2) / 255.0
                gx0 = x_pad
                gy0 = base_y - clamped_size
                sx0, sy0 = max(0, -gx0), max(0, -gy0)
                dx0, dy0 = max(0, gx0), max(0, gy0)
                cw = min(clamped_size - sx0, w_g - dx0)
                ch_h = min(gh - sy0, h_g - dy0)
                if cw > 0 and ch_h > 0:
                    sprites[idx, dy0 : dy0 + ch_h, dx0 : dx0 + cw] = alpha[sy0 : sy0 + ch_h, sx0 : sx0 + cw]
    elif backend == "pillow":
        font = ImageFont.truetype(str(fp), max(1, int(round(sz_f))))
        for idx, ch in enumerate(charset):
            im = Image.new("L", (w_g, h_g), 0)
            ImageDraw.Draw(im).text((float(x_pad), float(base_y)), ch, fill=255, font=font, anchor="ls")
            sprites[idx] = np.asarray(im, dtype=np.float32) / 255.0
            advances[idx] = max(1.0, float(font.getlength(ch)))
    elif backend == "freetype":
        from freetype.raw import FT_Outline_Embolden, FT_Set_Transform

        face = ft.Face(str(fp))
        if no_hint or not sz_f.is_integer():
            face.set_char_size(0, int(round(sz_f * 64.0)), 72, 72)
        else:
            face.set_pixel_sizes(0, int(sz_f))
        if p.subpixel_dx != 0.0 or p.subpixel_dy != 0.0:
            delta = ft.Vector(int(round(p.subpixel_dx * 64.0)), int(round(-p.subpixel_dy * 64.0)))
            FT_Set_Transform(face._FT_Face, None, ctypes.byref(delta))
        base_flags = (ft.FT_LOAD_NO_HINTING if no_hint else ft.FT_LOAD_TARGET_NORMAL) | ft.FT_LOAD_NO_BITMAP
        use_embolden = p.embolden > 1e-6
        emb_strength = int(round(float(p.embolden) * 64.0))
        for idx, ch in enumerate(charset):
            if use_embolden:
                face.load_char(ch, ft.FT_LOAD_DEFAULT | base_flags)
                if face.glyph.format == ft.FT_GLYPH_FORMAT_OUTLINE:
                    FT_Outline_Embolden(ctypes.byref(face._FT_Face.contents.glyph.contents.outline), emb_strength)
                face.glyph.render(ft.FT_RENDER_MODE_NORMAL)
            else:
                face.load_char(ch, ft.FT_LOAD_RENDER | base_flags)
            g = face.glyph
            adv = (float(g.linearHoriAdvance) / 65536.0) if no_hint else (float(g.advance.x) / 64.0)
            advances[idx] = max(1.0, adv)
            buf_u8 = _ft_bitmap_to_u8(g)
            if buf_u8 is not None:
                bh, bw = buf_u8.shape
                buf = buf_u8.astype(np.float32) * (1.0 / 255.0)
                gx0 = int(round(x_pad + g.bitmap_left))
                gy0 = int(round(base_y - g.bitmap_top))
                sx0, sy0 = max(0, -gx0), max(0, -gy0)
                dx0, dy0 = max(0, gx0), max(0, gy0)
                cw = min(bw - sx0, w_g - dx0)
                ch_h = min(bh - sy0, h_g - dy0)
                if cw > 0 and ch_h > 0:
                    sprites[idx, dy0 : dy0 + ch_h, dx0 : dx0 + cw] = buf[sy0 : sy0 + ch_h, sx0 : sx0 + cw]
    else:
        raise ValueError(f"Unknown raster backend: {backend!r}")

    if abs(float(p.gamma) - 1.0) > 1e-6:
        sprites = np.power(np.clip(sprites, 0.0, 1.0), max(0.1, float(p.gamma))).astype(np.float32)

    if blur_s > 1e-4:
        from unmosaic.kernel import separable_gaussian_blur

        sprites = separable_gaussian_blur(sprites, blur_s, blur_s, bg=0.0).astype(np.float32)
    elif box_mean is not None:
        sprites = _box_mean_2d(sprites, box_mean[0], box_mean[1]).astype(np.float32)

    grad2: np.ndarray | None = None
    if compute_grad2:
        if n > 0:
            gy, gx = np.gradient(sprites, axis=(1, 2))
            grad2 = (gx * gx + gy * gy).astype(np.float32)
        else:
            grad2 = np.zeros_like(sprites, dtype=np.float32)
    result = (sprites, advances, grad2, h_g, w_g, base_y, x_pad)
    _SPRITE_BANK_CACHE[cache_key] = result
    _SPRITE_BANK_CACHE.move_to_end(cache_key)
    while len(_SPRITE_BANK_CACHE) > _SPRITE_BANK_CACHE_MAX:
        _SPRITE_BANK_CACHE.popitem(last=False)
    return result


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
        face.load_char(ch, ft.FT_LOAD_RENDER | ft.FT_LOAD_TARGET_NORMAL | ft.FT_LOAD_NO_BITMAP)
        glyph = face.glyph
        buf_u8 = _ft_bitmap_to_u8(glyph)
        if buf_u8 is not None:
            bh, bw = buf_u8.shape
            buf = buf_u8.astype(np.float32) * (1.0 / 255.0)
            gx = int(round(pen_x + glyph.bitmap_left))
            gy = int(round(baseline - glyph.bitmap_top))
            sx0, sy0 = max(0, -gx), max(0, -gy)
            dx0, dy0 = max(0, gx), max(0, gy)
            cw = min(bw - sx0, width - dx0)
            ch_h = min(bh - sy0, height - dy0)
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
            face.load_char(ch, ft.FT_LOAD_RENDER | ft.FT_LOAD_TARGET_NORMAL | ft.FT_LOAD_NO_BITMAP)
            glyph = face.glyph
            mask = np.zeros((cell_h, cell_w), dtype=np.uint8)
            buf = _ft_bitmap_to_u8(glyph)
            if buf is not None:
                bh, bw = buf.shape
                gx = int(round(x_off + glyph.bitmap_left))
                gy = int(round(baseline - glyph.bitmap_top))
                sx0, sy0 = max(0, -gx), max(0, -gy)
                dx0, dy0 = max(0, gx), max(0, gy)
                cw = min(bw - sx0, cell_w - dx0)
                ch_h = min(bh - sy0, cell_h - dy0)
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
