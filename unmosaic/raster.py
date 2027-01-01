"""Unified rasterizer (FreeType zero-copy + 1-bit MONO unpack, DirectWrite, Pillow) & Rust sprite prep."""

from __future__ import annotations

import ctypes, hashlib, importlib.util, math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import freetype as ft
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unmosaic.paths import CACHE_DIR, MOSAIC_LENS_DIR, WECHAT_MOSAIC_DIR, _resolve_path

_MOD_CACHE: dict[str, Any] = {}
_FT_FACE_CACHE: dict[str, Any] = {}
_SPRITE_BANK_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int]] = OrderedDict()
_RAW_PREFIX_CACHE: OrderedDict[tuple[Any, ...], tuple[str, np.ndarray, np.ndarray]] = OrderedDict()
_U8_F32 = (np.arange(256, dtype=np.float32) * (1.0 / 255.0))
_DW_FAMILY_EXACT = {"msyh.ttc": "Microsoft YaHei", "msjh.ttc": "Microsoft JhengHei", "simhei.ttf": "SimHei", "simsun.ttc": "SimSun", "deng.ttf": "DengXian", "simkai.ttf": "KaiTi", "simfang.ttf": "FangSong", "segoeui.ttf": "Segoe UI", "arial.ttf": "Arial", "calibri.ttf": "Calibri", "consola.ttf": "Consolas", "cour.ttf": "Courier New"}
_FULL_CJK = "".join(chr(c) for c in range(0x4E00, 0x9FFF + 1))
_LOWER = "abcdefghijklmnopqrstuvwxyz"


def _load_mod(name: str, path: Path) -> Any:
    if name not in _MOD_CACHE:
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {name} from {path}")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); _MOD_CACHE[name] = mod
    return _MOD_CACHE[name]


def _alphabets_mod() -> Any: return _load_mod("_mosaic_lens_alphabets", MOSAIC_LENS_DIR / "python" / "alphabets.py")
def _dwrite_mod() -> Any: return _load_mod("_wechat_mosaic_dwrite", WECHAT_MOSAIC_DIR / "scripts" / "dwrite.py")
def get_alphabet(name: str = "common", extra: str = "") -> str:
    mod = _alphabets_mod()
    if name == "common": chars = mod.COMMON
    elif name == "full": chars = _FULL_CJK
    elif name == "lower": chars = _LOWER
    elif name in mod.ALPHABETS: chars = mod.alphabet(name)
    else: raise ValueError(f"Unknown alphabet {name!r}; expected common, full, lower, or {mod.ALPHABETS}")
    return "".join(dict.fromkeys(chars + extra)) if extra else chars
def get_variants(text: str) -> list[dict[str, str]]: return _alphabets_mod().variants(text)


@dataclass(frozen=True)
class RenderParams:
    embolden: float = 0.0; gamma: float = 1.0; subpixel_dx: float = 0.0; subpixel_dy: float = 0.0


def directwrite_family_exact(font_path: Path | str) -> str | None: return _DW_FAMILY_EXACT.get(Path(font_path).name.lower())
def _get_ft_face(fp_str: str, index: int = 0) -> Any:
    key = f"{fp_str}#{index}"
    if key not in _FT_FACE_CACHE:
        _FT_FACE_CACHE[key] = ft.Face(fp_str, index=index)
    face = _FT_FACE_CACHE[key]
    # A cached face retains the last calibration's subpixel transform across size changes.
    ft.FT_Set_Transform(face._FT_Face, None, None)
    return face


def _ft_bitmap_to_u8(glyph: Any) -> np.ndarray | None:
    b = glyph._FT_GlyphSlot.contents.bitmap
    if b.rows <= 0 or b.width <= 0 or not b.buffer:
        return None
    raw = np.frombuffer(ctypes.string_at(b.buffer, b.rows * abs(b.pitch)), dtype=np.uint8).reshape(b.rows, abs(b.pitch))
    if b.pitch < 0: raw = raw[::-1]
    return (np.unpackbits(raw, axis=1)[:, : b.width] * 255).astype(np.uint8) if b.pixel_mode == ft.FT_PIXEL_MODE_MONO else raw[:, : b.width]


def _box_mean_2d(sprites: np.ndarray, bh: int, bw: int) -> np.ndarray:
    from unmosaic.native import prep_sprites
    return prep_sprites(sprites, bh, bw, compute_grad2=False)[0]


def _blit(dst: np.ndarray, src: np.ndarray, gx: int, gy: int, *, use_max: bool = False) -> None:
    bh, bw = src.shape
    h, w = dst.shape
    sx0, sy0, dx0, dy0 = max(0, -gx), max(0, -gy), max(0, gx), max(0, gy)
    cw, ch_h = min(bw - sx0, w - dx0), min(bh - sy0, h - dy0)
    if cw > 0 and ch_h > 0:
        dst[dy0 : dy0 + ch_h, dx0 : dx0 + cw] = np.maximum(dst[dy0 : dy0 + ch_h, dx0 : dx0 + cw], src[sy0 : sy0 + ch_h, sx0 : sx0 + cw]) if use_max else src[sy0 : sy0 + ch_h, sx0 : sx0 + cw]


def _sprite_canvas(size: float, bh: int, bw: int, blur_pad: int) -> tuple[int, int, int, int]:
    pad = max(10, bw + 2, blur_pad)
    height = max(48, math.ceil(size) + 2 * max(bh, blur_pad) + 32)
    width = max(40, math.ceil(size) + pad + max(bw, blur_pad) + 14)
    return height, width, round(height * 0.72), pad


def render_sprite_bank(font_path: Path | str, size: float, charset: str, *, no_hint: bool = False, backend: str = "freetype", params: RenderParams | None = None, box_mean: tuple[int, int] | None = None, blur_sigma: float = 0.0, blur_kernel: np.ndarray | None = None, compute_grad2: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int]:
    fp = Path(font_path); rp_str = str(_resolve_path(str(fp)))
    p, sz_f, blur_s = params or RenderParams(), float(size), max(0.0, float(blur_sigma))
    key = (rp_str, round(sz_f, 3), hashlib.blake2b(charset.encode("utf-8"), digest_size=12).digest(), bool(no_hint), backend, p, box_mean, round(blur_s, 3), None if blur_kernel is None else blur_kernel.tobytes(), bool(compute_grad2))
    if key in _SPRITE_BANK_CACHE:
        _SPRITE_BANK_CACHE.move_to_end(key); return _SPRITE_BANK_CACHE[key]
    bm_h, bm_w = (max(1, int(box_mean[0])), max(1, int(box_mean[1]))) if box_mean is not None else (0, 0)
    bpad = max(4, math.ceil(3.0 * blur_s) + 2) if blur_s > 1e-4 else 0
    if blur_kernel is not None:
        bpad = max(bpad, len(blur_kernel) // 2 + 2)
    crop_shape = _sprite_canvas(sz_f, bm_h, bm_w, bpad)
    n = len(charset)
    # FreeType pixels depend on the glyph origin, not on the averaging grid.
    # Keep a shared byte canvas for common pitches and take the original
    # baseline-aligned crop before convolution (even for asymmetric boxes).
    share_raw = backend == "freetype" and box_mean is not None and max(bm_h, bm_w) <= 12 and not bpad
    h_g, w_g, base_y, x_pad = _sprite_canvas(sz_f, 12, 12, 0) if share_raw else crop_shape
    raw_dtype = np.uint8 if share_raw else np.float32
    raw_key = (rp_str, round(sz_f, 3), bool(no_hint), backend, p, h_g, w_g, x_pad, share_raw)
    cached_raw = _RAW_PREFIX_CACHE.get(raw_key)
    start_idx = 0
    if cached_raw is not None and cached_raw[0].startswith(charset):
        _RAW_PREFIX_CACHE.move_to_end(raw_key)
        sprites = cached_raw[1][:n] if share_raw else cached_raw[1][:n].copy()
        advances = cached_raw[2][:n].copy()
        start_idx = n
    elif cached_raw is not None and charset.startswith(cached_raw[0]):
        sprites, advances = np.zeros((n, h_g, w_g), dtype=raw_dtype), np.zeros(n, dtype=np.float32)
        m = len(cached_raw[0])
        sprites[:m], advances[:m] = cached_raw[1], cached_raw[2]
        start_idx = m
    else:
        sprites, advances = np.zeros((n, h_g, w_g), dtype=raw_dtype), np.zeros(n, dtype=np.float32)
    if start_idx < n:
        if backend == "directwrite":
            fam, csz = directwrite_family_exact(fp), int(round(sz_f))
            if fam is None:
                raise ValueError(f"Font {fp.name!r} has no exact DirectWrite family mapping")
            if not (10 <= csz <= 42):
                raise ValueError(f"DirectWrite size {csz} outside supported range [10, 42]")
            dw, gh = _dwrite_mod(), csz + (csz + 2) // 3 + 2
            stride = csz * gh * 3
            for st in range(start_idx, n, 2048):
                chunk = charset[st : st + 2048]
                raw = dw.subpixels(chunk, csz, fam, 400)
                for i in range(len(chunk)):
                    advances[st + i] = float(csz)
                    _blit(sprites[st + i], np.frombuffer(raw[i * stride : (i + 1) * stride], dtype=np.uint8).reshape(gh, csz, 3).astype(np.float32).mean(axis=2) / 255.0, x_pad, base_y - csz)
        elif backend == "pillow":
            font = ImageFont.truetype(rp_str, max(1, int(round(sz_f))))
            for idx in range(start_idx, n):
                ch = charset[idx]
                im = Image.new("L", (w_g, h_g), 0); ImageDraw.Draw(im).text((float(x_pad), float(base_y)), ch, fill=255, font=font, anchor="ls")
                sprites[idx], advances[idx] = _U8_F32[np.asarray(im, dtype=np.uint8)], max(1.0, float(font.getlength(ch)))
        elif backend == "freetype":
            from freetype.raw import FT_Outline_Embolden
            face = _get_ft_face(rp_str)
            face.set_char_size(0, int(round(sz_f * 64.0)), 72, 72) if (no_hint or not sz_f.is_integer()) else face.set_pixel_sizes(0, int(sz_f))
            if p.subpixel_dx or p.subpixel_dy:
                shift = ft.Vector(round(p.subpixel_dx * 64.0), round(-p.subpixel_dy * 64.0))
                ft.FT_Set_Transform(face._FT_Face, None, ctypes.byref(shift))
            flags, emb = (ft.FT_LOAD_NO_HINTING if no_hint else ft.FT_LOAD_TARGET_NORMAL) | ft.FT_LOAD_NO_BITMAP, p.embolden > 1e-6
            emb_s = int(round(float(p.embolden) * 64.0))
            for idx in range(start_idx, n):
                ch = charset[idx]
                if emb:
                    face.load_char(ch, ft.FT_LOAD_DEFAULT | flags)
                    if face.glyph.format == ft.FT_GLYPH_FORMAT_OUTLINE:
                        FT_Outline_Embolden(ctypes.byref(face._FT_Face.contents.glyph.contents.outline), emb_s)
                    face.glyph.render(ft.FT_RENDER_MODE_NORMAL)
                else:
                    face.load_char(ch, ft.FT_LOAD_RENDER | flags)
                g = face.glyph
                advances[idx] = max(1.0, (float(g.linearHoriAdvance) / 65536.0) if no_hint else (float(g.advance.x) / 64.0))
                buf = _ft_bitmap_to_u8(g)
                if buf is not None:
                    _blit(sprites[idx], buf if share_raw else _U8_F32[buf], int(round(x_pad + g.bitmap_left)), int(round(base_y - g.bitmap_top)))
        else:
            raise ValueError(f"Unknown raster backend: {backend!r}")
        if n > 0 and not (bpad and n > 128) and (cached_raw is None or len(charset) > len(cached_raw[0])):
            _RAW_PREFIX_CACHE[raw_key] = (charset, sprites if share_raw else sprites.copy(), advances.copy())
            _RAW_PREFIX_CACHE.move_to_end(raw_key)
            while len(_RAW_PREFIX_CACHE) > 128:
                _RAW_PREFIX_CACHE.popitem(last=False)
    if share_raw:
        y0, x0 = base_y - crop_shape[2], x_pad - crop_shape[3]
        h_g, w_g, base_y, x_pad = crop_shape
        sprites = sprites[:, y0:y0 + h_g, x0:x0 + w_g] * _U8_F32[1]
    if abs(float(p.gamma) - 1.0) > 1e-6:
        sprites = np.power(np.clip(sprites, 0.0, 1.0), max(0.1, float(p.gamma))).astype(np.float32)
    grad2: np.ndarray | None = None
    if (blur_s > 1e-4 or blur_kernel is not None) and n > 0:
        from unmosaic.kernel import gaussian_kernel_1d
        from unmosaic.native import blur_bank
        sprites = blur_bank(sprites, gaussian_kernel_1d(blur_s) if blur_kernel is None else blur_kernel)
        if compute_grad2 and n > 0:
            from unmosaic.native import prep_sprites
            sprites, grad2 = prep_sprites(sprites, 1, 1, compute_grad2=True)
    elif (box_mean is not None or compute_grad2) and n > 0:
        from unmosaic.native import prep_sprites
        sprites, grad2 = prep_sprites(sprites, *(box_mean or (1, 1)), compute_grad2=compute_grad2)
    elif compute_grad2:
        grad2 = np.zeros_like(sprites, dtype=np.float32)
    res = (sprites, advances, grad2, h_g, w_g, base_y, x_pad)
    # A full CJK blur bank can exceed 100 MB, and continuous sigma estimates
    # rarely repeat. Retain the small calibration banks only.
    if bpad and n > 128:
        return res
    _SPRITE_BANK_CACHE[key] = res
    while len(_SPRITE_BANK_CACHE) > 160:
        _SPRITE_BANK_CACHE.popitem(last=False)
    return res


def render_line(text: str, font_path: Path, size: int, width: int, height: int, x: float = 0.0, baseline: float | None = None, advance: float | None = None, fg: int = 0, bg: int = 255, backend: str = "freetype", face_index: int = 0) -> np.ndarray:
    fp = _resolve_path(str(font_path))
    base = float(baseline) if baseline is not None else float(int(round(size * 0.92)))
    if backend == "freetype":
        canvas, face, pen_x = np.zeros((height, width), dtype=np.float32), _get_ft_face(str(fp), face_index), float(x)
        face.set_pixel_sizes(0, int(size))
        for ch in text:
            face.load_char(ch, ft.FT_LOAD_RENDER | ft.FT_LOAD_TARGET_NORMAL | ft.FT_LOAD_NO_BITMAP)
            g, buf = face.glyph, _ft_bitmap_to_u8(face.glyph)
            if buf is not None:
                _blit(canvas, buf.astype(np.float32) * (1.0 / 255.0), int(round(pen_x + g.bitmap_left)), int(round(base - g.bitmap_top)), use_max=True)
            pen_x += float(advance) if advance is not None else float(g.advance.x) / 64.0
        return (float(bg) + (float(fg) - float(bg)) * canvas).astype(np.float32)
    if backend == "directwrite":
        csz = max(10, min(42, int(size))); gh = csz + (csz + 2) // 3 + 2; stride = csz * gh * 3
        canvas, raw, pen_x, step = np.zeros((height, width), dtype=np.float32), _dwrite_mod().subpixels(text, csz, directwrite_family_exact(fp) or "Microsoft YaHei", 400), float(x), float(advance) if advance is not None else float(csz)
        for i in range(len(text)):
            _blit(canvas, np.frombuffer(raw[i * stride : (i + 1) * stride], dtype=np.uint8).reshape(gh, csz, 3).astype(np.float32).mean(axis=2) / 255.0, int(round(pen_x)), int(round(base - csz)), use_max=True)
            pen_x += step
        return (float(bg) + (float(fg) - float(bg)) * canvas).astype(np.float32)
    if backend == "pillow":
        img = Image.new("L", (int(width), int(height)), int(bg)); draw = ImageDraw.Draw(img); font = ImageFont.truetype(str(fp), int(size), index=face_index)
        if advance is None:
            draw.text((float(x), base), text, fill=int(fg), font=font, anchor="ls")
        else:
            for i, ch in enumerate(text):
                draw.text((float(x) + i * float(advance), base), ch, fill=int(fg), font=font, anchor="ls")
        return np.asarray(img, dtype=np.float32)
    raise ValueError(f"Unknown raster backend: {backend!r}")


def build_glyph_bank(chars: str, font_path: Path, size: int, cell_w: int, cell_h: int, x_off: float, baseline: float, fg: int = 0, bg: int = 255, backend: str = "freetype", face_index: int = 0, use_cache: bool = True) -> tuple[list[str], np.ndarray]:
    fp = _resolve_path(str(font_path))
    st = fp.stat()
    ck = hashlib.sha256(f"{fp.name}|{st.st_size}|{face_index}|{size}|{cell_w}|{cell_h}|{x_off:.3f}|{baseline:.3f}|{backend}".encode() + chars.encode("utf-8")).hexdigest()[:24]
    cfile = CACHE_DIR / "glyphs" / f"{ck}.npz"
    if use_cache and cfile.is_file():
        d = np.load(cfile, allow_pickle=False)
        return list(str(d["chars"].item())), (float(bg) + (float(fg) - float(bg)) * (d["alpha"].astype(np.float32) / 255.0)).astype(np.float32)
    kept, alphas = [], []
    if backend == "freetype":
        face = _get_ft_face(str(fp), face_index); face.set_pixel_sizes(0, int(size))
        for ch in chars:
            if ch != " " and not face.get_char_index(ord(ch)): continue
            face.load_char(ch, ft.FT_LOAD_RENDER | ft.FT_LOAD_TARGET_NORMAL | ft.FT_LOAD_NO_BITMAP)
            g, mask, buf = face.glyph, np.zeros((cell_h, cell_w), dtype=np.uint8), _ft_bitmap_to_u8(face.glyph)
            if buf is not None: _blit(mask, buf, int(round(x_off + g.bitmap_left)), int(round(baseline - g.bitmap_top)))
            kept.append(ch); alphas.append(mask)
    elif backend == "directwrite":
        csz = max(10, min(42, int(size))); gh = csz + (csz + 2) // 3 + 2; stride = csz * gh * 3; dw = _dwrite_mod(); fam = directwrite_family_exact(fp) or "Microsoft YaHei"
        for st_i in range(0, len(chars), 2048):
            chunk = chars[st_i : st_i + 2048]; raw = dw.subpixels(chunk, csz, fam, 400)
            for i, ch in enumerate(chunk):
                mask = np.zeros((cell_h, cell_w), dtype=np.uint8)
                _blit(mask, np.round(np.frombuffer(raw[i * stride : (i + 1) * stride], dtype=np.uint8).reshape(gh, csz, 3).mean(axis=2)).astype(np.uint8), int(round(x_off)), int(round(baseline - csz)))
                kept.append(ch); alphas.append(mask)
    else:
        font = ImageFont.truetype(str(fp), int(size), index=face_index)
        for ch in chars:
            im = Image.new("L", (cell_w, cell_h), 0); ImageDraw.Draw(im).text((float(x_off), float(baseline)), ch, fill=255, font=font, anchor="ls")
            kept.append(ch); alphas.append(np.asarray(im, dtype=np.uint8))
    au8 = np.stack(alphas, axis=0) if alphas else np.zeros((0, cell_h, cell_w), dtype=np.uint8)
    if use_cache and kept:
        cfile.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(cfile, chars="".join(kept), alpha=au8)
    return kept, (float(bg) + (float(fg) - float(bg)) * (au8.astype(np.float32) / 255.0)).astype(np.float32)
