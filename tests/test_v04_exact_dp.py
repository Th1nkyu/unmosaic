import io
from pathlib import Path

import freetype as ft
import numpy as np
from PIL import Image

from unmosaic.kernel import apply_forward
from unmosaic.paths import FONTS_DIR, resolve_font
from unmosaic.pipeline import solve
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec
from unmosaic.stochastic import _is_subseq, solve_proportional_line


def _render_ft_alpha(text: str, fp: Path, size: int, width: int, height: int, x0: float, base_y: float) -> np.ndarray:
    no_hint = fp.suffix.lower() == ".otf"
    face = ft.Face(str(fp))
    if no_hint:
        face.set_char_size(0, int(round(size * 64)), 72, 72)
    else:
        face.set_pixel_sizes(0, int(size))
    flags = ft.FT_LOAD_RENDER | (ft.FT_LOAD_NO_HINTING if no_hint else ft.FT_LOAD_TARGET_NORMAL)
    canvas = np.zeros((height, width), dtype=np.float32)
    pen = float(x0)
    for ch in text:
        face.load_char(ch, flags)
        g = face.glyph
        b = g.bitmap
        if b.rows > 0 and b.width > 0:
            buf = np.array(b.buffer, dtype=np.float32).reshape(b.rows, b.pitch)[:, : b.width] / 255.0
            gx = int(round(pen + g.bitmap_left))
            gy = int(round(base_y - g.bitmap_top))
            y0, y1 = max(0, gy), min(height, gy + b.rows)
            x_0, x_1 = max(0, gx), min(width, gx + b.width)
            if y1 > y0 and x_1 > x_0:
                canvas[y0:y1, x_0:x_1] = np.maximum(canvas[y0:y1, x_0:x_1], buf[y0 - gy : y1 - gy, x_0 - gx : x_1 - gx])
        pen += (float(g.linearHoriAdvance) / 65536.0) if no_hint else (float(g.advance.x) / 64.0)
    return canvas


def _apply_float_point_sample_jpeg(clean_a: np.ndarray, bx: float, by: float, ix: float, iy: float, *, quality: int = 75) -> np.ndarray:
    h, w = clean_a.shape
    mos_a = np.zeros_like(clean_a)
    for r in range(-2, int(h / by) + 3):
        ry0, ry1 = max(0, int(round(iy + r * by))), min(h, int(round(iy + (r + 1) * by)))
        yc = min(h - 1, max(0, int(round(iy + (r + 0.5) * by))))
        for c in range(-4, int(w / bx) + 4):
            cx0, cx1 = max(0, int(round(ix + c * bx))), min(w, int(round(ix + (c + 1) * bx)))
            xc = min(w - 1, max(0, int(round(ix + (c + 0.5) * bx))))
            if ry1 > ry0 and cx1 > cx0:
                mos_a[ry0:ry1, cx0:cx1] = clean_a[yc, xc]
    green = np.array([149.0, 236.0, 105.0], dtype=np.float32)
    rgb = np.clip((1.0 - 0.9 * mos_a[..., None]) * green[None, None, :], 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def test_exact_intpix_dp_recovers_long_25char_proportional_hex():
    fp = FONTS_DIR / "MiSans-Regular.otf"
    if not fp.is_file():
        fp = resolve_font("zh")
    truth = "4a7f2b90c1e5d836f0a2c4e18"
    bx, by, ix, iy = 15.2087, 15.2295, 67.162, 58.538
    clean_a = _render_ft_alpha(truth, fp, 43, 720, 196, 64.0, 94.0)
    rgb = _apply_float_point_sample_jpeg(clean_a, bx, by, ix, iy, quality=75)
    spec = DegradationSpec(
        kind="point_sample",
        block_x=bx,
        block_y=by,
        offset_x=ix % bx,
        offset_y=iy % by,
        sample_dx=0.5,
        sample_dy=0.5,
        fg=24,
        bg=195,
    )
    res, _ = solve_proportional_line(
        [rgb],
        spec,
        charset="0123456789abcdef",
        font_paths=[fp],
        size=43,
        beam_width=32,
    )
    assert res.metrics.rmse < 5.0, f"rmse={res.metrics.rmse} text={res.best_text}"
    matches = sum(1 for a, b in zip(res.best_text, truth) if a == b)
    best_cand_match = max(sum(1 for a, b in zip(c.text, truth) if a == b) for c in res.candidates)
    assert max(matches, best_cand_match) >= 15, f"matches={matches}/{len(truth)} best={res.best_text} truth={truth}"


def test_native_pre_resize_grid_inversion_green_bubble(tmp_path: Path):
    fp = FONTS_DIR / "MiSans-Regular.otf"
    if not fp.is_file():
        fp = resolve_font("zh")
    line1 = "a7e7435f5c0e4ec1e5cf912f5"
    line2 = "350"
    w0, h0 = 758, 206
    bub_a = np.zeros((h0 - 33, w0 - 43), dtype=np.float32)
    l1 = _render_ft_alpha(line1, fp, 44, bub_a.shape[1], 72, 28.0, 52.0)
    l2 = _render_ft_alpha(line2, fp, 44, bub_a.shape[1], 72, 28.0, 52.0)
    bub_a[16:88, :] = np.maximum(bub_a[16:88, :], l1)
    bub_a[84:156, :] = np.maximum(bub_a[84:156, :], l2)

    mos_a = np.zeros_like(bub_a)
    b_orig = 16
    for y0 in range(0, bub_a.shape[0], b_orig):
        yc = min(bub_a.shape[0] - 1, y0 + b_orig // 2)
        for x0 in range(0, bub_a.shape[1], b_orig):
            xc = min(bub_a.shape[1] - 1, x0 + b_orig // 2)
            mos_a[y0 : y0 + b_orig, x0 : x0 + b_orig] = bub_a[yc, xc]

    canvas = np.full((h0, w0, 3), 238, dtype=np.uint8)
    green = np.array([149.0, 236.0, 105.0], dtype=np.float32)
    canvas[32 : h0 - 1, 41 : w0 - 2] = np.clip((1.0 - 0.9 * mos_a[..., None]) * green[None, None, :], 0, 255).astype(np.uint8)
    scale = 15.21 / 16.0
    im = Image.fromarray(canvas).resize((int(round(w0 * scale)), int(round(h0 * scale))), Image.Resampling.NEAREST)
    p = tmp_path / "native_b16_hex.png"
    im.save(p, format="JPEG", quality=75)

    rep = solve([p], charset="0123456789abcdef", font=fp)
    assert len(rep.regions) == 2
    r1 = rep.regions[0]
    assert r1.metrics.rmse < 2.0, f"rmse={r1.metrics.rmse} notes={r1.notes}"
    assert "b_orig=16.0" in r1.notes, f"notes={r1.notes}"
    assert "size=44" in r1.notes, f"notes={r1.notes}"
    assert r1.best_text.startswith("a7e743"), f"best={r1.best_text} truth={line1}"
    assert "□" in r1.honest_text, f"expected honest tie masking when obs_bits < 100b: {r1.honest_text}"


def test_exact_probabilistic_dp_stochastic_and_jittered_hex():
    font = resolve_font("zh")
    truth_st = "a9f0"
    clean_st = render_line(truth_st, font, size=42, width=160, height=90, x=24.0, baseline=60.0, advance=None, fg=0, bg=255, backend="freetype")
    st_spec = DegradationSpec(kind="stochastic_point", block_x=12.0, block_y=12.0)
    frames = [apply_forward(clean_st, st_spec, rng=np.random.default_rng(200 + m)) for m in range(6)]
    res_st, _ = solve_proportional_line(
        frames, st_spec, charset="0123456789abcdef", font_paths=[font], size=42, beam_width=24,
    )
    assert res_st.engine == "unmosaic.proportional_stochastic"
    acc_st = sum(1 for a, b in zip(res_st.best_text, truth_st) if a == b) / len(truth_st)
    assert acc_st >= 0.75 or any(c.text == truth_st for c in res_st.candidates), f"got {res_st.best_text}"

    # Jittered point-sample (r=1px) with subsequence & non-substring constraint
    truth_j = "a0b1f4"
    clean_j = render_line(truth_j, font, size=42, width=200, height=90, x=24.0, baseline=60.0, advance=None, fg=0, bg=255, backend="freetype")
    j_spec = DegradationSpec(kind="stochastic_point", block_x=10.0, block_y=10.0, jitter_radius=1.0, sample_dx=0.3, sample_dy=0.5)
    j_frames = [apply_forward(clean_j, j_spec, rng=np.random.default_rng(300 + m)) for m in range(6)]
    res_j, _ = solve_proportional_line(
        j_frames, j_spec, charset="0123456789abcdef", font_paths=[font], size=42, beam_width=24,
        subseq="01f4", not_substr="01f4",
    )
    assert _is_subseq("01f4", res_j.best_text), f"got {res_j.best_text}"
    assert "01f4" not in res_j.best_text, f"got {res_j.best_text}"
    acc_j = sum(1 for a, b in zip(res_j.best_text, truth_j) if a == b) / len(truth_j)
    assert acc_j >= 0.75 or any(c.text == truth_j for c in res_j.candidates), f"got {res_j.best_text}"


def test_expanded_font_bank_discovers_system_and_popular_fonts_and_resolves_hints():
    import time
    from unmosaic.paths import list_proportional_fonts

    fonts = list_proportional_fonts("0123456789abcdef")
    names = {p.name for p in fonts}
    assert len(fonts) >= 40, f"expected >=40 fonts, got {len(fonts)}"
    for expected in ("msyh.ttc", "segoeui.ttf", "calibri.ttf", "consola.ttf", "arial.ttf"):
        assert expected in names, f"missing system font {expected}"
    for expected in ("HarmonyOS_Sans_Regular.ttf", "OPPOSans-Regular.ttf", "vivoSans-Regular.ttf", "Roboto-Regular.ttf", "NotoSans-Regular.ttf", "JetBrainsMono-Regular.ttf", "WeChatSansStd-Regular.ttf", "PingFangSC-Regular.otf"):
        assert expected in names, f"missing popular font {expected}"

    assert resolve_font(explicit="harmonyos").name == "HarmonyOS_Sans_Regular.ttf"
    assert resolve_font(family_hint="OPPO Sans").name == "OPPOSans-Regular.ttf"
    assert resolve_font(family_hint="Calibri").name.lower() == "calibri.ttf"
    assert resolve_font(explicit="wechatsans").name == "WeChatSansStd-Regular.ttf"
    assert resolve_font(explicit="pingfang").name == "PingFangSC-Regular.otf"

    # Full auto-font Stage-1 + Stage-2 search across the entire ~60-font bank on synthetic HarmonyOS Sans
    h_fp = resolve_font(explicit="harmonyos")
    truth = "4a7f2b90c1e5d836f0a2"
    bx, by, ix, iy = 15.2087, 15.2295, 67.162, 58.538
    clean_a = _render_ft_alpha(truth, h_fp, 44, 620, 180, 64.0, 94.0)
    rgb = _apply_float_point_sample_jpeg(clean_a, bx, by, ix, iy, quality=75)
    spec = DegradationSpec(
        kind="point_sample",
        block_x=bx,
        block_y=by,
        offset_x=ix % bx,
        offset_y=iy % by,
        sample_dx=0.5,
        sample_dy=0.5,
        fg=24,
        bg=195,
    )
    t0 = time.perf_counter()
    res, _ = solve_proportional_line(
        [rgb], spec, charset="0123456789abcdef", font_paths=None, size=44, beam_width=24,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"auto-font 60+ search took {elapsed:.1f}s"
    assert res.metrics.rmse < 2.0, f"rmse={res.metrics.rmse} notes={res.notes}"
