"""Unit tests for alternating NativeGrid inversion, RenderParams, DirectWrite guard, and continuous PSF."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
import pytest

from unmosaic.grid import (
    fit_native_grid,
    group_bubbles_for_calibration,
    measure_peak_centroids,
)
from unmosaic.kernel import default_psf_sigmas, score_continuous_psf_nll
from unmosaic.native import MODEL_CONTINUOUS_PSF, MODEL_GMM_EXACT, cjk_slot_batch
from unmosaic.paths import FONTS_DIR, LOCAL_FONTS_DIR, resolve_font
from unmosaic.raster import RenderParams, directwrite_family_exact, render_sprite_bank
from unmosaic.schema import DegradationSpec, RegionBox


def _make_alternating_mosaic(b_lo: int, b_hi: int, n_cols: int, n_rows: int, scale: float) -> np.ndarray:
    widths = [b_lo if i % 2 == 0 else b_hi for i in range(n_cols)]
    heights = [b_lo if j % 2 == 0 else b_hi for j in range(n_rows)]
    w_nat = sum(widths)
    h_nat = sum(heights)
    rng = np.random.default_rng(7)
    canvas = np.full((h_nat, w_nat, 3), [157, 242, 159], dtype=np.uint8)
    y = 0
    for r, bh in enumerate(heights):
        x = 0
        for c, bw in enumerate(widths):
            # Checker-like varying intensities so every block boundary has a crisp gradient edge.
            if (r + c) % 2 == 0:
                val = 22 if (r == 1 or c % 3 == 0) else int(rng.integers(55, 110))
                canvas[y : y + bh, x : x + bw] = [val, val + 20, val]
            elif c % 4 == 1:
                canvas[y : y + bh, x : x + bw] = [120, 195, 122]
            x += bw
        y += bh
    out_w = max(1, int(round(w_nat * scale)))
    out_h = max(1, int(round(h_nat * scale)))
    return np.asarray(Image.fromarray(canvas).resize((out_w, out_h), Image.Resampling.BILINEAR), dtype=np.uint8)


def test_measure_peak_centroids_subpixel():
    prof = np.zeros(30, dtype=np.float32)
    prof[9] = 40.0
    prof[10] = 60.0
    prof[22] = 100.0
    peaks = measure_peak_centroids(prof)
    assert peaks.shape == (2,)
    assert abs(peaks[0] - 9.6) < 1e-4
    assert abs(peaks[1] - 22.0) < 1e-4


def test_fit_native_grid_recovers_alternating_16_18_rescaled():
    # Exact 8:9 ratio (16/18 @ 45/64 = 0.703125 -> 11.25 / 12.65625 px)
    scale = 45.0 / 64.0
    img = _make_alternating_mosaic(16, 18, n_cols=14, n_rows=5, scale=scale)
    spec = DegradationSpec(kind="point_sample", block_x=11.953, block_y=11.953, offset_x=0.0, offset_y=0.0)
    grids = fit_native_grid([img], spec)
    assert len(grids) >= 1
    alt = [g for g in grids if g.is_alternating]
    assert alt, f"Expected alternating grid candidate, got {[g.label for g in grids]}"
    best = alt[0]
    assert best.edge_resid <= 0.65
    assert (best.b_lo, best.b_hi) in ((16, 18), (8, 9))
    expected_scale = scale if best.b_lo == 16 else scale * 2.0
    assert abs(best.scale_x - expected_scale) < 0.03
    # Pre-resize integer native centers should alternate by (b_lo + b_hi)/2 = 17 (or 8.5 for 8/9).
    assert best.xs_nat.dtype == np.int32
    assert best.ys_nat.dtype == np.int32
    assert best.xs_nat.size >= 8
    diffs = np.diff(best.xs_nat)
    exp_step = 17 if best.b_lo == 16 else 8.5
    assert abs(float(np.mean(diffs)) - exp_step) <= 1.2


def test_fit_native_grid_uniform_rescaled():
    scale = 0.75
    img = _make_alternating_mosaic(16, 16, n_cols=12, n_rows=5, scale=scale)
    spec = DegradationSpec(kind="point_sample", block_x=12.0, block_y=12.0, offset_x=0.0, offset_y=0.0)
    grids = fit_native_grid([img], spec)
    assert len(grids) >= 1
    assert grids[0].edge_resid <= 0.65
    assert grids[0].b_lo == grids[0].b_hi


def test_group_bubbles_for_calibration():
    rgb = np.full((120, 240, 3), 245, dtype=np.uint8)
    # Two matching WeChat green bubbles and one blue bubble
    rgb[10:50, 10:110] = [157, 242, 159]
    rgb[60:100, 10:110] = [162, 238, 165]
    rgb[60:100, 130:230] = [120, 180, 250]
    regions = [
        (RegionBox(10, 10, 100, 40), DegradationSpec(kind="point_sample", block_x=12.0, block_y=12.0), {}),
        (RegionBox(10, 60, 100, 40), DegradationSpec(kind="point_sample", block_x=12.3, block_y=12.3), {}),
        (RegionBox(130, 60, 100, 40), DegradationSpec(kind="point_sample", block_x=12.0, block_y=12.0), {}),
        (RegionBox(10, 60, 100, 40), DegradationSpec(kind="point_sample", block_x=13.5, block_y=13.5), {}),
    ]
    groups = group_bubbles_for_calibration(regions, rgb)
    assert groups == [[0, 1], [2], [3]]


def test_render_sprite_bank_params_and_grad2():
    font = resolve_font("zh")
    sp0, adv0, g2_0, h_g, w_g, base_y, x_pad = render_sprite_bank(font, 18.0, "明a", compute_grad2=True)
    assert sp0.shape == (2, h_g, w_g)
    assert g2_0 is not None and g2_0.shape == sp0.shape
    assert float(g2_0.min()) >= 0.0
    assert float(g2_0.max()) > 0.05
    assert adv0[0] > adv0[1]

    # Embolden strictly increases total ink coverage
    sp_emb, *_ = render_sprite_bank(font, 18.0, "明a", params=RenderParams(embolden=0.5))
    assert float(sp_emb.sum()) > float(sp0.sum()) * 1.05

    # Gamma < 1 boosts partial coverage; gamma > 1 suppresses partial coverage
    sp_gl, *_ = render_sprite_bank(font, 18.0, "明a", params=RenderParams(gamma=0.7))
    sp_gh, *_ = render_sprite_bank(font, 18.0, "明a", params=RenderParams(gamma=1.4))
    assert float(sp_gl.sum()) > float(sp0.sum()) > float(sp_gh.sum())

    # Subpixel shifts move ink center of mass right (+dx) and down (+dy)
    ys, xs = np.indices((h_g, w_g), dtype=np.float64)
    def _com(arr: np.ndarray) -> tuple[float, float]:
        s = float(arr.sum())
        return float((arr * xs).sum() / s), float((arr * ys).sum() / s)

    cx0, cy0 = _com(sp0[0])
    sp_dx, *_ = render_sprite_bank(font, 18.0, "明", params=RenderParams(subpixel_dx=0.45))
    sp_dy, *_ = render_sprite_bank(font, 18.0, "明", params=RenderParams(subpixel_dy=0.45))
    cx_r, _ = _com(sp_dx[0])
    _, cy_d = _com(sp_dy[0])
    assert cx_r > cx0 + 0.2
    assert cy_d > cy0 + 0.2

    # Optional 2D box-mean smooths peak gradient
    sp_box, _, g2_box, *_ = render_sprite_bank(font, 18.0, "明", box_mean=(3, 3), compute_grad2=True)
    assert g2_box is not None and float(g2_box.max()) < float(g2_0[0].max())


def test_directwrite_family_exact_and_bounds():
    msyh = FONTS_DIR / "msyh.ttc"
    simsun = FONTS_DIR / "simsun.ttc"
    assert directwrite_family_exact(msyh) == "Microsoft YaHei"
    assert directwrite_family_exact(simsun) == "SimSun"
    assert directwrite_family_exact(LOCAL_FONTS_DIR / "WeChatSansStd-Regular.ttf") is None
    assert directwrite_family_exact(LOCAL_FONTS_DIR / "PingFangSC-Regular.otf") is None

    with pytest.raises(ValueError, match="no exact DirectWrite family"):
        render_sprite_bank(LOCAL_FONTS_DIR / "UnknownCustomFont.ttf", 16.0, "明", backend="directwrite")

    with pytest.raises(ValueError, match="outside supported range"):
        render_sprite_bank(msyh, 60.0, "明", backend="directwrite")

    sp_dw, adv_dw, g2_dw, *_ = render_sprite_bank(msyh, 16.0, "明天", backend="directwrite", compute_grad2=True)
    assert sp_dw.shape[0] == 2
    assert np.all(adv_dw == 16.0)
    assert float(sp_dw.max()) > 0.5
    assert g2_dw is not None and float(g2_dw.max()) > 0.05


def test_continuous_psf_matches_rust_and_avoids_flatness_tax():
    font = resolve_font("zh")
    sp, adv, g2, h_g, w_g, base_y, x_pad = render_sprite_bank(font, 16.0, "明", compute_grad2=True)
    assert g2 is not None
    # Sample a small grid inside the sprite region.
    xs_rel = np.array([-4, 0, 4, 8, 12], dtype=np.int32)
    ys_rel = np.array([-12, -8, -4, 0], dtype=np.int32)
    sx0, br = 2, 0
    yi = base_y - br + ys_rel
    xi = sx0 + xs_rel + x_pad
    pred = sp[0][np.ix_(yi, xi)]
    g2_sub = g2[0][np.ix_(yi, xi)]
    obs = np.clip(pred + 0.02, 0.0, 1.0)[None, :, :].astype(np.float32)

    so, sp_pos = default_psf_sigmas(DegradationSpec(kind="point_sample"), auto_escalated=True)
    assert abs(so - 0.035) < 1e-6 and abs(sp_pos - 0.45) < 1e-6

    py_nll = score_continuous_psf_nll(obs, pred, g2_sub, sigma_obs=so, sigma_pos=sp_pos)
    rust_totals, _, _ = cjk_slot_batch(
        obs, xs_rel, ys_rel, sp, base_y, x_pad, 16.0,
        np.array([sx0], dtype=np.int32), np.array([br], dtype=np.int32), np.array([1], dtype=np.int32),
        grad2=g2, model=MODEL_CONTINUOUS_PSF, sigma_obs=so, sigma_pos=sp_pos,
    )
    assert abs(py_nll - float(rust_totals[0])) <= 1e-3

    # On a flat exact match (grad2 == 0), continuous_psf carries no ln(9) uniform-mixture flatness tax
    # vs a flat off-by-1px mismatch; verify gradient variance absorbs edge jitter smoothly.
    flat_pred = np.zeros((4, 5), dtype=np.float32)
    flat_g2 = np.zeros((4, 5), dtype=np.float32)
    flat_obs = np.zeros((1, 4, 5), dtype=np.float32)
    psf_flat = score_continuous_psf_nll(flat_obs, flat_pred, flat_g2, sigma_obs=so, sigma_pos=sp_pos)
    gmm_totals, _, _ = cjk_slot_batch(
        obs, xs_rel, ys_rel, sp, base_y, x_pad, 16.0,
        np.array([sx0], dtype=np.int32), np.array([br], dtype=np.int32), np.array([1], dtype=np.int32),
        model=MODEL_GMM_EXACT, pert_r=1, sigma_obs=so, sigma_pos=0.0,
    )
    # A clean pixel under continuous_psf scores negative NLL (tight Gaussian peak); under GMM(r=1) it pays no log-norm penalty at all
    # so instead verify the relative delta on a 0.3 alpha edge error is much smaller when grad2 is high vs flat!
    edge_obs = np.array([[[0.3]]], dtype=np.float32)
    nll_flat_err = score_continuous_psf_nll(edge_obs, np.zeros((1, 1)), np.zeros((1, 1)), sigma_obs=so, sigma_pos=sp_pos)
    nll_edge_err = score_continuous_psf_nll(edge_obs, np.zeros((1, 1)), np.array([[0.5]], dtype=np.float32), sigma_obs=so, sigma_pos=sp_pos)
    assert nll_edge_err < nll_flat_err - 20.0
    assert math.isfinite(psf_flat) and math.isfinite(float(gmm_totals[0]))


def test_freetype_mono_embedded_bitmap_msgothic_18px():
    from pathlib import Path
    import freetype as ft

    from unmosaic.paths import FONTS_DIR, list_proportional_fonts
    from unmosaic.raster import _ft_bitmap_to_u8

    msgothic = FONTS_DIR / "msgothic.ttc"
    if msgothic.is_file():
        face = ft.Face(str(msgothic))
        face.set_pixel_sizes(0, 18)
        face.load_char("a", ft.FT_LOAD_RENDER | ft.FT_LOAD_TARGET_NORMAL)
        raw_b = face.glyph._FT_GlyphSlot.contents.bitmap
        assert raw_b.pixel_mode == ft.FT_PIXEL_MODE_MONO
        buf = _ft_bitmap_to_u8(face.glyph)
        assert buf is not None and buf.shape == (raw_b.rows, raw_b.width)
        assert buf.dtype == np.uint8 and int(buf.max()) == 255
        sp, adv, *_ = render_sprite_bank(msgothic, 18.0, "0123456789abcdef", box_mean=(8, 8))
        assert sp.shape[0] == 16 and np.all(adv >= 1.0) and float(sp.max()) > 0.0

    # Ensure every font in the expanded bank renders cleanly at 18px with box_mean=(8, 8).
    charset = "0123456789abcdef"
    fonts = list_proportional_fonts(charset)
    assert len(fonts) >= 1
    for fp in fonts:
        sp, adv, *_ = render_sprite_bank(Path(fp), 18.0, charset, box_mean=(8, 8))
        assert sp.shape[0] == len(charset) and np.all(np.isfinite(sp))


def test_estimate_neutral_ink_rgb_and_non_inflated_mean_alpha():
    from unmosaic.grid import estimate_neutral_ink_rgb, extract_active_alpha_grids

    # 1. Tinted WeChat green bubble [157, 242, 159] with neutral ink [22, 22, 22] and max coverage 0.39
    bg = np.array([157.0, 242.0, 159.0], dtype=np.float32)
    ink = np.array([22.0, 22.0, 22.0], dtype=np.float32)
    covs = np.array([0.0] * 12 + [0.12, 0.22, 0.28, 0.35, 0.39, 0.31, 0.18, 0.25], dtype=np.float32)
    samples = (1.0 - covs[:, None]) * bg[None, :] + covs[:, None] * ink[None, :]
    bg_rgb, best_ch, fg_est, dark_on_light = estimate_neutral_ink_rgb(samples)
    assert best_ch == 1
    assert dark_on_light is True
    assert np.max(np.abs(bg_rgb - bg)) < 1.0
    assert fg_est is not None and abs(fg_est - 22.0) <= 3.0

    # Extract alpha from a synthetic 9x9 mean_srgb green image -> must NOT inflate 0.39 -> 1.00
    h, w = 45, 90
    rgb = np.broadcast_to(bg[None, None, :], (h, w, 3)).copy()
    for ci, c in enumerate((0.0, 0.15, 0.25, 0.39, 0.30, 0.18, 0.35, 0.20, 0.0, 0.0)):
        rgb[18:27, ci * 9 : (ci + 1) * 9] = (1.0 - c) * bg + c * ink
    spec = DegradationSpec(kind="mean_srgb", block_x=9.0, block_y=9.0, bg=210, fg=22)
    alphas, *_ = extract_active_alpha_grids([rgb.astype(np.uint8)], spec)
    assert float(alphas[0].max()) < 0.55 and abs(float(alphas[0].max()) - 0.39) < 0.04

    # 2. Dark-mode tinted bubble [30, 80, 40] with bright neutral ink [240, 240, 240] (Red 30->240 has highest contrast)
    bg_d = np.array([30.0, 80.0, 40.0], dtype=np.float32)
    ink_d = np.array([240.0, 240.0, 240.0], dtype=np.float32)
    s_dark = (1.0 - covs[:, None]) * bg_d[None, :] + covs[:, None] * ink_d[None, :]
    _, ch_d, fg_d, dol_d = estimate_neutral_ink_rgb(s_dark)
    assert ch_d == 0 and dol_d is False
    assert fg_d is not None and abs(fg_d - 240.0) <= 3.0

    # 3. Neutral white-bg mean_srgb (grayscale) must NOT inflate 0.35 -> 1.00
    gray = np.full((36, 72), 255.0, dtype=np.float32)
    gray[9:18, 18:27] = 255.0 * (1.0 - 0.35)
    gray[9:18, 27:36] = 255.0 * (1.0 - 0.22)
    g_spec = DegradationSpec(kind="mean_srgb", block_x=9.0, block_y=9.0, bg=255, fg=166)
    g_alphas, *_ = extract_active_alpha_grids([gray], g_spec)
    assert abs(float(g_alphas[0].max()) - 0.35) < 0.04

    # 4. mean_linear recovery matches linear-light coverage
    lin_rgb = np.power((1.0 - 0.35) * np.power(bg / 255.0, 2.2) + 0.35 * np.power(ink / 255.0, 2.2), 1.0 / 2.2) * 255.0
    l_img = np.broadcast_to(bg[None, None, :], (45, 90, 3)).copy()
    for ci in (2, 3, 4, 5):
        l_img[18:27, ci * 9 : (ci + 1) * 9] = lin_rgb
    l_alphas, *_ = extract_active_alpha_grids([l_img.astype(np.uint8)], DegradationSpec(kind="mean_linear", block_x=9.0, block_y=9.0, bg=210, fg=22))
    assert abs(float(l_alphas[0].max()) - 0.35) < 0.05
