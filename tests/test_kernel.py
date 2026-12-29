import math
from pathlib import Path

import numpy as np
import pytest

from unmosaic.kernel import (
    apply_forward,
    block_boxes,
    build_block_distributions,
    calibrate_ties,
    extract_block_values,
    gaussian_kernel_1d,
    render_diff_image,
    score_marginal_log_likelihood,
    score_residual,
    separable_gaussian_blur,
    to_luma,
)
from unmosaic.schema import DegradationSpec


def test_to_luma_handles_rgb_and_rgba():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    luma = to_luma(rgb)
    assert luma.shape == (1, 3)
    assert luma.dtype == np.float32
    assert math.isclose(float(luma[0, 0]), 255 * 0.299, abs_tol=0.1)
    assert math.isclose(float(luma[0, 1]), 255 * 0.587, abs_tol=0.1)
    assert math.isclose(float(luma[0, 2]), 255 * 0.114, abs_tol=0.1)

    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    assert to_luma(rgba).shape == (2, 2)


def test_mean_srgb_vs_linear_divergence():
    stripes = np.zeros((8, 8), dtype=np.float32)
    stripes[:, ::2] = 255.0

    srgb_out = apply_forward(stripes, DegradationSpec(kind="mean_srgb", block_x=8, block_y=8))
    lin_out = apply_forward(stripes, DegradationSpec(kind="mean_linear", block_x=8, block_y=8))

    assert math.isclose(float(srgb_out[0, 0]), 127.5, abs_tol=0.5)
    assert math.isclose(float(lin_out[0, 0]), 186.0, abs_tol=2.0)


def test_point_sample_coords():
    img = np.arange(64, dtype=np.float32).reshape(8, 8)
    tl = apply_forward(img, DegradationSpec(kind="point_sample", block_x=8, block_y=8, sample_dx=0.0, sample_dy=0.0))
    ctr = apply_forward(img, DegradationSpec(kind="point_sample", block_x=8, block_y=8, sample_dx=0.5, sample_dy=0.5))
    assert float(tl[0, 0]) == 0.0
    assert float(ctr[0, 0]) == float(img[4, 4])


def test_separable_gaussian_matches_2d_and_preserves_bg():
    rng = np.random.default_rng(7)
    img = np.full((24, 24), 255.0, dtype=np.float32)
    img[8:16, 8:16] = rng.uniform(0, 200, size=(8, 8))
    sigma = 2.0
    sep = separable_gaussian_blur(img, sigma, sigma, bg=255.0)

    k = gaussian_kernel_1d(sigma)
    r = len(k) // 2
    k2d = np.outer(k, k)
    padded = np.pad(img, r, mode="constant", constant_values=255.0)
    ref = np.zeros_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            ref[y, x] = float(np.sum(padded[y : y + 2 * r + 1, x : x + 2 * r + 1] * k2d))

    assert np.max(np.abs(sep - ref)) < 1e-4
    # Constant border stays near bg=255
    assert float(sep[0, 0]) > 254.99
    # Also verify 3D batch matches 2D
    batch = np.stack([img, img * 0.5 + 127.5], axis=0)
    bsep = separable_gaussian_blur(batch, sigma, sigma, bg=255.0)
    assert np.max(np.abs(bsep[0] - sep)) < 1e-4


def test_secondary_resize_happens_after_mosaic():
    img = np.zeros((16, 16), dtype=np.float32)
    img[:, 8:] = 255.0
    spec = DegradationSpec(kind="mean_srgb", block_x=8, block_y=8, scale_x=0.5, scale_y=1.0, resize_interp="bilinear")
    out = apply_forward(img, spec)
    assert out.shape == (16, 8)
    # After block-mosaic into [0..0, 255..255], bilinear downsample creates soft seam at x=3,4
    assert 0.0 < float(out[0, 4]) < 255.0 or 0.0 < float(out[0, 3]) < 255.0


def _make_synthetic_glyph_bank(n: int = 40, size: int = 32, seed: int = 42) -> np.ndarray:
    """Create N distinct synthetic stroke patterns resembling characters on white bg."""
    rng = np.random.default_rng(seed)
    bank = np.full((n, size, size), 255.0, dtype=np.float32)
    for i in range(n):
        # Draw 4-6 thick distinct strokes per glyph
        for _ in range(5):
            if rng.random() < 0.5:
                y = int(rng.integers(2, size - 6))
                x0 = int(rng.integers(2, size // 2))
                x1 = int(rng.integers(x0 + 6, size - 2))
                bank[i, y : y + 4, x0:x1] = 0.0
            else:
                x = int(rng.integers(2, size - 6))
                y0 = int(rng.integers(2, size // 2))
                y1 = int(rng.integers(y0 + 6, size - 2))
                bank[i, y0:y1, x : x + 4] = 0.0
    return bank


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        ("stochastic_point", {"block_x": 8, "block_y": 8}),
        ("jittered_mean", {"block_x": 8, "block_y": 8, "jitter_radius": 3.0, "noise_std": 6.0}),
        ("pixel_scatter", {"block_x": 8, "block_y": 8, "scatter_radius": 3}),
    ],
)
def test_probabilistic_marginal_breaks_randomized_mosaics(kind, kwargs):
    bank = _make_synthetic_glyph_bank(n=40, size=32, seed=123)
    target_idx = 17
    spec = DegradationSpec(kind=kind, **kwargs)
    hists, mins, maxs = build_block_distributions(bank, spec, n_bins=16)

    # Single frame (M=1)
    rng = np.random.default_rng(99)
    obs1 = apply_forward(bank[target_idx], spec, rng=rng)
    vals1 = extract_block_values(obs1, spec)
    obs_sigma = max(10.0, spec.noise_std * 1.5)
    ll1 = score_marginal_log_likelihood(vals1, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=spec.dither_bound)
    order1 = np.argsort(-ll1)
    rank1 = int(np.where(order1 == target_idx)[0][0]) + 1
    assert rank1 <= 3, f"{kind} single-frame rank={rank1}, expected <= 3"

    # Multi-frame fusion (M=3 improves/preserves rank; M=8 converges to Top-1 for stochastic_point)
    n_frames = 8 if kind == "stochastic_point" else 3
    ll_multi = np.zeros(len(bank), dtype=np.float32)
    for m in range(n_frames):
        obsm = apply_forward(bank[target_idx], spec, rng=np.random.default_rng(200 + m))
        valsm = extract_block_values(obsm, spec)
        ll_multi += score_marginal_log_likelihood(valsm, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=spec.dither_bound)
    rank_multi = int(np.where(np.argsort(-ll_multi) == target_idx)[0][0]) + 1
    assert rank_multi == 1, f"{kind} multi-frame (M={n_frames}) rank={rank_multi}"

    # Compare against deterministic mean_srgb baseline RMSE for stochastic_point
    if kind == "stochastic_point":
        det_pred = apply_forward(bank, DegradationSpec(kind="mean_srgb", block_x=8, block_y=8))
        det_rmses = np.sqrt(np.mean((det_pred - obs1[None, :, :]) ** 2, axis=(1, 2)))
        det_rank = int(np.where(np.argsort(det_rmses) == target_idx)[0][0]) + 1
        assert rank1 <= det_rank


def test_calibrate_ties_exact_noisy_unique_and_bayesian():
    # Exact clean tie
    best, tied, gap, unc, cred, _ = calibrate_ties(np.array([0.0, 0.0, 5.0]), ["A", "B", "C"], margin=0.0, min_gap=0.5)
    assert best == "A" and tied == 2 and unc is True and gap == 0.0

    # Noisy tie caught by adaptive 5% margin (0.05 * 4.0 = 0.20 >= 0.15)
    best, tied, gap, unc, cred, _ = calibrate_ties(np.array([4.0, 4.15, 10.0]), ["A", "B", "C"], margin=0.0, min_gap=0.5)
    assert tied == 2 and unc is True

    # Clean unique winner
    best, tied, gap, unc, cred, _ = calibrate_ties(np.array([0.0, 3.0, 5.0]), ["A", "B", "C"], margin=0.0, min_gap=0.5)
    assert best == "A" and tied == 1 and unc is False and math.isclose(gap, 3.0)

    # Bayesian log-likelihood mode
    best, tied, gap, unc, cred, top = calibrate_ties(
        np.array([-1.0, -1.2, -10.0]), ["A", "B", "C"], is_log_lik=True
    )
    assert best == "A" and unc is True and "A" in cred and "B" in cred and "C" not in cred
    assert top[0].prob is not None and top[0].prob > top[1].prob


def test_render_diff_image_creates_valid_png(tmp_path: Path):
    target = np.full((32, 64), 240.0, dtype=np.float32)
    target[8:24, 16:48] = 40.0
    cand1 = target.copy()
    cand2 = np.full_like(target, 240.0)
    out = tmp_path / "diff 对比.png"
    res = render_diff_image(target, [("good", cand1, 0.0), ("bad", cand2, 95.0)], out)
    assert res == out
    assert out.is_file() and out.stat().st_size > 200
    m = score_residual(cand1, target, spec=DegradationSpec(kind="mean_srgb", block_x=8, block_y=8))
    assert m.rmse == 0.0 and len(m.block_errors) == len(block_boxes(32, 64, DegradationSpec(kind="mean_srgb", block_x=8, block_y=8)))
