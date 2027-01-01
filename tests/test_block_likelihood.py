"""Brute-force checks for the per-block edge negative log-likelihood kernel."""

from __future__ import annotations

import math

import numpy as np
import pytest

from unmosaic import native
from unmosaic.block_likelihood import block_nll


def _loops(sprites, ids, obs, left, top, width, height, sigma, mean_weight, outlier):
    """Textbook double-loop evaluation, independent of the vectorised paths."""
    n_c, h_g, w_g = sprites.shape
    out = []
    for gid in ids:
        total = 0.0
        for bi in range(len(obs)):
            pixels = []
            for dy in range(height):
                for dx in range(width):
                    y, x = int(top[bi]) + dy, int(left[bi]) + dx
                    pixels.append(float(sprites[gid, y, x]) if 0 <= y < h_g and 0 <= x < w_g else 0.0)
            o = float(obs[bi])
            edge = sum(math.exp(-0.5 * ((o - p) / sigma) ** 2) for p in pixels) / len(pixels)
            mean = sum(pixels) / len(pixels)
            tail = math.exp(-0.5 * ((o - mean) / sigma) ** 2)
            like = (1.0 - outlier) * ((1.0 - mean_weight) * edge + mean_weight * tail) + outlier
            total -= math.log(like)
        out.append(total)
    return np.asarray(out, dtype=np.float64)


def _problem(seed=11, n_c=5, h_g=17, w_g=13, n_b=9, n_k=4):
    rng = np.random.default_rng(seed)
    sprites = rng.random((n_c, h_g, w_g), dtype=np.float32)
    ids = rng.integers(0, n_c, size=n_k).astype(np.int32)
    obs = rng.random(n_b, dtype=np.float32)
    left = rng.integers(-4, w_g, size=n_b).astype(np.int32)
    top = rng.integers(-4, h_g, size=n_b).astype(np.int32)
    return sprites, ids, obs, left, top


def test_matches_bruteforce_with_out_of_bounds_blocks():
    sprites, ids, obs, left, top = _problem()
    got = block_nll(sprites, ids, obs, left, top, 5, 4)
    want = _loops(sprites, ids, obs, left, top, 5, 4, 0.04, 0.35, 0.003)
    assert got.shape == (len(ids),) and got.dtype == np.float32
    assert np.allclose(got, want, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("width,height", [(1, 1), (2, 7), (9, 3)])
def test_block_shapes_and_offsets_agree_with_bruteforce(width, height):
    sprites, ids, obs, left, top = _problem(seed=width * 31 + height)
    got = block_nll(sprites, ids[:1], obs, left, top, width, height)
    want = _loops(sprites, ids[:1], obs, left, top, width, height, 0.04, 0.35, 0.003)
    assert np.allclose(got, want, rtol=2e-4, atol=2e-4)


def test_pure_block_mean_likelihood_ignores_pixel_scatter():
    sprites = np.array([[[0.0, 0.5], [0.5, 0.0]], [[0.25, 0.25], [0.25, 0.25]]], dtype=np.float32)
    obs = np.array([0.25, 0.0, 0.9], dtype=np.float32)
    left = np.zeros(3, dtype=np.int32)
    top = np.zeros(3, dtype=np.int32)
    got = block_nll(sprites, np.array([0, 1], dtype=np.int32), obs, left, top, 2, 2, mean_weight=1.0)
    # Both glyphs average 0.25 per block, so the pure mean model scores them alike.
    assert np.allclose(got, _loops(sprites, np.array([0, 1]), obs, left, top, 2, 2, 0.04, 1.0, 0.003), rtol=2e-4, atol=2e-4)
    assert abs(float(got[0] - got[1])) < 1e-5


def test_sparse_blocks_and_zero_observations_score_exactly():
    rng = np.random.default_rng(3)
    sprites = np.zeros((3, 8, 8), dtype=np.float32)
    sprites[1] = rng.random((8, 8), dtype=np.float32) * 0.05
    ids = np.array([0, 1, 2], dtype=np.int32)
    obs = np.zeros(40, dtype=np.float32)
    left = rng.integers(-6, 7, size=40).astype(np.int32)
    top = rng.integers(-6, 7, size=40).astype(np.int32)
    got = block_nll(sprites, ids, obs, left, top, 4, 4, sigma=0.02, outlier=1e-6)
    want = _loops(sprites, ids, obs, left, top, 4, 4, 0.02, 0.35, 1e-6)
    # An all-blank glyph matches zero observations perfectly, so its loss is ~0.
    assert got[0] < 1e-3 and got[2] < 1e-3
    assert got[1] > got[0] + 1.0
    assert np.allclose(got, want, rtol=1e-3, atol=1e-3)


def test_fully_outside_blocks_read_zero_ink():
    sprites = np.full((2, 6, 6), 0.7, dtype=np.float32)
    obs = np.array([0.0, 0.0], dtype=np.float32)
    left = np.array([-9, 20], dtype=np.int32)
    top = np.array([-9, 20], dtype=np.int32)
    got = block_nll(sprites, np.array([0, 1], dtype=np.int32), obs, left, top, 3, 3, sigma=0.05)
    # Zero ink against zero observations is a perfect fit even when nothing is inside.
    assert np.allclose(got, 0.0, atol=1e-6)


def test_empty_inputs_return_empty_scores():
    sprites = np.zeros((2, 4, 4), dtype=np.float32)
    empty_ids = np.zeros(0, dtype=np.int32)
    assert block_nll(sprites, empty_ids, np.zeros(1), np.zeros(1), np.zeros(1), 2, 2).shape == (0,)
    assert block_nll(sprites, np.zeros(3, dtype=np.int32), np.zeros(0), np.zeros(0), np.zeros(0), 2, 2).tolist() == [0.0, 0.0, 0.0]


def test_rejects_bad_arguments():
    sprites = np.zeros((2, 4, 4), dtype=np.float32)
    obs, left, top = np.zeros(2), np.zeros(2), np.zeros(2)
    with pytest.raises(ValueError):
        block_nll(sprites, np.array([0, 2]), obs, left, top, 2, 2)
    with pytest.raises(ValueError):
        block_nll(sprites, np.array([0]), obs, left[:1], top, 2, 2)
    with pytest.raises(ValueError):
        block_nll(sprites, np.array([0]), obs, left, top, 0, 2)
    with pytest.raises(ValueError):
        block_nll(sprites, np.array([0]), obs, left, top, 2, 2, sigma=0.0)
    with pytest.raises(ValueError):
        block_nll(sprites, np.array([0]), obs, left, top, 2, 2, outlier=1.5)
    # A zero floor lets an underflowed block likelihood go to inf in one path
    # and to the kernel clamp in the other, so it is rejected up front.
    with pytest.raises(ValueError):
        block_nll(sprites, np.array([0]), obs, left, top, 2, 2, outlier=0.0)
    with pytest.raises(ValueError):
        block_nll(sprites, np.array([0]), obs, left, top, 2, 2, outlier=-0.1)


def test_numpy_fallback_matches_native(monkeypatch):
    sprites, ids, obs, left, top = _problem(seed=29)
    native_out = block_nll(sprites, ids, obs, left, top, 4, 3)
    monkeypatch.setattr(native, "block_nll", lambda *a, **k: None)
    fallback = block_nll(sprites, ids, obs, left, top, 4, 3)
    assert fallback.dtype == np.float32
    assert np.allclose(native_out, fallback, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("sigma", [1e-6, 0.01, 1e9])
def test_tiny_outlier_floor_matches_across_six_sigma_cutoff(monkeypatch, sigma):
    bank = np.zeros((1, 1, 1), dtype=np.float32)
    args = (bank, [0], [0.055, 0.065], [0, 0], [0, 0], 1, 1)
    actual = block_nll(*args, outlier=1e-30, sigma=sigma)
    monkeypatch.setattr(native, "block_nll", lambda *a, **k: None)
    expected = block_nll(*args, outlier=1e-30, sigma=sigma)
    assert np.isfinite(actual).all()
    assert np.allclose(actual, expected, atol=1e-4)
    if sigma == 0.01:
        assert float(expected[0]) == pytest.approx(0.5 * 5.5 ** 2 - math.log(1e-30))


def test_contiguous_bank_is_passed_through_without_copy(monkeypatch):
    bank = np.random.default_rng(5).random((6, 9, 9), dtype=np.float32)
    seen = []

    def spy(sp, *args, **kwargs):
        seen.append(sp)
        return None

    monkeypatch.setattr(native, "block_nll", spy)
    ids = np.arange(6, dtype=np.int32)
    obs, left, top = np.full(3, 0.2, dtype=np.float32), np.zeros(3, dtype=np.int32), np.zeros(3, dtype=np.int32)
    block_nll(bank, ids, obs, left, top, 3, 3)
    # A contiguous float32 bank reaches the kernel as the caller's own array,
    # so no per-call copy or re-layout of a 20-50 MB bank can happen.
    assert seen and seen[0] is bank


def test_strided_bank_matches_the_contiguous_copy():
    bank = np.random.default_rng(7).random((6, 9, 9), dtype=np.float32)
    wide = np.zeros((6, 9, 18), dtype=np.float32)
    wide[:, :, ::2] = bank
    view = wide[:, :, ::2]
    assert not view.flags["C_CONTIGUOUS"]
    ids = np.arange(6, dtype=np.int32)
    obs, left, top = np.full(3, 0.2, dtype=np.float32), np.zeros(3, dtype=np.int32), np.zeros(3, dtype=np.int32)
    assert np.allclose(block_nll(view, ids, obs, left, top, 3, 3), block_nll(bank, ids, obs, left, top, 3, 3))
