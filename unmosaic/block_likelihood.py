"""Marginal negative log-likelihood for random point and block mean mosaics.

The likelihood of one block mixes the average response across possible sample
points with the response of its mean, then adds a uniform outlier floor::

    L = (1 - outlier) * ((1 - mean_weight) * avg_px exp(-0.5 ((obs - px) / sigma)^2)
                         + mean_weight * exp(-0.5 ((obs - avg_px) / sigma)^2))
        + outlier

Blocks are independent, so a candidate score is the sum of ``-log(L)`` over the
blocks. Pixels outside the glyph plane read as zero ink. The Rust kernel is used
when ``bin/unmosaic_core.dll`` carries it, otherwise a NumPy path scores the
same formula.

Both implementations truncate Gaussian responses at six standard deviations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from unmosaic import native

__all__ = ["block_nll"]

DEFAULT_SIGMA = 0.04
DEFAULT_MEAN_WEIGHT = 0.35
DEFAULT_OUTLIER = 0.003
# Mirrors the floor the Rust kernel applies before taking the logarithm.
MIN_LIKELIHOOD = 1e-300


def _bank(sprites: Any) -> np.ndarray:
    """Return the glyph bank as contiguous float32 without re-scanning it."""
    arr = sprites if isinstance(sprites, np.ndarray) else np.asarray(sprites)
    if arr.ndim != 3:
        raise ValueError("sprites must have shape (C, H, W)")
    if arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float32)


def _vector(values: Any, name: str, dtype: Any) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.dtype == dtype and arr.flags["C_CONTIGUOUS"]:
        return arr
    return np.ascontiguousarray(arr, dtype=dtype)


def _reference_nll(bank: np.ndarray, ids: np.ndarray, obs: np.ndarray, left: np.ndarray,
                   top: np.ndarray, width: int, height: int, sigma: float,
                   mean_weight: float, outlier: float) -> np.ndarray:
    """NumPy evaluation of the block likelihood, used by pre-extension DLLs."""
    _, h_g, w_g = bank.shape
    rows = top.astype(np.int64)[:, None] + np.arange(height, dtype=np.int64)
    cols = left.astype(np.int64)[:, None] + np.arange(width, dtype=np.int64)
    keep = ((rows >= 0) & (rows < h_g))[:, :, None] & ((cols >= 0) & (cols < w_g))[:, None, :]
    rows = np.clip(rows, 0, max(h_g - 1, 0))
    cols = np.clip(cols, 0, max(w_g - 1, 0))
    sig = float(np.float32(sigma))

    def response(delta: np.ndarray) -> np.ndarray:
        u = delta / sig
        return np.where(np.abs(u) < 6.0, np.exp(-0.5 * u ** 2), 0.0)

    out = np.empty(ids.size, dtype=np.float32)
    for ci in range(ids.size):
        win = bank[int(ids[ci])][rows[:, :, None], cols[:, None, :]].astype(np.float64)
        win = np.where(keep, win, 0.0)
        pixel = response(obs[:, None, None] - win).mean(axis=(1, 2))
        tail = response(obs - win.mean(axis=(1, 2)))
        like = (1.0 - outlier) * ((1.0 - mean_weight) * pixel + mean_weight * tail) + outlier
        # The same floor the kernel applies, so extreme sigma cannot make one
        # path report a clamped finite value while the other reports inf.
        out[ci] = -np.log(np.maximum(like, MIN_LIKELIHOOD)).sum()
    return out


def block_nll(sprites: np.ndarray, ids: Any, obs: Any, left: Any, top: Any, width: int, height: int, *,
              sigma: float = DEFAULT_SIGMA, mean_weight: float = DEFAULT_MEAN_WEIGHT,
              outlier: float = DEFAULT_OUTLIER) -> np.ndarray:
    """Return the summed block negative log-likelihood for every candidate glyph.

    ``sprites`` is a ``(C, H, W)`` ink bank in 0..1, ``ids`` the ``K`` glyph
    indices to score, and ``obs``/``left``/``top`` the ``B`` observed block
    values with their top-left corner in glyph coordinates. Positive ``width``
    and ``height`` describe one block; pixels outside the glyph plane read as
    zero ink. The result is ``(K,)`` float32.

    A positive ``outlier`` keeps a finite cost for unexplained blocks.
    """
    bank = _bank(sprites)
    n_c, h_g, w_g = bank.shape
    if h_g < 1 or w_g < 1:
        raise ValueError("sprites must have a positive height and width")
    glyph_ids = _vector(ids, "ids", np.int32)
    if glyph_ids.size and (int(glyph_ids.min()) < 0 or int(glyph_ids.max()) >= n_c):
        raise ValueError(f"ids must lie in [0, {n_c})")
    values = _vector(obs, "obs", np.float32)
    xs = _vector(left, "left", np.int32)
    ys = _vector(top, "top", np.int32)
    if xs.size != values.size or ys.size != values.size:
        raise ValueError("obs, left and top must share one length")
    if int(width) < 1 or int(height) < 1:
        raise ValueError("width and height must be positive integers")
    sig, tail_w, floor = float(sigma), float(mean_weight), float(outlier)
    if not (np.finfo(np.float32).tiny <= sig <= np.finfo(np.float32).max):
        raise ValueError("sigma must be a positive normal float32 value")
    if not (0.0 <= tail_w <= 1.0):
        raise ValueError("mean_weight must lie in [0, 1]")
    if not (np.finfo(np.float32).tiny <= floor <= 1.0):
        raise ValueError("outlier must be a normal float32 value in (0, 1]")
    if glyph_ids.size == 0:
        return np.zeros(0, dtype=np.float32)
    if values.size == 0:
        return np.zeros(glyph_ids.size, dtype=np.float32)
    bw, bh = int(width), int(height)
    try:
        scored = native.block_nll(bank, glyph_ids, values, xs, ys, bw, bh,
                                  sigma=sig, mean_weight=tail_w, outlier=floor)
    except (OSError, RuntimeError):
        scored = None
    if scored is None:
        scored = _reference_nll(bank, glyph_ids, values, xs, ys, bw, bh, sig, tail_w, floor)
    return scored
