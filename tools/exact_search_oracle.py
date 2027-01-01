"""Small-alphabet exhaustive oracle for validating variable-width DP search.

This is a research/diagnostic helper, not part of the production decoder. It
enumerates every string up to max_len and scores the full rendered alpha mask
against every observation frame. Keep the test alphabet and max_len small:
the search space is sum(len(charset) ** n for n in 1..max_len).
"""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np

from unmosaic.lattice import _render_full_line_alpha
from unmosaic.native import MODEL_EXACT, dp_variable_width


def exhaustive_physical_rank(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: int,
    br: int,
    *,
    max_len: int,
    additive: bool = False,
) -> list[tuple[float, str]]:
    """Return every short string sorted by full-image SSE (lower is better).

    The renderer and DP must share the same sprite bank, advances, grid phase,
    origin, and compositing rule. This deliberately bypasses beam pruning,
    language-model costs, and candidate shortlists.
    """
    obs = np.asarray(obs_stack, dtype=np.float32)
    if obs.ndim == 2:
        obs = obs[None, ...]
    if obs.ndim != 3 or obs.shape[0] == 0:
        raise ValueError("obs_stack must have shape (frames, rows, cols)")
    if not charset or len(set(charset)) != len(charset):
        raise ValueError("charset must be non-empty and contain unique characters")
    if max_len < 1:
        raise ValueError("max_len must be >= 1")

    ranked: list[tuple[float, str]] = []
    for length in range(1, max_len + 1):
        for chars in product(charset, repeat=length):
            text = "".join(chars)
            total_sse = 0.0
            for frame in obs:
                _, pred = _render_full_line_alpha(
                    text, frame, sprites, advances, sprites.shape[1],
                    sprites.shape[2], base_y, x_pad, charset, sx0, br,
                    xs_rel, ys_rel, additive=additive,
                )
                diff = pred - frame
                total_sse += float(np.sum(diff * diff))
            ranked.append((total_sse, text))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return ranked


def compare_beam_to_oracle(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: int,
    br: int,
    *,
    max_len: int,
    k_keep: int = 3,
    top_k: int = 32,
    q: int = 2,
) -> dict[str, Any]:
    """Compare one native point-DP run with the exhaustive physical-score oracle.

    A missing oracle winner is a measured search-recall failure for this
    configuration. The point-sample native API uses k_keep; beam_k is used
    by the box-mean solver.
    """
    oracle = exhaustive_physical_rank(
        obs_stack, xs_rel, ys_rel, sprites, advances, base_y, x_pad,
        charset, sx0, br, max_len=max_len,
    )
    native = dp_variable_width(
        obs_stack, xs_rel, ys_rel, sprites, advances, base_y, x_pad,
        sx0, br, model=MODEL_EXACT, q=q, open_right=False,
        top_k=top_k, max_len=max_len, k_keep=k_keep,
    )
    native_texts = ["".join(charset[i] for i in ids) for _, _, ids, _ in native]
    native_scores = {text: float(phys) for _, phys, ids, _ in native
                     for text in ["".join(charset[i] for i in ids)]}
    oracle_best_score, oracle_best_text = oracle[0]
    recovered = oracle_best_text in native_scores
    native_best_score = native_scores.get(oracle_best_text)
    return {
        "oracle_best_text": oracle_best_text,
        "oracle_best_sse": oracle_best_score,
        "oracle_winner_in_native_top_k": recovered,
        "native_top_k": native_texts,
        "native_score_for_oracle_winner": native_best_score,
        "oracle_ranked": oracle,
        "native_paths": native,
        "k_keep": int(k_keep),
        "max_len": int(max_len),
    }
