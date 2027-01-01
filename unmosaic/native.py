"""ctypes bridge for the zero-dependency Rust native core with exact pure-NumPy fallback."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from unmosaic.paths import BIN_DIR

ABI_VERSION = 1
MODEL_EXACT = 0
MODEL_CONTINUOUS_PSF = 1
MODEL_GMM_EXACT = 2
INF_COST = 1.0e30
NATIVE_DLL_PATH = BIN_DIR / "unmosaic_core.dll"

_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False
_LOAD_ERROR: str | None = None

_F32_P = ctypes.POINTER(ctypes.c_float)
_I32_P = ctypes.POINTER(ctypes.c_int32)


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.unmosaic_core_version.argtypes = []
    lib.unmosaic_core_version.restype = ctypes.c_uint32

    lib.unmosaic_dp_batch_score.argtypes = [
        _F32_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        _I32_P, _I32_P,
        _F32_P, _F32_P, _F32_P,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        _I32_P, _I32_P, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
        ctypes.c_int32, ctypes.c_int32,
        _F32_P, ctypes.c_float, ctypes.c_int32,
        _F32_P,
    ]
    lib.unmosaic_dp_batch_score.restype = ctypes.c_int32

    lib.unmosaic_dp_variable_width.argtypes = [
        _F32_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        _I32_P, _I32_P,
        _F32_P, _F32_P, _F32_P,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        _I32_P, ctypes.c_int32,
        _I32_P, ctypes.c_int32,
        _I32_P, ctypes.c_int32,
        _I32_P, ctypes.c_int32,
        ctypes.c_int32,
        _I32_P, ctypes.c_int32,
        _F32_P, ctypes.c_float,
        ctypes.c_int32, ctypes.c_int32,
        _I32_P, _I32_P, _F32_P, _F32_P, _I32_P, _I32_P,
    ]
    lib.unmosaic_dp_variable_width.restype = ctypes.c_int32

    lib.unmosaic_cjk_slot_batch.argtypes = [
        _F32_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        _I32_P, _I32_P,
        _F32_P, _F32_P,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float,
        _I32_P, _I32_P, _I32_P, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int32,
        _F32_P, _F32_P, _F32_P,
    ]
    lib.unmosaic_cjk_slot_batch.restype = ctypes.c_int32

    if hasattr(lib, "unmosaic_dp_box_mean_batch_score"):
        lib.unmosaic_dp_box_mean_batch_score.argtypes = [
            _F32_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P,
            _F32_P, _F32_P, _F32_P,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32,
            _F32_P, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _F32_P,
        ]
        lib.unmosaic_dp_box_mean_batch_score.restype = ctypes.c_int32

    if hasattr(lib, "unmosaic_dp_box_mean_variable_width"):
        lib.unmosaic_dp_box_mean_variable_width.argtypes = [
            _F32_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P,
            _F32_P, _F32_P, _F32_P,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _I32_P, ctypes.c_int32,
            _I32_P, ctypes.c_int32,
            _I32_P, ctypes.c_int32,
            _I32_P, ctypes.c_int32,
            ctypes.c_int32,
            _I32_P, ctypes.c_int32,
            _F32_P, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P, _F32_P, _F32_P, _I32_P, _I32_P,
        ]
        lib.unmosaic_dp_box_mean_variable_width.restype = ctypes.c_int32

    if hasattr(lib, "unmosaic_cjk_box_mean_batch"):
        lib.unmosaic_cjk_box_mean_batch.argtypes = [
            _F32_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P,
            _F32_P, _F32_P,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float,
            _I32_P, _I32_P, _I32_P, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _F32_P, _F32_P,
        ]
        lib.unmosaic_cjk_box_mean_batch.restype = ctypes.c_int32

    if hasattr(lib, "unmosaic_dp_trie_batch_score"):
        lib.unmosaic_dp_trie_batch_score.argtypes = [
            _F32_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P,
            _F32_P, _F32_P, _F32_P,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P, _I32_P, _F32_P, _F32_P,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _F32_P,
        ]
        lib.unmosaic_dp_trie_batch_score.restype = ctypes.c_int32

    if hasattr(lib, "unmosaic_dp_trie_variable_width"):
        lib.unmosaic_dp_trie_variable_width.argtypes = [
            _F32_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P,
            _F32_P, _F32_P, _F32_P,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32,
            _I32_P, ctypes.c_int32,
            _I32_P, ctypes.c_int32,
            _I32_P, _I32_P, _I32_P, _F32_P, _F32_P,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            _I32_P, _I32_P, _F32_P, _F32_P, _I32_P,
        ]
        lib.unmosaic_dp_trie_variable_width.restype = ctypes.c_int32


def _native_disabled() -> bool:
    return os.environ.get("UNMOSAIC_NO_NATIVE", "").strip().lower() in ("1", "true", "yes")


def _load_lib() -> ctypes.CDLL | None:
    global _LIB, _LOAD_ATTEMPTED, _LOAD_ERROR
    if _native_disabled():
        return None
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True
    if not NATIVE_DLL_PATH.is_file():
        _LOAD_ERROR = f"missing {NATIVE_DLL_PATH}"
        return None
    try:
        lib = ctypes.CDLL(str(NATIVE_DLL_PATH))
        _bind_signatures(lib)
        ver = int(lib.unmosaic_core_version())
        if ver != ABI_VERSION:
            _LOAD_ERROR = f"ABI mismatch: got {ver}, expected {ABI_VERSION}"
            return None
        _LIB = lib
        _LOAD_ERROR = None
        return lib
    except Exception as exc:
        _LOAD_ERROR = str(exc)
        _LIB = None
        return None


def reset_native_loader() -> None:
    """Clear cached DLL handle (useful in tests toggling UNMOSAIC_NO_NATIVE)."""
    global _LIB, _LOAD_ATTEMPTED, _LOAD_ERROR
    _LIB = None
    _LOAD_ATTEMPTED = False
    _LOAD_ERROR = None


def has_native_core() -> bool:
    """Return True when the Rust native DLL is loaded and ABI-compatible."""
    return _load_lib() is not None


def native_core_version() -> int | None:
    lib = _load_lib()
    return int(lib.unmosaic_core_version()) if lib is not None else None


def native_core_info() -> str:
    if _native_disabled():
        return "disabled (UNMOSAIC_NO_NATIVE=1, fallback=numpy)"
    lib = _load_lib()
    if lib is not None:
        return f"v{int(lib.unmosaic_core_version())} ({NATIVE_DLL_PATH})"
    return f"fallback=numpy ({_LOAD_ERROR or 'unavailable'})"


def _round_even(x: float) -> int:
    return int(round(x))


def _py_bg_col_cost(obs: np.ndarray, k: int, model: int, var0: float, sig2: float) -> float:
    col = obs[:, :, k]
    if model == MODEL_EXACT:
        return float(np.sum(col * col))
    if model == MODEL_CONTINUOUS_PSF:
        log_term = math.log(2.0 * math.pi * var0)
        return float(np.sum(0.5 * ((col * col) / var0 + log_term)))
    return float(np.sum((col * col) / sig2))


def _py_cell_cost(
    obs: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    ci: int,
    yi: int,
    xi: int,
    ri: int,
    ka: int,
    model: int,
    pert_r: int,
    var0: float,
    sp2: float,
    sig2: float,
) -> float:
    h_g, w_g = sprites.shape[1], sprites.shape[2]
    o_vec = obs[:, ri, ka]
    if model == MODEL_EXACT:
        val = float(sprites[ci, yi, xi]) if (0 <= yi < h_g and 0 <= xi < w_g) else 0.0
        d = val - o_vec
        return float(np.sum(d * d))
    if model == MODEL_CONTINUOUS_PSF:
        val = float(sprites[ci, yi, xi]) if (0 <= yi < h_g and 0 <= xi < w_g) else 0.0
        g2 = float(grad2[ci, yi, xi]) if (grad2 is not None and 0 <= yi < h_g and 0 <= xi < w_g) else 0.0
        var = max(1e-6, var0 + sp2 * g2)
        d = val - o_vec
        return float(np.sum(0.5 * ((d * d) / var + math.log(2.0 * math.pi * var))))
    if 0 <= yi < h_g and 0 <= xi < w_g:
        pr = max(0, pert_r)
        step = max(1, pr // 2) if pr > 2 else 1
        offs = range(-pr, pr + 1, step)
        n_off = len(offs)
        win_vals = np.zeros(n_off * n_off, dtype=np.float32)
        idx = 0
        for dy in offs:
            yy = yi + dy
            for dx in offs:
                xx = xi + dx
                if 0 <= yy < h_g and 0 <= xx < w_g:
                    win_vals[idx] = sprites[ci, yy, xx]
                idx += 1
        d2 = -((win_vals[None, :] - o_vec[:, None]) ** 2) / sig2
        mx = d2.max(axis=1)
        lse = mx + np.log(np.mean(np.exp(d2 - mx[:, None]), axis=1))
        return float(-np.sum(lse))
    return float(np.sum((o_vec * o_vec) / sig2))


def _py_build_grid_ctx(
    obs: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    sx0: int,
    br: int,
    model: int,
    var0: float,
    sig2: float,
    open_right: bool,
    pert_r: int = 0,
) -> dict[str, Any] | None:
    _, n_rows, n_cols = obs.shape
    if n_cols == 0 or n_rows == 0 or advances.size == 0:
        return None
    xs_int = sx0 + xs_rel
    ys_int = base_y - br + ys_rel
    bg_cols = np.array([_py_bg_col_cost(obs, k, model, var0, sig2) for k in range(n_cols)], dtype=np.float32)
    cum_bg = np.concatenate([[0.0], np.cumsum(bg_cols)]).astype(np.float32)
    k_start = int(np.searchsorted(xs_int, 0))
    adv_f = np.maximum(1.0, advances.astype(np.float64))
    adv_i = np.array([_round_even(float(a)) for a in adv_f], dtype=np.int32)
    mean_adv = float(np.mean(adv_f))
    max_adv = int(math.ceil(float(np.max(adv_f))))
    last_x = int(xs_int[-1])
    max_x = max(1, last_x + 1) if open_right else max(1, last_x)
    if open_right:
        min_end = float(last_x) + 0.5
    elif n_cols >= 2:
        end_pad = max(2, int(pert_r)) if model == MODEL_GMM_EXACT else 2
        min_end = max(0.5 * mean_adv, float(int(xs_int[-2]) - end_pad))
    else:
        min_end = 1.0
    k_len = max(1, max_x + max_adv + 16)
    k_of_x = [int(np.searchsorted(xs_int, x)) for x in range(k_len)]
    return {
        "xs_int": xs_int, "ys_int": ys_int, "cum_bg": cum_bg,
        "init_cost": float(cum_bg[k_start]), "max_x": max_x, "min_end": min_end,
        "max_adv": max_adv, "adv_f": adv_f, "adv_i": adv_i, "k_of_x": k_of_x,
    }


def _py_cost_mat(
    obs: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    gc: dict[str, Any],
    x_pad: int,
    model: int,
    pert_r: int,
    var0: float,
    sp2: float,
    sig2: float,
    col_masks: list[set[int]] | None = None,
) -> np.ndarray:
    n_c = sprites.shape[0]
    n_rows = obs.shape[1]
    max_x = gc["max_x"]
    k_of_x = gc["k_of_x"]
    xs_int = gc["xs_int"]
    ys_int = gc["ys_int"]
    adv_i = gc["adv_i"]
    cost_mat = np.zeros((3, max_x + 1, n_c), dtype=np.float32)
    for d_idx, delta in enumerate((-1, 0, 1)):
        for p_int in range(max_x + 1):
            k0 = k_of_x[p_int]
            mask = col_masks[k0] if (col_masks is not None and k0 < len(col_masks)) else None
            for ci in range(n_c):
                if mask is not None and ci not in mask:
                    continue
                xe = max(0, p_int + int(adv_i[ci]) + delta)
                k1 = k_of_x[min(xe, len(k_of_x) - 1)]
                if k1 <= k0:
                    continue
                acc = 0.0
                for ka in range(k0, k1):
                    xi = int(xs_int[ka]) - p_int + x_pad
                    for ri in range(n_rows):
                        acc += _py_cell_cost(obs, sprites, grad2, ci, int(ys_int[ri]), xi, ri, ka, model, pert_r, var0, sp2, sig2)
                cost_mat[d_idx, p_int, ci] = acc
    return cost_mat


def _py_dp_batch_score(
    obs: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx0_arr: np.ndarray,
    br_arr: np.ndarray,
    model: int,
    pert_r: int,
    sigma_obs: float,
    sigma_pos: float,
    q: int,
    open_right: bool,
    char_unigram: np.ndarray | None,
    lm_weight: float,
) -> np.ndarray:
    so = max(1e-3, float(sigma_obs))
    sp = max(0.0, float(sigma_pos))
    var0 = max(1e-6, so * so)
    sp2 = sp * sp
    sig2 = max(1e-6, 2.0 * so * so)
    q = max(1, int(q))
    n_c = sprites.shape[0]
    n_cols = obs.shape[2]
    out = np.full(sx0_arr.size, INF_COST, dtype=np.float32)
    for ji in range(sx0_arr.size):
        gc = _py_build_grid_ctx(obs, xs_rel, ys_rel, advances, base_y, int(sx0_arr[ji]), int(br_arr[ji]), model, var0, sig2, open_right, pert_r=pert_r)
        if gc is None:
            continue
        cost_mat = _py_cost_mat(obs, sprites, grad2, gc, x_pad, model, pert_r, var0, sp2, sig2)
        max_x = gc["max_x"]
        max_b = int(math.ceil(max_x * q)) + max(20, gc["max_adv"] * q)
        k_of_x = gc["k_of_x"]
        xs_int = gc["xs_int"]
        ys_int = gc["ys_int"]
        n_rows = obs.shape[1]
        cum_bg = gc["cum_bg"]
        adv_f = gc["adv_f"]
        adv_i = gc["adv_i"]
        buckets: list[tuple[float, float, float, int, int] | None] = [None] * (max_b + 1)
        buckets[0] = (gc["init_cost"], gc["init_cost"], 0.0, -1, 0)
        best_term = INF_COST
        for b in range(max_b):
            st = buckets[b]
            if st is None:
                continue
            tot, phys, pen, last_ci, prev_p = st
            p_int = _round_even(pen)
            p_u = max(0, p_int)
            ke = k_of_x[min(p_u, len(k_of_x) - 1)]
            if pen >= gc["min_end"]:
                if model == MODEL_GMM_EXACT and pert_r > 0 and last_ci >= 0:
                    ke_bg = min(n_cols, max(ke, int(np.searchsorted(xs_int, p_int + pert_r + 1))))
                    tail = float(cum_bg[n_cols] - cum_bg[ke_bg])
                    for ka in range(ke, ke_bg):
                        xi = int(xs_int[ka]) - prev_p + x_pad
                        for ri in range(n_rows):
                            tail += _py_cell_cost(obs, sprites, grad2, last_ci, int(ys_int[ri]), xi, ri, ka, model, pert_r, var0, sp2, sig2)
                else:
                    tail = float(cum_bg[n_cols] - cum_bg[ke])
                cand = tot + tail
                if cand < best_term:
                    best_term = cand
            if p_int >= max_x or p_u > max_x:
                continue
            for ci in range(n_c):
                np_x = pen + float(adv_f[ci])
                nb = _round_even(np_x * q)
                if nb < 0 or nb > max_b:
                    continue
                np_int = _round_even(np_x)
                nk = k_of_x[min(max(0, np_int), len(k_of_x) - 1)]
                if pen >= gc["min_end"] and nk <= ke:
                    continue
                d_idx = max(0, min(2, np_int - p_int - int(adv_i[ci]) + 1))
                step_phys = float(cost_mat[d_idx, p_u, ci])
                u_b = (-lm_weight * float(char_unigram[ci])) if (char_unigram is not None and lm_weight != 0.0) else 0.0
                ntot = tot + step_phys + u_b
                prev = buckets[nb]
                if prev is None or ntot < prev[0]:
                    buckets[nb] = (ntot, phys + step_phys, np_x, ci, p_int)
        out[ji] = best_term
    return out


def _py_dp_variable_width(
    obs: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx0: int,
    br: int,
    model: int,
    pert_r: int,
    sigma_obs: float,
    sigma_pos: float,
    q: int,
    open_right: bool,
    k_keep: int,
    subseq_ids: list[int],
    kmp_table: np.ndarray | None,
    prefix_ids: list[int],
    suffix_ids: list[int],
    accept_any_subseq: bool,
    col_cand_ids: np.ndarray | None,
    char_unigram: np.ndarray | None,
    lm_weight: float,
    top_k: int,
    max_len: int,
) -> list[tuple[float, float, list[int], int]]:
    if top_k <= 0 or max_len <= 0 or obs.size == 0 or sprites.size == 0:
        return []
    so = max(1e-3, float(sigma_obs))
    sp = max(0.0, float(sigma_pos))
    var0 = max(1e-6, so * so)
    sp2 = sp * sp
    sig2 = max(1e-6, 2.0 * so * so)
    gc = _py_build_grid_ctx(obs, xs_rel, ys_rel, advances, base_y, sx0, br, model, var0, sig2, open_right, pert_r=pert_r)
    if gc is None:
        return []
    n_c = sprites.shape[0]
    n_rows = obs.shape[1]
    n_cols = obs.shape[2]
    xs_int = gc["xs_int"]
    ys_int = gc["ys_int"]
    col_masks: list[set[int]] | None = None
    if col_cand_ids is not None and col_cand_ids.size > 0 and col_cand_ids.shape[1] > 0:
        col_masks = [{int(v) for v in col_cand_ids[k] if 0 <= int(v) < n_c} for k in range(min(n_cols, col_cand_ids.shape[0]))]
    cost_mat = _py_cost_mat(obs, sprites, grad2, gc, x_pad, model, pert_r, var0, sp2, sig2, col_masks=col_masks)
    q = max(1, int(q))
    k_keep = max(1, int(k_keep))
    n_sub = len(subseq_ids)
    n_forb = int(kmp_table.shape[0]) if (kmp_table is not None and kmp_table.ndim == 2) else 0
    nf = max(1, n_forb)
    max_x = gc["max_x"]
    max_b = int(math.ceil(max_x * q)) + max(20, gc["max_adv"] * q)
    k_of_x = gc["k_of_x"]
    cum_bg = gc["cum_bg"]
    adv_f = gc["adv_f"]
    adv_i = gc["adv_i"]
    prune_gap = 2.5 if model == MODEL_EXACT else 18.0
    buckets: list[dict[int, list[tuple[float, float, float, int, tuple[int, ...]]]]] = [{} for _ in range(max_b + 1)]
    buckets[0][0] = [(gc["init_cost"], gc["init_cost"], 0.0, 0, ())]
    term: list[tuple[float, float, int, tuple[int, ...]]] = []
    pref_t = tuple(prefix_ids)
    suff_t = tuple(suffix_ids)
    for b in range(max_b):
        st_map = buckets[b]
        if not st_map:
            continue
        min_b_tot = min(lst[0][0] for lst in st_map.values())
        tot_ent = sum(len(lst) for lst in st_map.values())
        prune_active = tot_ent > 1 and not suff_t
        for st, entries in st_map.items():
            ss = st // nf
            ks = st % nf
            for tot, phys, pen, prev_p, seq in entries:
                if prune_active and tot > min_b_tot + prune_gap:
                    continue
                p_int = _round_even(pen)
                p_u = max(0, p_int)
                ke = k_of_x[min(p_u, len(k_of_x) - 1)]
                if pen >= gc["min_end"] and len(seq) >= len(pref_t) and (not suff_t or seq[-len(suff_t):] == suff_t):
                    if model == MODEL_GMM_EXACT and pert_r > 0 and seq:
                        last_ci = seq[-1]
                        ke_bg = min(n_cols, max(ke, int(np.searchsorted(xs_int, p_int + pert_r + 1))))
                        tail = float(cum_bg[n_cols] - cum_bg[ke_bg])
                        for ka in range(ke, ke_bg):
                            xi = int(xs_int[ka]) - prev_p + x_pad
                            for ri in range(n_rows):
                                tail += _py_cell_cost(obs, sprites, grad2, last_ci, int(ys_int[ri]), xi, ri, ka, model, pert_r, var0, sp2, sig2)
                    else:
                        tail = float(cum_bg[n_cols] - cum_bg[ke])
                    term.append((tot + tail, phys + tail, ss, seq))
                if p_int >= max_x or p_u > max_x or len(seq) >= max_len:
                    continue
                mask = col_masks[ke] if (col_masks is not None and ke < len(col_masks)) else None
                for ci in range(n_c):
                    if mask is not None and ci not in mask:
                        continue
                    if len(seq) < len(pref_t) and ci != pref_t[len(seq)]:
                        continue
                    if n_forb > 0:
                        assert kmp_table is not None
                        nks = int(kmp_table[ks, ci])
                        if nks == n_forb or nks < 0:
                            continue
                    else:
                        nks = 0
                    np_x = pen + float(adv_f[ci])
                    nb = _round_even(np_x * q)
                    if nb < 0 or nb > max_b:
                        continue
                    np_int = _round_even(np_x)
                    nk = k_of_x[min(max(0, np_int), len(k_of_x) - 1)]
                    if pen >= gc["min_end"] and nk <= ke:
                        continue
                    d_idx = max(0, min(2, np_int - p_int - int(adv_i[ci]) + 1))
                    step_phys = float(cost_mat[d_idx, p_u, ci])
                    u_b = (-lm_weight * float(char_unigram[ci])) if (char_unigram is not None and lm_weight != 0.0) else 0.0
                    ntot = tot + step_phys + u_b
                    nss = ss + 1 if (n_sub > 0 and ss < n_sub and ci == subseq_ids[ss]) else ss
                    nst = nss * nf + nks
                    dst = buckets[nb].setdefault(nst, [])
                    if len(dst) >= k_keep and ntot >= dst[-1][0]:
                        continue
                    dst.append((ntot, phys + step_phys, np_x, p_int, seq + (ci,)))
                    dst.sort(key=lambda e: e[0])
                    if len(dst) > k_keep:
                        del dst[k_keep:]
    filt = term if (accept_any_subseq or n_sub == 0) else [t for t in term if t[2] == n_sub]
    filt.sort(key=lambda t: t[0])
    out: list[tuple[float, float, list[int], int]] = []
    seen: set[tuple[int, ...]] = set()
    for tot, phys, ss, seq in filt:
        if not seq or seq in seen:
            continue
        seen.add(seq)
        out.append((float(tot), float(phys), list(seq), int(ss)))
        if len(out) >= top_k:
            break
    return out


def _py_cjk_slot_batch(
    obs: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    base_y: int,
    x_pad: int,
    adv: float,
    sx0_arr: np.ndarray,
    br_arr: np.ndarray,
    n_chars_arr: np.ndarray,
    model: int,
    pert_r: int,
    sigma_obs: float,
    sigma_pos: float,
    pen_n: float,
    return_matrix: bool,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    so = max(1e-3, float(sigma_obs))
    sp = max(0.0, float(sigma_pos))
    var0 = max(1e-6, so * so)
    sp2 = sp * sp
    sig2 = max(1e-6, 2.0 * so * so)
    n_c = sprites.shape[0]
    n_rows = obs.shape[1]
    n_cols = obs.shape[2]
    adv_f = max(1.0, float(adv))
    out_t = np.full(sx0_arr.size, INF_COST, dtype=np.float32)
    out_mat: np.ndarray | None = None
    out_unc = 0.0
    for ji in range(sx0_arr.size):
        sx0 = int(sx0_arr[ji])
        br = int(br_arr[ji])
        n_ch = max(0, int(n_chars_arr[ji]))
        covered = np.zeros(n_cols, dtype=bool)
        mat = np.zeros((n_ch, n_c), dtype=np.float32) if (return_matrix and sx0_arr.size == 1) else None
        sum_min = 0.0
        for pos in range(n_ch):
            p0 = pos * adv_f
            p1 = (pos + 1) * adv_f
            p0_i = _round_even(p0)
            pairs = []
            for c_idx in range(n_cols):
                x = sx0 + int(xs_rel[c_idx])
                if p0 <= x < p1:
                    ix = x - p0_i + x_pad
                    if 0 <= ix < sprites.shape[2]:
                        covered[c_idx] = True
                        pairs.append((c_idx, ix))
            sc = np.zeros(n_c, dtype=np.float32)
            if pairs:
                for ci in range(n_c):
                    acc = 0.0
                    for ri in range(n_rows):
                        yi = base_y - br + int(ys_rel[ri])
                        for ck, xi in pairs:
                            acc += _py_cell_cost(obs, sprites, grad2, ci, yi, xi, ri, ck, model, pert_r, var0, sp2, sig2)
                    sc[ci] = acc
            sum_min += float(sc.min()) if sc.size else 0.0
            if mat is not None:
                mat[pos] = sc
        unc = sum(_py_bg_col_cost(obs, k, model, var0, sig2) for k in range(n_cols) if not covered[k])
        out_t[ji] = unc + sum_min + float(pen_n) * n_ch
        if mat is not None:
            out_mat = mat
            out_unc = float(unc)
    return out_t, out_mat, out_unc


def _py_find_sprite_x_bounds(sprites: np.ndarray, x_pad: int, bw: int) -> tuple[int, int]:
    nz = np.where(sprites.max(axis=(0, 1)) > 1e-6)[0]
    if nz.size > 0:
        return int(nz[0]) - int(x_pad), int(nz[-1]) - int(x_pad)
    return -(bw // 2), bw // 2


def _py_score_col_pred(
    obs: np.ndarray,
    k: int,
    pred: np.ndarray,
    g2: np.ndarray | None,
    model: int,
    var0: float,
    sp2: float,
    sig2: float,
) -> float:
    vc = np.clip(pred, 0.0, 1.0)
    d = vc[None, :] - obs[:, :, k]
    if model == MODEL_EXACT:
        return float(np.sum(d * d))
    if model == MODEL_CONTINUOUS_PSF:
        gv = g2 if g2 is not None else np.zeros_like(vc)
        var = np.maximum(1e-6, var0 + sp2 * gv)[None, :]
        return float(np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var))))
    return float(np.sum((d * d) / sig2))


def _py_open_col_lb(
    obs: np.ndarray,
    k: int,
    pred: np.ndarray,
    model: int,
    var0: float,
    sp2: float,
    w_rem_for_first: tuple[int, int] | None,
) -> float:
    vc = np.clip(pred, 0.0, 1.0)
    o = obs[:, :, k]
    if model == MODEL_EXACT:
        over = np.maximum(0.0, vc[None, :] - o)
        acc = float(np.sum(over * over))
        if w_rem_for_first is not None:
            wr, bw = w_rem_for_first
            max_add = float(max(0, wr) + 1) / float(max(1, bw))
            under = np.maximum(0.0, o - vc[None, :] - max_add)
            acc += float(np.sum(under * under))
        return acc
    if model == MODEL_CONTINUOUS_PSF:
        denom = max(1e-6, 2.0 * (var0 + sp2 * 0.25))
        over = np.maximum(0.0, vc[None, :] - o)
        return float(np.sum((over * over) / denom))
    return 0.0


def _py_box_mean_dp_core(
    obs: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx0: int,
    br: int,
    model: int,
    sigma_obs: float,
    sigma_pos: float,
    q: int,
    open_right: bool,
    box_mean_w: int,
    beam_k: int,
    char_unigram: np.ndarray | None,
    lm_weight: float,
    *,
    decode: bool = False,
    k_keep: int = 4,
    subseq_ids: list[int] | None = None,
    kmp_table: np.ndarray | None = None,
    prefix_ids: list[int] | None = None,
    suffix_ids: list[int] | None = None,
    accept_any_subseq: bool = False,
    col_cand_ids: np.ndarray | None = None,
    top_k: int = 32,
    max_len: int = 64,
) -> float | list[tuple[float, float, list[int], int]]:
    _, n_rows, n_cols = obs.shape
    n_c, h_g, w_g = sprites.shape
    if n_cols == 0 or n_rows == 0 or n_c == 0 or advances.size == 0:
        return [] if decode else INF_COST
    so = max(1e-3, float(sigma_obs))
    sp_p = max(0.0, float(sigma_pos))
    var0 = max(1e-6, so * so)
    sp2 = sp_p * sp_p
    sig2 = max(1e-6, 2.0 * so * so)
    bw = max(1, int(box_mean_w))
    half_l = bw // 2
    half_r = bw - 1 - half_l
    g_min_l, _ = _py_find_sprite_x_bounds(sprites, x_pad, bw)
    xs_int = sx0 + xs_rel
    ys_int = base_y - br + ys_rel
    valid_y = (ys_int >= 0) & (ys_int < h_g)
    ys_clip = np.clip(ys_int, 0, h_g - 1)
    sp_y = sprites[:, ys_clip, :] * valid_y[None, :, None]
    use_g2 = model == MODEL_CONTINUOUS_PSF
    g2_y = (grad2[:, ys_clip, :] * valid_y[None, :, None]) if (use_g2 and grad2 is not None) else None
    bg_cols = np.array([_py_bg_col_cost(obs, k, model, var0, sig2) for k in range(n_cols)], dtype=np.float32)
    cum_bg = np.concatenate([[0.0], np.cumsum(bg_cols)]).astype(np.float32)
    k0_init = int(np.searchsorted(xs_int, g_min_l))
    init_cost = float(cum_bg[k0_init])
    adv_f = np.maximum(1.0, advances.astype(np.float64))
    last_x = int(xs_int[-1])
    max_x = max(1, last_x + 1) if open_right else max(1, last_x + half_l + 1)
    min_end = (float(last_x) + 0.5) if open_right else (max(1.0, float(int(xs_int[-2]) - half_l - 1)) if n_cols >= 2 else 1.0)
    q = max(1, int(q))
    max_b = int(math.ceil(max_x * q)) + max(12, int(math.ceil(float(np.max(adv_f)) * q))) + 8
    cap = max(4, int(max(beam_k, k_keep) if decode else beam_k))
    sub_l = list(subseq_ids or [])
    n_sub = len(sub_l)
    n_forb = int(kmp_table.shape[0]) if (kmp_table is not None and kmp_table.ndim == 2) else 0
    nf = max(1, n_forb)
    pref_t = tuple(prefix_ids or [])
    suff_t = tuple(suffix_ids or [])
    col_masks: list[set[int]] | None = None
    if decode and col_cand_ids is not None and col_cand_ids.size > 0 and col_cand_ids.shape[1] > 0:
        col_masks = [{int(v) for v in col_cand_ids[k] if 0 <= int(v) < n_c} for k in range(min(n_cols, col_cand_ids.shape[0]))]

    max_open = 5
    z_carry = np.zeros((max_open, n_rows), dtype=np.float32)
    z_g2 = np.zeros((max_open, n_rows), dtype=np.float32) if use_g2 else None
    buckets: list[dict[int, list[tuple[float, float, float, float, int, np.ndarray, np.ndarray | None, tuple[int, ...]]]]] = [{} for _ in range(max_b + 1)]
    buckets[0][0] = [(init_cost, init_cost, init_cost, 0.0, k0_init, z_carry, z_g2, ())]
    best_term = INF_COST
    term: list[tuple[float, float, int, tuple[int, ...]]] = []
    can_prune = (model == MODEL_EXACT) and ((not decode) or (n_sub == 0 and n_forb == 0 and not suff_t))
    prune_m = 0.5 if decode else 0.05

    for b in range(max_b):
        st_map = buckets[b]
        if not st_map:
            continue
        for st, ents in st_map.items():
            ss = st // nf
            ks = st % nf
            ents.sort(key=lambda e: e[0])
            for skey, c_tot, c_phys, pen, k_open, carry_a, carry_g, seq in ents[:cap]:
                if can_prune and skey >= best_term + prune_m:
                    continue
                p_int = _round_even(pen)
                if pen >= min_end and ((not decode) or (len(seq) >= len(pref_t) and (not suff_t or seq[-len(suff_t):] == suff_t))):
                    if open_right:
                        tail = sum(_py_open_col_lb(obs, k_open + s, carry_a[s], model, var0, sp2, None) for s in range(max_open) if k_open + s < n_cols) if model == MODEL_EXACT else 0.0
                    else:
                        tail = 0.0
                        for s in range(max_open):
                            kk = k_open + s
                            if kk >= n_cols:
                                break
                            g_sl = carry_g[s] if (use_g2 and carry_g is not None) else None
                            tail += _py_score_col_pred(obs, kk, carry_a[s], g_sl, model, var0, sp2, sig2)
                        if k_open + max_open < n_cols:
                            tail += float(cum_bg[n_cols] - cum_bg[k_open + max_open])
                    t_tot, t_phys = c_tot + tail, c_phys + tail
                    if t_tot < best_term:
                        best_term = t_tot
                    if decode:
                        term.append((t_tot, t_phys, ss, seq))
                if p_int >= max_x or (decode and len(seq) >= max_len):
                    continue
                ke = int(np.searchsorted(xs_int, p_int)) if decode else 0
                mask = col_masks[ke] if (decode and col_masks is not None and ke < len(col_masks)) else None
                for ci in range(n_c):
                    if mask is not None and ci not in mask:
                        continue
                    if decode and len(seq) < len(pref_t) and ci != pref_t[len(seq)]:
                        continue
                    if decode and n_forb > 0:
                        assert kmp_table is not None
                        nks = int(kmp_table[ks, ci])
                        if nks == n_forb or nks < 0:
                            continue
                    else:
                        nks = 0
                    np_x = pen + float(adv_f[ci])
                    nb = _round_even(np_x * q)
                    if nb < 0 or nb > max_b:
                        continue
                    np_int = _round_even(np_x)
                    new_ko = k_open
                    while new_ko < n_cols and int(xs_int[new_ko]) < np_int + g_min_l:
                        new_ko += 1
                    close_cost = 0.0
                    for kk in range(k_open, new_ko):
                        s = kk - k_open
                        pred = carry_a[s].copy() if s < max_open else np.zeros(n_rows, dtype=np.float32)
                        g_sl = (carry_g[s].copy() if (s < max_open and carry_g is not None) else np.zeros(n_rows, dtype=np.float32)) if use_g2 else None
                        xi = int(xs_int[kk]) - p_int + x_pad
                        if 0 <= xi < w_g:
                            pred += sp_y[ci, :, xi]
                            if use_g2 and g2_y is not None and g_sl is not None:
                                g_sl += g2_y[ci, :, xi]
                        close_cost += _py_score_col_pred(obs, kk, pred, g_sl, model, var0, sp2, sig2)
                    u_b = (-lm_weight * float(char_unigram[ci])) if (char_unigram is not None and lm_weight != 0.0) else 0.0
                    n_phys = c_phys + close_cost
                    n_tot = c_tot + close_cost + u_b
                    nc_a = np.zeros((max_open, n_rows), dtype=np.float32)
                    nc_g = np.zeros((max_open, n_rows), dtype=np.float32) if use_g2 else None
                    lb = 0.0
                    for s in range(max_open):
                        kk = new_ko + s
                        if kk >= n_cols:
                            break
                        old_s = kk - k_open
                        if 0 <= old_s < max_open:
                            nc_a[s] = carry_a[old_s]
                            if use_g2 and nc_g is not None and carry_g is not None:
                                nc_g[s] = carry_g[old_s]
                        xi = int(xs_int[kk]) - p_int + x_pad
                        if 0 <= xi < w_g:
                            nc_a[s] += sp_y[ci, :, xi]
                            if use_g2 and nc_g is not None and g2_y is not None:
                                nc_g[s] += g2_y[ci, :, xi]
                        w_rem = (int(xs_int[kk]) + half_r + 1 - np_int, bw) if (not open_right and s == 0) else None
                        lb += _py_open_col_lb(obs, kk, nc_a[s], model, var0, sp2, w_rem)
                    nskey = n_tot + lb
                    if can_prune and nskey >= best_term + prune_m:
                        continue
                    nss = ss + 1 if (decode and n_sub > 0 and ss < n_sub and ci == sub_l[ss]) else ss
                    nst = nss * nf + nks
                    buckets[nb].setdefault(nst, []).append((nskey, n_tot, n_phys, np_x, new_ko, nc_a, nc_g, (seq + (ci,)) if decode else ()))

    if not decode:
        return float(best_term)
    filt = term if (accept_any_subseq or n_sub == 0) else [t for t in term if t[2] == n_sub]
    filt.sort(key=lambda t: t[0])
    out: list[tuple[float, float, list[int], int]] = []
    seen: set[tuple[int, ...]] = set()
    for tot, phys, ss, seq in filt:
        if not seq or seq in seen:
            continue
        seen.add(seq)
        out.append((float(tot), float(phys), list(seq), int(ss)))
        if len(out) >= top_k:
            break
    return out


def _py_cjk_box_mean_batch(
    obs: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    base_y: int,
    x_pad: int,
    adv: float,
    sx0_arr: np.ndarray,
    br_arr: np.ndarray,
    n_chars_arr: np.ndarray,
    model: int,
    sigma_obs: float,
    sigma_pos: float,
    pen_n: float,
    box_mean_w: int,
    k_slot: int,
) -> tuple[np.ndarray, float]:
    so = max(1e-3, float(sigma_obs))
    sp_p = max(0.0, float(sigma_pos))
    var0 = max(1e-6, so * so)
    sp2 = sp_p * sp_p
    sig2 = max(1e-6, 2.0 * so * so)
    n_c, h_g, w_g = sprites.shape
    _, n_rows, n_cols = obs.shape
    bw = max(1, int(box_mean_w))
    adv_f = max(1.0, float(adv))
    g_min_l, g_max_r = _py_find_sprite_x_bounds(sprites, x_pad, bw)
    use_g2 = model == MODEL_CONTINUOUS_PSF
    k_eff = max(1, min(int(k_slot), n_c))
    out_t = np.full(sx0_arr.size, INF_COST, dtype=np.float32)
    out_unc = 0.0
    for ji in range(sx0_arr.size):
        sx0, br, n_ch = int(sx0_arr[ji]), int(br_arr[ji]), max(0, int(n_chars_arr[ji]))
        if n_ch == 0:
            unc = sum(_py_bg_col_cost(obs, k, model, var0, sig2) for k in range(n_cols))
            out_t[ji] = unc
            if sx0_arr.size == 1:
                out_unc = float(unc)
            continue
        ys_int = base_y - br + ys_rel
        valid_y = (ys_int >= 0) & (ys_int < h_g)
        ys_clip = np.clip(ys_int, 0, h_g - 1)
        sp_y = sprites[:, ys_clip, :] * valid_y[None, :, None]
        g2_y = (grad2[:, ys_clip, :] * valid_y[None, :, None]) if (use_g2 and grad2 is not None) else None
        p_slots = [_round_even(t * adv_f) for t in range(n_ch)]
        unary_cols: list[list[tuple[int, int]]] = [[] for _ in range(n_ch)]
        pair_cols: list[list[tuple[int, int, int]]] = [[] for _ in range(max(0, n_ch - 1))]
        unc = 0.0
        for k in range(n_cols):
            xk = sx0 + int(xs_rel[k])
            touch = []
            for t in range(n_ch):
                dx = xk - p_slots[t]
                if g_min_l <= dx <= g_max_r and 0 <= dx + x_pad < w_g:
                    touch.append((t, dx + x_pad))
            if not touch:
                unc += _py_bg_col_cost(obs, k, model, var0, sig2)
            elif len(touch) == 1:
                unary_cols[touch[0][0]].append((k, touch[0][1]))
            else:
                best_i = 0
                if len(touch) > 2:
                    best_d = 10**9
                    for i in range(len(touch) - 1):
                        if touch[i + 1][0] == touch[i][0] + 1:
                            d = abs(xk - p_slots[touch[i][0]]) + abs(xk - p_slots[touch[i + 1][0]])
                            if d < best_d:
                                best_d = d
                                best_i = i
                t_l, xi_l = touch[best_i]
                _, xi_r = touch[best_i + 1]
                if t_l < len(pair_cols):
                    pair_cols[t_l].append((k, xi_l, xi_r))
                else:
                    unary_cols[t_l].append((k, xi_l))
        col_max = sp_y.max(axis=0) if model == MODEL_EXACT else None  # (R, W)
        unary = np.zeros((n_ch, n_c), dtype=np.float32)
        tops: list[np.ndarray] = []
        for t in range(n_ch):
            for k, xi in unary_cols[t]:
                vc = np.clip(sp_y[:, :, xi], 0.0, 1.0)
                d = vc[:, None, :] - obs[None, :, :, k]
                if model == MODEL_EXACT:
                    unary[t] += np.sum(d * d, axis=(1, 2)).astype(np.float32)
                elif model == MODEL_CONTINUOUS_PSF:
                    gv = g2_y[:, :, xi] if g2_y is not None else np.zeros_like(vc)
                    var = np.maximum(1e-6, var0 + sp2 * gv)[:, None, :]
                    unary[t] += np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var)), axis=(1, 2)).astype(np.float32)
                else:
                    unary[t] += np.sum((d * d) / sig2, axis=(1, 2)).astype(np.float32)
            lb = unary[t].copy()
            if model == MODEL_EXACT and col_max is not None:
                if t > 0:
                    for k, xi_l, xi_r in pair_cols[t - 1]:
                        v = sp_y[:, :, xi_r]
                        mo = col_max[:, xi_l][None, :]
                        o = obs[None, :, :, k]
                        over = np.maximum(0.0, v[:, None, :] - o)
                        under = np.maximum(0.0, o - v[:, None, :] - mo[:, None, :])
                        lb += np.sum(over * over + under * under, axis=(1, 2)).astype(np.float32)
                if t + 1 < n_ch:
                    for k, xi_l, xi_r in pair_cols[t]:
                        v = sp_y[:, :, xi_l]
                        mo = col_max[:, xi_r][None, :]
                        o = obs[None, :, :, k]
                        over = np.maximum(0.0, v[:, None, :] - o)
                        under = np.maximum(0.0, o - v[:, None, :] - mo[:, None, :])
                        lb += np.sum(over * over + under * under, axis=(1, 2)).astype(np.float32)
            tops.append(np.argsort(lb, kind="stable")[:k_eff])
        dp = unary[0, tops[0]].copy()
        for t in range(n_ch - 1):
            c_l, c_r = tops[t], tops[t + 1]
            pw = np.zeros((k_eff, k_eff), dtype=np.float32)
            for k, xi_l, xi_r in pair_cols[t]:
                pred = np.clip(sp_y[c_l, :, xi_l][:, None, :] + sp_y[c_r, :, xi_r][None, :, :], 0.0, 1.0)
                d = pred[:, :, None, :] - obs[None, None, :, :, k]
                if model == MODEL_EXACT:
                    pw += np.sum(d * d, axis=(2, 3)).astype(np.float32)
                elif model == MODEL_CONTINUOUS_PSF:
                    gv = (g2_y[c_l, :, xi_l][:, None, :] + g2_y[c_r, :, xi_r][None, :, :]) if g2_y is not None else np.zeros_like(pred)
                    var = np.maximum(1e-6, var0 + sp2 * gv)[:, :, None, :]
                    pw += np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var)), axis=(2, 3)).astype(np.float32)
                else:
                    pw += np.sum((d * d) / sig2, axis=(2, 3)).astype(np.float32)
            dp = np.min(dp[:, None] + pw + unary[t + 1, c_r][None, :], axis=0)
        out_t[ji] = float(unc) + float(np.min(dp)) + float(pen_n) * n_ch
        if sx0_arr.size == 1:
            out_unc = float(unc)
    return out_t, out_unc


def dp_batch_score(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx0_arr: np.ndarray,
    br_arr: np.ndarray,
    *,
    grad2: np.ndarray | None = None,
    model: int = MODEL_EXACT,
    pert_r: int = 0,
    sigma_obs: float = 0.05,
    sigma_pos: float = 0.0,
    q: int = 2,
    open_right: bool = False,
    char_unigram: np.ndarray | None = None,
    lm_weight: float = 0.0,
    box_mean_w: int = 0,
    beam_k: int = 16,
    max_threads: int = 12,
    force_python: bool = False,
) -> np.ndarray:
    """Parallel unconstrained variable-width DP best score for each (sx0, br) job."""
    obs_c = np.ascontiguousarray(obs_stack, dtype=np.float32)
    xr_c = np.ascontiguousarray(xs_rel, dtype=np.int32)
    yr_c = np.ascontiguousarray(ys_rel, dtype=np.int32)
    sp_c = np.ascontiguousarray(sprites, dtype=np.float32)
    g2_c = np.ascontiguousarray(grad2, dtype=np.float32) if grad2 is not None else None
    adv_c = np.ascontiguousarray(advances, dtype=np.float32)
    sx_c = np.ascontiguousarray(sx0_arr, dtype=np.int32)
    br_c = np.ascontiguousarray(br_arr, dtype=np.int32)
    uni_c = np.ascontiguousarray(char_unigram, dtype=np.float32) if char_unigram is not None else None

    use_bm = int(box_mean_w) > 0 and int(model) != MODEL_GMM_EXACT
    lib = None if force_python else _load_lib()
    if use_bm:
        if lib is not None and hasattr(lib, "unmosaic_dp_box_mean_batch_score") and sx_c.size > 0:
            out = np.full(sx_c.size, INF_COST, dtype=np.float32)
            rc = int(lib.unmosaic_dp_box_mean_batch_score(
                obs_c.ctypes.data_as(_F32_P), obs_c.shape[0], obs_c.shape[1], obs_c.shape[2],
                xr_c.ctypes.data_as(_I32_P), yr_c.ctypes.data_as(_I32_P),
                sp_c.ctypes.data_as(_F32_P),
                g2_c.ctypes.data_as(_F32_P) if g2_c is not None else None,
                adv_c.ctypes.data_as(_F32_P),
                sp_c.shape[0], sp_c.shape[1], sp_c.shape[2], int(base_y), int(x_pad),
                sx_c.ctypes.data_as(_I32_P), br_c.ctypes.data_as(_I32_P), sx_c.size,
                int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
                int(q), 1 if open_right else 0,
                uni_c.ctypes.data_as(_F32_P) if uni_c is not None else None,
                float(lm_weight), int(box_mean_w), int(beam_k), int(max_threads),
                out.ctypes.data_as(_F32_P),
            ))
            if rc == 0:
                return out
        return np.array([
            _py_box_mean_dp_core(
                obs_c, xr_c, yr_c, sp_c, g2_c, adv_c, int(base_y), int(x_pad),
                int(sx_c[ji]), int(br_c[ji]), int(model), float(sigma_obs), float(sigma_pos),
                int(q), open_right, int(box_mean_w), int(beam_k), uni_c, float(lm_weight),
                decode=False,
            )
            for ji in range(sx_c.size)
        ], dtype=np.float32)

    if lib is not None and sx_c.size > 0:
        out = np.full(sx_c.size, INF_COST, dtype=np.float32)
        rc = int(lib.unmosaic_dp_batch_score(
            obs_c.ctypes.data_as(_F32_P), obs_c.shape[0], obs_c.shape[1], obs_c.shape[2],
            xr_c.ctypes.data_as(_I32_P), yr_c.ctypes.data_as(_I32_P),
            sp_c.ctypes.data_as(_F32_P),
            g2_c.ctypes.data_as(_F32_P) if g2_c is not None else None,
            adv_c.ctypes.data_as(_F32_P),
            sp_c.shape[0], sp_c.shape[1], sp_c.shape[2], int(base_y), int(x_pad),
            sx_c.ctypes.data_as(_I32_P), br_c.ctypes.data_as(_I32_P), sx_c.size,
            int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
            int(q), 1 if open_right else 0,
            uni_c.ctypes.data_as(_F32_P) if uni_c is not None else None,
            float(lm_weight), int(max_threads),
            out.ctypes.data_as(_F32_P),
        ))
        if rc == 0:
            return out
    return _py_dp_batch_score(
        obs_c, xr_c, yr_c, sp_c, g2_c, adv_c, int(base_y), int(x_pad),
        sx_c, br_c, int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
        int(q), open_right, uni_c, float(lm_weight),
    )


def dp_variable_width(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx0: int,
    br: int,
    *,
    grad2: np.ndarray | None = None,
    model: int = MODEL_EXACT,
    pert_r: int = 0,
    sigma_obs: float = 0.05,
    sigma_pos: float = 0.0,
    q: int = 4,
    open_right: bool = False,
    k_keep: int = 4,
    subseq_ids: list[int] | None = None,
    kmp_table: np.ndarray | None = None,
    prefix_ids: list[int] | None = None,
    suffix_ids: list[int] | None = None,
    accept_any_subseq: bool = False,
    col_cand_ids: np.ndarray | None = None,
    char_unigram: np.ndarray | None = None,
    lm_weight: float = 0.0,
    box_mean_w: int = 0,
    beam_k: int = 16,
    top_k: int = 32,
    max_len: int = 64,
    force_python: bool = False,
) -> list[tuple[float, float, list[int], int]]:
    """Run unified variable-width quantized-pen DFA DP; returns (tot_cost, raw_phys_cost, char_ids, ss_state)."""
    obs_c = np.ascontiguousarray(obs_stack, dtype=np.float32)
    xr_c = np.ascontiguousarray(xs_rel, dtype=np.int32)
    yr_c = np.ascontiguousarray(ys_rel, dtype=np.int32)
    sp_c = np.ascontiguousarray(sprites, dtype=np.float32)
    g2_c = np.ascontiguousarray(grad2, dtype=np.float32) if grad2 is not None else None
    adv_c = np.ascontiguousarray(advances, dtype=np.float32)
    sub_l = list(subseq_ids or [])
    pref_l = list(prefix_ids or [])
    suff_l = list(suffix_ids or [])
    sub_c = np.ascontiguousarray(sub_l, dtype=np.int32) if sub_l else None
    kmp_c = np.ascontiguousarray(kmp_table, dtype=np.int32) if (kmp_table is not None and kmp_table.size > 0) else None
    n_forb = int(kmp_c.shape[0]) if (kmp_c is not None and kmp_c.ndim == 2) else 0
    pref_c = np.ascontiguousarray(pref_l, dtype=np.int32) if pref_l else None
    suff_c = np.ascontiguousarray(suff_l, dtype=np.int32) if suff_l else None
    cand_c = np.ascontiguousarray(col_cand_ids, dtype=np.int32) if (col_cand_ids is not None and col_cand_ids.size > 0) else None
    m_cand = int(cand_c.shape[1]) if (cand_c is not None and cand_c.ndim == 2) else 0
    uni_c = np.ascontiguousarray(char_unigram, dtype=np.float32) if char_unigram is not None else None

    use_bm = int(box_mean_w) > 0 and int(model) != MODEL_GMM_EXACT
    lib = None if force_python else _load_lib()
    if use_bm:
        if lib is not None and hasattr(lib, "unmosaic_dp_box_mean_variable_width") and top_k > 0 and max_len > 0:
            out_seqs = np.full((top_k, max_len), -1, dtype=np.int32)
            out_lens = np.zeros(top_k, dtype=np.int32)
            out_phys = np.zeros(top_k, dtype=np.float32)
            out_tot = np.zeros(top_k, dtype=np.float32)
            out_ss = np.zeros(top_k, dtype=np.int32)
            out_cnt = ctypes.c_int32(0)
            rc = int(lib.unmosaic_dp_box_mean_variable_width(
                obs_c.ctypes.data_as(_F32_P), obs_c.shape[0], obs_c.shape[1], obs_c.shape[2],
                xr_c.ctypes.data_as(_I32_P), yr_c.ctypes.data_as(_I32_P),
                sp_c.ctypes.data_as(_F32_P),
                g2_c.ctypes.data_as(_F32_P) if g2_c is not None else None,
                adv_c.ctypes.data_as(_F32_P),
                sp_c.shape[0], sp_c.shape[1], sp_c.shape[2], int(base_y), int(x_pad),
                int(sx0), int(br),
                int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
                int(q), 1 if open_right else 0, int(k_keep),
                sub_c.ctypes.data_as(_I32_P) if sub_c is not None else None, len(sub_l),
                kmp_c.ctypes.data_as(_I32_P) if kmp_c is not None else None, n_forb,
                pref_c.ctypes.data_as(_I32_P) if pref_c is not None else None, len(pref_l),
                suff_c.ctypes.data_as(_I32_P) if suff_c is not None else None, len(suff_l),
                1 if accept_any_subseq else 0,
                cand_c.ctypes.data_as(_I32_P) if cand_c is not None else None, m_cand,
                uni_c.ctypes.data_as(_F32_P) if uni_c is not None else None, float(lm_weight),
                int(box_mean_w), int(beam_k),
                int(top_k), int(max_len),
                out_seqs.ctypes.data_as(_I32_P),
                out_lens.ctypes.data_as(_I32_P),
                out_phys.ctypes.data_as(_F32_P),
                out_tot.ctypes.data_as(_F32_P),
                out_ss.ctypes.data_as(_I32_P),
                ctypes.byref(out_cnt),
            ))
            if rc == 0:
                n = int(out_cnt.value)
                return [
                    (float(out_tot[i]), float(out_phys[i]), [int(v) for v in out_seqs[i, : int(out_lens[i])]], int(out_ss[i]))
                    for i in range(n)
                ]
        res_py = _py_box_mean_dp_core(
            obs_c, xr_c, yr_c, sp_c, g2_c, adv_c, int(base_y), int(x_pad),
            int(sx0), int(br), int(model), float(sigma_obs), float(sigma_pos),
            int(q), open_right, int(box_mean_w), int(beam_k), uni_c, float(lm_weight),
            decode=True, k_keep=int(k_keep), subseq_ids=sub_l, kmp_table=kmp_c,
            prefix_ids=pref_l, suffix_ids=suff_l, accept_any_subseq=accept_any_subseq,
            col_cand_ids=cand_c, top_k=int(top_k), max_len=int(max_len),
        )
        assert isinstance(res_py, list)
        return res_py

    if lib is not None and top_k > 0 and max_len > 0:
        out_seqs = np.full((top_k, max_len), -1, dtype=np.int32)
        out_lens = np.zeros(top_k, dtype=np.int32)
        out_phys = np.zeros(top_k, dtype=np.float32)
        out_tot = np.zeros(top_k, dtype=np.float32)
        out_ss = np.zeros(top_k, dtype=np.int32)
        out_cnt = ctypes.c_int32(0)
        rc = int(lib.unmosaic_dp_variable_width(
            obs_c.ctypes.data_as(_F32_P), obs_c.shape[0], obs_c.shape[1], obs_c.shape[2],
            xr_c.ctypes.data_as(_I32_P), yr_c.ctypes.data_as(_I32_P),
            sp_c.ctypes.data_as(_F32_P),
            g2_c.ctypes.data_as(_F32_P) if g2_c is not None else None,
            adv_c.ctypes.data_as(_F32_P),
            sp_c.shape[0], sp_c.shape[1], sp_c.shape[2], int(base_y), int(x_pad),
            int(sx0), int(br),
            int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
            int(q), 1 if open_right else 0, int(k_keep),
            sub_c.ctypes.data_as(_I32_P) if sub_c is not None else None, len(sub_l),
            kmp_c.ctypes.data_as(_I32_P) if kmp_c is not None else None, n_forb,
            pref_c.ctypes.data_as(_I32_P) if pref_c is not None else None, len(pref_l),
            suff_c.ctypes.data_as(_I32_P) if suff_c is not None else None, len(suff_l),
            1 if accept_any_subseq else 0,
            cand_c.ctypes.data_as(_I32_P) if cand_c is not None else None, m_cand,
            uni_c.ctypes.data_as(_F32_P) if uni_c is not None else None, float(lm_weight),
            int(top_k), int(max_len),
            out_seqs.ctypes.data_as(_I32_P),
            out_lens.ctypes.data_as(_I32_P),
            out_phys.ctypes.data_as(_F32_P),
            out_tot.ctypes.data_as(_F32_P),
            out_ss.ctypes.data_as(_I32_P),
            ctypes.byref(out_cnt),
        ))
        if rc == 0:
            n = int(out_cnt.value)
            return [
                (float(out_tot[i]), float(out_phys[i]), [int(v) for v in out_seqs[i, : int(out_lens[i])]], int(out_ss[i]))
                for i in range(n)
            ]
    return _py_dp_variable_width(
        obs_c, xr_c, yr_c, sp_c, g2_c, adv_c, int(base_y), int(x_pad),
        int(sx0), int(br), int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
        int(q), open_right, int(k_keep), sub_l, kmp_c, pref_l, suff_l, accept_any_subseq,
        cand_c, uni_c, float(lm_weight), int(top_k), int(max_len),
    )


def cjk_slot_batch(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    base_y: int,
    x_pad: int,
    adv: float,
    sx0_arr: np.ndarray,
    br_arr: np.ndarray,
    n_chars_arr: np.ndarray,
    *,
    grad2: np.ndarray | None = None,
    model: int = MODEL_EXACT,
    pert_r: int = 0,
    sigma_obs: float = 0.055,
    sigma_pos: float = 0.0,
    pen_n: float = 0.0,
    return_matrix: bool = False,
    box_mean_w: int = 0,
    k_slot: int = 48,
    max_threads: int = 12,
    force_python: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Parallel CJK slot scoring batch; when n_jobs==1 and return_matrix=True returns (totals, slot_matrix, unc_cost)."""
    obs_c = np.ascontiguousarray(obs_stack, dtype=np.float32)
    xr_c = np.ascontiguousarray(xs_rel, dtype=np.int32)
    yr_c = np.ascontiguousarray(ys_rel, dtype=np.int32)
    sp_c = np.ascontiguousarray(sprites, dtype=np.float32)
    g2_c = np.ascontiguousarray(grad2, dtype=np.float32) if grad2 is not None else None
    sx_c = np.ascontiguousarray(sx0_arr, dtype=np.int32)
    br_c = np.ascontiguousarray(br_arr, dtype=np.int32)
    nc_c = np.ascontiguousarray(n_chars_arr, dtype=np.int32)

    use_bm = int(box_mean_w) > 0 and int(model) != MODEL_GMM_EXACT and not return_matrix
    lib = None if force_python else _load_lib()
    if use_bm:
        if lib is not None and hasattr(lib, "unmosaic_cjk_box_mean_batch") and sx_c.size > 0:
            out_t = np.full(sx_c.size, INF_COST, dtype=np.float32)
            out_unc = ctypes.c_float(0.0)
            rc = int(lib.unmosaic_cjk_box_mean_batch(
                obs_c.ctypes.data_as(_F32_P), obs_c.shape[0], obs_c.shape[1], obs_c.shape[2],
                xr_c.ctypes.data_as(_I32_P), yr_c.ctypes.data_as(_I32_P),
                sp_c.ctypes.data_as(_F32_P),
                g2_c.ctypes.data_as(_F32_P) if g2_c is not None else None,
                sp_c.shape[0], sp_c.shape[1], sp_c.shape[2], int(base_y), int(x_pad),
                float(adv),
                sx_c.ctypes.data_as(_I32_P), br_c.ctypes.data_as(_I32_P), nc_c.ctypes.data_as(_I32_P), sx_c.size,
                int(model), int(pert_r), float(sigma_obs), float(sigma_pos), float(pen_n),
                int(box_mean_w), int(k_slot), int(max_threads),
                out_t.ctypes.data_as(_F32_P),
                ctypes.byref(out_unc),
            ))
            if rc == 0:
                return out_t, None, float(out_unc.value)
        out_t, out_unc = _py_cjk_box_mean_batch(
            obs_c, xr_c, yr_c, sp_c, g2_c, int(base_y), int(x_pad), float(adv),
            sx_c, br_c, nc_c, int(model), float(sigma_obs), float(sigma_pos),
            float(pen_n), int(box_mean_w), int(k_slot),
        )
        return out_t, None, out_unc

    if lib is not None and sx_c.size > 0:
        out_t = np.full(sx_c.size, INF_COST, dtype=np.float32)
        out_mat: np.ndarray | None = None
        out_unc = ctypes.c_float(0.0)
        if return_matrix and sx_c.size == 1:
            out_mat = np.zeros((max(0, int(nc_c[0])), sp_c.shape[0]), dtype=np.float32)
        rc = int(lib.unmosaic_cjk_slot_batch(
            obs_c.ctypes.data_as(_F32_P), obs_c.shape[0], obs_c.shape[1], obs_c.shape[2],
            xr_c.ctypes.data_as(_I32_P), yr_c.ctypes.data_as(_I32_P),
            sp_c.ctypes.data_as(_F32_P),
            g2_c.ctypes.data_as(_F32_P) if g2_c is not None else None,
            sp_c.shape[0], sp_c.shape[1], sp_c.shape[2], int(base_y), int(x_pad),
            float(adv),
            sx_c.ctypes.data_as(_I32_P), br_c.ctypes.data_as(_I32_P), nc_c.ctypes.data_as(_I32_P), sx_c.size,
            int(model), int(pert_r), float(sigma_obs), float(sigma_pos), float(pen_n),
            int(max_threads),
            out_t.ctypes.data_as(_F32_P),
            out_mat.ctypes.data_as(_F32_P) if out_mat is not None else None,
            ctypes.byref(out_unc),
        ))
        if rc == 0:
            return out_t, out_mat, float(out_unc.value)
    return _py_cjk_slot_batch(
        obs_c, xr_c, yr_c, sp_c, g2_c, int(base_y), int(x_pad), float(adv),
        sx_c, br_c, nc_c, int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
        float(pen_n), return_matrix,
    )


def _py_dp_trie_box_mean(
    obs: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx0: int,
    br: int,
    model: int,
    sigma_obs: float,
    sigma_pos: float,
    q: int,
    open_right: bool,
    prefix_ids: list[int],
    suffix_ids: list[int],
    trie: dict[str, Any],
    lm_scale: float,
    box_mean_w: int,
    beam_k: int,
    max_len: int,
    record_paths: bool,
) -> tuple[float, list[tuple[float, float, list[int]]]]:
    m_frames, n_rows, n_cols = obs.shape
    n_c, h_g, w_g = sprites.shape
    bw = max(1, int(box_mean_w))
    half_l = bw // 2
    half_r = bw - 1 - half_l
    g_min_l, _ = _py_find_sprite_x_bounds(sprites, x_pad, bw)
    var0 = max(1e-6, float(sigma_obs) * float(sigma_obs))
    sp2 = float(sigma_pos) * float(sigma_pos)
    sig2 = 2.0 * var0
    use_g2 = model == MODEL_CONTINUOUS_PSF
    e_off = trie["edge_off"]
    e_ch = trie["edge_ch"]
    e_to = trie["edge_to"]
    w_cost = trie["word_cost"]
    m_cost = trie["min_cost"]
    sp_id = int(trie["space_id"])

    xs_int = sx0 + xs_rel.astype(np.int32)
    ys_int = base_y - br + ys_rel.astype(np.int32)
    cum_bg = np.zeros(n_cols + 1, dtype=np.float32)
    for k in range(n_cols):
        cum_bg[k + 1] = cum_bg[k] + _py_bg_col_cost(obs, k, model, var0, sig2)
    k0_init = int(np.searchsorted(xs_int, g_min_l))
    init_cost = float(cum_bg[k0_init])
    last_x = int(xs_int[-1])
    max_x = max(1, last_x + 1) if open_right else max(1, last_x + half_l + 1)
    act_cols = np.where(np.max(obs, axis=(0, 1)) > 0.04)[0]
    last_act_k = int(act_cols[-1]) if act_cols.size else max(0, n_cols - 2)
    min_end = float(last_x) + 0.5 if open_right else (max(1.0, float(int(xs_int[last_act_k]) - half_l - 1)) if n_cols >= 2 else 1.0)
    q = max(1, int(q))
    max_adv = float(np.max(np.maximum(advances, 1.0)))
    max_b = int(math.ceil(max_x * q)) + max(12, int(math.ceil(max_adv * q))) + 8
    raw_cap = max(32, int(beam_k) * 2)
    prune_margin = 0.5 if record_paths else 0.0
    can_prune = model == MODEL_EXACT and not suffix_ids

    sp_y = np.zeros((n_c, w_g, n_rows), dtype=np.float32)
    g2_y = np.zeros((n_c, w_g, n_rows), dtype=np.float32) if use_g2 else None
    for r in range(n_rows):
        yi = int(ys_int[r])
        if 0 <= yi < h_g:
            sp_y[:, :, r] = sprites[:, yi, :]
            if use_g2 and grad2 is not None:
                g2_y[:, :, r] = grad2[:, yi, :]

    z_a = np.zeros((5, n_rows), dtype=np.float32)
    z_g = np.zeros((5, n_rows), dtype=np.float32) if use_g2 else None
    buckets: list[list[tuple[Any, ...]]] = [[] for _ in range(max_b + 1)]
    buckets[0].append((init_cost, init_cost, init_cost, 0.0, k0_init, z_a, z_g, 0, 0, ()))
    pref_t = tuple(prefix_ids)
    suff_t = tuple(suffix_ids)
    best_term = INF_COST
    term_paths: list[tuple[float, float, list[int]]] = []

    for b in range(max_b):
        ents = buckets[b]
        if not ents:
            continue
        ents.sort(key=lambda e: (e[0], e[7], e[3]))
        kept: list[tuple[Any, ...]] = []
        node_cnt: dict[int, int] = {}
        for ent in ents:
            if can_prune and ent[0] >= best_term + prune_margin:
                break
            u = ent[7]
            cap_u = 4 if u == 0 else 2
            c_u = node_cnt.get(u, 0)
            if c_u < cap_u:
                node_cnt[u] = c_u + 1
                kept.append(ent)
                if len(kept) >= beam_k:
                    break
        for ent in kept:
            skey, c_tot, c_phys, pen, ko, ca, cg, u, lead_sp, seq = ent
            if can_prune and skey >= best_term + prune_margin:
                continue
            p_int = _round_even(pen)
            is_word_end = u > 0 and float(w_cost[u]) >= 0.0
            if is_word_end and lead_sp != 5 and pen >= min_end and len(seq) >= len(pref_t) and (not suff_t or seq[-len(suff_t) :] == suff_t):
                if open_right:
                    tail = 0.0
                    if model == MODEL_EXACT:
                        for s in range(5):
                            kk = ko + s
                            if kk >= n_cols:
                                break
                            tail += _py_open_col_lb(obs, kk, ca[s], model, var0, sp2, None)
                else:
                    tail = 0.0
                    for s in range(5):
                        kk = ko + s
                        if kk >= n_cols:
                            break
                        tail += _py_score_col_pred(obs, kk, ca[s], cg[s] if use_g2 and cg is not None else None, model, var0, sp2, sig2)
                    if ko + 5 < n_cols:
                        tail += float(cum_bg[n_cols] - cum_bg[ko + 5])
                end_lm = float(lm_scale) * max(0.0, float(w_cost[u]) - float(m_cost[u]))
                t_tot = c_tot + tail + end_lm
                t_phys = c_phys + tail
                if t_tot < best_term:
                    best_term = t_tot
                if record_paths:
                    term_paths.append((t_tot, t_phys, list(seq)))
            if p_int >= max_x or len(seq) >= max_len:
                continue
            trans: list[tuple[int, int, float, int]] = []
            for ei in range(int(e_off[u]), int(e_off[u + 1])):
                ci = int(e_ch[ei])
                if 0 <= ci < n_c:
                    vu = int(e_to[ei])
                    d = float(m_cost[vu]) if u == 0 else max(0.0, float(m_cost[vu]) - float(m_cost[u]))
                    nl = (5 if lead_sp == 4 else 3) if u == 0 else 2
                    trans.append((ci, vu, float(lm_scale) * d, nl))
            if is_word_end and lead_sp != 5 and 0 <= sp_id < n_c:
                d = max(0.0, float(w_cost[u]) - float(m_cost[u]))
                nl = 4 if lead_sp == 3 else 2
                trans.append((sp_id, 0, float(lm_scale) * d, nl))
            if u == 0 and lead_sp == 0 and len(seq) == 0 and 0 <= sp_id < n_c:
                trans.append((sp_id, 0, float(lm_scale) * 1.0, 1))
            for ci, v, dlm, n_lead in trans:
                if len(seq) < len(pref_t) and ci != pref_t[len(seq)]:
                    continue
                np_x = pen + max(1.0, float(advances[ci]))
                nb = _round_even(np_x * q)
                if nb < 0 or nb > max_b:
                    continue
                np_int = _round_even(np_x)
                new_ko = ko
                while new_ko < n_cols and int(xs_int[new_ko]) < np_int + g_min_l:
                    new_ko += 1
                close_cost = 0.0
                for kk in range(ko, new_ko):
                    s = kk - ko
                    pred = ca[s].copy() if s < 5 else np.zeros(n_rows, dtype=np.float32)
                    pg = (cg[s].copy() if s < 5 else np.zeros(n_rows, dtype=np.float32)) if (use_g2 and cg is not None) else None
                    xi = int(xs_int[kk]) - p_int + x_pad
                    if 0 <= xi < w_g:
                        pred += sp_y[ci, xi]
                        if pg is not None and g2_y is not None:
                            pg += g2_y[ci, xi]
                    close_cost += _py_score_col_pred(obs, kk, pred, pg, model, var0, sp2, sig2)
                n_phys = c_phys + close_cost
                n_tot = c_tot + close_cost + dlm
                nc_a = np.zeros((5, n_rows), dtype=np.float32)
                nc_g = np.zeros((5, n_rows), dtype=np.float32) if use_g2 else None
                lb = 0.0
                for s in range(5):
                    kk = new_ko + s
                    if kk >= n_cols:
                        break
                    os_ = kk - ko
                    pred = ca[os_].copy() if 0 <= os_ < 5 else np.zeros(n_rows, dtype=np.float32)
                    pg = (cg[os_].copy() if 0 <= os_ < 5 else np.zeros(n_rows, dtype=np.float32)) if (use_g2 and cg is not None) else None
                    xi = int(xs_int[kk]) - p_int + x_pad
                    if 0 <= xi < w_g:
                        pred += sp_y[ci, xi]
                        if pg is not None and g2_y is not None:
                            pg += g2_y[ci, xi]
                    nc_a[s] = pred
                    if nc_g is not None and pg is not None:
                        nc_g[s] = pg
                    w_rem = (int(xs_int[kk]) + half_r + 1 - np_int, bw) if ((not open_right) and s == 0) else None
                    lb += _py_open_col_lb(obs, kk, pred, model, var0, sp2, w_rem)
                nskey = n_tot + lb
                if can_prune and nskey >= best_term + prune_margin:
                    continue
                bv = buckets[nb]
                new_ent = (nskey, n_tot, n_phys, np_x, new_ko, nc_a, nc_g, v, n_lead, seq + (ci,))
                if len(bv) >= raw_cap:
                    wi = max(range(len(bv)), key=lambda i: bv[i][0])
                    if nskey < bv[wi][0]:
                        bv[wi] = new_ent
                else:
                    bv.append(new_ent)

    if not record_paths:
        return best_term, []
    term_paths.sort(key=lambda t: t[0])
    return best_term, term_paths


def _py_dp_trie_point(
    obs: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx0: int,
    br: int,
    model: int,
    pert_r: int,
    sigma_obs: float,
    sigma_pos: float,
    q: int,
    open_right: bool,
    prefix_ids: list[int],
    suffix_ids: list[int],
    trie: dict[str, Any],
    lm_scale: float,
    beam_k: int,
    max_len: int,
    record_paths: bool,
) -> tuple[float, list[tuple[float, float, list[int]]]]:
    var0 = max(1e-6, float(sigma_obs) * float(sigma_obs))
    sp2 = float(sigma_pos) * float(sigma_pos)
    sig2 = 2.0 * var0
    gc = _py_build_grid_ctx(obs, xs_rel, ys_rel, advances, base_y, sx0, br, model, var0, sig2, open_right, pert_r=pert_r)
    if gc is None:
        return INF_COST, []
    xs_int = gc["xs_int"]
    ys_int = gc["ys_int"]
    cum_bg = gc["cum_bg"]
    init_cost = gc["init_cost"]
    max_x = gc["max_x"]
    min_end = gc["min_end"]
    if (not open_right) and obs.shape[2] >= 2:
        act_cols = np.where(np.max(obs, axis=(0, 1)) > 0.04)[0]
        last_act_k = int(act_cols[-1]) if act_cols.size else max(0, obs.shape[2] - 2)
        end_pad = max(2, int(pert_r)) if model == MODEL_GMM_EXACT else 2
        mean_adv = float(np.mean(gc["adv_f"]))
        min_end = max(0.5 * mean_adv, float(int(xs_int[last_act_k]) - end_pad))
    adv_i = gc["adv_i"]
    k_of_x = gc["k_of_x"]
    _, n_rows, n_cols = obs.shape
    n_c = sprites.shape[0]
    q = max(1, int(q))
    max_b = int(math.ceil(max_x * q)) + max(20, int(gc["max_adv"]) * q)
    cost_mat = _py_cost_mat(obs, sprites, grad2, gc, x_pad, model, pert_r, var0, sp2, sig2)
    raw_cap = max(32, int(beam_k) * 2)
    prune_margin = 0.5 if record_paths else 0.0
    can_prune = model == MODEL_EXACT and not suffix_ids

    e_off = trie["edge_off"]
    e_ch = trie["edge_ch"]
    e_to = trie["edge_to"]
    w_cost = trie["word_cost"]
    m_cost = trie["min_cost"]
    sp_id = int(trie["space_id"])

    buckets: list[list[tuple[float, float, float, int, int, int, tuple[int, ...]]]] = [[] for _ in range(max_b + 1)]
    buckets[0].append((init_cost, init_cost, 0.0, 0, 0, 0, ()))
    pref_t = tuple(prefix_ids)
    suff_t = tuple(suffix_ids)
    best_term = INF_COST
    term_paths: list[tuple[float, float, list[int]]] = []

    for b in range(max_b):
        ents = buckets[b]
        if not ents:
            continue
        ents.sort(key=lambda e: (e[0], e[4], e[2]))
        kept: list[tuple[float, float, float, int, int, int, tuple[int, ...]]] = []
        node_cnt: dict[int, int] = {}
        for ent in ents:
            if can_prune and ent[0] >= best_term + prune_margin:
                break
            u = ent[4]
            cap_u = 4 if u == 0 else 2
            c_u = node_cnt.get(u, 0)
            if c_u < cap_u:
                node_cnt[u] = c_u + 1
                kept.append(ent)
                if len(kept) >= beam_k:
                    break
        for tot, phys, pen, prev_p, u, lead_sp, seq in kept:
            if can_prune and tot >= best_term + prune_margin:
                continue
            p_int = _round_even(pen)
            p_u = max(0, p_int)
            ke = int(k_of_x[min(p_u, len(k_of_x) - 1)])
            is_word_end = u > 0 and float(w_cost[u]) >= 0.0
            if is_word_end and lead_sp != 5 and pen >= min_end and len(seq) >= len(pref_t) and (not suff_t or seq[-len(suff_t) :] == suff_t):
                if model == MODEL_GMM_EXACT and pert_r > 0 and seq:
                    last_ci = seq[-1]
                    ke_bg = min(n_cols, max(ke, int(np.searchsorted(xs_int, p_int + pert_r + 1))))
                    tail = float(cum_bg[n_cols] - cum_bg[ke_bg])
                    for ka in range(ke, ke_bg):
                        xi = int(xs_int[ka]) - prev_p + x_pad
                        for ri in range(n_rows):
                            tail += _py_cell_cost(obs, sprites, grad2, last_ci, int(ys_int[ri]), xi, ri, ka, model, pert_r, var0, sp2, sig2)
                else:
                    tail = float(cum_bg[n_cols] - cum_bg[ke])
                end_lm = float(lm_scale) * max(0.0, float(w_cost[u]) - float(m_cost[u]))
                t_tot = tot + tail + end_lm
                t_phys = phys + tail
                if t_tot < best_term:
                    best_term = t_tot
                if record_paths:
                    term_paths.append((t_tot, t_phys, list(seq)))
            if p_int >= max_x or p_u > max_x or len(seq) >= max_len:
                continue
            trans: list[tuple[int, int, float, int]] = []
            for ei in range(int(e_off[u]), int(e_off[u + 1])):
                ci = int(e_ch[ei])
                if 0 <= ci < n_c:
                    vu = int(e_to[ei])
                    d = float(m_cost[vu]) if u == 0 else max(0.0, float(m_cost[vu]) - float(m_cost[u]))
                    nl = (5 if lead_sp == 4 else 3) if u == 0 else 2
                    trans.append((ci, vu, float(lm_scale) * d, nl))
            if is_word_end and lead_sp != 5 and 0 <= sp_id < n_c:
                d = max(0.0, float(w_cost[u]) - float(m_cost[u]))
                nl = 4 if lead_sp == 3 else 2
                trans.append((sp_id, 0, float(lm_scale) * d, nl))
            if u == 0 and lead_sp == 0 and len(seq) == 0 and 0 <= sp_id < n_c:
                trans.append((sp_id, 0, float(lm_scale) * 1.0, 1))
            for ci, v, dlm, n_lead in trans:
                if len(seq) < len(pref_t) and ci != pref_t[len(seq)]:
                    continue
                np_x = pen + max(1.0, float(advances[ci]))
                nb = _round_even(np_x * q)
                if nb < 0 or nb > max_b:
                    continue
                np_int = _round_even(np_x)
                d_idx = min(2, max(0, np_int - p_int - int(adv_i[ci]) + 1))
                step_phys = float(cost_mat[d_idx, p_u, ci])
                nphys = phys + step_phys
                ntot = tot + step_phys + dlm
                if can_prune and ntot >= best_term + prune_margin:
                    continue
                bv = buckets[nb]
                new_ent = (ntot, nphys, np_x, p_int, v, n_lead, seq + (ci,))
                if len(bv) >= raw_cap:
                    wi = max(range(len(bv)), key=lambda i: bv[i][0])
                    if ntot < bv[wi][0]:
                        bv[wi] = new_ent
                else:
                    bv.append(new_ent)

    if not record_paths:
        return best_term, []
    term_paths.sort(key=lambda t: t[0])
    return best_term, term_paths


def dp_trie_batch_score(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx_arr: np.ndarray,
    br_arr: np.ndarray,
    trie: dict[str, Any],
    *,
    grad2: np.ndarray | None = None,
    model: int = MODEL_EXACT,
    pert_r: int = 0,
    sigma_obs: float = 0.055,
    sigma_pos: float = 0.0,
    q: int = 2,
    open_right: bool = False,
    lm_scale: float = 0.0,
    box_mean_w: int = 0,
    beam_k: int = 56,
    max_threads: int = 12,
    force_python: bool = False,
) -> np.ndarray:
    """Batch-score (sx0, br) alignments under a weight-pushed word Trie."""
    obs_c = np.ascontiguousarray(obs_stack, dtype=np.float32)
    xr_c = np.ascontiguousarray(xs_rel, dtype=np.int32)
    yr_c = np.ascontiguousarray(ys_rel, dtype=np.int32)
    sp_c = np.ascontiguousarray(sprites, dtype=np.float32)
    g2_c = np.ascontiguousarray(grad2, dtype=np.float32) if grad2 is not None else None
    adv_c = np.ascontiguousarray(advances, dtype=np.float32)
    sx_c = np.ascontiguousarray(sx_arr, dtype=np.int32)
    br_c = np.ascontiguousarray(br_arr, dtype=np.int32)
    out = np.full(sx_c.size, INF_COST, dtype=np.float32)
    if sx_c.size == 0:
        return out

    e_off = np.ascontiguousarray(trie["edge_off"], dtype=np.int32)
    e_ch = np.ascontiguousarray(trie["edge_ch"], dtype=np.int32)
    e_to = np.ascontiguousarray(trie["edge_to"], dtype=np.int32)
    w_cost = np.ascontiguousarray(trie["word_cost"], dtype=np.float32)
    m_cost = np.ascontiguousarray(trie["min_cost"], dtype=np.float32)
    sp_id = int(trie["space_id"])

    lib = None if force_python else _load_lib()
    if lib is not None and hasattr(lib, "unmosaic_dp_trie_batch_score"):
        rc = int(lib.unmosaic_dp_trie_batch_score(
            obs_c.ctypes.data_as(_F32_P), obs_c.shape[0], obs_c.shape[1], obs_c.shape[2],
            xr_c.ctypes.data_as(_I32_P), yr_c.ctypes.data_as(_I32_P),
            sp_c.ctypes.data_as(_F32_P),
            g2_c.ctypes.data_as(_F32_P) if g2_c is not None else None,
            adv_c.ctypes.data_as(_F32_P),
            sp_c.shape[0], sp_c.shape[1], sp_c.shape[2], int(base_y), int(x_pad),
            sx_c.ctypes.data_as(_I32_P), br_c.ctypes.data_as(_I32_P), sx_c.size,
            int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
            int(q), 1 if open_right else 0,
            e_off.ctypes.data_as(_I32_P),
            e_ch.ctypes.data_as(_I32_P) if e_ch.size else None,
            e_to.ctypes.data_as(_I32_P) if e_to.size else None,
            w_cost.ctypes.data_as(_F32_P),
            m_cost.ctypes.data_as(_F32_P),
            w_cost.size, e_ch.size, sp_id,
            float(lm_scale), int(box_mean_w), int(beam_k), int(max_threads),
            out.ctypes.data_as(_F32_P),
        ))
        if rc == 0:
            return out

    max_l = max(32, obs_c.shape[2] * 3)
    for i in range(sx_c.size):
        if int(box_mean_w) > 0:
            val, _ = _py_dp_trie_box_mean(
                obs_c, xr_c, yr_c, sp_c, g2_c, adv_c, int(base_y), int(x_pad),
                int(sx_c[i]), int(br_c[i]), int(model), float(sigma_obs), float(sigma_pos),
                int(q), open_right, [], [], trie, float(lm_scale), int(box_mean_w),
                max(8, int(beam_k)), max_l, False,
            )
        else:
            val, _ = _py_dp_trie_point(
                obs_c, xr_c, yr_c, sp_c, g2_c, adv_c, int(base_y), int(x_pad),
                int(sx_c[i]), int(br_c[i]), int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
                int(q), open_right, [], [], trie, float(lm_scale),
                max(8, int(beam_k)), max_l, False,
            )
        out[i] = np.float32(val)
    return out


def dp_trie_variable_width(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    sx0: int,
    br: int,
    trie: dict[str, Any],
    *,
    grad2: np.ndarray | None = None,
    model: int = MODEL_EXACT,
    pert_r: int = 0,
    sigma_obs: float = 0.055,
    sigma_pos: float = 0.0,
    q: int = 2,
    open_right: bool = False,
    prefix_ids: list[int] | None = None,
    suffix_ids: list[int] | None = None,
    lm_scale: float = 0.0,
    box_mean_w: int = 0,
    beam_k: int = 160,
    top_k: int = 32,
    max_len: int = 64,
    force_python: bool = False,
) -> list[tuple[float, float, list[int], int]]:
    """Decode top-k sequences under a weight-pushed word Trie; matches dp_variable_width return tuples."""
    obs_c = np.ascontiguousarray(obs_stack, dtype=np.float32)
    xr_c = np.ascontiguousarray(xs_rel, dtype=np.int32)
    yr_c = np.ascontiguousarray(ys_rel, dtype=np.int32)
    sp_c = np.ascontiguousarray(sprites, dtype=np.float32)
    g2_c = np.ascontiguousarray(grad2, dtype=np.float32) if grad2 is not None else None
    adv_c = np.ascontiguousarray(advances, dtype=np.float32)
    pref_l = list(prefix_ids or [])
    suff_l = list(suffix_ids or [])
    pref_c = np.ascontiguousarray(pref_l, dtype=np.int32) if pref_l else None
    suff_c = np.ascontiguousarray(suff_l, dtype=np.int32) if suff_l else None

    e_off = np.ascontiguousarray(trie["edge_off"], dtype=np.int32)
    e_ch = np.ascontiguousarray(trie["edge_ch"], dtype=np.int32)
    e_to = np.ascontiguousarray(trie["edge_to"], dtype=np.int32)
    w_cost = np.ascontiguousarray(trie["word_cost"], dtype=np.float32)
    m_cost = np.ascontiguousarray(trie["min_cost"], dtype=np.float32)
    sp_id = int(trie["space_id"])

    lib = None if force_python else _load_lib()
    if lib is not None and hasattr(lib, "unmosaic_dp_trie_variable_width"):
        tk = max(1, int(top_k))
        ml = max(1, int(max_len))
        out_seqs = np.full((tk, ml), -1, dtype=np.int32)
        out_lens = np.zeros(tk, dtype=np.int32)
        out_phys = np.zeros(tk, dtype=np.float32)
        out_tot = np.zeros(tk, dtype=np.float32)
        out_cnt = ctypes.c_int32(0)
        rc = int(lib.unmosaic_dp_trie_variable_width(
            obs_c.ctypes.data_as(_F32_P), obs_c.shape[0], obs_c.shape[1], obs_c.shape[2],
            xr_c.ctypes.data_as(_I32_P), yr_c.ctypes.data_as(_I32_P),
            sp_c.ctypes.data_as(_F32_P),
            g2_c.ctypes.data_as(_F32_P) if g2_c is not None else None,
            adv_c.ctypes.data_as(_F32_P),
            sp_c.shape[0], sp_c.shape[1], sp_c.shape[2], int(base_y), int(x_pad),
            int(sx0), int(br),
            int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
            int(q), 1 if open_right else 0,
            pref_c.ctypes.data_as(_I32_P) if pref_c is not None else None, len(pref_l),
            suff_c.ctypes.data_as(_I32_P) if suff_c is not None else None, len(suff_l),
            e_off.ctypes.data_as(_I32_P),
            e_ch.ctypes.data_as(_I32_P) if e_ch.size else None,
            e_to.ctypes.data_as(_I32_P) if e_to.size else None,
            w_cost.ctypes.data_as(_F32_P),
            m_cost.ctypes.data_as(_F32_P),
            w_cost.size, e_ch.size, sp_id,
            float(lm_scale), int(box_mean_w), int(beam_k), tk, ml,
            out_seqs.ctypes.data_as(_I32_P),
            out_lens.ctypes.data_as(_I32_P),
            out_phys.ctypes.data_as(_F32_P),
            out_tot.ctypes.data_as(_F32_P),
            ctypes.byref(out_cnt),
        ))
        if rc == 0:
            n = int(out_cnt.value)
            return [
                (float(out_tot[i]), float(out_phys[i]), [int(v) for v in out_seqs[i, : int(out_lens[i])]], 0)
                for i in range(n)
            ]

    if int(box_mean_w) > 0:
        _, paths = _py_dp_trie_box_mean(
            obs_c, xr_c, yr_c, sp_c, g2_c, adv_c, int(base_y), int(x_pad),
            int(sx0), int(br), int(model), float(sigma_obs), float(sigma_pos),
            int(q), open_right, pref_l, suff_l, trie, float(lm_scale), int(box_mean_w),
            max(8, int(beam_k)), int(max_len), True,
        )
    else:
        _, paths = _py_dp_trie_point(
            obs_c, xr_c, yr_c, sp_c, g2_c, adv_c, int(base_y), int(x_pad),
            int(sx0), int(br), int(model), int(pert_r), float(sigma_obs), float(sigma_pos),
            int(q), open_right, pref_l, suff_l, trie, float(lm_scale),
            max(8, int(beam_k)), int(max_len), True,
        )
    seen: set[tuple[int, ...]] = set()
    out_list: list[tuple[float, float, list[int], int]] = []
    for tot, phys, seq in paths:
        if len(out_list) >= int(top_k):
            break
        key = tuple(seq)
        if not seq or len(seq) > int(max_len) or key in seen:
            continue
        seen.add(key)
        out_list.append((float(tot), float(phys), seq, 0))
    return out_list
