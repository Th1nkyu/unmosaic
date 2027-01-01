"""ctypes bridge for the required zero-dependency Rust native core (`bin/unmosaic_core.dll`)."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from unmosaic.paths import BIN_DIR

ABI_VERSION, MODEL_EXACT, MODEL_CONTINUOUS_PSF, MODEL_GMM_EXACT, INF_COST = 1, 0, 1, 2, 1.0e30
NATIVE_DLL_PATH = BIN_DIR / "unmosaic_core.dll"
_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False
_FP, _IP, _I, _F = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_float


def _bind(lib: ctypes.CDLL) -> None:
    lib.unmosaic_core_version.argtypes, lib.unmosaic_core_version.restype = [], ctypes.c_uint32
    specs = {
        "unmosaic_prep_sprites": [_FP, _I, _I, _I, _I, _I, _I, _FP, _FP],
        "unmosaic_dp_batch_score": [_FP, _I, _I, _I, _IP, _IP, _FP, _FP, _FP, _I, _I, _I, _I, _I, _IP, _IP, _I, _I, _I, _F, _F, _I, _I, _FP, _F, _I, _FP],
        "unmosaic_dp_variable_width": [_FP, _I, _I, _I, _IP, _IP, _FP, _FP, _FP, _I, _I, _I, _I, _I, _I, _I, _I, _I, _F, _F, _I, _I, _I, _IP, _I, _IP, _I, _IP, _I, _IP, _I, _I, _IP, _I, _FP, _F, _I, _I, _IP, _IP, _FP, _FP, _IP, _IP],
        "unmosaic_cjk_slot_batch": [_FP, _I, _I, _I, _IP, _IP, _FP, _FP, _I, _I, _I, _I, _I, _F, _IP, _IP, _IP, _I, _I, _I, _F, _F, _F, _I, _FP, _FP, _FP],
        "unmosaic_dp_box_mean_batch_score": [_FP, _I, _I, _I, _IP, _IP, _FP, _FP, _FP, _I, _I, _I, _I, _I, _IP, _IP, _I, _I, _I, _F, _F, _I, _I, _FP, _F, _I, _I, _I, _FP],
        "unmosaic_dp_box_mean_variable_width": [_FP, _I, _I, _I, _IP, _IP, _FP, _FP, _FP, _I, _I, _I, _I, _I, _I, _I, _I, _I, _F, _F, _I, _I, _I, _IP, _I, _IP, _I, _IP, _I, _IP, _I, _I, _IP, _I, _FP, _F, _I, _I, _I, _I, _IP, _IP, _FP, _FP, _IP, _IP],
        "unmosaic_cjk_box_mean_batch": [_FP, _I, _I, _I, _IP, _IP, _FP, _FP, _I, _I, _I, _I, _I, _F, _IP, _IP, _IP, _I, _I, _I, _F, _F, _F, _I, _I, _I, _FP, _FP],
        "unmosaic_dp_trie_batch_score": [_FP, _I, _I, _I, _IP, _IP, _FP, _FP, _FP, _I, _I, _I, _I, _I, _IP, _IP, _I, _I, _I, _F, _F, _I, _I, _IP, _IP, _IP, _FP, _FP, _I, _I, _I, _F, _I, _I, _I, _FP],
        "unmosaic_dp_trie_variable_width": [_FP, _I, _I, _I, _IP, _IP, _FP, _FP, _FP, _I, _I, _I, _I, _I, _I, _I, _I, _I, _F, _F, _I, _I, _IP, _I, _IP, _I, _IP, _IP, _IP, _FP, _FP, _I, _I, _I, _F, _I, _I, _I, _I, _IP, _IP, _FP, _FP, _IP],
    }
    # Additive ABI v1 feature. Old builds retain the NumPy reference path.
    if hasattr(lib, "unmosaic_line_batch"):
        specs["unmosaic_line_batch"] = [
            _FP, _I, _I, _I, _IP, _IP, _FP, _I, _I, _I, _FP, _IP, _I, _IP, _I, _I,
            ctypes.POINTER(ctypes.c_double),
        ]
    if hasattr(lib, "unmosaic_overlap_scores"):
        specs["unmosaic_overlap_scores"] = [_FP, _FP, _FP, _I, _I, _I, _I, _I, _FP]
    if hasattr(lib, "unmosaic_blur_bank"):
        specs["unmosaic_blur_bank"] = [_FP, _I, _I, _I, _FP, _I, _FP]
    if hasattr(lib, "unmosaic_block_nll"):
        specs["unmosaic_block_nll"] = [_FP, _I, _I, _I, _IP, _I, _FP, _IP, _IP, _I, _I, _I, _F, _F, _F, _I, _FP]
    for name, args in specs.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, _I


def _require_lib() -> ctypes.CDLL:
    global _LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED and _LIB is not None:
        return _LIB
    _LOAD_ATTEMPTED = True
    if not NATIVE_DLL_PATH.is_file():
        raise RuntimeError(f"Missing native Rust core DLL at {NATIVE_DLL_PATH}; run `cargo build --release` in native/unmosaic_core")
    lib = ctypes.CDLL(str(NATIVE_DLL_PATH))
    _bind(lib)
    if int(lib.unmosaic_core_version()) != ABI_VERSION:
        raise RuntimeError(f"ABI mismatch: expected {ABI_VERSION}")
    _LIB = lib
    return lib


def reset_native_loader() -> None:
    global _LIB, _LOAD_ATTEMPTED
    _LIB, _LOAD_ATTEMPTED = None, False


def has_native_core() -> bool:
    try:
        _require_lib(); return True
    except Exception:
        return False


def native_core_version() -> int | None:
    try:
        return int(_require_lib().unmosaic_core_version())
    except Exception:
        return None


def native_core_info() -> str:
    try:
        return f"rust (ABI v{int(_require_lib().unmosaic_core_version())}, {NATIVE_DLL_PATH.name})"
    except Exception as exc:
        return f"unavailable ({exc})"


def _f32(a: np.ndarray | None) -> np.ndarray | None: return None if a is None else np.ascontiguousarray(a, dtype=np.float32)
def _i32(a: Any) -> np.ndarray | None: return None if a is None else np.ascontiguousarray(a, dtype=np.int32)


def _pf(a: np.ndarray | None) -> Any: return None if (a is None or a.size == 0) else a.ctypes.data_as(_FP)
def _pi(a: np.ndarray | None) -> Any: return None if (a is None or a.size == 0) else a.ctypes.data_as(_IP)


def line_batch(obs: np.ndarray, sequences: list[list[int]], sprites: np.ndarray, advances: np.ndarray,
               xs: np.ndarray, ys: np.ndarray, *, fit: bool) -> np.ndarray | None:
    """Return gain, dx, dy, SSE and robust loss per path. None for pre-extension DLLs."""
    fn = getattr(_require_lib(), "unmosaic_line_batch", None)
    if fn is None:
        return None
    a, sp, adv, xr, yr = _f32(obs), _f32(sprites), _f32(advances), _i32(xs), _i32(ys)
    if (a.ndim != 3 or sp.ndim != 3 or not a.size or not sp.size or adv.shape != (len(sp),)
            or xr.shape != (a.shape[2],) or yr.shape != (a.shape[1],)):
        raise ValueError("Invalid line batch dimensions")
    lengths = [len(ids) for ids in sequences]
    offsets = np.cumsum([0, *lengths], dtype=np.int32)
    packed = np.asarray([i for seq in sequences for i in seq], dtype=np.int32)
    if packed.ndim != 1 or packed.size != int(offsets[-1]) or np.any((packed < 0) | (packed >= len(sp))):
        raise ValueError("Invalid glyph IDs")
    out = np.empty((len(sequences), 5), dtype=np.float64)
    if not packed.size:
        return None
    rc = fn(_pf(a), *a.shape, _pi(xr), _pi(yr), _pf(sp), *sp.shape, _pf(adv), _pi(packed),
            packed.size, _pi(offsets), len(sequences), int(fit), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if rc:
        raise RuntimeError(f"unmosaic_line_batch failed with rc={rc}")
    return out


def overlap_scores(left: np.ndarray, right: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Score the Cartesian product of two glyph lists on shared sample columns."""
    a, b, obs = _f32(left), _f32(right), _f32(target)
    if (a.ndim != 3 or b.ndim != 3 or obs.ndim != 3 or not a.size or not b.size or not obs.size
            or a.shape[1:] != b.shape[1:] or a.shape[1:] != obs.shape[1:]):
        raise ValueError("Expected (glyphs or frames, columns, rows) with matching spatial dimensions")
    out = np.zeros((len(a), len(b)), dtype=np.float32)
    fn = getattr(_require_lib(), "unmosaic_overlap_scores", None)
    if fn is None:
        for k in range(obs.shape[1]):
            pred = np.clip(a[:, None, k] + b[None, :, k], 0., 1.)
            out += np.sum((pred[:, :, None] - obs[:, k]) ** 2, axis=(2, 3))
    elif fn(_pf(a), _pf(b), _pf(obs), len(a), len(b), *obs.shape, _pf(out)):
        raise RuntimeError("unmosaic_overlap_scores failed")
    return out


def blur_bank(sprites: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Filter independent glyph alpha planes with zero ink beyond their edges."""
    sp, weights = _f32(sprites), _f32(kernel)
    if sp.ndim != 3 or not sp.size or weights.ndim != 1 or weights.size % 2 != 1:
        raise ValueError("Expected a glyph bank and an odd-length kernel")
    fn = getattr(_require_lib(), "unmosaic_blur_bank", None)
    if fn is None:
        from unmosaic.kernel import separable_filter
        return separable_filter(sp, weights, weights, bg=0.0)
    out = np.empty_like(sp)
    if fn(_pf(sp), *sp.shape, _pf(weights), weights.size, _pf(out)):
        raise RuntimeError("unmosaic_blur_bank failed")
    return out


def block_nll(sprites: np.ndarray, ids: np.ndarray, obs: np.ndarray, left: np.ndarray, top: np.ndarray,
              width: int, height: int, *, sigma: float, mean_weight: float, outlier: float) -> np.ndarray | None:
    """Summed per-block edge negative log-likelihood. None for pre-extension DLLs."""
    fn = getattr(_require_lib(), "unmosaic_block_nll", None)
    if fn is None:
        return None
    sp, gid, a, xs, ys = _f32(sprites), _i32(ids), _f32(obs), _i32(left), _i32(top)
    if sp.ndim != 3 or not sp.size or gid.ndim != 1 or not gid.size or a.ndim != 1 or not a.size:
        raise ValueError("Expected a glyph bank, glyph IDs and observed block values")
    if xs.shape != a.shape or ys.shape != a.shape:
        raise ValueError("obs, left and top must share one length")
    out = np.empty(gid.size, dtype=np.float32)
    rc = fn(_pf(sp), *sp.shape, _pi(gid), gid.size, _pf(a), _pi(xs), _pi(ys), a.size,
            int(width), int(height), float(sigma), float(mean_weight), float(outlier), 0, _pf(out))
    if rc != 0:
        raise RuntimeError(f"unmosaic_block_nll failed with rc={rc}")
    return out


def prep_sprites(sprites: np.ndarray, bh: int = 1, bw: int = 1, *, compute_grad2: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    sp = np.ascontiguousarray(sprites, dtype=np.float32)
    out_sp, out_g2 = np.empty_like(sp), (np.empty_like(sp) if compute_grad2 else None)
    rc = _require_lib().unmosaic_prep_sprites(_pf(sp), *sp.shape, max(1, int(bh)), max(1, int(bw)), 1 if compute_grad2 else 0, _pf(out_sp), _pf(out_g2))
    if rc != 0:
        raise RuntimeError(f"unmosaic_prep_sprites failed with rc={rc}")
    return out_sp, out_g2


def dp_batch_score(obs_stack: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray, sprites: np.ndarray, advances: np.ndarray, base_y: int, x_pad: int, sx0_arr: np.ndarray, br_arr: np.ndarray, *, grad2: np.ndarray | None = None, model: int = MODEL_EXACT, pert_r: int = 0, sigma_obs: float = 0.06, sigma_pos: float = 0.45, q: int = 2, open_right: bool = False, char_unigram: np.ndarray | None = None, lm_weight: float = 0.0, box_mean_w: int = 0, beam_k: int = 12, max_threads: int = 12, best_bound: float = INF_COST) -> np.ndarray:
    obs, xr, yr, sp, g2, adv, sxs, brs, uni = _f32(obs_stack), _i32(xs_rel), _i32(ys_rel), _f32(sprites), _f32(grad2), _f32(advances), _i32(sx0_arr), _i32(br_arr), _f32(char_unigram)
    out = np.full(int(sxs.size), INF_COST, dtype=np.float32)
    if sxs.size == 0 or obs.size == 0 or sp.size == 0:
        return out
    if best_bound < INF_COST * 0.5:
        out[0] = np.float32(best_bound)
    lib = _require_lib()
    common = (_pf(obs), *obs.shape, _pi(xr), _pi(yr), _pf(sp), _pf(g2), _pf(adv), *sp.shape, int(base_y), int(x_pad), _pi(sxs), _pi(brs), int(sxs.size), int(model), int(pert_r), float(sigma_obs), float(sigma_pos), int(q), 1 if open_right else 0, _pf(uni), float(lm_weight))
    rc = lib.unmosaic_dp_box_mean_batch_score(*common, int(box_mean_w), int(beam_k), int(max_threads), _pf(out)) if box_mean_w > 0 else lib.unmosaic_dp_batch_score(*common, int(max_threads), _pf(out))
    if rc != 0:
        raise RuntimeError(f"dp_batch_score failed with rc={rc}")
    return out


def dp_variable_width(obs_stack: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray, sprites: np.ndarray, advances: np.ndarray, base_y: int, x_pad: int, sx0: int, br: int, *, grad2: np.ndarray | None = None, model: int = MODEL_EXACT, pert_r: int = 0, sigma_obs: float = 0.06, sigma_pos: float = 0.45, q: int = 2, open_right: bool = False, k_keep: int = 3, subseq_ids: Any = None, kmp_table: np.ndarray | None = None, prefix_ids: Any = None, suffix_ids: Any = None, accept_any_subseq: bool = False, col_cand_ids: np.ndarray | None = None, char_unigram: np.ndarray | None = None, lm_weight: float = 0.0, top_k: int = 16, max_len: int = 64, box_mean_w: int = 0, beam_k: int = 16) -> list[tuple[float, float, list[int], int]]:
    obs, xr, yr, sp, g2, adv, uni = _f32(obs_stack), _i32(xs_rel), _i32(ys_rel), _f32(sprites), _f32(grad2), _f32(advances), _f32(char_unigram)
    top_k, max_len = max(0, int(top_k)), max(0, int(max_len))
    if top_k == 0 or max_len == 0 or obs.size == 0 or sp.size == 0:
        return []
    sub = _i32(subseq_ids) if (subseq_ids is not None and len(subseq_ids) > 0) else None
    kmp = _i32(kmp_table) if (kmp_table is not None and kmp_table.size > 0) else None
    pref = _i32(prefix_ids) if (prefix_ids is not None and len(prefix_ids) > 0) else None
    suff = _i32(suffix_ids) if (suffix_ids is not None and len(suffix_ids) > 0) else None
    col_c = _i32(col_cand_ids) if (col_cand_ids is not None and col_cand_ids.size > 0) else None
    out_seqs, out_lens, out_phys, out_tot, out_ss, out_cnt = np.full((top_k, max_len), -1, dtype=np.int32), np.zeros(top_k, dtype=np.int32), np.zeros(top_k, dtype=np.float32), np.zeros(top_k, dtype=np.float32), np.zeros(top_k, dtype=np.int32), _I(0)
    lib = _require_lib()
    common = (_pf(obs), *obs.shape, _pi(xr), _pi(yr), _pf(sp), _pf(g2), _pf(adv), *sp.shape, int(base_y), int(x_pad), int(sx0), int(br), int(model), int(pert_r), float(sigma_obs), float(sigma_pos), int(q), 1 if open_right else 0, int(k_keep), _pi(sub), 0 if sub is None else int(sub.size), _pi(kmp), 0 if kmp is None else int(kmp.shape[0]), _pi(pref), 0 if pref is None else int(pref.size), _pi(suff), 0 if suff is None else int(suff.size), 1 if accept_any_subseq else 0, _pi(col_c), int(col_c.shape[1]) if (col_c is not None and col_c.ndim == 2) else 0, _pf(uni), float(lm_weight))
    tail = (top_k, max_len, _pi(out_seqs), _pi(out_lens), _pf(out_phys), _pf(out_tot), _pi(out_ss), ctypes.byref(out_cnt))
    rc = lib.unmosaic_dp_box_mean_variable_width(*common, int(box_mean_w), int(beam_k), *tail) if box_mean_w > 0 else lib.unmosaic_dp_variable_width(*common, *tail)
    if rc != 0:
        raise RuntimeError(f"dp_variable_width failed with rc={rc}")
    return [(float(out_tot[i]), float(out_phys[i]), out_seqs[i, : int(out_lens[i])].tolist(), int(out_ss[i])) for i in range(int(out_cnt.value))]


def cjk_slot_batch(obs_stack: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray, sprites: np.ndarray, base_y: int, x_pad: int, adv: float, sx0_arr: np.ndarray, br_arr: np.ndarray, n_chars_arr: np.ndarray, *, grad2: np.ndarray | None = None, model: int = MODEL_EXACT, pert_r: int = 0, sigma_obs: float = 0.06, sigma_pos: float = 0.45, pen_n: float = 0.0, return_matrix: bool = False, box_mean_w: int = 0, k_slot: int = 48, max_threads: int = 12, best_bound: float = INF_COST) -> tuple[np.ndarray, np.ndarray | None, float]:
    obs, xr, yr, sp, g2, sxs, brs, ncs = _f32(obs_stack), _i32(xs_rel), _i32(ys_rel), _f32(sprites), _f32(grad2), _i32(sx0_arr), _i32(br_arr), _i32(n_chars_arr)
    out_t, c_unc = np.full(int(sxs.size), INF_COST, dtype=np.float32), _F(0.0)
    if sxs.size == 0 or obs.size == 0 or sp.size == 0:
        return out_t, None, 0.0
    if not return_matrix and best_bound < INF_COST * 0.5:
        out_t[0] = np.float32(best_bound)
    lib = _require_lib()
    common = (_pf(obs), *obs.shape, _pi(xr), _pi(yr), _pf(sp), _pf(g2), *sp.shape, int(base_y), int(x_pad), float(adv), _pi(sxs), _pi(brs), _pi(ncs), int(sxs.size), int(model), int(pert_r), float(sigma_obs), float(sigma_pos), float(pen_n))
    if box_mean_w > 0 and not return_matrix:
        rc = lib.unmosaic_cjk_box_mean_batch(*common, int(box_mean_w), int(k_slot), int(max_threads), _pf(out_t), ctypes.byref(c_unc))
        mat = None
    else:
        mat = np.zeros((max(0, int(ncs[0])), sp.shape[0]), dtype=np.float32) if (return_matrix and sxs.size == 1) else None
        rc = lib.unmosaic_cjk_slot_batch(*common, int(max_threads), _pf(out_t), _pf(mat), ctypes.byref(c_unc))
    if rc != 0:
        raise RuntimeError(f"cjk_slot_batch failed with rc={rc}")
    return out_t, mat, float(c_unc.value)


def _trie_args(t: dict[str, Any]) -> tuple[Any, ...]:
    eo, ec, et, wc, mc = _i32(t["edge_off"]), _i32(t["edge_ch"]), _i32(t["edge_to"]), _f32(t["word_cost"]), _f32(t["min_cost"])
    return _pi(eo), _pi(ec), _pi(et), _pf(wc), _pf(mc), int(t["n_nodes"]), int(ec.size), int(t["space_id"])


def dp_trie_batch_score(obs_stack: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray, sprites: np.ndarray, advances: np.ndarray, base_y: int, x_pad: int, sx0_arr: np.ndarray, br_arr: np.ndarray, trie: dict[str, Any], *, grad2: np.ndarray | None = None, model: int = MODEL_EXACT, pert_r: int = 0, sigma_obs: float = 0.06, sigma_pos: float = 0.45, q: int = 2, open_right: bool = False, lm_scale: float = 0.05, box_mean_w: int = 0, beam_k: int = 24, max_threads: int = 12, best_bound: float = INF_COST) -> np.ndarray:
    obs, xr, yr, sp, g2, adv, sxs, brs = _f32(obs_stack), _i32(xs_rel), _i32(ys_rel), _f32(sprites), _f32(grad2), _f32(advances), _i32(sx0_arr), _i32(br_arr)
    out = np.full(int(sxs.size), INF_COST, dtype=np.float32)
    if sxs.size == 0 or obs.size == 0 or sp.size == 0:
        return out
    if best_bound < INF_COST * 0.5:
        out[0] = np.float32(best_bound)
    rc = _require_lib().unmosaic_dp_trie_batch_score(_pf(obs), *obs.shape, _pi(xr), _pi(yr), _pf(sp), _pf(g2), _pf(adv), *sp.shape, int(base_y), int(x_pad), _pi(sxs), _pi(brs), int(sxs.size), int(model), int(pert_r), float(sigma_obs), float(sigma_pos), int(q), 1 if open_right else 0, *_trie_args(trie), float(lm_scale), int(box_mean_w), int(beam_k), int(max_threads), _pf(out))
    if rc != 0:
        raise RuntimeError(f"dp_trie_batch_score failed with rc={rc}")
    return out


def dp_trie_variable_width(obs_stack: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray, sprites: np.ndarray, advances: np.ndarray, base_y: int, x_pad: int, sx0: int, br: int, trie: dict[str, Any], *, grad2: np.ndarray | None = None, model: int = MODEL_EXACT, pert_r: int = 0, sigma_obs: float = 0.06, sigma_pos: float = 0.45, q: int = 2, open_right: bool = False, prefix_ids: Any = None, suffix_ids: Any = None, lm_scale: float = 0.05, box_mean_w: int = 0, beam_k: int = 24, top_k: int = 24, max_len: int = 64) -> list[tuple[float, float, list[int], int]]:
    obs, xr, yr, sp, g2, adv = _f32(obs_stack), _i32(xs_rel), _i32(ys_rel), _f32(sprites), _f32(grad2), _f32(advances)
    top_k, max_len = max(0, int(top_k)), max(0, int(max_len))
    if top_k == 0 or max_len == 0 or obs.size == 0 or sp.size == 0:
        return []
    pref = _i32(prefix_ids) if (prefix_ids is not None and len(prefix_ids) > 0) else None
    suff = _i32(suffix_ids) if (suffix_ids is not None and len(suffix_ids) > 0) else None
    out_seqs, out_lens, out_phys, out_tot, out_cnt = np.full((top_k, max_len), -1, dtype=np.int32), np.zeros(top_k, dtype=np.int32), np.zeros(top_k, dtype=np.float32), np.zeros(top_k, dtype=np.float32), _I(0)
    rc = _require_lib().unmosaic_dp_trie_variable_width(_pf(obs), *obs.shape, _pi(xr), _pi(yr), _pf(sp), _pf(g2), _pf(adv), *sp.shape, int(base_y), int(x_pad), int(sx0), int(br), int(model), int(pert_r), float(sigma_obs), float(sigma_pos), int(q), 1 if open_right else 0, _pi(pref), 0 if pref is None else int(pref.size), _pi(suff), 0 if suff is None else int(suff.size), *_trie_args(trie), float(lm_scale), int(box_mean_w), int(beam_k), top_k, max_len, _pi(out_seqs), _pi(out_lens), _pf(out_phys), _pf(out_tot), ctypes.byref(out_cnt))
    if rc != 0:
        raise RuntimeError(f"dp_trie_variable_width failed with rc={rc}")
    return [(float(out_tot[i]), float(out_phys[i]), out_seqs[i, : int(out_lens[i])].tolist(), 0) for i in range(int(out_cnt.value))]
