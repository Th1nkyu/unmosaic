"""Unified Rust-accelerated variable-width lattice solver, NativeGrid calibration, and DFA join."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from unmosaic.grid import NativeGrid, extract_active_alpha_grids, fit_native_grid
from unmosaic.kernel import (
    build_block_distributions,
    default_psf_sigmas,
    score_marginal_log_likelihood,
    to_luma,
)
from unmosaic.lm import LanguageModel, build_en_word_trie, en_word_nll
from unmosaic.native import (
    INF_COST,
    MODEL_CONTINUOUS_PSF,
    MODEL_EXACT,
    MODEL_GMM_EXACT,
    cjk_slot_batch,
    dp_batch_score,
    dp_trie_batch_score,
    dp_trie_variable_width,
    dp_variable_width,
    has_native_core,
)
from unmosaic.paths import FONTS_DIR, LOCAL_FONTS_DIR, WECHAT_MOSAIC_DIR, list_proportional_fonts, resolve_font
from unmosaic.raster import (
    RenderParams,
    directwrite_family_exact,
    get_alphabet,
    get_variants,
    render_sprite_bank,
)
from unmosaic.rescorer import (
    LocalNGramRescorer,
    NullRescorer,
    SentenceRescorer,
    build_rescorer,
    rescore_with_physical_gate,
)
from unmosaic.schema import (
    CandidateResult,
    DegradationSpec,
    PositionInfo,
    RegionBox,
    RegionResult,
    ResidualMetrics,
    SlotCandidate,
)

_MIXED_ASCII = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ +-:.,!?"
_CJK_PUNCT = "，。！？、：；"
_MODEL_NAMES = {
    MODEL_EXACT: "exact",
    MODEL_CONTINUOUS_PSF: "continuous_psf",
    MODEL_GMM_EXACT: "gmm_exact",
}


def _empirical_bit_budget(obs_alpha: np.ndarray) -> tuple[float, float, int]:
    """Estimate Shannon entropy per block, total observed bits, and active block count."""
    active = obs_alpha[obs_alpha > 0.04]
    n_active = int(active.size)
    if n_active == 0:
        return 0.0, 0.0, 0
    q = np.clip(np.round(active * 15.0).astype(np.int32), 0, 15)
    counts = np.bincount(q, minlength=16).astype(np.float64)
    probs = counts[counts > 0] / float(n_active)
    h_blk = float(-np.sum(probs * np.log2(probs)))
    return h_blk, h_blk * float(n_active), n_active


def _is_subseq(sub: str, text: str) -> bool:
    if not sub:
        return True
    it = iter(text)
    return all(ch in it for ch in sub)


def _subseq_progress(sub: str, text: str) -> int:
    idx = 0
    n = len(sub)
    for ch in text:
        if idx < n and ch == sub[idx]:
            idx += 1
    return idx


def _kmp_table_np(pattern: str, charset: str) -> np.ndarray | None:
    m = len(pattern)
    if m == 0:
        return None
    n_c = len(charset)
    lps = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = lps[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
            lps[i] = j
    table = np.zeros((m, n_c), dtype=np.int32)
    for s in range(m):
        for ci, ch in enumerate(charset):
            k = s
            while k > 0 and pattern[k] != ch:
                k = lps[k - 1]
            if pattern[k] == ch:
                k += 1
            table[s, ci] = k
    return table


def _has_mixed_scripts(text: str) -> bool:
    has_cjk = any(ord(ch) > 127 for ch in text)
    has_ascii = any(32 <= ord(ch) <= 126 and not ch.isspace() for ch in text)
    return has_cjk and has_ascii


def _load_top_cjk_chars(top_n_cjk: int = 2000) -> str:
    chars_file = WECHAT_MOSAIC_DIR / "scripts" / "data" / "chars.json"
    if chars_file.is_file():
        cdata = json.loads(chars_file.read_text(encoding="utf-8"))
        base_c = cdata.get("chars", "")
        freqs = cdata.get("freq", [])
        if len(base_c) == len(freqs) and freqs:
            order_f = np.argsort(-np.asarray(freqs, dtype=np.float64))
            return "".join(base_c[int(i)] for i in order_f[: min(top_n_cjk, len(base_c))])
    return get_alphabet("common")[:top_n_cjk]


def build_mixed_charset(
    lang: str = "auto",
    *,
    custom_charset: str | None = None,
    extra_chars: str = "",
    top_n_cjk: int = 2000,
) -> str:
    """Build unified charset for pure Latin, pure CJK, mixed CJK+ASCII+punct, or explicit custom set."""
    if custom_charset:
        base = custom_charset
    elif lang == "en":
        base = "abcdefghijklmnopqrstuvwxyz0123456789 "
    elif lang == "zh":
        base = _load_top_cjk_chars(top_n_cjk) + _CJK_PUNCT
    else:
        base = _load_top_cjk_chars(top_n_cjk) + _CJK_PUNCT + _MIXED_ASCII
    if extra_chars:
        base = "".join(dict.fromkeys(base + extra_chars))
    return base


def _rescore_stochastic_canvas_exact(
    texts: list[str],
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    charset: str,
    sx_v: float,
    br_v: float,
    spec: DegradationSpec,
) -> list[tuple[float, str]]:
    """Re-score top DP candidates with exact 2D block histograms via kernel.build_block_distributions."""
    if not texts:
        return []
    m_frames, n_rows, n_cols = obs_stack.shape
    _, h_g, w_g = sprites.shape
    bx, by = max(1.0, float(spec.block_x)), max(1.0, float(spec.block_y))
    can_w = max(1, int(round(n_cols * bx)))
    can_h = max(1, int(round(n_rows * by)))
    x_org = 0.5 * bx - float(sx_v) - float(xs_rel[0])
    y_top = int(round(base_y - float(br_v) + float(ys_rel[0]) - 0.5 * by))
    sy0, sy1 = max(0, y_top), min(h_g, y_top + can_h)
    dy0, sh = max(0, -y_top), max(0, sy1 - sy0)
    sp_ink = (1.0 - sprites[:, sy0:sy1, :]) * 255.0
    cmap = {ch: i for i, ch in enumerate(charset)}
    fin = np.full((len(texts), can_h, can_w), 255.0, dtype=np.float32)
    for ti, txt in enumerate(texts):
        pen_x = 0.0
        for ch in txt:
            ci = cmap.get(ch)
            if ci is None:
                continue
            gx = int(round(x_org + pen_x - x_pad))
            s0, d0 = max(0, -gx), max(0, gx)
            cw = min(w_g - s0, can_w - d0)
            if sh > 0 and cw > 0:
                fin[ti, dy0 : dy0 + sh, d0 : d0 + cw] = np.minimum(fin[ti, dy0 : dy0 + sh, d0 : d0 + cw], sp_ink[ci, :, s0 : s0 + cw])
            pen_x += float(advances[ci])
    eval_spec = DegradationSpec(
        kind="stochastic_point", block_x=bx, block_y=by, offset_x=0.0, offset_y=0.0,
        noise_std=spec.noise_std, dither_bound=spec.dither_bound, fg=0, bg=255,
    )
    obs_sigma = max(12.0, float(spec.noise_std) * 1.5 + 8.0)
    hists, mins, maxs = build_block_distributions(fin, eval_spec, n_bins=16)
    obs_flat = ((1.0 - obs_stack) * 255.0).reshape(m_frames, -1)
    ll_tot = np.zeros(len(texts), dtype=np.float32)
    for m in range(m_frames):
        ll_tot += score_marginal_log_likelihood(obs_flat[m], hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=spec.dither_bound)
    order = np.argsort(-ll_tot)
    return [(float(-ll_tot[int(i)]), texts[int(i)]) for i in order]


def _polish_stochastic_canvas_exact(
    init_resc: list[tuple[float, str]],
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    base_y: int,
    x_pad: int,
    charset: str,
    sx_v: float,
    br_v: float,
    spec: DegradationSpec,
    *,
    prefix: str = "",
    suffix: str = "",
    subseq: str = "",
    not_substr: str = "",
) -> list[tuple[float, str]]:
    """Greedy 1-char substitution polish over top-3 stochastic candidates using exact 2D histograms."""
    if not init_resc:
        return []
    resc = list(init_resc)
    seen = {t for _, t in resc}
    best_nll = resc[0][0]
    for _ in range(3):
        muts: list[str] = []
        for _, base in resc[:3]:
            for pos in range(len(base)):
                if pos < len(prefix) or (suffix and pos >= len(base) - len(suffix)):
                    continue
                for ch in charset:
                    m = base[:pos] + ch + base[pos + 1 :]
                    if m in seen:
                        continue
                    if prefix and not m.startswith(prefix):
                        continue
                    if suffix and not m.endswith(suffix):
                        continue
                    if subseq and not _is_subseq(subseq, m):
                        continue
                    if not_substr and not_substr in m:
                        continue
                    seen.add(m)
                    muts.append(m)
        if not muts:
            break
        m_resc = _rescore_stochastic_canvas_exact(
            muts, obs_stack, xs_rel, ys_rel, sprites, advances, base_y, x_pad, charset, sx_v, br_v, spec,
        )
        resc = sorted(resc + m_resc, key=lambda x: x[0])[:64]
        if resc[0][0] >= best_nll - 1e-4:
            break
        best_nll = resc[0][0]
    return resc


def _extract_blur_alpha_grid(
    norm_targets: list[np.ndarray],
    spec: DegradationSpec,
) -> tuple[NativeGrid, list[np.ndarray], np.ndarray, np.ndarray]:
    """Nyquist-subsample and tightly crop a blurred text line into an alpha NativeGrid."""
    h, w = norm_targets[0].shape[:2]
    sig = max(0.5, float(spec.sigma_x))
    step = max(2, min(4, int(round(sig * 1.4))))
    fg_v, bg_v = float(spec.fg), float(spec.bg)
    contrast = max(1.0, abs(bg_v - fg_v))
    xs_full = np.arange(0, w, step, dtype=np.int32)
    ys_full = np.arange(0, h, step, dtype=np.int32)
    full_alphas: list[np.ndarray] = []
    union_act: np.ndarray | None = None
    for arr in norm_targets:
        a = (bg_v - arr) / contrast if fg_v < bg_v else (arr - bg_v) / contrast
        sub = np.clip(a, 0.0, 1.0)[np.ix_(ys_full, xs_full)].astype(np.float32)
        full_alphas.append(sub)
        m = sub > 0.03
        union_act = m if union_act is None else (union_act | m)
    if union_act is not None and np.any(union_act):
        pad = max(2, int(math.ceil(2.5 * sig / step)))
        ar, ac = np.where(union_act)
        r0 = max(0, int(ar.min()) - pad)
        r1 = min(ys_full.size, int(ar.max()) + pad + 1)
        c0 = max(0, int(ac.min()) - pad)
        c1 = min(xs_full.size, int(ac.max()) + pad + 1)
    else:
        r0, r1, c0, c1 = 0, ys_full.size, 0, xs_full.size
    alphas = [f[r0:r1, c0:c1] for f in full_alphas]
    xs_rel = ((np.arange(c0, c1, dtype=np.int32) - c0) * step).astype(np.int32)
    ys_rel = ((np.arange(r0, r1, dtype=np.int32) - r0) * step).astype(np.int32)
    ng = NativeGrid(
        obs_alphas=alphas, xs_rel=xs_rel, ys_rel=ys_rel,
        xs_nat=xs_rel, ys_nat=ys_rel, scale_x=1.0, scale_y=1.0,
        b_lo=step, b_hi=step, is_alternating=False, edge_resid=0.0, label=f"blur_sub{step}",
    )
    return ng, alphas, xs_rel, ys_rel


def _render_full_line_alpha(
    text: str,
    obs_alpha: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    h_g: int,
    w_g: int,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: float,
    base_rel: float,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    *,
    additive: bool = False,
) -> tuple[float, np.ndarray]:
    """Composite exact line alpha (max-union or additive clip for box_mean) and return (alpha_rmse, pred)."""
    n_rows, n_cols = obs_alpha.shape
    cmap = {ch: i for i, ch in enumerate(charset)}
    xs_int = np.round(sx0 + xs_rel).astype(np.int32)
    ys_int = np.round(base_y - base_rel + ys_rel).astype(np.int32)
    pred = np.zeros((n_rows, n_cols), dtype=np.float32)
    pen_x = 0.0
    for ch in text:
        ci = cmap.get(ch)
        if ci is None:
            continue
        p_int = int(round(pen_x))
        for k in range(n_cols):
            xi = int(xs_int[k]) - p_int + x_pad
            if 0 <= xi < w_g:
                for r in range(n_rows):
                    yi = int(ys_int[r])
                    if 0 <= yi < h_g:
                        v = float(sprites[ci, yi, xi])
                        if additive:
                            pred[r, k] += v
                        elif v > pred[r, k]:
                            pred[r, k] = v
        pen_x += float(advances[ci])
    if additive:
        pred = np.clip(pred, 0.0, 1.0)
    diff = pred - obs_alpha
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    return rmse, pred


def build_col_shortlist(
    obs_alpha: np.ndarray,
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
    pert_r: int = 0,
    m_cjk: int = 64,
    m_ascii: int = 48,
) -> np.ndarray:
    """Vectorized per-column glyph shortlist (n_cols, M_cand) padded with -1 for mixed DP."""
    n_c, h_g, w_g = sprites.shape
    n_rows, n_cols = obs_alpha.shape
    ys_i = base_y - br + ys_rel
    valid_y = (ys_i >= 0) & (ys_i < h_g)
    ys_clip = np.clip(ys_i, 0, h_g - 1)
    # Sample sprite strips at observed y rows: (N, R, W_g)
    sp_y = sprites[:, ys_clip, :] * valid_y[None, :, None]
    if pert_r > 0:
        sp_pad = np.pad(sp_y, ((0, 0), (0, 0), (pert_r, pert_r)), mode="constant")
    else:
        sp_pad = sp_y

    cjk_idx = np.array([i for i, ch in enumerate(charset) if ord(ch) > 127], dtype=np.int32)
    asc_idx = np.array([i for i, ch in enumerate(charset) if ord(ch) <= 127], dtype=np.int32)
    kc = min(m_cjk, cjk_idx.size)
    ka = min(m_ascii, asc_idx.size)
    m_cand = max(1, kc + ka)
    out = np.full((n_cols, m_cand), -1, dtype=np.int32)
    max_adv = max(4, min(w_g - x_pad - 1, int(math.ceil(float(np.max(advances))))))
    dx_stride = 1 if max_adv <= 20 else 2
    dxs = np.arange(0, max_adv + 1, dx_stride, dtype=np.int32)

    for k in range(n_cols):
        o_col = obs_alpha[:, k]  # (R,)
        best_err = np.full(n_c, 1e9, dtype=np.float32)
        for dx in dxs:
            xi = int(x_pad + dx)
            if 0 <= xi < w_g:
                if pert_r > 0:
                    patch = sp_pad[:, :, xi : xi + 2 * pert_r + 1]  # (N, R, 2r+1)
                    err = np.min((patch - o_col[None, :, None]) ** 2, axis=2).sum(axis=1)
                else:
                    err = ((sp_y[:, :, xi] - o_col[None, :]) ** 2).sum(axis=1)
                best_err = np.minimum(best_err, err)
        picks: list[int] = []
        if kc > 0:
            ce = best_err[cjk_idx]
            top_c = cjk_idx[np.argpartition(ce, min(kc - 1, ce.size - 1))[:kc]]
            picks.extend(int(v) for v in top_c)
        if ka > 0:
            ae = best_err[asc_idx]
            top_a = asc_idx[np.argpartition(ae, min(ka - 1, ae.size - 1))[:ka]]
            picks.extend(int(v) for v in top_a)
        if picks:
            out[k, : len(picks)] = np.asarray(picks, dtype=np.int32)
    return out


def _excess_psf_floor(obs_stack: np.ndarray, sigma_obs: float) -> float:
    so = max(1e-3, float(sigma_obs))
    var0 = max(1e-6, so * so)
    return float(obs_stack.size) * 0.5 * math.log(2.0 * math.pi * var0)


def _c1_err_vec(
    sp_p: np.ndarray,
    ys_i: np.ndarray,
    hg_p: int,
    wg_p: int,
    sx_a: np.ndarray,
    xp_p: int,
    c1_v: np.ndarray,
    pert_r: int,
    *,
    overshoot_only: bool = False,
) -> np.ndarray:
    if pert_r <= 0:
        gs = sp_p[:, np.clip(ys_i, 0, hg_p - 1), :] * ((ys_i >= 0) & (ys_i < hg_p))[None, :, None]
        ix_c = np.clip(sx_a + xp_p, 0, wg_p - 1)
        diff = gs[:, :, ix_c] - c1_v[None, :, None]
        if overshoot_only:
            diff = np.maximum(0.0, diff)
        return (diff * diff).sum(axis=1).min(axis=0)
    pad_sp = np.pad(sp_p, ((0, 0), (pert_r, pert_r), (pert_r, pert_r)), mode="constant", constant_values=0.0)
    best_e = np.full(sx_a.size, 999.0, dtype=np.float32)
    for dy in range(-pert_r, pert_r + 1):
        y_d = ys_i + pert_r + dy
        vy = (y_d >= 0) & (y_d < hg_p + 2 * pert_r)
        gs = pad_sp[:, np.clip(y_d, 0, hg_p + 2 * pert_r - 1), :] * vy[None, :, None]
        for dx in range(-pert_r, pert_r + 1):
            ix_c = np.clip(sx_a + xp_p + pert_r + dx, 0, wg_p + 2 * pert_r - 1)
            e_d = ((gs[:, :, ix_c] - c1_v[None, :, None]) ** 2).sum(axis=1).min(axis=0)
            best_e = np.minimum(best_e, e_d)
    return best_e


def _spread_order(seq: list[tuple[float, float, float, int, int]]) -> list[tuple[float, float, float, int, int]]:
    if len(seq) <= 2:
        return seq
    out: list[tuple[float, float, float, int, int]] = []
    q: list[tuple[int, int]] = [(0, len(seq) - 1)]
    while q:
        lo, hi = q.pop(0)
        mid = (lo + hi) // 2
        out.append(seq[mid])
        if lo <= mid - 1:
            q.append((lo, mid - 1))
        if mid + 1 <= hi:
            q.append((mid + 1, hi))
    return out


def _interleave_c1_pairs(
    c1_pairs: list[tuple[float, float, float, int, int]],
    limit: int,
) -> list[tuple[float, float, float, int, int]]:
    by_br: dict[int, list[tuple[float, float, float, int, int]]] = {}
    for item in c1_pairs:
        by_br.setdefault(item[4], []).append(item)
    groups: list[list[tuple[float, float, float, int, int]]] = []
    for raw_g in by_br.values():
        spread_g: list[tuple[float, float, float, int, int]] = []
        i = 0
        while i < len(raw_g):
            j = i + 1
            while j < len(raw_g) and raw_g[j][0] == raw_g[i][0] and raw_g[j][1] == raw_g[i][1]:
                j += 1
            spread_g.extend(_spread_order(raw_g[i:j]))
            i = j
        groups.append(spread_g)
    out: list[tuple[float, float, float, int, int]] = []
    idx = 0
    while len(out) < limit:
        added = False
        for g in groups:
            if idx < len(g):
                out.append(g[idx])
                added = True
                if len(out) >= limit:
                    break
        if not added:
            break
        idx += 1
    return out


def _filter_brs(
    obs_alpha: np.ndarray,
    sprites: np.ndarray,
    ys_rel: np.ndarray,
    base_y: int,
    h_g: int,
    cand_brs: list[int],
    *,
    pert_r: int = 0,
    check_blank: bool = True,
    has_descenders: bool = False,
    diluted: bool = False,
) -> list[int]:
    obs_row_max = obs_alpha.max(axis=1)
    has_blank = check_blank and obs_alpha.shape[0] >= 3 and float(obs_alpha[0].max()) < 0.04 and float(obs_alpha[-1].max()) < 0.04
    sp_rmax = sprites.max(axis=2)
    row_max = sp_rmax.max(axis=0)
    q25_row: np.ndarray | None = None
    if diluted and pert_r <= 0:
        non_empty = sp_rmax.max(axis=1) > 0.05
        q25_row = np.percentile(sp_rmax[non_empty], 25, axis=0) if np.any(non_empty) else row_max
    out: list[int] = []
    for br_i in cand_brs:
        ys_br = base_y - br_i + ys_rel
        ok = True
        if pert_r <= 0:
            if has_blank:
                ym1, yp2 = int(ys_br[0]), int(ys_br[-1])
                top_ok = ym1 < 0 or float(row_max[ym1]) < 0.08
                # Do not reject baseline positions solely because unused descender glyphs touch the bottom blank row.
                bot_ok = has_descenders or yp2 >= h_g or float(row_max[yp2]) < 0.08
                ok = top_ok and bot_ok
            if ok:
                row_thr = 0.5 if check_blank else 0.15
                min_sp_thr = 0.35 if check_blank else 0.05
                for ri in range(obs_alpha.shape[0]):
                    yr = int(ys_br[ri])
                    obs_r = float(obs_row_max[ri])
                    if obs_r > row_thr:
                        if yr < 0 or yr >= h_g or float(row_max[yr]) <= min_sp_thr:
                            ok = False
                            break
                    elif q25_row is not None and obs_r < 0.08:
                        if 0 <= yr < h_g and float(q25_row[yr]) > obs_r + 0.07:
                            ok = False
                            break
        else:
            for ri in range(obs_alpha.shape[0]):
                if float(obs_row_max[ri]) > 0.6:
                    y0 = max(0, int(ys_br[ri]) - pert_r)
                    y1 = min(h_g, int(ys_br[ri]) + pert_r + 1)
                    if y1 <= y0 or float(row_max[y0:y1].max()) <= 0.25:
                        ok = False
                        break
        if ok:
            out.append(br_i)
    return out or cand_brs


def _make_uniform_grid(
    obs_alphas: list[np.ndarray],
    bx: float,
    by: float,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    bo: float,
    *,
    edge_resid: float = 999.0,
) -> NativeGrid:
    same = abs(bo - bx) <= 1e-4
    n_rows, n_cols = obs_alphas[0].shape
    if same:
        xr, yr = xs_rel.astype(np.int32), ys_rel.astype(np.int32)
        sy = by
        label = f"obs({bx:.2f}x{by:.2f})"
    else:
        xr = np.round((np.arange(n_cols, dtype=np.float32) - 1.0) * bo).astype(np.int32)
        yr = np.round((np.arange(n_rows, dtype=np.float32) - 1.0) * bo).astype(np.int32)
        sy = bo
        label = f"uni({bo:.1f}@{bx / max(1e-6, bo):.4f}x)"
    return NativeGrid(
        obs_alphas=obs_alphas,
        xs_rel=xr,
        ys_rel=yr,
        xs_nat=xr,
        ys_nat=yr,
        scale_x=float(bx / max(1e-6, bo)),
        scale_y=float(by / max(1e-6, sy)),
        b_lo=max(1, int(round(bo))),
        b_hi=max(1, int(round(bo))),
        is_alternating=False,
        edge_resid=float(edge_resid),
        label=label,
    )


def _grid_step(grid: NativeGrid, fallback_bx: float) -> float:
    return 0.5 * float(grid.b_lo + grid.b_hi) if grid.is_alternating else float(grid.b_lo or fallback_bx)


def refine_render_params(
    obs_stack: np.ndarray,
    grid: NativeGrid,
    font_path: Path,
    size: float,
    charset: str,
    sx0: int,
    br: int,
    *,
    no_hint: bool = False,
    best_rmse: float,
    is_cjk: bool = False,
    n_chars: int = 1,
    adv_override: float | None = None,
    box_mean: tuple[int, int] | None = None,
) -> tuple[RenderParams, str, int, int, float]:
    """Bounded coordinate descent over (embolden, gamma, subpixel_dx, subpixel_dy) + directwrite."""
    cur_p = RenderParams()
    cur_backend = "freetype"
    cur_sx, cur_br = int(sx0), int(br)
    cur_rmse = float(best_rmse)
    if cur_rmse <= 0.008:
        return cur_p, cur_backend, cur_sx, cur_br, cur_rmse

    n_pix = max(1, int(obs_stack[0].size))
    sx_arr = np.array([cur_sx + ds for ds in (-1, 0, 1) if cur_sx + ds >= 0], dtype=np.int32)
    br_arr = np.array([cur_br + db for db in (-1, 0, 1) if cur_br + db >= 2], dtype=np.int32)
    sx_grid = np.repeat(sx_arr, br_arr.size)
    br_grid = np.tile(br_arr, sx_arr.size)

    def _eval(rp: RenderParams, backend: str) -> tuple[float, int, int]:
        sp, adv, _g2, _hg, _wg, by_g, xp_g = render_sprite_bank(
            font_path, size, charset, no_hint=no_hint, backend=backend, params=rp, box_mean=box_mean
        )
        bm_w = int(box_mean[1]) if box_mean is not None else 0
        if is_cjk:
            adv_m = float(adv_override if adv_override is not None else np.median(adv[: min(50, adv.size)]))
            nc_a = np.full(sx_grid.size, max(1, int(n_chars)), dtype=np.int32)
            tots, _, _ = cjk_slot_batch(
                obs_stack, grid.xs_rel, grid.ys_rel, sp, by_g, xp_g, adv_m,
                sx_grid, br_grid, nc_a, model=MODEL_EXACT, pert_r=0, box_mean_w=bm_w,
            )
            bi = int(np.argmin(tots))
            return math.sqrt(max(0.0, float(tots[bi])) / n_pix), int(sx_grid[bi]), int(br_grid[bi])
        scores = dp_batch_score(
            obs_stack, grid.xs_rel, grid.ys_rel, sp, adv, by_g, xp_g,
            sx_grid, br_grid, model=MODEL_EXACT, q=2 if bm_w > 0 else 4, box_mean_w=bm_w,
        )
        bi = int(np.argmin(scores))
        if float(scores[bi]) >= INF_COST * 0.5:
            return 999.0, cur_sx, cur_br
        return math.sqrt(max(0.0, float(scores[bi])) / n_pix), int(sx_grid[bi]), int(br_grid[bi])

    eval_charset = charset[: min(250, len(charset))] if is_cjk else charset
    if is_cjk:
        charset_orig = charset
        charset = eval_charset
        # Keep baseline comparable on the same eval_charset
        base_r, base_sx, base_br = _eval(cur_p, cur_backend)
        cur_rmse = base_r
        cur_sx, cur_br = base_sx, base_br
        _ = charset_orig

    # Test DirectWrite on eligible installed Windows CJK fonts (10 <= size <= 42)
    sz_i = int(round(float(size)))
    if is_cjk and directwrite_family_exact(font_path) is not None and 10 <= sz_i <= 42:
        try:
            dw_r, dw_sx, dw_br = _eval(RenderParams(), "directwrite")
            if dw_r + 0.001 < cur_rmse:
                cur_rmse, cur_sx, cur_br = dw_r, dw_sx, dw_br
                cur_backend = "directwrite"
                cur_p = RenderParams()
        except Exception:
            pass

    # Coordinate sweep for FreeType continuous parameters
    if cur_backend == "freetype":
        axes: list[tuple[str, tuple[float, ...]]] = [
            ("embolden", (0.0, 0.25, 0.5)),
            ("gamma", (0.8, 1.0, 1.25)),
            ("subpixel_dx", (-0.35, 0.0, 0.35)),
            ("subpixel_dy", (-0.35, 0.0, 0.35)),
        ]
        for field_name, vals in axes:
            cur_val = getattr(cur_p, field_name)
            best_local = (cur_rmse, cur_p, cur_sx, cur_br)
            for v in vals:
                if abs(v - cur_val) < 1e-6:
                    continue
                cand_p = RenderParams(**{**cur_p.__dict__, field_name: v})
                r_v, sx_v, br_v = _eval(cand_p, "freetype")
                if r_v + 0.001 < best_local[0]:
                    best_local = (r_v, cand_p, sx_v, br_v)
            cur_rmse, cur_p, cur_sx, cur_br = best_local
            if cur_rmse <= 0.008:
                break

    if cur_rmse + 0.001 >= best_rmse and cur_backend == "freetype" and cur_p == RenderParams():
        return RenderParams(), "freetype", int(sx0), int(br), float(best_rmse)
    return cur_p, cur_backend, cur_sx, cur_br, cur_rmse


def _candidate_grids_for_spec(
    targets: list[np.ndarray],
    spec: DegradationSpec,
    bx: float,
    size: float | None,
    *,
    allow_alt: bool = True,
) -> tuple[list[NativeGrid], list[np.ndarray], np.ndarray, np.ndarray]:
    obs_alphas, xs_rel, ys_rel, _, _ = extract_active_alpha_grids(targets, spec)
    base_g = _make_uniform_grid(obs_alphas, bx, float(spec.block_y), xs_rel, ys_rel, bx)
    grids: list[NativeGrid] = []
    if size is not None:
        return [base_g], obs_alphas, xs_rel, ys_rel

    bos: list[float] = []
    if 13.5 <= bx <= 17.5:
        bos = [16.0, 18.0] if abs(bx - round(bx)) > 0.05 else [float(bx), 16.0, 18.0]
    elif abs(bx - round(bx)) <= 0.05:
        bos = [float(bx)]
    else:
        bos = [float(round(bx)), float(bx)]
    for bo in bos:
        grids.append(_make_uniform_grid(obs_alphas, bx, float(spec.block_y), xs_rel, ys_rel, bo))

    if allow_alt and spec.kind != "pixel_scatter":
        fitted = fit_native_grid(targets, spec, max_candidates=5)
        base_resid = next((g.edge_resid for g in fitted if not g.is_alternating and abs(g.scale_x - 1.0) < 1e-3), 999.0)
        alt_cands = [fg for fg in fitted if fg.is_alternating and fg.edge_resid <= 0.65 and fg.edge_resid + 0.15 < base_resid]
        if alt_cands:
            alt_cands.sort(key=lambda fg: (0 if (fg.scale_x <= 1.05 and fg.edge_resid <= 0.25) else 1, round(fg.edge_resid, 3)))
            grids.append(alt_cands[0])
    return grids, obs_alphas, xs_rel, ys_rel


def _cand_sizes_for_bo(
    bo: float,
    bx: float,
    obs_alpha: np.ndarray,
    by: float,
    size: float | None,
    sizes: list[int] | None,
    *,
    is_diluted: bool = False,
) -> list[float]:
    sc = bo / bx if bx > 0 else 1.0
    if size is not None:
        return [float(size)]
    if sizes is not None:
        return [float(int(round(s * sc))) if abs(bo - bx) > 1e-4 else float(s) for s in sizes]
    if 13.5 <= bx <= 17.5:
        base_sizes: tuple[float, ...] = (40.0, 42.0, 44.0, 46.0)
    else:
        row_thr = 0.04 if is_diluted else 0.06
        act_rows = max(1, int(np.count_nonzero(obs_alpha.max(axis=1) > row_thr)))
        h_ink = max(bx * (1.2 if act_rows <= 2 else 2.0), (act_rows - 0.25) * by)
        if is_diluted:
            lo_sz = max(10, int(round(h_ink * 0.60)))
            hi_sz = max(lo_sz + 2, int(round(h_ink * 1.38)))
            if lo_sz <= 18:
                base_sizes = tuple(list(range(lo_sz, min(hi_sz, 20) + 1)) + list(range(22, hi_sz + 1, 2)))
            else:
                sz_mults = (0.75, 0.85, 0.95, 1.05, 1.18, 1.30)
                base_sizes = tuple(sorted({max(10.0, float(int(round(h_ink * m)))) for m in sz_mults}))
        else:
            sz_mults = (0.75, 0.92, 1.1, 1.28, 1.5) if act_rows <= 2 else (0.75, 0.92, 1.1, 1.28)
            base_sizes = tuple(sorted({max(10.0, float(int(round(h_ink * m)))) for m in sz_mults}))
    return sorted({float(int(round(s * sc))) for s in base_sizes}) if abs(bo - bx) > 1e-4 else list(base_sizes)


def _metric_from_cost(cost: float, model: int, n_pix: int) -> float:
    if model == MODEL_EXACT:
        return math.sqrt(max(0.0, cost) / max(1, n_pix))
    return float(cost)


def _compute_positions_0lm(
    pool: list[tuple[float, float, str]],
    model: int,
    n_pix: int,
    margin: float,
) -> tuple[list[PositionInfo], str]:
    if not pool:
        return [], ""
    best_text = pool[0][2]
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    if model == MODEL_EXACT:
        best_rmse = _metric_from_cost(pool[0][1], model, n_pix)
        eff_m = max(float(margin), 0.05 * best_rmse, 0.02)
        tied = [p for p in pool if _metric_from_cost(p[1], model, n_pix) <= best_rmse + eff_m]
        gap = (
            (_metric_from_cost(pool[1][1], model, n_pix) - best_rmse) * 255.0
            if len(pool) > 1
            else 255.0
        )
        for i, ch in enumerate(best_text):
            alts = list(dict.fromkeys(p[2][i] for p in tied if i < len(p[2])))
            is_u = len(alts) > 1
            disp = "□" if is_u else ch
            honest_chars.append(disp)
            positions.append(
                PositionInfo(
                    index=i, best_char=ch, phys_char=ch, display_char=disp,
                    tied_best=max(1, len(alts)), local_gap=round(float(gap), 4),
                    is_uncertain=is_u, credible_set_95=alts[:16],
                )
            )
    else:
        nlls = np.array([p[1] for p in pool], dtype=np.float64)
        probs = np.exp(-np.clip(nlls - nlls[0], 0.0, 80.0))
        probs /= max(1e-12, float(np.sum(probs)))
        cum = np.cumsum(probs)
        k_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
        cred_texts = [pool[i][2] for i in range(min(k_cred, len(pool)))]
        gap = float(nlls[1] - nlls[0]) if len(nlls) > 1 else 10.0
        for i, ch in enumerate(best_text):
            alts = list(dict.fromkeys(t[i] for t in cred_texts if i < len(t)))
            p_pos = float(sum(probs[k] for k in range(len(probs)) if i < len(pool[k][2]) and pool[k][2][i] == ch))
            is_u = len(alts) > 1 or p_pos < 0.80
            disp = "□" if is_u else ch
            honest_chars.append(disp)
            positions.append(
                PositionInfo(
                    index=i, best_char=ch, phys_char=ch, display_char=disp,
                    tied_best=max(1, len(alts)), local_gap=round(gap, 4),
                    is_uncertain=is_u, credible_set_95=alts[:16],
                )
            )
    return positions, "".join(honest_chars)


def _positions_from_ranked(ranked: list[dict[str, Any]], best_text: str, phys_text: str) -> list[PositionInfo]:
    if not ranked or not best_text:
        return []
    same_len = [c for c in ranked if len(str(c["text"])) == len(best_text)] or ranked[:1]
    total_w = sum(max(0.0, float(c.get("prob", 0.0))) for c in same_len) or 1.0
    gap = float(ranked[1]["total_cost"] - ranked[0]["total_cost"]) if len(ranked) > 1 else 10.0
    out: list[PositionInfo] = []
    for i, ch in enumerate(best_text):
        mass: dict[str, float] = {}
        for c in same_len:
            t = str(c["text"])
            if i < len(t):
                mass[t[i]] = mass.get(t[i], 0.0) + max(0.0, float(c.get("prob", 0.0))) / total_w
        items = sorted(mass.items(), key=lambda kv: -kv[1])
        cum = 0.0
        cred: list[str] = []
        for k_ch, p_ch in items:
            cred.append(k_ch)
            cum += p_ch
            if cum >= 0.95:
                break
        is_u = len(cred) > 1 or (items[0][1] < 0.80 if items else True)
        disp = "□" if is_u else ch
        out.append(
            PositionInfo(
                index=i, best_char=ch,
                phys_char=phys_text[i] if i < len(phys_text) else ch,
                display_char=disp, tied_best=max(1, len(cred)),
                local_gap=round(gap, 4), is_uncertain=is_u,
                credible_set_95=cred[:16],
                top=[SlotCandidate(char=k_ch, score=round(float(ranked[0]["phys_cost"]), 4), prob=round(p_ch, 4)) for k_ch, p_ch in items[:6]],
            )
        )
    return out


def _slot_temp(model: int, sigma_obs: float, fit_alpha_rmse: float, excess_nll: float | None) -> float:
    if model == MODEL_EXACT:
        eff_sig = max(0.06, float(sigma_obs), float(fit_alpha_rmse))
        return 2.0 * eff_sig * eff_sig
    return max(1.0, 1.0 + 2.0 * float(excess_nll)) if excess_nll is not None else 1.0


def _merge_cjk_slot_and_seq_positions(
    best_text: str,
    phys_only_text: str,
    ranked: list[dict[str, Any]],
    slot_costs: list[np.ndarray],
    charset: str,
    model: int,
    sigma_obs: float,
    *,
    fit_alpha_rmse: float = 0.0,
    excess_nll: float | None = None,
) -> tuple[list[PositionInfo], str]:
    """Union full-alphabet per-slot posteriors with sequence posteriors to prevent Viterbi prefix collapse."""
    seq_pos = _positions_from_ranked(ranked, best_text, phys_only_text)
    temp_slot = _slot_temp(model, sigma_obs, fit_alpha_rmse, excess_nll)
    c_to_i = {ch: idx for idx, ch in enumerate(charset)}
    out: list[PositionInfo] = []
    honest: list[str] = []
    for t, ch in enumerate(best_text):
        sp = seq_pos[t] if t < len(seq_pos) else PositionInfo(
            index=t, best_char=ch, phys_char=phys_only_text[t] if t < len(phys_only_text) else ch,
            display_char="□", tied_best=len(charset), local_gap=0.0, is_uncertain=True,
        )
        if t < len(slot_costs) and slot_costs[t].size > 0:
            sc_t = slot_costs[t].astype(np.float64)
            probs = np.exp(-np.clip((sc_t - float(sc_t.min())) / temp_slot, 0.0, 80.0))
            probs /= max(1e-12, float(np.sum(probs)))
            order = np.argsort(-probs)
            cum = np.cumsum(probs[order])
            k_slot_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
            slot_cred_top = [charset[int(i)] for i in order[: min(16, k_slot_cred)]]
            ci = c_to_i.get(ch)
            slot_top_p = float(probs[ci]) if ci is not None else 0.0
            is_u = sp.is_uncertain or (k_slot_cred > 1) or (slot_top_p < 0.80)
            tied = max(sp.tied_best, k_slot_cred)
            cred = list(dict.fromkeys(sp.credible_set_95 + slot_cred_top))[:16]
            gap = float(sc_t[int(order[1])] - sc_t[int(order[0])]) if sc_t.size > 1 else sp.local_gap
            top_items = [SlotCandidate(char=charset[int(i)], score=round(float(sc_t[int(i)]), 4), prob=round(float(probs[int(i)]), 4)) for i in order[:6]]
        else:
            is_u, tied, cred, gap, top_items = True, max(sp.tied_best, len(charset)), sp.credible_set_95, sp.local_gap, sp.top
        disp = "□" if is_u else ch
        honest.append(disp)
        out.append(PositionInfo(
            index=t, best_char=ch, phys_char=sp.phys_char, display_char=disp,
            tied_best=tied, local_gap=round(gap, 4), is_uncertain=is_u,
            credible_set_95=cred, top=top_items,
        ))
    return out, "".join(honest)


def _audit_variable_width_positions(
    best_text: str,
    base_positions: list[PositionInfo],
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    advances: np.ndarray,
    grad2: np.ndarray | None,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: int,
    br: int,
    *,
    model: int,
    pert_r: int,
    sigma_obs: float,
    sigma_pos: float,
    subseq: str = "",
    not_substr: str = "",
    full_prefix: str = "",
    full_suffix: str = "",
    fit_alpha_rmse: float = 0.0,
    excess_nll: float | None = None,
    additive: bool = False,
) -> tuple[list[PositionInfo], str]:
    """Fixed-context width-compatible single-position posterior audit to catch K-best prefix collapse."""
    if not best_text:
        return base_positions, ""
    c_to_i = {ch: idx for idx, ch in enumerate(charset)}
    xs_int = sx0 + xs_rel
    ys_int = base_y - br + ys_rel
    h_g, w_g = sprites.shape[1], sprites.shape[2]
    valid_y = (ys_int >= 0) & (ys_int < h_g)
    ys_clip = np.clip(ys_int, 0, h_g - 1)
    n_rows = obs_stack.shape[1]
    n_cols = obs_stack.shape[2]
    var0 = max(1e-6, float(sigma_obs) * float(sigma_obs))
    sp2 = float(sigma_pos) * float(sigma_pos)
    sig2 = max(1e-6, 2.0 * var0)
    temp_slot = _slot_temp(model, sigma_obs, fit_alpha_rmse, excess_nll)
    n_c = len(charset)

    pred_raw: np.ndarray | None = None
    g2_raw: np.ndarray | None = None
    if additive:
        pred_raw = np.zeros((n_rows, n_cols), dtype=np.float32)
        if model == MODEL_CONTINUOUS_PSF and grad2 is not None:
            g2_raw = np.zeros((n_rows, n_cols), dtype=np.float32)
        px_acc = 0.0
        for ch_f in best_text:
            ci_f = c_to_i.get(ch_f)
            if ci_f is None:
                continue
            pf_i = int(round(px_acc))
            for ka in range(n_cols):
                xi_f = int(xs_int[ka]) - pf_i + x_pad
                if 0 <= xi_f < w_g:
                    pred_raw[:, ka] += sprites[ci_f, ys_clip, xi_f] * valid_y
                    if g2_raw is not None and grad2 is not None:
                        g2_raw[:, ka] += grad2[ci_f, ys_clip, xi_f] * valid_y
            px_acc += float(advances[ci_f])

    out: list[PositionInfo] = []
    honest: list[str] = []
    pen_x = 0.0
    for i, ch in enumerate(best_text):
        pos = base_positions[i] if i < len(base_positions) else PositionInfo(
            index=i, best_char=ch, phys_char=ch, display_char="□", tied_best=1, local_gap=0.0, is_uncertain=True,
        )
        ci0 = c_to_i.get(ch)
        if ci0 is None:
            out.append(pos)
            honest.append(pos.display_char)
            continue
        adv_i = float(advances[ci0])
        p_int = int(round(pen_x))
        p_next = int(round(pen_x + adv_i))
        if additive:
            touched = [ka for ka in range(n_cols) if 0 <= int(xs_int[ka]) - p_int + x_pad < w_g]
            k0, k1 = (touched[0], touched[-1] + 1) if touched else (0, 0)
        else:
            k0 = int(np.searchsorted(xs_int, p_int))
            k1 = int(np.searchsorted(xs_int, p_next))
            touched = list(range(k0, min(k1, n_cols)))
        tol_w = max(1.5, 0.25 * adv_i)
        compat = [ci for ci in range(n_c) if abs(float(advances[ci]) - adv_i) <= tol_w]
        if len(compat) < min(n_c, 4):
            compat = sorted(range(n_c), key=lambda ci: abs(float(advances[ci]) - adv_i))[: min(n_c, 4)]
        if subseq or not_substr:
            pre = full_prefix + best_text[:i]
            suf = best_text[i + 1 :] + full_suffix
            filt = []
            for ci in compat:
                cand_full = pre + charset[ci] + suf
                if subseq and not _is_subseq(subseq, cand_full):
                    continue
                if not_substr and not_substr in cand_full:
                    continue
                filt.append(ci)
            if filt:
                compat = filt
        if ci0 not in compat:
            compat.append(ci0)
        pen_x += adv_i

        if not touched or not compat:
            is_u = pos.is_uncertain or (len(compat) > 1)
            tied = max(pos.tied_best, len(compat))
            disp = "□" if is_u else ch
            honest.append(disp)
            out.append(PositionInfo(
                index=i, best_char=ch, phys_char=pos.phys_char, display_char=disp,
                tied_best=tied, local_gap=pos.local_gap, is_uncertain=is_u,
                credible_set_95=(list(dict.fromkeys(pos.credible_set_95 + [charset[c] for c in compat[:16]]))[:16]),
                top=pos.top,
            ))
            continue

        comp_a = np.asarray(compat, dtype=np.int32)
        costs = np.zeros(comp_a.size, dtype=np.float64)
        for ka in touched:
            xi = int(xs_int[ka]) - p_int + x_pad
            o_col = obs_stack[:, :, ka]  # (M, R)
            if additive and pred_raw is not None:
                if 0 <= xi < w_g:
                    own_a = sprites[ci0, ys_clip, xi] * valid_y
                    bg_a = pred_raw[:, ka] - own_a
                    vals = np.clip(bg_a[None, :] + sprites[comp_a][:, ys_clip, xi] * valid_y[None, :], 0.0, 1.0)
                    if model == MODEL_CONTINUOUS_PSF:
                        own_g = (grad2[ci0, ys_clip, xi] * valid_y) if grad2 is not None else 0.0
                        bg_g = (g2_raw[:, ka] - own_g) if g2_raw is not None else 0.0
                        g2v = (bg_g[None, :] + grad2[comp_a][:, ys_clip, xi] * valid_y[None, :]) if grad2 is not None else np.zeros_like(vals)
                else:
                    vals = np.clip(np.broadcast_to(pred_raw[:, ka][None, :], (comp_a.size, n_rows)), 0.0, 1.0)
                    g2v = np.zeros_like(vals)
                diff = vals[:, None, :] - o_col[None, :, :]
                if model == MODEL_EXACT:
                    costs += np.sum(diff * diff, axis=(1, 2))
                elif model == MODEL_CONTINUOUS_PSF:
                    var = np.maximum(1e-6, var0 + sp2 * g2v)
                    costs += np.sum(0.5 * ((diff * diff) / var[:, None, :] + np.log(2.0 * math.pi * var[:, None, :])), axis=(1, 2))
                else:
                    costs += np.sum((diff * diff) / sig2, axis=(1, 2))
            elif model == MODEL_EXACT:
                if 0 <= xi < w_g:
                    vals = sprites[comp_a][:, ys_clip, xi] * valid_y[None, :]  # (K, R)
                else:
                    vals = np.zeros((comp_a.size, n_rows), dtype=np.float32)
                diff = vals[:, None, :] - o_col[None, :, :]
                costs += np.sum(diff * diff, axis=(1, 2))
            elif model == MODEL_CONTINUOUS_PSF:
                if 0 <= xi < w_g:
                    vals = sprites[comp_a][:, ys_clip, xi] * valid_y[None, :]
                    g2v = (grad2[comp_a][:, ys_clip, xi] * valid_y[None, :]) if grad2 is not None else np.zeros_like(vals)
                else:
                    vals = np.zeros((comp_a.size, n_rows), dtype=np.float32)
                    g2v = np.zeros((comp_a.size, n_rows), dtype=np.float32)
                var = np.maximum(1e-6, var0 + sp2 * g2v)
                diff = vals[:, None, :] - o_col[None, :, :]
                costs += np.sum(0.5 * ((diff * diff) / var[:, None, :] + np.log(2.0 * math.pi * var[:, None, :])), axis=(1, 2))
            else:
                pr = max(0, pert_r)
                w_cnt = (2 * pr + 1) * (2 * pr + 1)
                win_v = np.zeros((comp_a.size, n_rows, w_cnt), dtype=np.float32)
                idx_w = 0
                for dy in range(-pr, pr + 1):
                    y_d = ys_int + dy
                    vy = (y_d >= 0) & (y_d < h_g)
                    yc = np.clip(y_d, 0, h_g - 1)
                    for dx in range(-pr, pr + 1):
                        xx = xi + dx
                        if 0 <= xx < w_g:
                            win_v[:, :, idx_w] = sprites[comp_a][:, yc, xx] * vy[None, :]
                        idx_w += 1
                # (K, M, R, W)
                d2 = -((win_v[:, None, :, :] - o_col[None, :, :, None]) ** 2) / sig2
                mx = np.max(d2, axis=3)
                lse = mx + np.log(np.mean(np.exp(d2 - mx[:, :, :, None]), axis=3))
                costs += -np.sum(lse, axis=(1, 2))

        probs = np.exp(-np.clip((costs - float(costs.min())) / temp_slot, 0.0, 80.0))
        probs /= max(1e-12, float(np.sum(probs)))
        order = np.argsort(-probs)
        cum = np.cumsum(probs[order])
        k_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
        local_cred = [charset[int(comp_a[int(j)])] for j in order[: min(16, k_cred)]]
        loc_idx = compat.index(ci0)
        local_top_p = float(probs[loc_idx])
        is_u = pos.is_uncertain or (k_cred > 1) or (local_top_p < 0.80)
        tied = max(pos.tied_best, k_cred)
        disp = "□" if is_u else ch
        honest.append(disp)
        out.append(PositionInfo(
            index=i, best_char=ch, phys_char=pos.phys_char, display_char=disp,
            tied_best=tied, local_gap=round(float(costs[int(order[1])] - costs[int(order[0])]) if costs.size > 1 else pos.local_gap, 4),
            is_uncertain=is_u,
            credible_set_95=list(dict.fromkeys(pos.credible_set_95 + local_cred))[:16],
            top=[SlotCandidate(char=charset[int(comp_a[int(j)])], score=round(float(costs[int(j)]), 4), prob=round(float(probs[int(j)]), 4)) for j in order[:6]],
        ))
    return out, "".join(honest)


def solve_proportional_lattice(
    targets: list[np.ndarray],
    spec: DegradationSpec,
    *,
    charset: str,
    font_paths: list[Path] | None = None,
    size: float | None = None,
    sizes: list[int] | None = None,
    calibration: dict[str, Any] | None = None,
    lang: str = "en",
    lm_weight: float = 0.0,
    beam_width: int = 32,
    margin: float = 0.0,
    min_gap: float = 0.5,
    subseq: str = "",
    not_substr: str = "",
    prefix: str = "",
    suffix: str = "",
    accept_partial_subseq: bool = False,
    rescorer: SentenceRescorer | None = None,
    phys_gate: float | None = None,
    likelihood_model: str | int | None = None,
    native_grid: NativeGrid | None = None,
    _allow_trie: bool = True,
) -> tuple[RegionResult, dict[str, Any]]:
    """Unified Rust-accelerated proportional-font decoder (exact, continuous_psf, gmm_exact, box_hist)."""
    if not targets:
        raise ValueError("targets must contain at least one frame")
    if not charset:
        raise ValueError("charset cannot be empty")
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape[:2]
    bx, by = (4.0, 4.0) if spec.kind == "pixel_scatter" else (float(spec.block_x), float(spec.block_y))

    is_blur = spec.kind == "gaussian_blur"
    blur_sig = max(0.5, float(spec.sigma_x)) if is_blur else 0.0
    is_mean_pert = spec.kind == "jittered_mean"
    use_box_mean = spec.kind in ("mean_srgb", "mean_linear", "jittered_mean")
    use_linear_conv = use_box_mean or is_blur
    is_gmm_spec = (
        (spec.kind == "stochastic_point" and 0.0 < float(spec.jitter_radius) < min(bx, by) * 0.5)
        or spec.kind in ("jittered_mean", "pixel_scatter")
    )
    is_full_block_stoch = (
        spec.kind == "stochastic_point"
        and not is_gmm_spec
        and len(norm_targets) > 1
        and likelihood_model is None
    )

    if likelihood_model in (MODEL_CONTINUOUS_PSF, "continuous_psf"):
        model = MODEL_CONTINUOUS_PSF
    elif likelihood_model in (MODEL_GMM_EXACT, "gmm_exact") or is_gmm_spec or is_full_block_stoch:
        model = MODEL_GMM_EXACT
    else:
        model = MODEL_EXACT

    if is_full_block_stoch:
        pert_r = min(6, max(1, int(round(min(bx, by) * 0.45))))
    elif is_mean_pert:
        pert_r = max(1, int(math.ceil(spec.jitter_radius if spec.jitter_radius > 0 else 2.0)))
    elif spec.kind == "pixel_scatter":
        pert_r = max(1, int(spec.scatter_radius if spec.scatter_radius > 0 else 2))
    elif model == MODEL_GMM_EXACT:
        pert_r = max(1, int(math.ceil(spec.jitter_radius if spec.jitter_radius > 0 else 1.0)))
    else:
        pert_r = 0

    if model == MODEL_CONTINUOUS_PSF:
        sigma_obs, sigma_pos = default_psf_sigmas(spec, auto_escalated=True)
    elif is_full_block_stoch:
        sigma_obs = max(0.08, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0)
        sigma_pos = 0.0
    else:
        sigma_obs = max(0.04, (float(spec.noise_std) / (3.0 if is_mean_pert else 1.0) + 0.6 * float(spec.dither_bound)) / 255.0)
        sigma_pos = 0.0

    # Prepare candidate NativeGrids
    if native_grid is not None:
        obs_alphas = native_grid.obs_alphas
        xs_rel, ys_rel = native_grid.xs_rel, native_grid.ys_rel
        cand_grids = [native_grid]
    elif calibration is not None and calibration.get("native_grid") is not None:
        ng: NativeGrid = calibration["native_grid"]
        obs_alphas = ng.obs_alphas
        xs_rel, ys_rel = ng.xs_rel, ng.ys_rel
        cand_grids = [ng]
    elif is_blur:
        ng_b, obs_alphas, xs_rel, ys_rel = _extract_blur_alpha_grid(norm_targets, spec)
        cand_grids = [ng_b]
    else:
        cand_grids, obs_alphas, xs_rel, ys_rel = _candidate_grids_for_spec(
            targets, spec, bx, size, allow_alt=(model == MODEL_EXACT or model == MODEL_CONTINUOUS_PSF)
        )
        if is_mean_pert or spec.kind == "pixel_scatter":
            cand_grids = [_make_uniform_grid(obs_alphas, bx, by, xs_rel, ys_rel, bx)]

    obs_alpha = obs_alphas[0]
    obs_stack = np.stack(obs_alphas, axis=0).astype(np.float32)
    n_pix = max(1, int(obs_alpha.size))
    h_blk, obs_bits, n_active = _empirical_bit_budget(obs_alpha)
    use_grad2 = model == MODEL_CONTINUOUS_PSF
    native_ok = has_native_core()
    cmap = {ch: i for i, ch in enumerate(charset)}
    subseq_ids = [cmap[ch] for ch in subseq if ch in cmap] if subseq else []
    prefix_ids = [cmap[ch] for ch in prefix if ch in cmap] if prefix else []
    suffix_ids = [cmap[ch] for ch in suffix if ch in cmap] if suffix else []
    kmp_np = _kmp_table_np(not_substr, charset) if not_substr else None

    use_rescorer = rescorer if rescorer is not None else build_rescorer(lm_weight=lm_weight, charset=charset)
    en_trie_cand = (
        build_en_word_trie(charset, max_words=5000)
        if (
            _allow_trie
            and model == MODEL_EXACT
            and lang in ("en", "auto")
            and lm_weight > 0.0
            and not isinstance(use_rescorer, NullRescorer)
            and not subseq
            and not not_substr
            and not is_full_block_stoch
            and not accept_partial_subseq
        )
        else None
    )
    en_trie = en_trie_cand if use_linear_conv else None
    if en_trie is not None:
        sig_t = 0.015 if use_box_mean else 0.010
        trie_lm_scale = float(lm_weight) * 2.0 * (sig_t * sig_t)
    else:
        trie_lm_scale = 0.0
    uni_arr: np.ndarray | None = None
    in_dp_lm_w = 0.0
    if en_trie is None and lm_weight > 0.0 and not isinstance(use_rescorer, NullRescorer) and model != MODEL_EXACT:
        lm_u = LanguageModel(lang if lang in ("zh", "en", "mixed", "auto") else "en")
        uni_arr = np.array([lm_u.unigram_logp(ch) for ch in charset], dtype=np.float32)
        in_dp_lm_w = lm_weight * 0.1

    sprite_cache: dict[tuple[str, float, bool, float, RenderParams, str], tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int]] = {}

    def _get_sprites(
        fp_p: Path,
        sz_p: float,
        nh_p: bool,
        bo_p: float,
        rp: RenderParams = RenderParams(),
        backend: str = "freetype",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int]:
        key = (str(fp_p.resolve()), float(sz_p), bool(nh_p), float(bo_p), rp, backend)
        hit = sprite_cache.get(key)
        if hit is not None:
            return hit
        bm = None
        if use_box_mean:
            bh_p = max(1, int(round(bo_p if abs(bo_p - bx) > 1e-4 else by)))
            bw_p = max(1, int(round(bo_p)))
            bm = (bh_p, bw_p)
        res = render_sprite_bank(
            fp_p, sz_p, charset, no_hint=nh_p, backend=backend, params=rp,
            box_mean=bm, blur_sigma=blur_sig, compute_grad2=use_grad2,
        )
        sprite_cache[key] = res
        return res

    # Build candidate configs: (fp, sz, nh, grid, sx_grid, br_grid)
    cfg_specs: list[tuple[Path, float, bool, NativeGrid, list[int], list[int] | None]] = []
    if calibration is not None and calibration.get("top_cals"):
        short_cal = int(calibration.get("n_cols", 99)) <= 10
        seen_c: set[tuple[str, float, bool, float]] = set()
        for idx_tc, tc in enumerate(calibration["top_cals"][:6]):
            fp_tc = Path(tc["font_path"])
            sz_tc = float(tc["size"])
            nh_tc = bool(tc.get("no_hint", True))
            bo_tc = float(tc.get("b_orig", bx))
            g_tc = tc.get("native_grid") or _make_uniform_grid(obs_alphas, bx, by, xs_rel, ys_rel, bo_tc)
            sx_tc = int(round(float(tc["sx0"])))
            sx_g = list(range(max(0, sx_tc - 3), sx_tc + 4))
            sz_list = [v for v in (sz_tc - 1.0, sz_tc, sz_tc + 1.0) if v >= 12.0] if (size is None and short_cal and idx_tc < 3) else [sz_tc]
            for sz_v in sz_list:
                kc = (str(fp_tc.resolve()), sz_v, nh_tc, bo_tc)
                if kc not in seen_c:
                    seen_c.add(kc)
                    cfg_specs.append((fp_tc, sz_v, nh_tc, g_tc, sx_g, None))
    elif calibration is not None:
        fp_c = Path(calibration["font_path"])
        sz_c = float(calibration["size"])
        nh_c = bool(calibration.get("no_hint", True))
        bo_c = float(calibration.get("b_orig", bx))
        g_c = calibration.get("native_grid") or _make_uniform_grid(obs_alphas, bx, by, xs_rel, ys_rel, bo_c)
        sx_c = int(round(float(calibration["sx0"])))
        bo_i = max(1, int(round(bo_c)))
        sx_set: set[int] = set(range(max(0, sx_c - 2), sx_c + 3))
        if calibration.get("free_baseline"):
            shifts = {-bo_i, bo_i}
            if calibration.get("sx_shift"):
                shifts.add(int(round(float(calibration["sx_shift"]))))
            for delta_b in shifts:
                base_sx = sx_c + delta_b
                if base_sx >= -2:
                    sx_set.update(range(max(0, base_sx - 2), base_sx + 3))
        br_c = calibration.get("base_rel")
        br_g = None if (br_c is None or calibration.get("free_baseline")) else [int(round(float(br_c) + d)) for d in (-2, -1, 0, 1, 2)]
        cfg_specs.append((fp_c, sz_c, nh_c, g_c, sorted(sx_set), br_g))
    else:
        cand_fonts = list(font_paths) if font_paths else list_proportional_fonts(charset=charset)
        for g_cand in cand_grids:
            bo = _grid_step(g_cand, bx)
            if is_blur:
                act_rows_b = np.where(obs_alpha.max(axis=1) > 0.08)[0]
                act_cols_b = np.where(obs_alpha.max(axis=0) > 0.08)[0]
                y0_b = int(ys_rel[act_rows_b[0]]) if act_rows_b.size else 0
                y1_b = int(ys_rel[act_rows_b[-1]]) if act_rows_b.size else h
                x0_b = int(xs_rel[act_cols_b[0]]) if act_cols_b.size else 0
                if size is not None:
                    cand_sizes = [float(size)]
                elif sizes is not None:
                    cand_sizes = [float(s) for s in sizes]
                else:
                    h_b = max(12.0, float(y1_b - y0_b) - 1.5 * blur_sig)
                    cand_sizes = sorted({max(10.0, float(int(round(h_b * m)))) for m in (0.85, 1.0, 1.15, 1.3)})
                bm_b = max(4, int(round(max(1.0, blur_sig) * 3.0)))
                sx_g_i = list(range(-x0_b - bm_b // 2, -x0_b + bm_b // 2 + 4, 2))
                br_est = int(round(y0_b + (y1_b - y0_b) * 0.78))
                br_g_i: list[int] | None = list(range(max(2, br_est - 6), br_est + 7, 2))
            else:
                cand_sizes = _cand_sizes_for_bo(bo, bx, obs_alpha, by, size, sizes, is_diluted=use_box_mean)
                bo_i = max(1, int(round(bo)))
                if use_box_mean:
                    sx_lo = -(bo_i // 2)
                    sx_max = bo_i - (bo_i // 2) + 2
                else:
                    sx_lo = 0
                    sx_max = max(bo_i + 4, int(round(max(cand_sizes) * 0.55)))
                sx_g_i = (
                    list(range(sx_lo, max(sx_lo + 2, sx_max), 2))
                    if (en_trie is not None and use_box_mean)
                    else list(range(sx_lo, max(sx_lo + 2, sx_max)))
                )
                br_g_i = None
            for fp in cand_fonts:
                nh_opts = (False,) if use_box_mean else ((True, False) if fp.suffix.lower() == ".otf" else (False,))
                for nh in nh_opts:
                    for sz in cand_sizes:
                        cfg_specs.append((fp, sz, nh, g_cand, sx_g_i, br_g_i))

    has_desc = any(ch in "gjpqyQ,_;" for ch in charset)

    def _build_pairs(
        obs_sub: np.ndarray,
        g_cur: NativeGrid,
        sp: np.ndarray,
        adv: np.ndarray,
        hg: int,
        wg: int,
        by_g: int,
        xp_g: int,
        sz_v: float,
        sx_grid: list[int],
        br_grid: list[int] | None,
        max_pairs: int,
    ) -> list[tuple[int, int]]:
        br_lo = max(2, int(round(sz_v * 0.25)))
        br_hi = max(br_lo + 1, int(round(sz_v * 0.90)))
        if use_box_mean:
            bo_b = _grid_step(g_cur, bx)
            bh_b = max(1, int(round(bo_b if abs(bo_b - bx) > 1e-4 else by)))
            br_hi += bh_b // 2
        cand_brs = br_grid if br_grid is not None else _filter_brs(
            obs_sub, sp, g_cur.ys_rel, by_g, hg, list(range(br_lo, br_hi + 1)),
            pert_r=pert_r, check_blank=(model == MODEL_EXACT and not use_linear_conv), has_descenders=has_desc,
            diluted=use_box_mean,
        )
        sx_arr = np.array(sx_grid, dtype=np.int32)
        sx_center = float(sx_arr[sx_arr.size // 2]) if sx_arr.size else 0.0
        br_center = sz_v * 0.65
        min_adv_i = max(1, int(round(float(np.min(adv)))))
        has_c1 = (not is_blur) and (not is_full_block_stoch) and obs_sub.shape[1] >= 2 and float(obs_sub[:, 1].max()) > 0.1 and float(obs_sub[:, 0].max()) <= 0.06
        c1_v = obs_sub[:, 1] if has_c1 else None
        pairs: list[tuple[float, float, float, int, int]] = []
        for br_i in cand_brs:
            if c1_v is not None and sx_arr.size > 0:
                ys_i = by_g - br_i + g_cur.ys_rel
                errs = _c1_err_vec(sp, ys_i, hg, wg, sx_arr, xp_g, c1_v, pert_r, overshoot_only=use_linear_conv)
                thr = 0.08 if model == MODEL_EXACT else 0.12
                keep = np.where((errs < thr) | (sx_arr >= min_adv_i))[0]
                if keep.size == 0:
                    keep = np.argsort(errs)[: min(6 if model != MODEL_EXACT else 4, errs.size)]
                for ki in keep:
                    sx_i = int(sx_arr[ki])
                    ev = 0.0 if sx_i >= min_adv_i else round(float(errs[ki]), 3)
                    sd = abs(float(sx_i) - sx_center) if calibration is not None else 0.0
                    pairs.append((ev, sd, abs(float(br_i) - br_center), sx_i, br_i))
            else:
                for sx_i in sx_arr:
                    sd = abs(float(sx_i) - sx_center) if calibration is not None else 0.0
                    pairs.append((0.0, sd, abs(float(br_i) - br_center), int(sx_i), br_i))
        pairs.sort()
        return [(p[3], p[4]) for p in _interleave_c1_pairs(pairs, max_pairs)]

    blur_bm_w = max(4, int(round(max(1.0, blur_sig) * 3.0))) if is_blur else 0
    s1_thr = 24 if model == MODEL_EXACT else 12
    unique_fg_count = len({(item[0].resolve(), item[2], item[3].label) for item in cfg_specs})
    run_s1 = calibration is None and len(cfg_specs) > s1_thr and not (en_trie is not None and unique_fg_count <= 10)
    if run_s1:
        screen_cols = min(obs_alpha.shape[1], 14)
        is_prefix = screen_cols < obs_alpha.shape[1]
        sc_stack = obs_stack[:, :, :screen_cols]
        by_fg: dict[tuple[Path, bool, str], list[tuple[Path, float, bool, NativeGrid, list[int], list[int] | None]]] = {}
        for item in cfg_specs:
            by_fg.setdefault((item[0].resolve(), item[2], item[3].label), []).append(item)
        s1_cap = 32 if (en_trie is not None and not use_box_mean) else (64 if native_ok else 10)
        s1_rank: list[tuple[float, int, tuple[Path, bool, str]]] = []
        hit_thr = (0.008 * 0.008 * sc_stack[0].size) if model == MODEL_EXACT else 0.5
        for key_fg, grp in by_fg.items():
            rep_grp = [grp[0], grp[1], grp[-1]] if len(grp) >= 4 else grp
            best_g = INF_COST
            best_sx = 0
            for fp_s, sz_s, nh_s, g_s, sx_g_s, br_g_s in rep_grp:
                bo_s = _grid_step(g_s, bx)
                sp_s, adv_s, g2_s, hg_s, wg_s, by_s, xp_s = _get_sprites(fp_s, sz_s, nh_s, bo_s)
                sc_xr = g_s.xs_rel[:screen_cols]
                g_sub = NativeGrid(
                    obs_alphas=[sc_stack[0]], xs_rel=sc_xr, ys_rel=g_s.ys_rel,
                    xs_nat=sc_xr, ys_nat=g_s.ys_rel, scale_x=g_s.scale_x, scale_y=g_s.scale_y,
                    b_lo=g_s.b_lo, b_hi=g_s.b_hi, is_alternating=g_s.is_alternating, edge_resid=g_s.edge_resid, label=g_s.label,
                )
                ep = _build_pairs(sc_stack[0], g_sub, sp_s, adv_s, hg_s, wg_s, by_s, xp_s, sz_s, sx_g_s, br_g_s, s1_cap)
                if not ep:
                    continue
                sx_a = np.array([p[0] for p in ep], dtype=np.int32)
                br_a = np.array([p[1] for p in ep], dtype=np.int32)
                bm_w_s = blur_bm_w if is_blur else (max(1, int(round(bo_s))) if use_box_mean else 0)
                if en_trie is not None:
                    scores = dp_trie_batch_score(
                        sc_stack, sc_xr, g_s.ys_rel, sp_s, adv_s, by_s, xp_s, sx_a, br_a, en_trie,
                        grad2=g2_s, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                        q=2, open_right=is_prefix, lm_scale=trie_lm_scale, box_mean_w=bm_w_s, beam_k=20,
                    )
                else:
                    scores = dp_batch_score(
                        sc_stack, sc_xr, g_s.ys_rel, sp_s, adv_s, by_s, xp_s, sx_a, br_a,
                        grad2=g2_s, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                        q=2, open_right=is_prefix, box_mean_w=bm_w_s, beam_k=(8 if use_linear_conv else 12),
                    )
                bi = int(np.argmin(scores))
                val = float(scores[bi])
                if val < best_g:
                    best_g = val
                    best_sx = int(sx_a[bi])
                if model == MODEL_EXACT and best_g < hit_thr:
                    break
            s1_rank.append((best_g, best_sx, key_fg))
        s1_rank.sort(key=lambda t: t[0])
        keep_k = 4 if (model != MODEL_EXACT and len(cfg_specs) <= 36) else 6
        new_cfgs: list[tuple[Path, float, bool, NativeGrid, list[int], list[int] | None]] = []
        for r_s1, sx_s1, key_fg in s1_rank[:keep_k]:
            for fp_s, sz_s, nh_s, g_s, sx_g_s, br_g_s in by_fg[key_fg]:
                use_sx = list(range(max(0, sx_s1 - 3), sx_s1 + 4)) if (model == MODEL_EXACT and r_s1 <= hit_thr) else sx_g_s
                new_cfgs.append((fp_s, sz_s, nh_s, g_s, use_sx, br_g_s))
        cfg_specs = new_cfgs

    # Stage 2: batched full-line scoring across surviving configs
    coarse_q = 2 if (use_linear_conv or en_trie is not None) else (4 if obs_alpha.shape[1] > 16 else 2)
    s2_cap = 48 if (en_trie is not None and not use_box_mean) else (256 if (native_ok and len(cfg_specs) <= 16 and model == MODEL_EXACT) else (64 if native_ok else 20))
    best_cost = INF_COST
    best_by_font: dict[tuple[str, float], tuple[float, dict[str, Any]]] = {}
    stoch_top_pairs: list[tuple[int, int]] = []
    fp0, sz0, nh0, g0, sx0_l, _ = cfg_specs[0]
    best_cfg: dict[str, Any] = {
        "font_path": str(fp0),
        "size": int(sz0) if float(sz0).is_integer() else sz0,
        "no_hint": nh0,
        "b_orig": _grid_step(g0, bx),
        "native_grid": g0,
        "sx0": float(sx0_l[0]),
        "base_rel": float(round(sz0 * 0.72)),
    }

    for fp, sz, nh, g_cur, sx_g, br_g in cfg_specs:
        bo = _grid_step(g_cur, bx)
        sp, adv, g2, hg, wg, by_g, xp_g = _get_sprites(fp, sz, nh, bo)
        ep = _build_pairs(obs_alpha, g_cur, sp, adv, hg, wg, by_g, xp_g, sz, sx_g, br_g, s2_cap)
        if not ep:
            continue
        sx_a = np.array([p[0] for p in ep], dtype=np.int32)
        br_a = np.array([p[1] for p in ep], dtype=np.int32)
        bm_w_2 = blur_bm_w if is_blur else (max(1, int(round(bo))) if use_box_mean else 0)
        if en_trie is not None:
            scores = dp_trie_batch_score(
                obs_stack, g_cur.xs_rel, g_cur.ys_rel, sp, adv, by_g, xp_g, sx_a, br_a, en_trie,
                grad2=g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                q=coarse_q, lm_scale=trie_lm_scale, box_mean_w=bm_w_2, beam_k=24,
            )
        else:
            scores = dp_batch_score(
                obs_stack, g_cur.xs_rel, g_cur.ys_rel, sp, adv, by_g, xp_g, sx_a, br_a,
                grad2=g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                q=coarse_q, box_mean_w=bm_w_2, beam_k=(10 if use_linear_conv else 16),
            )
        bi = int(np.argmin(scores))
        sc_val = float(scores[bi])
        if sc_val >= INF_COST * 0.5:
            continue
        metric_val = _metric_from_cost(sc_val, model, n_pix)
        cfg_d = {
            "font_path": str(fp),
            "size": int(sz) if float(sz).is_integer() else sz,
            "no_hint": nh,
            "b_orig": float(bo),
            "native_grid": g_cur,
            "sx0": float(sx_a[bi]),
            "base_rel": float(br_a[bi]),
            "score": float(metric_val),
        }
        fk = (str(fp.resolve()), float(bo))
        prev_f = best_by_font.get(fk)
        if prev_f is None or metric_val < prev_f[0]:
            best_by_font[fk] = (metric_val, cfg_d)
        if sc_val < best_cost - 1e-6 or (abs(sc_val - best_cost) <= 1e-6 and abs(float(sx_a[bi])) < abs(float(best_cfg["sx0"]))):
            best_cost = sc_val
            best_cfg = cfg_d
            if is_full_block_stoch:
                picked: list[tuple[int, int]] = []
                ord_s = np.argsort(scores)
                for idx_s in ord_s:
                    pair_s = (int(sx_a[idx_s]), int(br_a[idx_s]))
                    if all(abs(pair_s[0] - p[0]) >= 2 for p in picked):
                        picked.append(pair_s)
                        if len(picked) >= 8:
                            break
                for idx_s in ord_s:
                    if len(picked) >= 8:
                        break
                    pair_s = (int(sx_a[idx_s]), int(br_a[idx_s]))
                    if pair_s not in picked:
                        picked.append(pair_s)
                stoch_top_pairs = picked

    # Fine refinement around winning config (size ±1, sx0 ±1, br ±1, plus no_hint=True check on non-OTF)
    win_fp = Path(best_cfg["font_path"])
    win_sz = float(best_cfg["size"])
    win_nh = bool(best_cfg["no_hint"])
    win_g: NativeGrid = best_cfg["native_grid"]
    win_bo = float(best_cfg["b_orig"])
    c_sx = int(round(float(best_cfg["sx0"])))
    c_br = int(round(float(best_cfg["base_rel"])))
    bm_w_win = blur_bm_w if is_blur else (max(1, int(round(win_bo))) if use_box_mean else 0)
    sx_lo_r = (c_sx - 4) if is_blur else (-(bm_w_win // 2) if use_box_mean else 0)
    sx_lim = (c_sx + 5) if is_blur else ((bm_w_win - (bm_w_win // 2) + 2) if use_box_mean else max(int(round(win_bo)) + 4, c_sx + 4))
    sz_deltas = (-2.0, -1.0, 0.0, 1.0, 2.0) if use_box_mean else (-1.0, 0.0, 1.0)
    refine_sizes = [v for v in (win_sz + d for d in sz_deltas) if v >= 10.0] if size is None else [win_sz]
    r_pairs = [
        (c_sx + ds, c_br + db)
        for ds in (-1, 0, 1)
        for db in (-1, 0, 1)
        if sx_lo_r <= c_sx + ds < sx_lim and c_br + db >= 2
    ]
    if r_pairs:
        ref_q = 2 if (use_linear_conv or en_trie is not None) else 4
        if en_trie is not None:
            top_refine_cfgs = [v[1] for v in sorted(best_by_font.values(), key=lambda t: t[0])[:5]] or [best_cfg]
            pass1_best: list[tuple[float, dict[str, Any]]] = []
            for rc_d in top_refine_cfgs:
                r_fp = Path(rc_d["font_path"])
                r_sz0 = float(rc_d["size"])
                r_nh = bool(rc_d["no_hint"])
                r_g: NativeGrid = rc_d["native_grid"]
                r_bo = float(rc_d["b_orig"])
                rsx0 = int(round(float(rc_d["sx0"])))
                rbr0 = int(round(float(rc_d["base_rel"])))
                rbm_w = blur_bm_w if is_blur else (max(1, int(round(r_bo))) if use_box_mean else 0)
                r_sx_lo = (rsx0 - 4) if is_blur else (-(rbm_w // 2) if use_box_mean else 0)
                r_sx_lim = (rsx0 + 5) if is_blur else ((rbm_w - (rbm_w // 2) + 2) if use_box_mean else max(int(round(r_bo)) + 4, rsx0 + 4))
                rp_local = [
                    (rsx0 + ds, rbr0 + db)
                    for ds in (-1, 0, 1)
                    for db in (-1, 0, 1)
                    if r_sx_lo <= rsx0 + ds < r_sx_lim and rbr0 + db >= 2
                ]
                if not rp_local:
                    continue
                rsx_u = np.array([p[0] for p in rp_local], dtype=np.int32)
                rbr_u = np.array([p[1] for p in rp_local], dtype=np.int32)
                sp_r, adv_r, g2_r, _, _, by_r, xp_r = _get_sprites(r_fp, r_sz0, r_nh, r_bo)
                sc_r = dp_trie_batch_score(
                    obs_stack, r_g.xs_rel, r_g.ys_rel, sp_r, adv_r, by_r, xp_r, rsx_u, rbr_u, en_trie,
                    grad2=g2_r, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                    q=ref_q, lm_scale=trie_lm_scale, box_mean_w=rbm_w, beam_k=64,
                )
                bi = int(np.argmin(sc_r))
                sc_ri = float(sc_r[bi])
                upd_d = {
                    **rc_d,
                    "size": int(r_sz0) if float(r_sz0).is_integer() else float(r_sz0),
                    "sx0": float(rsx_u[bi]),
                    "base_rel": float(rbr_u[bi]),
                    "score": float(_metric_from_cost(sc_ri, model, n_pix)),
                }
                pass1_best.append((sc_ri, upd_d))
                if sc_ri < best_cost - 1e-6 or (abs(sc_ri - best_cost) <= 1e-6 and abs(float(rsx_u[bi])) < abs(float(best_cfg["sx0"]))):
                    best_cost = sc_ri
                    best_cfg = upd_d
            if size is None and pass1_best:
                pass1_best.sort(key=lambda t: t[0])
                for _, rc_d in pass1_best[:2]:
                    r_fp = Path(rc_d["font_path"])
                    r_sz0 = float(rc_d["size"])
                    r_nh = bool(rc_d["no_hint"])
                    r_g = rc_d["native_grid"]
                    r_bo = float(rc_d["b_orig"])
                    rsx0 = int(round(float(rc_d["sx0"])))
                    rbr0 = int(round(float(rc_d["base_rel"])))
                    rbm_w = blur_bm_w if is_blur else (max(1, int(round(r_bo))) if use_box_mean else 0)
                    r_sx_lo = (rsx0 - 4) if is_blur else (-(rbm_w // 2) if use_box_mean else 0)
                    r_sx_lim = (rsx0 + 5) if is_blur else ((rbm_w - (rbm_w // 2) + 2) if use_box_mean else max(int(round(r_bo)) + 4, rsx0 + 4))
                    rp_local = [
                        (rsx0 + ds, rbr0 + db)
                        for ds in (-1, 0, 1)
                        for db in (-1, 0, 1)
                        if r_sx_lo <= rsx0 + ds < r_sx_lim and rbr0 + db >= 2
                    ]
                    if not rp_local:
                        continue
                    rsx_u = np.array([p[0] for p in rp_local], dtype=np.int32)
                    rbr_u = np.array([p[1] for p in rp_local], dtype=np.int32)
                    for r_sz in [v for v in (r_sz0 - 1.0, r_sz0 + 1.0) if v >= 10.0]:
                        sp_r, adv_r, g2_r, _, _, by_r, xp_r = _get_sprites(r_fp, r_sz, r_nh, r_bo)
                        sc_r = dp_trie_batch_score(
                            obs_stack, r_g.xs_rel, r_g.ys_rel, sp_r, adv_r, by_r, xp_r, rsx_u, rbr_u, en_trie,
                            grad2=g2_r, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                            q=ref_q, lm_scale=trie_lm_scale, box_mean_w=rbm_w, beam_k=64,
                        )
                        bi = int(np.argmin(sc_r))
                        sc_ri = float(sc_r[bi])
                        if sc_ri < best_cost - 1e-6 or (abs(sc_ri - best_cost) <= 1e-6 and abs(float(rsx_u[bi])) < abs(float(best_cfg["sx0"]))):
                            best_cost = sc_ri
                            best_cfg = {
                                **rc_d,
                                "size": int(r_sz) if float(r_sz).is_integer() else float(r_sz),
                                "sx0": float(rsx_u[bi]),
                                "base_rel": float(rbr_u[bi]),
                                "score": float(_metric_from_cost(best_cost, model, n_pix)),
                            }
            win_fp = Path(best_cfg["font_path"])
            win_sz = float(best_cfg["size"])
            win_nh = bool(best_cfg["no_hint"])
            win_g = best_cfg["native_grid"]
            win_bo = float(best_cfg["b_orig"])
            bm_w_win = blur_bm_w if is_blur else (max(1, int(round(win_bo))) if use_box_mean else 0)
        else:
            r_pairs_wide = (
                [(sx_i, c_br + db) for sx_i in range(sx_lo_r, sx_lim) for db in (-2, -1, 0, 1, 2) if c_br + db >= 2]
                if use_box_mean
                else r_pairs
            )
            for r_sz in refine_sizes:
                use_rp = r_pairs_wide if (use_box_mean and abs(r_sz - win_sz) > 1e-4) else r_pairs
                rsx_u = np.array([p[0] for p in use_rp], dtype=np.int32)
                rbr_u = np.array([p[1] for p in use_rp], dtype=np.int32)
                sp_r, adv_r, g2_r, _, _, by_r, xp_r = _get_sprites(win_fp, r_sz, win_nh, win_bo)
                sc_r = dp_batch_score(
                    obs_stack, win_g.xs_rel, win_g.ys_rel, sp_r, adv_r, by_r, xp_r, rsx_u, rbr_u,
                    grad2=g2_r, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                    q=ref_q, box_mean_w=bm_w_win, beam_k=(12 if use_linear_conv else 20),
                )
                bi = int(np.argmin(sc_r))
                sc_ri = float(sc_r[bi])
                if sc_ri < best_cost - 1e-6 or (abs(sc_ri - best_cost) <= 1e-6 and abs(float(rsx_u[bi])) < abs(float(best_cfg["sx0"]))):
                    best_cost = sc_ri
                    best_cfg = {
                        **best_cfg,
                        "size": int(r_sz) if float(r_sz).is_integer() else float(r_sz),
                        "sx0": float(rsx_u[bi]),
                        "base_rel": float(rbr_u[bi]),
                        "score": float(_metric_from_cost(best_cost, model, n_pix)),
                    }
        if not win_nh and calibration is None:
            sp_nh, adv_nh, g2_nh, _, _, by_nh, xp_nh = _get_sprites(win_fp, float(best_cfg["size"]), True, win_bo)
            if en_trie is not None:
                sc_nh = dp_trie_batch_score(
                    obs_stack, win_g.xs_rel, win_g.ys_rel, sp_nh, adv_nh, by_nh, xp_nh,
                    np.array([int(round(best_cfg["sx0"]))], dtype=np.int32),
                    np.array([int(round(best_cfg["base_rel"]))], dtype=np.int32),
                    en_trie,
                    grad2=g2_nh, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                    q=ref_q, lm_scale=trie_lm_scale, box_mean_w=bm_w_win, beam_k=48,
                )
            else:
                sc_nh = dp_batch_score(
                    obs_stack, win_g.xs_rel, win_g.ys_rel, sp_nh, adv_nh, by_nh, xp_nh,
                    np.array([int(round(best_cfg["sx0"]))], dtype=np.int32),
                    np.array([int(round(best_cfg["base_rel"]))], dtype=np.int32),
                    grad2=g2_nh, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                    q=ref_q, box_mean_w=bm_w_win, beam_k=(12 if use_linear_conv else 20),
                )
            nh_metric = _metric_from_cost(float(sc_nh[0]), model, n_pix)
            cur_metric = _metric_from_cost(best_cost, model, n_pix)
            delta = 0.005 if model == MODEL_EXACT else 0.5
            if nh_metric + delta < cur_metric:
                best_cost = float(sc_nh[0])
                best_cfg["no_hint"] = True
                best_cfg["score"] = float(nh_metric)

    # Optional bounded RenderParams refinement on winning exact fit when rmse > 0.008
    win_rp = calibration.get("render_params", RenderParams()) if (calibration and calibration.get("render_params")) else RenderParams()
    win_backend = str(calibration.get("backend", "freetype")) if calibration else "freetype"
    if model == MODEL_EXACT and calibration is None and not is_blur and en_trie is None:
        cur_rmse = _metric_from_cost(best_cost, MODEL_EXACT, n_pix)
        if cur_rmse > 0.008:
            bm = (max(1, int(round(win_bo if abs(win_bo - bx) > 1e-4 else by))), max(1, int(round(win_bo)))) if use_box_mean else None
            win_rp, win_backend, r_sx, r_br, r_rmse = refine_render_params(
                obs_stack, win_g, win_fp, float(best_cfg["size"]), charset,
                int(round(best_cfg["sx0"])), int(round(best_cfg["base_rel"])),
                no_hint=bool(best_cfg["no_hint"]), best_rmse=cur_rmse, is_cjk=False, box_mean=bm,
            )
            if r_rmse + 0.001 < cur_rmse:
                best_cfg["sx0"] = float(r_sx)
                best_cfg["base_rel"] = float(r_br)
                best_cfg["score"] = float(r_rmse)
                best_cost = r_rmse * r_rmse * n_pix

    best_cfg["render_params"] = win_rp
    best_cfg["backend"] = win_backend
    win_key = (str(win_fp.resolve()), float(win_bo))
    prev_win = best_by_font.get(win_key)
    win_metric = _metric_from_cost(best_cost, model, n_pix)
    if prev_win is None or win_metric < prev_win[0]:
        best_by_font[win_key] = (win_metric, dict(best_cfg))
    best_cfg["top_cals"] = [v[1] for v in sorted(best_by_font.values(), key=lambda t: t[0])[:6]]
    best_cfg["n_cols"] = int(obs_alpha.shape[1])
    best_cfg["n_active"] = int(n_active)

    # Final unified variable-width DFA DP decode
    dp_sp, dp_adv, dp_g2, dp_hg, dp_wg, dp_by, dp_xp = _get_sprites(
        win_fp, float(best_cfg["size"]), bool(best_cfg["no_hint"]), win_bo, win_rp, win_backend
    )
    dp_sx = int(round(float(best_cfg["sx0"])))
    dp_br = int(round(float(best_cfg["base_rel"])))
    top_k = max(32, int(beam_width))
    dp_q = 2 if use_linear_conv else 4
    dp_beam_k = 24 if use_linear_conv else 16
    if en_trie is not None:
        raw_paths = dp_trie_variable_width(
            obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, dp_sx, dp_br, en_trie,
            grad2=dp_g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
            q=dp_q, prefix_ids=prefix_ids, suffix_ids=suffix_ids,
            lm_scale=trie_lm_scale, box_mean_w=bm_w_win, beam_k=160,
            top_k=top_k, max_len=max(16, int(obs_alpha.shape[1]) * 2),
        )
    else:
        raw_paths = dp_variable_width(
            obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, dp_sx, dp_br,
            grad2=dp_g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
            q=dp_q, k_keep=4, subseq_ids=subseq_ids, kmp_table=kmp_np,
            prefix_ids=prefix_ids, suffix_ids=suffix_ids,
            accept_any_subseq=accept_partial_subseq,
            char_unigram=uni_arr, lm_weight=in_dp_lm_w,
            box_mean_w=bm_w_win, beam_k=dp_beam_k,
            top_k=top_k, max_len=max(16, int(obs_alpha.shape[1]) * 2),
        )

    state_pools: dict[int, list[tuple[float, str]]] = {}
    pool_items: list[tuple[float, float, str]] = []
    for tot, phys, ids, ss in raw_paths:
        txt = "".join(charset[i] for i in ids)
        pool_items.append((tot, phys, txt))
        m_val = _metric_from_cost(phys, model, n_pix)
        state_pools.setdefault(ss, []).append((m_val, txt))

    # Ensure every partial subseq state has candidates for cross-line DFA join
    if accept_partial_subseq and subseq_ids:
        for ss_req in range(1, len(subseq_ids) + 1):
            if state_pools.get(ss_req):
                continue
            extra = dp_variable_width(
                obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, dp_sx, dp_br,
                grad2=dp_g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                q=dp_q, k_keep=4, subseq_ids=subseq_ids[:ss_req], kmp_table=kmp_np,
                prefix_ids=prefix_ids, suffix_ids=suffix_ids,
                accept_any_subseq=False,
                char_unigram=uni_arr, lm_weight=in_dp_lm_w,
                box_mean_w=bm_w_win, beam_k=dp_beam_k,
                top_k=16, max_len=max(16, int(obs_alpha.shape[1]) * 2),
            )
            for _t, phys, ids, _ss in extra:
                txt = "".join(charset[i] for i in ids)
                state_pools.setdefault(ss_req, []).append((_metric_from_cost(phys, model, n_pix), txt))

    best_cfg["state_pools"] = state_pools
    best_cfg["model"] = model
    best_cfg["is_mean"] = bool(use_box_mean)
    if model != MODEL_EXACT:
        best_cfg["pert_r"] = int(pert_r)
        best_cfg["sigma_alpha"] = float(sigma_obs)
        best_cfg["sigma_pos"] = float(sigma_pos)

    # Sort pool by raw physical cost; re-score top 32 for linear-conv (additive) or full-block stochastic (2D block histograms)
    pool_items.sort(key=lambda t: t[1])
    used_post_trie = False
    if en_trie is None and en_trie_cand is not None and pool_items:
        char_rmse_pt = _metric_from_cost(pool_items[0][1], MODEL_EXACT, n_pix)
        if char_rmse_pt <= 0.015:
            pt_lm_scale = float(lm_weight) * 2.0 * (0.010 * 0.010)
            t_paths = dp_trie_variable_width(
                obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, dp_sx, dp_br, en_trie_cand,
                grad2=dp_g2, model=MODEL_EXACT, pert_r=0, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                q=dp_q, prefix_ids=prefix_ids, suffix_ids=suffix_ids,
                lm_scale=pt_lm_scale, box_mean_w=0, beam_k=128,
                top_k=top_k, max_len=max(16, int(obs_alpha.shape[1]) * 2),
            )
            if t_paths:
                t_items = [(tot_t, ph_t, "".join(charset[i] for i in ids_t)) for tot_t, ph_t, ids_t, _ in t_paths]
                t_txt = t_items[0][2]
                t_rmse = _metric_from_cost(t_items[0][1], MODEL_EXACT, n_pix)
                char_txt = pool_items[0][2]
                if t_rmse <= max(0.015, 2.0 * char_rmse_pt):
                    nll_t = n_pix * (t_rmse * t_rmse) / (2.0 * 0.010 * 0.010) + float(lm_weight) * en_word_nll(t_txt)
                    nll_c = n_pix * (char_rmse_pt * char_rmse_pt) / (2.0 * 0.010 * 0.010) + float(lm_weight) * len(char_txt) * math.log(max(2, len(charset)))
                    if nll_t < nll_c:
                        pool_items = t_items
                        used_post_trie = True
    if is_full_block_stoch and pool_items:
        cand_pairs_s: list[tuple[int, int]] = []
        for p_s in [(dp_sx, dp_br)] + stoch_top_pairs:
            if p_s not in cand_pairs_s:
                cand_pairs_s.append(p_s)
            if len(cand_pairs_s) >= 8:
                break
        best_stoch: tuple[float, int, int, list[tuple[float, str]]] | None = None
        for sx_t, br_t in cand_pairs_s:
            if (sx_t, br_t) == (dp_sx, dp_br):
                txts_t = [t[2] for t in pool_items[:32]]
            else:
                rp_t = dp_variable_width(
                    obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, sx_t, br_t,
                    grad2=dp_g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                    q=dp_q, k_keep=6, subseq_ids=subseq_ids, kmp_table=kmp_np,
                    prefix_ids=prefix_ids, suffix_ids=suffix_ids,
                    accept_any_subseq=accept_partial_subseq,
                    char_unigram=uni_arr, lm_weight=in_dp_lm_w,
                    box_mean_w=bm_w_win, beam_k=dp_beam_k,
                    top_k=32, max_len=max(16, int(obs_alpha.shape[1]) * 2),
                )
                txts_t = ["".join(charset[i] for i in ids) for _, _, ids, _ in rp_t]
            if not txts_t:
                continue
            resc_t = _rescore_stochastic_canvas_exact(
                txts_t, obs_stack, win_g.xs_rel, win_g.ys_rel,
                dp_sp, dp_adv, dp_by, dp_xp, charset, float(sx_t), float(br_t), spec,
            )
            if resc_t and (best_stoch is None or resc_t[0][0] < best_stoch[0]):
                best_stoch = (resc_t[0][0], sx_t, br_t, resc_t)
        if best_stoch is not None:
            _, dp_sx, dp_br, resc_s = best_stoch
            # Local +-1px alignment refinement on top-16 candidates
            top16_txts = [t for _, t in resc_s[:16]]
            for ds_f in (-1, 0, 1):
                for db_f in (-1, 0, 1):
                    if ds_f == 0 and db_f == 0:
                        continue
                    sx_f, br_f = dp_sx + ds_f, dp_br + db_f
                    if br_f < 2:
                        continue
                    r_f = _rescore_stochastic_canvas_exact(
                        top16_txts, obs_stack, win_g.xs_rel, win_g.ys_rel,
                        dp_sp, dp_adv, dp_by, dp_xp, charset, float(sx_f), float(br_f), spec,
                    )
                    if r_f and r_f[0][0] < resc_s[0][0]:
                        dp_sx, dp_br, resc_s = sx_f, br_f, r_f
            best_cfg["sx0"] = float(dp_sx)
            best_cfg["base_rel"] = float(dp_br)
            resc_s = _polish_stochastic_canvas_exact(
                resc_s, obs_stack, win_g.xs_rel, win_g.ys_rel,
                dp_sp, dp_adv, dp_by, dp_xp, charset, float(dp_sx), float(dp_br), spec,
                prefix=prefix, suffix=suffix, subseq=subseq, not_substr=not_substr,
            )
            pool_items = [(nll_s, nll_s, txt_s) for nll_s, txt_s in resc_s]
    elif model == MODEL_EXACT and use_linear_conv and pool_items:
        rescored: list[tuple[float, float, str]] = []
        for tot_p, _ph_p, txt_p in pool_items[:32]:
            r_true, _ = _render_full_line_alpha(
                txt_p, obs_alpha, dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp,
                charset, float(dp_sx), float(dp_br), win_g.xs_rel, win_g.ys_rel, additive=True,
            )
            phys_true = r_true * r_true * n_pix
            tot_true = (phys_true + trie_lm_scale * en_word_nll(txt_p)) if en_trie is not None else tot_p
            rescored.append((tot_true, phys_true, txt_p))
        rescored.sort(key=lambda t: t[0] if en_trie is not None else t[1])
        pool_items = rescored + pool_items[32:]
    phys_only_text = min(pool_items, key=lambda t: t[1])[2] if pool_items else ""
    notes: list[str] = [
        f"font={win_fp.name}",
        f"size={best_cfg['size']}",
        f"no_hint={bool(best_cfg['no_hint'])}",
        f"sx0={best_cfg['sx0']:.1f}",
        f"base_rel={best_cfg['base_rel']:.1f}",
        f"grid={obs_alpha.shape[0]}x{obs_alpha.shape[1]}",
        f"native_grid={win_g.label}",
        f"likelihood_model={_MODEL_NAMES[model]}",
        f"rescorer={use_rescorer.name}",
        f"native_core={'rust' if native_ok else 'numpy'}",
        f"H_block={h_blk:.2f}b",
        f"obs_bits={obs_bits:.1f}b/{n_active}blk",
        f"charset={len(charset)}",
    ]
    if en_trie is not None or used_post_trie:
        trie_n_w = en_trie["n_words"] if en_trie is not None else en_trie_cand["n_words"]
        notes.append(f"en_word_trie={trie_n_w}")
    if use_box_mean:
        bm_h = max(1, int(round(win_bo if abs(win_bo - bx) > 1e-4 else by)))
        bm_w = max(1, int(round(win_bo)))
        notes.append(f"box_mean={bm_w}x{bm_h}")
    if win_rp != RenderParams():
        notes.append(f"render_params=emb:{win_rp.embolden:.2f},gam:{win_rp.gamma:.2f},dx:{win_rp.subpixel_dx:.2f},dy:{win_rp.subpixel_dy:.2f}")
    if model == MODEL_CONTINUOUS_PSF and pool_items:
        floor = _excess_psf_floor(obs_stack, sigma_obs)
        ex_per = (pool_items[0][1] - floor) / max(1, n_active * obs_stack.shape[0])
        best_cfg["excess_nll_per_active"] = float(ex_per)
        notes.append(f"excess_nll={ex_per:.3f}/blk")

    if lm_weight > 0.0 and not isinstance(use_rescorer, NullRescorer) and pool_items:
        in_cands = [
            {"text": txt, "phys_cost": phys, **({"alpha_rmse": _metric_from_cost(phys, MODEL_EXACT, n_pix)} if model == MODEL_EXACT else {})}
            for _, phys, txt in pool_items
        ]
        min_rmse_p = _metric_from_cost(min(t[1] for t in pool_items), MODEL_EXACT, n_pix) if model == MODEL_EXACT else 0.0
        eff_pg = phys_gate if phys_gate is not None else (
            max(0.008, 0.50 * min_rmse_p)
            if (model == MODEL_EXACT and (en_trie is not None or used_post_trie))
            else (
                max(0.003, 0.35 * min_rmse_p)
                if (model == MODEL_EXACT and use_box_mean)
                else None
            )
        )
        ranked, honest_text, _gate = rescore_with_physical_gate(
            in_cands, model=model, n_active_blocks=max(1, n_active), lm_weight=lm_weight,
            rescorer=use_rescorer, lang=lang, phys_gate=eff_pg, notes=notes,
        )
        best_text = ranked[0]["text"] if ranked else phys_only_text
        positions = _positions_from_ranked(ranked, best_text, phys_only_text)
        best_phys = float(ranked[0]["phys_cost"]) if ranked else pool_items[0][1]
        cand_list = [(float(c["phys_cost"]), str(c["text"])) for c in ranked[:8]]
    else:
        positions, honest_text = _compute_positions_0lm(pool_items, model, n_pix, margin)
        best_text = pool_items[0][2] if pool_items else ""
        best_phys = pool_items[0][1] if pool_items else (INF_COST if model != MODEL_EXACT else 999.0 * 999.0 * n_pix)
        cand_list = [(phys, txt) for _, phys, txt in pool_items[:8]]
    if best_text and positions:
        positions, honest_text = _audit_variable_width_positions(
            best_text, positions, obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_g2,
            dp_by, dp_xp, charset, dp_sx, dp_br,
            model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
            subseq=subseq, not_substr=not_substr, full_prefix=prefix, full_suffix=suffix,
            fit_alpha_rmse=(_metric_from_cost(best_phys, MODEL_EXACT, n_pix) if model == MODEL_EXACT else 0.0),
            excess_nll=best_cfg.get("excess_nll_per_active"),
            additive=use_linear_conv,
        )

    # Exact metrics & legacy engine label
    if model == MODEL_EXACT:
        best_rmse = _metric_from_cost(best_phys, MODEL_EXACT, n_pix) if pool_items else 999.0
        best_rmse_255 = best_rmse * 255.0
        engine = "unmosaic.proportional_blur" if is_blur else "unmosaic.proportional_point"
        metrics = ResidualMetrics(rmse=round(best_rmse_255, 4), mae=round(best_rmse_255 * 0.7, 4), max_err=round(best_rmse_255, 4))
        cands = [
            CandidateResult(text=txt, score=round(_metric_from_cost(ph, MODEL_EXACT, n_pix) * 255.0, 4), engine=engine)
            for ph, txt in cand_list
        ]
        notes.append(f"alpha_rmse={best_rmse:.4f}")
        best_cfg["alpha_rmse"] = float(best_rmse)
    else:
        det_rmse = 0.0
        if best_text:
            det_rmse, _ = _render_full_line_alpha(
                best_text, obs_alpha, dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp,
                charset, float(dp_sx), float(dp_br), win_g.xs_rel, win_g.ys_rel, additive=use_linear_conv,
            )
        det_rmse_255 = det_rmse * 255.0
        engine = "unmosaic.proportional_stochastic" if is_full_block_stoch else "unmosaic.proportional_perturbed"
        metrics = ResidualMetrics(
            rmse=round(det_rmse_255, 4), mae=round(det_rmse_255 * 0.7, 4), max_err=round(det_rmse_255, 4),
            log_likelihood=round(-float(best_phys), 4),
        )
        cands = [
            CandidateResult(text=txt, score=round(-float(ph), 4), engine=engine, is_log_lik=True)
            for ph, txt in cand_list
        ]
        best_cfg["nll"] = float(best_phys)
        notes.append(f"pert_r={pert_r}")
        notes.append(f"nll={best_phys:.2f}")
        notes.append(f"frames={len(norm_targets)}")

    if subseq:
        notes.append(f"subseq={subseq}")
    if not_substr:
        notes.append(f"not_substr={not_substr}")
    if (subseq or not_substr) and not pool_items:
        notes.append("constraint_unsatisfied=true")
    if abs(win_bo - bx) > 0.05:
        notes.append(f"b_orig={win_bo:.1f}")

    if en_trie is not None:
        if model == MODEL_EXACT:
            trie_ok = bool(pool_items) and (best_rmse <= (0.020 if use_linear_conv else 0.010))
        else:
            trie_ok = bool(pool_items) and (float(best_cfg.get("excess_nll_per_active", 99.0)) <= 1.8)
        if not trie_ok:
            char_reg, char_cal = solve_proportional_lattice(
                targets, spec, charset=charset, font_paths=font_paths, size=size, sizes=sizes,
                calibration=calibration, lang=lang, lm_weight=lm_weight, beam_width=beam_width,
                margin=margin, min_gap=min_gap, subseq=subseq, not_substr=not_substr,
                prefix=prefix, suffix=suffix, accept_partial_subseq=accept_partial_subseq,
                rescorer=rescorer, phys_gate=phys_gate, likelihood_model=likelihood_model,
                native_grid=native_grid, _allow_trie=False,
            )
            if not pool_items:
                return char_reg, char_cal
            if model == MODEL_EXACT:
                char_rmse = float(char_reg.metrics.rmse) / 255.0
                if best_rmse > max(0.035, 3.0 * char_rmse):
                    return char_reg, char_cal
                sig_c = 0.015 if use_linear_conv else 0.010
                nll_t = n_pix * (best_rmse * best_rmse) / (2.0 * sig_c * sig_c) + float(lm_weight) * en_word_nll(best_text)
                nll_c = n_pix * (char_rmse * char_rmse) / (2.0 * sig_c * sig_c) + float(lm_weight) * len(char_reg.best_text) * math.log(max(2, len(charset)))
                if nll_c < nll_t:
                    return char_reg, char_cal
            else:
                char_phys = -(float(char_reg.metrics.log_likelihood) if char_reg.metrics.log_likelihood is not None else -1e9)
                nll_t = best_phys + float(lm_weight) * en_word_nll(best_text)
                nll_c = char_phys + float(lm_weight) * len(char_reg.best_text) * math.log(max(2, len(charset)))
                if best_phys > char_phys + 12.0 or nll_c < nll_t:
                    return char_reg, char_cal

    return (
        RegionResult(
            region_id=1,
            box=RegionBox(x=0, y=0, w=w, h=h),
            spec=spec,
            engine=engine,
            best_text=best_text,
            phys_only_text=phys_only_text,
            honest_text=honest_text,
            metrics=metrics,
            positions=positions,
            candidates=cands,
            notes=notes,
        ),
        best_cfg,
    )


def _cjk_point_fonts(font_paths: list[Path] | None) -> list[Path]:
    if font_paths:
        return [Path(fp) for fp in font_paths if Path(fp).is_file()]
    preferred = (
        LOCAL_FONTS_DIR / "PingFangSC-Regular.otf",
        FONTS_DIR / "msyh.ttc",
        LOCAL_FONTS_DIR / "WeChatSansStd-Regular.ttf",
        LOCAL_FONTS_DIR / "MiSans-Regular.otf",
        FONTS_DIR / "simhei.ttf",
        FONTS_DIR / "Deng.ttf",
    )
    out: list[Path] = []
    seen: set[Path] = set()
    for fp in preferred:
        if fp.is_file() and fp.resolve() not in seen:
            seen.add(fp.resolve())
            out.append(fp.resolve())
    if not out:
        out.append(resolve_font("zh"))
    return out


def _viterbi_topk_cjk(
    slot_costs: list[np.ndarray],
    charset: str,
    uni: np.ndarray,
    bg_idx: dict[tuple[int, int], float],
    *,
    eff_lm_w: float,
    uni_bias: float,
    k_slot: int = 24,
    top_k: int = 32,
) -> tuple[list[tuple[float, str]], str]:
    if not slot_costs:
        return [], ""
    phys_ids = [int(np.argmin(sc)) if sc.size > 0 else 0 for sc in slot_costs]
    phys_only = "".join(charset[i] for i in phys_ids)
    ks = min(k_slot, len(charset))
    slot_tops: list[list[int]] = []
    slot_phys: list[list[float]] = []
    for sc in slot_costs:
        comb = sc - (eff_lm_w * uni_bias) * uni
        top_idx = np.argsort(comb)[:ks]
        slot_tops.append([int(i) for i in top_idx])
        slot_phys.append([float(sc[int(i)]) for i in top_idx])
    dp_paths: list[tuple[float, float, list[int]]] = [
        (slot_phys[0][j] - eff_lm_w * float(uni[slot_tops[0][j]]), slot_phys[0][j], [slot_tops[0][j]])
        for j in range(len(slot_tops[0]))
    ]
    for t in range(1, len(slot_tops)):
        nxt: list[tuple[float, float, list[int]]] = []
        for j, cj in enumerate(slot_tops[t]):
            u_pen = -eff_lm_w * float(uni[cj])
            cands_j: list[tuple[float, float, list[int]]] = []
            for prev_sc, prev_ph, prev_seq in dp_paths:
                ci = prev_seq[-1]
                sc_val = prev_sc + slot_phys[t][j] + u_pen - eff_lm_w * bg_idx.get((ci, cj), 0.0)
                cands_j.append((sc_val, prev_ph + slot_phys[t][j], prev_seq + [cj]))
            cands_j.sort(key=lambda item: item[0])
            nxt.extend(cands_j[:2])
        nxt.sort(key=lambda item: item[0])
        dp_paths = nxt[: max(top_k, ks * 2)]
    dp_paths.sort(key=lambda item: item[0])
    out: list[tuple[float, str]] = []
    seen: set[str] = set()
    for _, ph, seq in dp_paths:
        txt = "".join(charset[i] for i in seq)
        if txt not in seen:
            seen.add(txt)
            out.append((float(ph), txt))
            if len(out) >= top_k:
                break
    if phys_only not in seen:
        ph_only = sum(float(slot_costs[t][phys_ids[t]]) for t in range(len(phys_ids)))
        out.append((float(ph_only), phys_only))
    return out, phys_only


def _decode_mixed_candidate(
    obs_stack: np.ndarray,
    grid: NativeGrid,
    font_path: Path,
    size: int,
    no_hint: bool,
    rp: RenderParams,
    backend: str,
    sx0: int,
    br: int,
    *,
    model: int,
    pert_r: int,
    sigma_obs: float,
    sigma_pos: float,
    lm_weight: float,
    rescorer: SentenceRescorer,
    phys_gate: float | None,
    n_active: int,
    box_mean: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], str, float, np.ndarray, np.ndarray, int, int, int, int, str] | None:
    mixed_cs = build_mixed_charset("mixed", top_n_cjk=1500)
    sp, adv, g2, hg, wg, by_g, xp_g = render_sprite_bank(
        font_path, float(size), mixed_cs, no_hint=no_hint, backend=backend, params=rp, box_mean=box_mean, compute_grad2=(model == MODEL_CONTINUOUS_PSF)
    )
    cand_ids = build_col_shortlist(
        obs_stack[0], grid.xs_rel, grid.ys_rel, sp, adv, by_g, xp_g, mixed_cs, sx0, br, pert_r=pert_r, m_cjk=64, m_ascii=48
    )
    lm_m = LanguageModel("mixed")
    uni = np.array([lm_m.unigram_logp(ch) for ch in mixed_cs], dtype=np.float32)
    in_dp_w = (lm_weight * 0.015 * 0.25) if model == MODEL_EXACT else (lm_weight * 0.1)
    bm_w_m = int(box_mean[1]) if box_mean is not None else 0
    paths = dp_variable_width(
        obs_stack, grid.xs_rel, grid.ys_rel, sp, adv, by_g, xp_g, sx0, br,
        grad2=g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
        q=2, k_keep=3, col_cand_ids=cand_ids, char_unigram=uni, lm_weight=in_dp_w,
        box_mean_w=bm_w_m, beam_k=16,
        top_k=24, max_len=max(12, int(obs_stack.shape[2]) + 2),
    )
    if not paths:
        return None
    n_pix = max(1, int(obs_stack[0].size))
    in_cands = [
        {
            "text": "".join(mixed_cs[i] for i in ids),
            "phys_cost": float(ph),
            **({"alpha_rmse": math.sqrt(max(0.0, float(ph)) / n_pix)} if model == MODEL_EXACT else {}),
        }
        for _, ph, ids, _ in paths
    ]
    ranked, honest, _ = rescore_with_physical_gate(
        in_cands, model=model, n_active_blocks=max(1, n_active), lm_weight=lm_weight,
        rescorer=rescorer, lang="mixed", phys_gate=phys_gate,
    )
    if not ranked:
        return None
    return ranked, honest, float(ranked[0]["phys_cost"]), sp, adv, hg, wg, by_g, xp_g, mixed_cs


def _decode_cjk_box_mean_final(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sprites: np.ndarray,
    grad2: np.ndarray | None,
    base_y: int,
    x_pad: int,
    adv: float,
    sx0: int,
    br: int,
    n_chars: int,
    charset: str,
    uni: np.ndarray,
    bg_idx: dict[tuple[int, int], float],
    *,
    model: int,
    sigma_obs: float,
    sigma_pos: float,
    eff_lm_w: float,
    uni_bias: float,
    box_mean_w: int,
    k_slot: int = 80,
    top_k: int = 32,
) -> tuple[list[tuple[float, str]], str, float, list[np.ndarray]]:
    """Exact pairwise Markov CJK box_mean decoder + fixed-context full-alphabet slot audit."""
    n_c, h_g, w_g = sprites.shape
    _, n_rows, n_cols = obs_stack.shape
    var0 = max(1e-6, float(sigma_obs) * float(sigma_obs))
    sp2 = float(sigma_pos) * float(sigma_pos)
    adv_f = max(1.0, float(adv))
    ys_int = base_y - br + ys_rel
    valid_y = (ys_int >= 0) & (ys_int < h_g)
    ys_clip = np.clip(ys_int, 0, h_g - 1)
    sp_y = sprites[:, ys_clip, :] * valid_y[None, :, None]
    use_g2 = model == MODEL_CONTINUOUS_PSF
    g2_y = (grad2[:, ys_clip, :] * valid_y[None, :, None]) if (use_g2 and grad2 is not None) else None
    nz = np.where(sp_y.max(axis=(0, 1)) > 1e-6)[0]
    if nz.size > 0:
        g_min_l, g_max_r = int(nz[0]) - x_pad, int(nz[-1]) - x_pad
    else:
        g_min_l, g_max_r = -(box_mean_w // 2), box_mean_w // 2

    p_slots = [int(round(t * adv_f)) for t in range(n_chars)]
    unary_cols: list[list[tuple[int, int]]] = [[] for _ in range(n_chars)]
    pair_cols: list[list[tuple[int, int, int]]] = [[] for _ in range(max(0, n_chars - 1))]
    unc_cols: list[int] = []
    for k in range(n_cols):
        xk = sx0 + int(xs_rel[k])
        touch = []
        for t in range(n_chars):
            dx = xk - p_slots[t]
            if g_min_l <= dx <= g_max_r and 0 <= dx + x_pad < w_g:
                touch.append((t, dx + x_pad))
        if not touch:
            unc_cols.append(k)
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

    unc_cost = 0.0
    for k in unc_cols:
        col = obs_stack[:, :, k]
        if model == MODEL_EXACT:
            unc_cost += float(np.sum(col * col))
        else:
            unc_cost += float(np.sum(0.5 * ((col * col) / var0 + math.log(2.0 * math.pi * var0))))

    col_max = sp_y.max(axis=0) if model == MODEL_EXACT else None
    k_eff = max(1, min(int(k_slot), n_c))
    unary = np.zeros((n_chars, n_c), dtype=np.float32)
    tops: list[np.ndarray] = []
    for t in range(n_chars):
        for k, xi in unary_cols[t]:
            vc = np.clip(sp_y[:, :, xi], 0.0, 1.0)
            d = vc[:, None, :] - obs_stack[None, :, :, k]
            if model == MODEL_EXACT:
                unary[t] += np.sum(d * d, axis=(1, 2)).astype(np.float32)
            else:
                gv = g2_y[:, :, xi] if g2_y is not None else np.zeros_like(vc)
                var = np.maximum(1e-6, var0 + sp2 * gv)[:, None, :]
                unary[t] += np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var)), axis=(1, 2)).astype(np.float32)
        lb = unary[t].copy()
        if model == MODEL_EXACT and col_max is not None:
            if t > 0:
                for k, xi_l, xi_r in pair_cols[t - 1]:
                    v = sp_y[:, :, xi_r]
                    mo = col_max[:, xi_l][None, :]
                    o = obs_stack[None, :, :, k]
                    over = np.maximum(0.0, v[:, None, :] - o)
                    under = np.maximum(0.0, o - v[:, None, :] - mo[:, None, :])
                    lb += np.sum(over * over + under * under, axis=(1, 2)).astype(np.float32)
            if t + 1 < n_chars:
                for k, xi_l, xi_r in pair_cols[t]:
                    v = sp_y[:, :, xi_l]
                    mo = col_max[:, xi_r][None, :]
                    o = obs_stack[None, :, :, k]
                    over = np.maximum(0.0, v[:, None, :] - o)
                    under = np.maximum(0.0, o - v[:, None, :] - mo[:, None, :])
                    lb += np.sum(over * over + under * under, axis=(1, 2)).astype(np.float32)
        if eff_lm_w > 0.0:
            lb_rank = lb - eff_lm_w * uni_bias * uni
        else:
            lb_rank = lb
        tops.append(np.argsort(lb_rank, kind="stable")[:k_eff])

    # Pairwise Viterbi + bigram LM keeping top-2 incoming paths per (t, j)
    dp_paths: list[tuple[float, float, list[int]]] = [
        (float(unary[0, ci]) - eff_lm_w * float(uni[ci]), float(unary[0, ci]), [int(ci)])
        for ci in tops[0]
    ]
    for t in range(n_chars - 1):
        c_r = tops[t + 1]
        c_l_prev = [p[2][-1] for p in dp_paths]
        c_l_arr = np.asarray(c_l_prev, dtype=np.int32)
        pw = np.zeros((len(dp_paths), k_eff), dtype=np.float32)
        for k, xi_l, xi_r in pair_cols[t]:
            pred = np.clip(sp_y[c_l_arr, :, xi_l][:, None, :] + sp_y[c_r, :, xi_r][None, :, :], 0.0, 1.0)
            d = pred[:, :, None, :] - obs_stack[None, None, :, :, k]
            if model == MODEL_EXACT:
                pw += np.sum(d * d, axis=(2, 3)).astype(np.float32)
            else:
                gv = (g2_y[c_l_arr, :, xi_l][:, None, :] + g2_y[c_r, :, xi_r][None, :, :]) if g2_y is not None else np.zeros_like(pred)
                var = np.maximum(1e-6, var0 + sp2 * gv)[:, :, None, :]
                pw += np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var)), axis=(2, 3)).astype(np.float32)
        nxt: list[tuple[float, float, list[int]]] = []
        for j, cj_np in enumerate(c_r):
            cj = int(cj_np)
            u_r = float(unary[t + 1, cj])
            u_pen = -eff_lm_w * float(uni[cj])
            cands_j: list[tuple[float, float, list[int]]] = []
            for i_prev, (prev_sc, prev_ph, prev_seq) in enumerate(dp_paths):
                ci = prev_seq[-1]
                pw_v = float(pw[i_prev, j])
                sc_val = prev_sc + pw_v + u_r + u_pen - eff_lm_w * bg_idx.get((ci, cj), 0.0)
                cands_j.append((sc_val, prev_ph + pw_v + u_r, prev_seq + [cj]))
            cands_j.sort(key=lambda item: item[0])
            nxt.extend(cands_j[:2])
        nxt.sort(key=lambda item: item[0])
        dp_paths = nxt[: max(top_k, k_eff * 2)]

    dp_paths.sort(key=lambda item: item[0])
    out: list[tuple[float, str]] = []
    seen: set[str] = set()
    for _, ph, seq in dp_paths:
        s = "".join(charset[i] for i in seq)
        if s not in seen:
            seen.add(s)
            out.append((float(ph), s))
            if len(out) >= top_k:
                break
    phys_only = min(dp_paths, key=lambda item: item[1])[2] if dp_paths else []
    phys_only_text = "".join(charset[i] for i in phys_only)
    best_ids = dp_paths[0][2] if dp_paths else []

    # Fixed-context full-alphabet slot_costs[t] around best_ids across all touched columns
    pred_raw = np.zeros((n_rows, n_cols), dtype=np.float32)
    g2_raw = np.zeros((n_rows, n_cols), dtype=np.float32) if use_g2 else None
    for t, ci_t in enumerate(best_ids):
        pt = p_slots[t]
        for k in range(n_cols):
            xi = sx0 + int(xs_rel[k]) - pt + x_pad
            if 0 <= xi < w_g:
                pred_raw[:, k] += sp_y[ci_t, :, xi]
                if g2_raw is not None and g2_y is not None:
                    g2_raw[:, k] += g2_y[ci_t, :, xi]

    slot_costs: list[np.ndarray] = []
    for t, ci_t in enumerate(best_ids):
        pt = p_slots[t]
        sc_t = np.zeros(n_c, dtype=np.float64)
        for k in range(n_cols):
            xi = sx0 + int(xs_rel[k]) - pt + x_pad
            if 0 <= xi < w_g:
                bg_a = pred_raw[:, k] - sp_y[ci_t, :, xi]
                vals = np.clip(bg_a[None, :] + sp_y[:, :, xi], 0.0, 1.0)
                d = vals[:, None, :] - obs_stack[None, :, :, k]
                if model == MODEL_EXACT:
                    sc_t += np.sum(d * d, axis=(1, 2))
                else:
                    bg_g = (g2_raw[:, k] - g2_y[ci_t, :, xi]) if (g2_raw is not None and g2_y is not None) else 0.0
                    gv = (bg_g[None, :] + g2_y[:, :, xi]) if g2_y is not None else np.zeros_like(vals)
                    var = np.maximum(1e-6, var0 + sp2 * gv)[:, None, :]
                    sc_t += np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var)), axis=(1, 2))
        slot_costs.append(sc_t)
    return out, phys_only_text, float(unc_cost), slot_costs


def solve_cjk_or_mixed_lattice(
    targets: list[np.ndarray],
    spec: DegradationSpec,
    *,
    font_paths: list[Path] | None = None,
    size: int | None = None,
    count: int | None = None,
    pert_r: int | None = None,
    lm_weight: float = 0.25,
    top_n_chars: int = 2000,
    margin: float = 0.0,
    calibration: dict[str, Any] | None = None,
    allow_mixed: bool = False,
    likelihood_model: str | int | None = None,
    rescorer: SentenceRescorer | None = None,
    phys_gate: float | None = None,
    native_grid: NativeGrid | None = None,
) -> tuple[RegionResult, dict[str, Any]]:
    """Unified CJK slot / mixed CJK+ASCII+punct lattice decoder backed by Rust cjk_slot_batch."""
    if not targets:
        raise ValueError("targets must contain at least one frame")
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape[:2]
    bx = float(spec.block_x)

    if likelihood_model in (MODEL_CONTINUOUS_PSF, "continuous_psf"):
        model = MODEL_CONTINUOUS_PSF
        use_pert_r = 0
        sigma_obs, sigma_pos = default_psf_sigmas(spec, auto_escalated=True)
    elif likelihood_model in (MODEL_GMM_EXACT, "gmm_exact") or (pert_r is not None and int(pert_r) > 0) or spec.kind == "stochastic_point":
        model = MODEL_GMM_EXACT
        use_pert_r = max(1, int(pert_r)) if pert_r is not None else max(1, int(math.ceil(spec.jitter_radius or 1.0)))
        sigma_obs = max(0.055, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0)
        sigma_pos = 0.0
    else:
        model = MODEL_EXACT
        use_pert_r = 0
        sigma_obs = max(0.055, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0)
        sigma_pos = 0.0

    # Candidate NativeGrids
    if native_grid is not None:
        cand_grids = [native_grid]
    elif calibration is not None and calibration.get("native_grid") is not None:
        cand_grids = [calibration["native_grid"]]
    else:
        obs_alphas, xs_rel, ys_rel, _, _ = extract_active_alpha_grids(targets, spec)
        base_g = _make_uniform_grid(obs_alphas, bx, float(spec.block_y), xs_rel, ys_rel, bx)
        cand_grids = [base_g]
        if calibration is None and spec.kind != "pixel_scatter":
            fitted = fit_native_grid(targets, spec, max_candidates=5)
            base_resid = next((g.edge_resid for g in fitted if not g.is_alternating and abs(g.scale_x - 1.0) < 1e-3), 999.0)
            alt_cands = [fg for fg in fitted if fg.is_alternating and fg.edge_resid <= 0.65 and fg.edge_resid + 0.15 < base_resid]
            if alt_cands:
                alt_cands.sort(key=lambda fg: (0 if (fg.scale_x <= 1.05 and fg.edge_resid <= 0.25) else 1, round(fg.edge_resid, 3)))
                best_alt = alt_cands[0]
                if best_alt.scale_x <= 1.05 and best_alt.edge_resid <= 0.18 and best_alt.edge_resid + 0.20 < base_resid:
                    cand_grids = [best_alt]
                else:
                    cand_grids.append(best_alt)

    obs_alpha0 = cand_grids[0].obs_alphas[0]
    n_pix = max(1, int(obs_alpha0.size))
    h_blk, obs_bits, n_active = _empirical_bit_budget(obs_alpha0)
    charset = build_mixed_charset("zh", top_n_cjk=top_n_chars)
    lm = LanguageModel("zh")
    uni = np.array([lm.unigram_logp(ch) for ch in charset], dtype=np.float32)
    c_to_i = {ch: idx for idx, ch in enumerate(charset)}
    bg_idx: dict[tuple[int, int], float] = {
        (c_to_i[p[0]], c_to_i[p[1]]): float(v) * 0.25
        for p, v in lm._zh_bigrams.items()
        if len(p) == 2 and p[0] in c_to_i and p[1] in c_to_i
    }
    use_grad2 = model == MODEL_CONTINUOUS_PSF
    use_box_mean = spec.kind in ("mean_srgb", "mean_linear", "jittered_mean")
    use_rescorer = rescorer if rescorer is not None else build_rescorer(lm_weight=lm_weight)
    pen_n = 0.8 if model != MODEL_EXACT else (0.001 if use_box_mean else 0.015)
    native_ok = has_native_core()

    def _bm_for_grid(g_ref: NativeGrid) -> tuple[int, int] | None:
        if not use_box_mean:
            return None
        step_n = _grid_step(g_ref, bx)
        bh_n = max(1, int(round(float(spec.block_y) if abs(step_n - bx) <= 1e-4 else step_n)))
        bw_n = max(1, int(round(step_n)))
        return (bh_n, bw_n)

    if calibration is not None:
        cand_fonts = [Path(calibration["font_path"])]
    else:
        cand_fonts = []
        for fp in _cjk_point_fonts(font_paths):
            sp_chk, *_ = render_sprite_bank(fp, 24.0, "中", no_hint=False)
            if float(sp_chk.max()) > 0.1:
                cand_fonts.append(fp)
        if not cand_fonts:
            cand_fonts = _cjk_point_fonts(None)[:1]

    s1_chars = charset[: min(500 if model == MODEL_EXACT else 250, len(charset))]
    s1_ranked: list[tuple[float, Path, int, bool, NativeGrid, int, int, int]] = []
    for g_cur in cand_grids:
        obs_st = np.stack(g_cur.obs_alphas, axis=0).astype(np.float32)
        oa = obs_st[0]
        step_nat = _grid_step(g_cur, bx)
        act_mask_rc = np.any(obs_st > 0.02, axis=0)
        act_cols = np.where(np.any(act_mask_rc, axis=0))[0]
        active_span = float(g_cur.xs_rel[int(act_cols[-1])] - g_cur.xs_rel[int(act_cols[0])] + step_nat) if act_cols.size > 0 else float(oa.shape[1]) * step_nat
        c1_v = oa[:, 1] if (oa.shape[1] >= 2 and float(oa[:, 1].max()) > 0.1 and float(oa[:, 0].max()) <= 0.06) else None

        strong_rows = max(1, int(np.count_nonzero(oa.max(axis=1) > 0.10)))
        small_ok = strong_rows <= 2
        if calibration is not None:
            cand_sizes = [int(calibration["size"])]
        elif size is not None:
            cand_sizes = [int(size)]
        elif model == MODEL_EXACT:
            min_mult = 1.1 if small_ok else 1.8
            max_mult = 2.6 if small_ok else 3.3
            lo_sz = max(10, (int(round(step_nat * min_mult)) // 2) * 2)
            hi_sz = max(lo_sz + 2, int(round(max(step_nat * max_mult, (strong_rows + 0.5) * step_nat))))
            cand_sizes = list(range(lo_sz, hi_sz + 1, 2))
        else:
            mults = (1.2, 1.5, 1.9, 2.3, 2.7) if small_ok else (1.9, 2.3, 2.7, 3.1)
            c_set = {max(10, int(round(step_nat * m))) for m in mults}
            if strong_rows >= 4:
                c_set.add(int(round(strong_rows * step_nat)))
            cand_sizes = sorted(c_set)

        for fp in cand_fonts:
            nh_s1 = bool(calibration["no_hint"]) if calibration is not None else (fp.suffix.lower() == ".otf")
            rp_s1 = calibration.get("render_params", RenderParams()) if (calibration and calibration.get("render_params")) else RenderParams()
            bk_s1 = str(calibration.get("backend", "freetype")) if calibration else "freetype"
            bm_s1 = _bm_for_grid(g_cur)
            bm_w1 = int(bm_s1[1]) if bm_s1 is not None else 0
            bm_h1 = int(bm_s1[0]) if bm_s1 is not None else 0
            for sz in cand_sizes:
                sp_s, adv_s, g2_s, hg_s, wg_s, by_s, xp_s = render_sprite_bank(
                    fp, float(sz), s1_chars, no_hint=nh_s1, backend=bk_s1, params=rp_s1, box_mean=bm_s1, compute_grad2=use_grad2
                )
                adv = float(np.median(adv_s[: min(50, len(adv_s))]))
                c_est = max(1, int(round(active_span / max(1.0, adv))))
                n_list = [int(count)] if count is not None else sorted({max(1, c_est - 1), c_est, c_est + 1})
                br_lo = max(2, int(round(sz * 0.25))) if use_box_mean else max(4, int(round(sz * 0.45)))
                br_hi = max(br_lo + 1, int(round(sz * 0.95))) + (bm_h1 // 2)
                sx_lo1 = -(bm_w1 // 2)
                sx_hi = max(2, int(round(adv)))
                cand_brs = _filter_brs(
                    oa, sp_s, g_cur.ys_rel, by_s, hg_s,
                    list(range(br_lo, br_hi + 1, 1 if model == MODEL_EXACT else 2)),
                    pert_r=use_pert_r, check_blank=(model == MODEL_EXACT and not use_box_mean),
                    diluted=use_box_mean,
                )
                sx_arr = np.arange(sx_lo1, sx_hi, 1 if model == MODEL_EXACT else 2, dtype=np.int32)
                jobs_sx: list[int] = []
                jobs_br: list[int] = []
                jobs_nc: list[int] = []
                for br_i in cand_brs:
                    if model == MODEL_EXACT and c1_v is not None and sx_arr.size > 0:
                        ys_i = by_s - br_i + g_cur.ys_rel
                        errs = _c1_err_vec(sp_s, ys_i, hg_s, wg_s, sx_arr, xp_s, c1_v, 0, overshoot_only=use_box_mean)
                        keep = np.where(errs < 0.12)[0]
                        sx_iter = [int(sx_arr[k]) for k in (keep if keep.size > 0 else np.argsort(errs)[: min(6, errs.size)])]
                    else:
                        sx_iter = [int(v) for v in sx_arr]
                    for sx0 in sx_iter:
                        for n_ch in n_list:
                            jobs_sx.append(sx0)
                            jobs_br.append(br_i)
                            jobs_nc.append(n_ch)
                if not jobs_sx:
                    continue
                tots, _, _ = cjk_slot_batch(
                    obs_st, g_cur.xs_rel, g_cur.ys_rel, sp_s, by_s, xp_s, adv,
                    np.array(jobs_sx, dtype=np.int32), np.array(jobs_br, dtype=np.int32), np.array(jobs_nc, dtype=np.int32),
                    grad2=g2_s, model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, pen_n=pen_n,
                    box_mean_w=bm_w1, k_slot=24,
                )
                bi = int(np.argmin(tots))
                s1_ranked.append((float(tots[bi]), fp, sz, nh_s1, g_cur, jobs_sx[bi], jobs_br[bi], jobs_nc[bi]))

    s1_ranked.sort(key=lambda t: t[0])

    # Stage 2: stride-1 refinement on full lexicon via batched Rust cjk_slot_batch
    best_cfg_score = INF_COST
    best_tuple: tuple[Path, int, bool, NativeGrid, int, int, int, float, np.ndarray, float, RenderParams, str] | None = None
    seen_s2: set[tuple[Path, int, bool, str]] = set()
    s2_top = s1_ranked[: (1 if calibration is not None else 3)]
    for _, fp, sz, _nh1, g_cur, sx0_c, br_c, n_ch_c in s2_top:
        obs_st = np.stack(g_cur.obs_alphas, axis=0).astype(np.float32)
        nh_opts = (bool(calibration["no_hint"]),) if calibration is not None else ((False, True) if fp.suffix.lower() == ".otf" else (False,))
        sz_opts = [sz] if (size is not None or calibration is not None) else sorted({max(10, sz + d) for d in (-1, 0, 1)})
        rp_c = calibration.get("render_params", RenderParams()) if (calibration and calibration.get("render_params")) else RenderParams()
        bk_c = str(calibration.get("backend", "freetype")) if calibration else "freetype"
        for nh in nh_opts:
            for r_sz in sz_opts:
                key_s2 = (fp.resolve(), r_sz, nh, g_cur.label)
                if key_s2 in seen_s2:
                    continue
                seen_s2.add(key_s2)
                bm_s2 = _bm_for_grid(g_cur)
                bm_w2 = int(bm_s2[1]) if bm_s2 is not None else 0
                sp_f, adv_f, g2_f, _, _, by_f, xp_f = render_sprite_bank(
                    fp, float(r_sz), charset, no_hint=nh, backend=bk_c, params=rp_c, box_mean=bm_s2, compute_grad2=use_grad2
                )
                adv = float(np.median(adv_f[: min(50, len(adv_f))]))
                n_opts = [int(count)] if count is not None else sorted({max(1, n_ch_c - 1), n_ch_c, n_ch_c + 1})
                j_sx: list[int] = []
                j_br: list[int] = []
                j_nc: list[int] = []
                sx_lo2 = -(bm_w2 // 2)
                for br in range(max(4, br_c - 2), br_c + 3):
                    for sx0 in range(max(sx_lo2, sx0_c - 2), sx0_c + 3):
                        for n_ch in n_opts:
                            j_sx.append(sx0)
                            j_br.append(br)
                            j_nc.append(n_ch)
                tots, _, _ = cjk_slot_batch(
                    obs_st, g_cur.xs_rel, g_cur.ys_rel, sp_f, by_f, xp_f, adv,
                    np.array(j_sx, dtype=np.int32), np.array(j_br, dtype=np.int32), np.array(j_nc, dtype=np.int32),
                    grad2=g2_f, model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, pen_n=pen_n,
                    box_mean_w=bm_w2, k_slot=64,
                )
                bi = int(np.argmin(tots))
                if float(tots[bi]) < best_cfg_score:
                    best_cfg_score = float(tots[bi])
                    best_tuple = (fp, r_sz, nh, g_cur, j_sx[bi], j_br[bi], j_nc[bi], adv, obs_st, pen_n, rp_c, bk_c)

    assert best_tuple is not None
    win_fp, win_sz, win_nh, win_g, win_sx0, win_br, win_n, win_adv, win_obs_st, _, win_rp, win_backend = best_tuple
    n_pix = max(1, int(win_obs_st[0].size))

    win_bm = _bm_for_grid(win_g)

    # Optional RenderParams + DirectWrite refinement on exact CJK fit when rmse > 0.008
    if model == MODEL_EXACT and calibration is None:
        raw_rmse = math.sqrt(max(0.0, best_cfg_score - pen_n * win_n) / n_pix)
        if raw_rmse > 0.008:
            rp_r, bk_r, sx_r, br_r, r_rmse = refine_render_params(
                win_obs_st, win_g, win_fp, float(win_sz), charset, win_sx0, win_br,
                no_hint=win_nh, best_rmse=raw_rmse, is_cjk=True, n_chars=win_n, adv_override=win_adv, box_mean=win_bm,
            )
            if r_rmse + 0.001 < raw_rmse:
                win_rp, win_backend, win_sx0, win_br = rp_r, bk_r, sx_r, br_r

    # Final decode: exact pairwise Markov + full-alphabet fixed-context audit for box_mean
    sp_w, adv_w, g2_w, hg_w, wg_w, by_w, xp_w = render_sprite_bank(
        win_fp, float(win_sz), charset, no_hint=win_nh, backend=win_backend, params=win_rp, box_mean=win_bm, compute_grad2=use_grad2
    )
    win_adv = float(np.median(adv_w[: min(50, len(adv_w))]))
    eff_lm_w = (float(lm_weight) * 2.0 * (0.005 ** 2)) if (model == MODEL_EXACT and use_box_mean) else (lm_weight if model != MODEL_EXACT else (lm_weight * 0.015))
    uni_bias = 0.15 if model != MODEL_EXACT else 0.5
    if win_bm is not None and model != MODEL_GMM_EXACT:
        v_cands, phys_only_text, win_unc, slot_costs = _decode_cjk_box_mean_final(
            win_obs_st, win_g.xs_rel, win_g.ys_rel, sp_w, g2_w, by_w, xp_w,
            win_adv, win_sx0, win_br, win_n, charset, uni, bg_idx,
            model=model, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
            eff_lm_w=eff_lm_w, uni_bias=uni_bias, box_mean_w=int(win_bm[1]),
            k_slot=80, top_k=32,
        )
    else:
        _, slot_mat, win_unc = cjk_slot_batch(
            win_obs_st, win_g.xs_rel, win_g.ys_rel, sp_w, by_w, xp_w, win_adv,
            np.array([win_sx0], dtype=np.int32), np.array([win_br], dtype=np.int32), np.array([win_n], dtype=np.int32),
            grad2=g2_w, model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, pen_n=pen_n,
            return_matrix=True,
        )
        assert slot_mat is not None
        slot_costs = [slot_mat[t] for t in range(win_n)]
        v_cands, phys_only_text = _viterbi_topk_cjk(
            slot_costs, charset, uni, bg_idx, eff_lm_w=eff_lm_w, uni_bias=uni_bias, k_slot=24, top_k=32
        )
    notes: list[str] = [
        f"font={win_fp.name}",
        f"size={win_sz}",
        f"no_hint={win_nh}",
        f"sx0={win_sx0}",
        f"base_rel={win_br}",
        f"grid={win_obs_st.shape[1]}x{win_obs_st.shape[2]}",
        f"native_grid={win_g.label}",
        f"likelihood_model={_MODEL_NAMES[model]}",
        f"rescorer={use_rescorer.name}",
        f"native_core={'rust' if native_ok else 'numpy'}",
        f"backend={win_backend}",
        f"H_block={h_blk:.2f}b",
        f"obs_bits={obs_bits:.1f}b/{n_active}blk",
        f"pert_r={use_pert_r}",
        f"n_chars={win_n}",
        f"charset={len(charset)}",
    ]
    if win_bm is not None:
        notes.append(f"box_mean={win_bm[1]}x{win_bm[0]}")
    if win_rp != RenderParams():
        notes.append(f"render_params=emb:{win_rp.embolden:.2f},gam:{win_rp.gamma:.2f},dx:{win_rp.subpixel_dx:.2f},dy:{win_rp.subpixel_dy:.2f}")

    in_cands = [
        {
            "text": txt,
            "phys_cost": float(win_unc + ph),
            **({"alpha_rmse": math.sqrt(max(0.0, float(win_unc + ph)) / n_pix)} if model == MODEL_EXACT else {}),
        }
        for ph, txt in v_cands
    ]
    best_exact_rmse = min((float(c["alpha_rmse"]) for c in in_cands), default=0.0) if (model == MODEL_EXACT and in_cands) else 0.0
    eff_zh_pg = phys_gate if phys_gate is not None else (
        max(0.003, 0.35 * best_exact_rmse)
        if (model == MODEL_EXACT and use_box_mean and in_cands)
        else None
    )
    ranked, honest_text, _ = rescore_with_physical_gate(
        in_cands, model=model, n_active_blocks=max(1, n_active), lm_weight=lm_weight,
        rescorer=use_rescorer, lang="zh", phys_gate=eff_zh_pg, notes=notes,
    )
    best_text = ranked[0]["text"] if ranked else phys_only_text
    best_phys_total = float(ranked[0]["phys_cost"]) if ranked else float(win_unc)
    best_total_cost = float(ranked[0]["total_cost"]) if ranked else best_phys_total
    psf_floor = _excess_psf_floor(win_obs_st, sigma_obs) if model == MODEL_CONTINUOUS_PSF else 0.0
    cjk_ex_nll = (best_phys_total - psf_floor) / max(1, n_active * win_obs_st.shape[0]) if model == MODEL_CONTINUOUS_PSF else None
    cjk_fit_rmse = math.sqrt(max(0.0, best_phys_total) / n_pix) if model == MODEL_EXACT else 0.0
    positions, honest_text = _merge_cjk_slot_and_seq_positions(
        best_text, phys_only_text, ranked, slot_costs, charset, model, sigma_obs,
        fit_alpha_rmse=cjk_fit_rmse, excess_nll=cjk_ex_nll,
    )
    used_mixed = False

    # Optional unified variable-width mixed CJK+ASCII+punct pass
    if allow_mixed:
        m_res = _decode_mixed_candidate(
            win_obs_st, win_g, win_fp, win_sz, win_nh, win_rp, win_backend, win_sx0, win_br,
            model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
            lm_weight=lm_weight, rescorer=use_rescorer, phys_gate=phys_gate, n_active=n_active,
            box_mean=win_bm,
        )
        if m_res is not None:
            m_ranked, m_honest, m_phys, sp_m, adv_m, hg_m, wg_m, by_m, xp_m, mixed_cs = m_res
            m_best = str(m_ranked[0]["text"])
            m_tot = float(m_ranked[0]["total_cost"])
            if _has_mixed_scripts(m_best):
                if model == MODEL_EXACT:
                    m_rmse = math.sqrt(max(0.0, m_phys) / n_pix)
                    c_rmse = math.sqrt(max(0.0, best_phys_total) / n_pix)
                    phys_ok = m_rmse <= c_rmse + 0.005
                else:
                    phys_ok = m_phys <= best_phys_total + 1.0
                if phys_ok and m_tot < best_total_cost:
                    ranked, best_text, best_phys_total = m_ranked, m_best, m_phys
                    base_m_pos = _positions_from_ranked(ranked, best_text, m_best)
                    m_ex_nll = (m_phys - psf_floor) / max(1, n_active * win_obs_st.shape[0]) if model == MODEL_CONTINUOUS_PSF else None
                    m_fit_rmse = math.sqrt(max(0.0, m_phys) / n_pix) if model == MODEL_EXACT else 0.0
                    positions, honest_text = _audit_variable_width_positions(
                        best_text, base_m_pos, win_obs_st, win_g.xs_rel, win_g.ys_rel, sp_m, adv_m, None,
                        by_m, xp_m, mixed_cs, int(win_sx0), int(win_br),
                        model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                        fit_alpha_rmse=m_fit_rmse, excess_nll=m_ex_nll, additive=use_box_mean,
                    )
                    sp_w, adv_w, hg_w, wg_w, by_w, xp_w, charset = sp_m, adv_m, hg_m, wg_m, by_m, xp_m, mixed_cs
                    used_mixed = True

    det_rmse, _ = _render_full_line_alpha(
        best_text, win_obs_st[0], sp_w, adv_w, hg_w, wg_w, by_w, xp_w,
        charset, float(win_sx0), float(win_br), win_g.xs_rel, win_g.ys_rel, additive=use_box_mean,
    )
    det_rmse_255 = det_rmse * 255.0
    if used_mixed:
        engine = "unmosaic.mixed_point" if model == MODEL_EXACT else "unmosaic.mixed_perturbed"
    else:
        engine = "unmosaic.cjk_point" if model == MODEL_EXACT else "unmosaic.cjk_perturbed"

    is_ll = model != MODEL_EXACT
    cands = [
        CandidateResult(
            text=str(c["text"]),
            score=round(-float(c["phys_cost"]) if is_ll else det_rmse_255, 4),
            engine=engine,
            is_log_lik=is_ll,
        )
        for c in ranked[:8]
    ]
    metrics = ResidualMetrics(
        rmse=round(det_rmse_255, 4),
        mae=round(det_rmse_255 * 0.7, 4),
        max_err=round(det_rmse_255, 4),
        log_likelihood=round(-best_phys_total, 4) if is_ll else None,
    )
    notes.append(f"alpha_rmse={det_rmse:.4f}")
    excess_nll_per_active: float | None = None
    if model == MODEL_CONTINUOUS_PSF:
        floor = _excess_psf_floor(win_obs_st, sigma_obs)
        excess_nll_per_active = (best_phys_total - floor) / max(1, n_active * win_obs_st.shape[0])
        notes.append(f"excess_nll={excess_nll_per_active:.3f}/blk")
    elif is_ll:
        notes.append(f"nll={best_phys_total:.2f}")

    meta = {
        "font_path": str(win_fp),
        "size": win_sz,
        "no_hint": win_nh,
        "sx0": float(win_sx0),
        "base_rel": float(win_br),
        "n_chars": win_n,
        "pert_r": use_pert_r,
        "nll": float(best_phys_total) if is_ll else None,
        "excess_nll_per_active": excess_nll_per_active,
        "alpha_rmse": float(det_rmse),
        "n_active": int(n_active),
        "native_grid": win_g,
        "render_params": win_rp,
        "backend": win_backend,
        "model": model,
    }
    return (
        RegionResult(
            region_id=1,
            box=RegionBox(x=0, y=0, w=w, h=h),
            spec=spec,
            engine=engine,
            best_text=best_text,
            phys_only_text=phys_only_text,
            honest_text=honest_text,
            metrics=metrics,
            positions=positions,
            candidates=cands,
            variants=get_variants(best_text),
            notes=notes,
        ),
        meta,
    )


def rerank_and_join_lines(
    prepared: list[tuple[int, RegionBox, DegradationSpec, dict[str, Any]]],
    i1: int,
    i2: int,
    all_rgb: list[np.ndarray],
    results_by_orig: dict[int, RegionResult],
    prop_cals: dict[int, dict[str, Any]],
    prop_meta: dict[int, tuple[str, list[Path] | None, str]],
    *,
    subseq: str = "",
    not_substr: str = "",
    lm_weight: float = 0.0,
    margin: float = 0.0,
    min_gap: float = 0.5,
    font_locked: bool = False,
    rescorer: SentenceRescorer | None = None,
    phys_gate: float | None = None,
    allow_rerank: bool = True,
    specs_override: dict[int, DegradationSpec] | None = None,
    notes_out: list[str] | None = None,
) -> float | None:
    """Jointly re-rank top-4 fonts on (long, short) lines and enforce cross-line DFA constraints."""
    o1, b1, s1_0, _ = prepared[i1]
    o2, b2, s2_0, _ = prepared[i2]
    s1 = specs_override[o1] if (specs_override and o1 in specs_override) else s1_0
    s2 = specs_override[o2] if (specs_override and o2 in specs_override) else s2_0
    if o1 not in prop_cals or o2 not in prop_cals:
        return None
    m1 = int(prop_cals[o1].get("model", MODEL_EXACT))
    m2 = int(prop_cals[o2].get("model", MODEL_EXACT))
    if m1 != m2:
        return None
    is_nll = m1 != MODEL_EXACT
    model = m1

    long_o, short_o = (o1, o2) if b1.w >= b2.w else (o2, o1)
    long_b, short_b = (b1, b2) if b1.w >= b2.w else (b2, b1)
    long_s, short_s = (s1, s2) if b1.w >= b2.w else (s2, s1)
    lc, sc = prop_cals[long_o], prop_cals[short_o]

    def _lock_cal(c_ref: dict[str, Any], s_ref: DegradationSpec, sx_shift: int = 0) -> dict[str, Any]:
        return {
            "font_path": c_ref["font_path"],
            "size": c_ref["size"],
            "b_orig": c_ref.get("b_orig", s_ref.block_x),
            "no_hint": c_ref.get("no_hint", False),
            "sx0": c_ref["sx0"],
            "free_baseline": True,
            "sx_shift": sx_shift,
            "render_params": c_ref.get("render_params"),
            "backend": c_ref.get("backend", "freetype"),
        }

    def _eval_short(c_ref: dict[str, Any]) -> tuple[RegionResult, dict[str, Any]]:
        s_frames = [rgb[short_b.y : short_b.y + short_b.h, short_b.x : short_b.x + short_b.w] for rgb in all_rgb]
        s_cs, s_fonts, s_lang = prop_meta[short_o]
        s_bx_ref = 4.0 if long_s.kind == "pixel_scatter" else float(long_s.block_x)
        s_shift = int(round((short_b.x - long_b.x) / max(1.0, s_bx_ref))) * int(round(float(c_ref.get("b_orig", s_bx_ref))))
        return solve_proportional_lattice(
            s_frames, short_s, charset=s_cs, font_paths=s_fonts, size=c_ref["size"],
            calibration=_lock_cal(c_ref, short_s, sx_shift=s_shift), lang=s_lang, lm_weight=lm_weight,
            margin=margin, min_gap=min_gap,
            subseq=subseq if (subseq or not_substr) else "", not_substr=not_substr,
            accept_partial_subseq=bool(subseq or not_substr),
            rescorer=rescorer, phys_gate=phys_gate, likelihood_model=model,
        )

    def _same_cfg(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
        return (
            Path(ca["font_path"]).resolve() == Path(cb["font_path"]).resolve()
            and float(ca["size"]) == float(cb["size"])
            and float(ca.get("b_orig", long_s.block_x)) == float(cb.get("b_orig", short_s.block_x))
            and bool(ca.get("no_hint", False)) == bool(cb.get("no_hint", False))
        )

    if not _same_cfg(lc, sc):
        was_esc = results_by_orig[short_o].escalated_to_stochastic
        res_s, cal_s = _eval_short(lc)
        res_s.region_id = short_o + 1
        res_s.box = short_b
        res_s.escalated_to_stochastic = was_esc
        results_by_orig[short_o] = res_s
        prop_cals[short_o] = cal_s
        sc = cal_s

    if allow_rerank and not font_locked:
        top_cands = lc.get("top_cals") or []
        if len(top_cands) > 1:
            def _lscore(c_d: dict[str, Any], reg_d: RegionResult) -> float:
                if is_nll:
                    return float(c_d.get("nll", -(reg_d.metrics.log_likelihood or -9999.0)))
                return float(reg_d.metrics.rmse) / 255.0

            n_l = max(1.0, float(lc.get("n_cols", 1) * 4))
            n_s = max(1.0, float(sc.get("n_cols", 1) * 5))
            cur_ls = _lscore(lc, results_by_orig[long_o])
            cur_ss = _lscore(sc, results_by_orig[short_o])
            cur_joint = (cur_ls + cur_ss) if is_nll else math.sqrt((cur_ls * cur_ls * n_l + cur_ss * cur_ss * n_s) / (n_l + n_s))
            best_tc = None
            best_tc_s = None
            best_j = cur_joint
            if is_nll or cur_joint >= 0.008:
                for tc in top_cands[:4]:
                    if _same_cfg(tc, lc) or "score" not in tc:
                        continue
                    tc_ls = float(tc["score"])
                    res_t, cal_t = _eval_short(tc)
                    tc_ss = _lscore(cal_t, res_t)
                    jv = (tc_ls + tc_ss) if is_nll else math.sqrt((tc_ls * tc_ls * n_l + tc_ss * tc_ss * n_s) / (n_l + n_s))
                    if jv + (0.5 if is_nll else 0.0005) < best_j:
                        best_j = jv
                        best_tc = tc
                        best_tc_s = (res_t, cal_t)
            if best_tc is not None and best_tc_s is not None:
                was_esc_l = results_by_orig[long_o].escalated_to_stochastic
                was_esc_s = results_by_orig[short_o].escalated_to_stochastic
                l_frames = [rgb[long_b.y : long_b.y + long_b.h, long_b.x : long_b.x + long_b.w] for rgb in all_rgb]
                l_cs, l_fonts, l_lang = prop_meta[long_o]
                res_l, cal_l = solve_proportional_lattice(
                    l_frames, long_s, charset=l_cs, font_paths=l_fonts, size=best_tc["size"],
                    calibration=_lock_cal(best_tc, long_s), lang=l_lang, lm_weight=lm_weight,
                    margin=margin, min_gap=min_gap,
                    subseq=subseq if (subseq or not_substr) else "", not_substr=not_substr,
                    accept_partial_subseq=bool(subseq or not_substr),
                    rescorer=rescorer, phys_gate=phys_gate, likelihood_model=model,
                )
                res_l.region_id = long_o + 1
                res_l.box = long_b
                res_l.escalated_to_stochastic = was_esc_l
                results_by_orig[long_o] = res_l
                prop_cals[long_o] = cal_l
                res_t, cal_t = best_tc_s
                res_t.region_id = short_o + 1
                res_t.box = short_b
                res_t.escalated_to_stochastic = was_esc_s
                results_by_orig[short_o] = res_t
                prop_cals[short_o] = cal_t

    best_fit_alpha: float | None = None
    if not is_nll:
        n_l = max(1.0, float(prop_cals[o1].get("n_cols", 1) * 4))
        n_r = max(1.0, float(prop_cals[o2].get("n_cols", 1) * 5))
        r1_a = float(results_by_orig[o1].metrics.rmse) / 255.0
        r2_a = float(results_by_orig[o2].metrics.rmse) / 255.0
        best_fit_alpha = math.sqrt((r1_a * r1_a * n_l + r2_a * r2_a * n_r) / (n_l + n_r))

    if not (subseq or not_substr):
        return best_fit_alpha

    # Cross-line DFA join via native.dp_variable_width
    c1, c2 = prop_cals[o1], prop_cals[o2]
    l1_cs, l2_cs = prop_meta[o1][0], prop_meta[o2][0]
    crops1 = [rgb[b1.y : b1.y + b1.h, b1.x : b1.x + b1.w] for rgb in all_rgb]
    crops2 = [rgb[b2.y : b2.y + b2.h, b2.x : b2.x + b2.w] for rgb in all_rgb]
    g1: NativeGrid = c1["native_grid"]
    g2_grid: NativeGrid = c2["native_grid"]
    if not g1.obs_alphas:
        oa1_l, xr1, yr1, _, _ = extract_active_alpha_grids(crops1, s1)
        g1 = _make_uniform_grid(oa1_l, float(s1.block_x), float(s1.block_y), xr1, yr1, float(c1.get("b_orig", s1.block_x)))
    if not g2_grid.obs_alphas:
        oa2_l, xr2, yr2, _, _ = extract_active_alpha_grids(crops2, s2)
        g2_grid = _make_uniform_grid(oa2_l, float(s2.block_x), float(s2.block_y), xr2, yr2, float(c2.get("b_orig", s2.block_x)))

    oa1_st = np.stack(g1.obs_alphas, axis=0).astype(np.float32)
    oa2_st = np.stack(g2_grid.obs_alphas, axis=0).astype(np.float32)
    n1, n2 = float(oa1_st[0].size), float(oa2_st[0].size)
    is_mean1 = bool(c1.get("is_mean", False))
    is_mean2 = bool(c2.get("is_mean", False))
    bo1 = float(c1.get("b_orig", s1.block_x))
    bo2 = float(c2.get("b_orig", s2.block_x))
    bm1 = (max(1, int(round(bo1))), max(1, int(round(bo1)))) if is_mean1 else None
    bm2 = (max(1, int(round(bo2))), max(1, int(round(bo2)))) if is_mean2 else None
    use_g2 = model == MODEL_CONTINUOUS_PSF
    sp1, adv1, gr1, _, _, by1, xp1 = render_sprite_bank(
        Path(c1["font_path"]), float(c1["size"]), l1_cs, no_hint=bool(c1.get("no_hint", False)),
        backend=str(c1.get("backend", "freetype")), params=c1.get("render_params") or RenderParams(),
        box_mean=bm1, compute_grad2=use_g2,
    )
    sp2, adv2, gr2, _, _, by2, xp2 = render_sprite_bank(
        Path(c2["font_path"]), float(c2["size"]), l2_cs, no_hint=bool(c2.get("no_hint", False)),
        backend=str(c2.get("backend", "freetype")), params=c2.get("render_params") or RenderParams(),
        box_mean=bm2, compute_grad2=use_g2,
    )
    cmap1 = {ch: i for i, ch in enumerate(l1_cs)}
    cmap2 = {ch: i for i, ch in enumerate(l2_cs)}
    kmp1 = _kmp_table_np(not_substr, l1_cs) if not_substr else None
    kmp2 = _kmp_table_np(not_substr, l2_cs) if not_substr else None
    pr1, pr2 = int(c1.get("pert_r", 0)), int(c2.get("pert_r", 0))
    sa1, sa2 = float(c1.get("sigma_alpha", 0.04)), float(c2.get("sigma_alpha", 0.04))
    sp_p1, sp_p2 = float(c1.get("sigma_pos", 0.0)), float(c2.get("sigma_pos", 0.0))

    bm_w1 = int(bm1[1]) if bm1 is not None else 0
    bm_w2 = int(bm2[1]) if bm2 is not None else 0
    pools1 = c1.get("state_pools") or {}
    if not pools1:
        sub1 = [cmap1[ch] for ch in subseq if ch in cmap1] if subseq else []
        raw1 = dp_variable_width(
            oa1_st, g1.xs_rel, g1.ys_rel, sp1, adv1, by1, xp1, int(round(c1["sx0"])), int(round(c1["base_rel"])),
            grad2=gr1, model=model, pert_r=pr1, sigma_obs=sa1, sigma_pos=sp_p1,
            q=2 if bm_w1 > 0 else 4, k_keep=4, subseq_ids=sub1, kmp_table=kmp1, accept_any_subseq=True,
            box_mean_w=bm_w1, beam_k=24,
            top_k=32, max_len=max(16, int(oa1_st.shape[2]) * 2),
        )
        pools1 = {}
        for _, ph, ids, ss in raw1:
            pools1.setdefault(ss, []).append((_metric_from_cost(ph, model, int(n1)), "".join(l1_cs[i] for i in ids)))

    pairs: list[tuple[float, float, float, str, str]] = []
    for ss, items1 in pools1.items():
        if not items1:
            continue
        rem_sub = subseq[ss:] if ss <= len(subseq) else ""
        rem_ids = [cmap2[ch] for ch in rem_sub if ch in cmap2] if rem_sub else []
        raw2 = dp_variable_width(
            oa2_st, g2_grid.xs_rel, g2_grid.ys_rel, sp2, adv2, by2, xp2, int(round(c2["sx0"])), int(round(c2["base_rel"])),
            grad2=gr2, model=model, pert_r=pr2, sigma_obs=sa2, sigma_pos=sp_p2,
            q=2 if bm_w2 > 0 else 4, k_keep=4, subseq_ids=rem_ids, kmp_table=kmp2, accept_any_subseq=False,
            box_mean_w=bm_w2, beam_k=24,
            top_k=16, max_len=max(16, int(oa2_st.shape[2]) * 2),
        )
        pool2 = [(_metric_from_cost(ph, model, int(n2)), "".join(l2_cs[i] for i in ids)) for _, ph, ids, _ in raw2]
        for v1, t1 in items1[:16]:
            for v2, t2 in pool2[:16]:
                joined = t1 + t2
                if subseq and not _is_subseq(subseq, joined):
                    continue
                if not_substr and not_substr in joined:
                    continue
                jv = (v1 + v2) if is_nll else math.sqrt((v1 * v1 * n1 + v2 * v2 * n2) / max(1.0, n1 + n2))
                pairs.append((jv, v1, v2, t1, t2))

    if pairs:
        pairs.sort(key=lambda t: t[0])
        best_j, bv1, bv2, bt1, bt2 = pairs[0]
        if is_nll:
            nlls_arr = np.array([p[0] for p in pairs[:32]], dtype=np.float64)
            probs = np.exp(-np.clip(nlls_arr - nlls_arr[0], 0.0, 80.0))
            probs /= max(1e-12, float(np.sum(probs)))
            cum = np.cumsum(probs)
            k_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
            cred_pairs = pairs[: min(k_cred, len(nlls_arr))]
            for reg_o, b_txt, b_n, p_idx in ((o1, bt1, bv1, 3), (o2, bt2, bv2, 4)):
                reg = results_by_orig[reg_o]
                reg.best_text = b_txt
                reg.phys_only_text = b_txt
                pos_l: list[PositionInfo] = []
                hc: list[str] = []
                for ci, ch in enumerate(b_txt):
                    alts = list(dict.fromkeys(p[p_idx][ci] for p in cred_pairs if ci < len(p[p_idx])))
                    pos_p = float(sum(probs[k] for k in range(len(probs)) if ci < len(pairs[k][p_idx]) and pairs[k][p_idx][ci] == ch))
                    is_u = len(alts) > 1 or pos_p < 0.80
                    disp = "□" if is_u else ch
                    hc.append(disp)
                    pos_l.append(PositionInfo(
                        index=ci, best_char=ch, phys_char=ch, display_char=disp,
                        tied_best=max(1, len(alts)),
                        local_gap=round(float(nlls_arr[1] - nlls_arr[0]) if len(nlls_arr) > 1 else 10.0, 4),
                        is_uncertain=is_u, credible_set_95=alts[:16],
                    ))
                reg.positions = pos_l
                reg.honest_text = "".join(hc)
                reg.metrics.log_likelihood = round(-float(b_n), 4)
                j_oa = oa1_st if p_idx == 3 else oa2_st
                j_g = g1 if p_idx == 3 else g2_grid
                j_sp, j_adv, j_gr = (sp1, adv1, gr1) if p_idx == 3 else (sp2, adv2, gr2)
                j_by, j_xp, j_cs = (by1, xp1, l1_cs) if p_idx == 3 else (by2, xp2, l2_cs)
                j_c = c1 if p_idx == 3 else c2
                j_pr, j_sa, j_sp_p = (pr1, sa1, sp_p1) if p_idx == 3 else (pr2, sa2, sp_p2)
                j_pre, j_suf = ("", bt2) if p_idx == 3 else (bt1, "")
                reg.positions, reg.honest_text = _audit_variable_width_positions(
                    b_txt, pos_l, j_oa, j_g.xs_rel, j_g.ys_rel, j_sp, j_adv, j_gr,
                    j_by, j_xp, j_cs, int(round(j_c["sx0"])), int(round(j_c["base_rel"])),
                    model=model, pert_r=j_pr, sigma_obs=j_sa, sigma_pos=j_sp_p,
                    subseq=subseq, not_substr=not_substr, full_prefix=j_pre, full_suffix=j_suf,
                    excess_nll=j_c.get("excess_nll_per_active"),
                    additive=(is_mean1 if p_idx == 3 else is_mean2),
                )
                uniq = list(dict.fromkeys(p[p_idx] for p in pairs))[:8]
                reg.candidates = [CandidateResult(text=t, score=round(-b_n, 4), engine=reg.engine, is_log_lik=True) for t in uniq]
                reg.notes.append(f"joined_nll={best_j:.2f}")
            if notes_out is not None:
                notes_out.append(f"joined_constraint=ok (cred_pairs={len(cred_pairs)})")
        else:
            best_fit_alpha = best_j
            eff_m = max(float(margin), 0.05 * best_j, 0.02)
            tied = [p for p in pairs if p[0] <= best_j + eff_m]
            for reg_o, b_txt, b_r, p_idx in ((o1, bt1, bv1, 3), (o2, bt2, bv2, 4)):
                reg = results_by_orig[reg_o]
                reg.best_text = b_txt
                reg.phys_only_text = b_txt
                pos_l = []
                hc = []
                for ci, ch in enumerate(b_txt):
                    alts = list(dict.fromkeys(p[p_idx][ci] for p in tied if ci < len(p[p_idx])))
                    is_u = len(alts) > 1
                    disp = "□" if is_u else ch
                    hc.append(disp)
                    pos_l.append(PositionInfo(
                        index=ci, best_char=ch, phys_char=ch, display_char=disp,
                        tied_best=max(1, len(alts)), local_gap=0.0 if is_u else 1.0,
                        is_uncertain=is_u, credible_set_95=alts[:16],
                    ))
                j_oa = oa1_st if p_idx == 3 else oa2_st
                j_g = g1 if p_idx == 3 else g2_grid
                j_sp, j_adv, j_gr = (sp1, adv1, gr1) if p_idx == 3 else (sp2, adv2, gr2)
                j_by, j_xp, j_cs = (by1, xp1, l1_cs) if p_idx == 3 else (by2, xp2, l2_cs)
                j_c = c1 if p_idx == 3 else c2
                j_pre, j_suf = ("", bt2) if p_idx == 3 else (bt1, "")
                reg.positions, reg.honest_text = _audit_variable_width_positions(
                    b_txt, pos_l, j_oa, j_g.xs_rel, j_g.ys_rel, j_sp, j_adv, j_gr,
                    j_by, j_xp, j_cs, int(round(j_c["sx0"])), int(round(j_c["base_rel"])),
                    model=model, pert_r=0, sigma_obs=0.04, sigma_pos=0.0,
                    subseq=subseq, not_substr=not_substr, full_prefix=j_pre, full_suffix=j_suf,
                    fit_alpha_rmse=b_r,
                    additive=(is_mean1 if p_idx == 3 else is_mean2),
                )
                b_r255 = b_r * 255.0
                reg.metrics = ResidualMetrics(rmse=round(b_r255, 4), mae=round(b_r255 * 0.7, 4), max_err=round(b_r255, 4))
                uniq = list(dict.fromkeys(p[p_idx] for p in pairs))[:8]
                reg.candidates = [CandidateResult(text=t, score=round(b_r255, 4), engine=reg.engine) for t in uniq]
                if not any(n.startswith("alpha_rmse=") for n in reg.notes):
                    reg.notes.append(f"alpha_rmse={b_r:.4f}")
                reg.notes.append(f"joined_rmse={best_j:.4f}")
            if notes_out is not None:
                notes_out.append(f"joined_constraint=ok (tied_pairs={len(tied)})")
    elif notes_out is not None:
        notes_out.append("joined_constraint=unsatisfied")
    return best_fit_alpha
