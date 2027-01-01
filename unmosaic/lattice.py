"""Unified Rust-accelerated variable-width lattice solver, NativeGrid calibration, and DFA join."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np

from unmosaic.grid import NativeGrid, _sample_indices, extract_active_alpha_grids, fit_native_grid, resolve_grid_phase
from unmosaic.kernel import prepare_blur, build_block_distributions, default_psf_sigmas, score_marginal_log_likelihood, to_luma
from unmosaic.lm import LanguageModel, _ZH_COMMON_BIGRAMS, build_en_word_trie, en_word_nll
from unmosaic.mean_fit import MeanFit, MeanSearch, SpriteBank
from unmosaic.native import (
    INF_COST, MODEL_CONTINUOUS_PSF, MODEL_EXACT, MODEL_GMM_EXACT,
    cjk_slot_batch, dp_batch_score, dp_trie_batch_score, dp_trie_variable_width, dp_variable_width, has_native_core, line_batch, overlap_scores, prep_sprites,
)
from unmosaic.paths import FONTS_DIR, LOCAL_FONTS_DIR, WECHAT_MOSAIC_DIR, _resolve_path, list_proportional_fonts, resolve_font
from unmosaic.raster import RenderParams, directwrite_family_exact, get_alphabet, get_variants, render_sprite_bank
from unmosaic.rescorer import NullRescorer, SentenceRescorer, build_rescorer, rescore_with_physical_gate
from unmosaic.schema import BLUR_KINDS, CandidateResult, DegradationSpec, PositionInfo, RegionBox, RegionResult, ResidualMetrics, SlotCandidate

_MIXED_ASCII = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ +-:.,!?"
_CJK_PUNCT = "，。！？、：；"
_MODEL_NAMES = {MODEL_EXACT: "exact", MODEL_CONTINUOUS_PSF: "continuous_psf", MODEL_GMM_EXACT: "gmm_exact"}


def _empirical_bit_budget(obs_alpha: np.ndarray) -> tuple[float, float, int]:
    active = obs_alpha[obs_alpha > 0.04]
    n_active = int(active.size)
    if n_active == 0:
        return 0.0, 0.0, 0
    counts = np.bincount(np.clip(np.round(active * 15.0).astype(np.int32), 0, 15), minlength=16).astype(np.float64)
    probs = counts[counts > 0] / float(n_active)
    h_blk = float(-np.sum(probs * np.log2(probs)))
    return h_blk, h_blk * float(n_active), n_active


def _is_subseq(sub: str, text: str) -> bool:
    it = iter(text)
    return not sub or all(ch in it for ch in sub)


def _kmp_table_np(pattern: str, charset: str) -> np.ndarray | None:
    m = len(pattern)
    if m == 0:
        return None
    lps, j = [0] * m, 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = lps[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
            lps[i] = j
    table = np.zeros((m, len(charset)), dtype=np.int32)
    for s in range(m):
        for ci, ch in enumerate(charset):
            k = s
            while k > 0 and pattern[k] != ch:
                k = lps[k - 1]
            table[s, ci] = k + (1 if pattern[k] == ch else 0)
    return table


def _has_mixed_scripts(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text) and any(32 <= ord(ch) <= 126 and not ch.isspace() for ch in text)


@lru_cache(maxsize=8)
def _load_top_cjk_chars(top_n_cjk: int = 2000) -> str:
    chars_file = WECHAT_MOSAIC_DIR / "scripts" / "data" / "chars.json"
    if chars_file.is_file():
        cdata = json.loads(chars_file.read_text(encoding="utf-8"))
        base_c, freqs = cdata.get("chars", ""), cdata.get("freq", [])
        if len(base_c) == len(freqs) and freqs:
            order_f = np.argsort(-np.asarray(freqs, dtype=np.float64))
            return "".join(base_c[int(i)] for i in order_f[: min(top_n_cjk, len(base_c))])
    return get_alphabet("common")[:top_n_cjk]


def build_mixed_charset(lang: str = "auto", *, custom_charset: str | None = None, extra_chars: str = "", top_n_cjk: int = 2000) -> str:
    if custom_charset:
        base = custom_charset
    elif lang == "en":
        base = "abcdefghijklmnopqrstuvwxyz0123456789 "
    elif lang == "zh":
        base = _load_top_cjk_chars(top_n_cjk) + _CJK_PUNCT
    else:
        base = _load_top_cjk_chars(top_n_cjk) + _CJK_PUNCT + _MIXED_ASCII
    return "".join(dict.fromkeys(base + extra_chars)) if extra_chars else base


def _probs_and_cred(costs: np.ndarray, temp: float = 1.0) -> tuple[np.ndarray, np.ndarray, int]:
    c = np.asarray(costs, dtype=np.float64)
    probs = np.exp(-np.clip((c - float(c.min())) / max(1e-12, float(temp)), 0.0, 80.0))
    probs /= max(1e-12, float(np.sum(probs)))
    order = np.argsort(-probs, kind="stable")
    cutoff = min(len(order) - 1, int(np.searchsorted(np.cumsum(probs[order]), 0.95)))
    return probs, order, int(np.count_nonzero(probs >= probs[order[cutoff]]))


def _rescore_stochastic_canvas_exact(
    texts: list[str], obs_stack: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray,
    sprites: np.ndarray, advances: np.ndarray, base_y: int, x_pad: int,
    charset: str, sx_v: float, br_v: float, spec: DegradationSpec,
) -> list[tuple[float, str]]:
    if not texts:
        return []
    m_frames, n_rows, n_cols = obs_stack.shape
    _, h_g, w_g = sprites.shape
    bx, by = max(1.0, float(spec.block_x)), max(1.0, float(spec.block_y))
    can_w, can_h = max(1, int(round(n_cols * bx))), max(1, int(round(n_rows * by)))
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
    eval_spec = DegradationSpec(kind="stochastic_point", block_x=bx, block_y=by, noise_std=spec.noise_std, dither_bound=spec.dither_bound, fg=0, bg=255)
    obs_sigma = max(12.0, float(spec.noise_std) * 1.5 + 8.0)
    hists, mins, maxs = build_block_distributions(fin, eval_spec, n_bins=16)
    obs_flat = ((1.0 - obs_stack) * 255.0).reshape(m_frames, -1)
    ll_tot = np.zeros(len(texts), dtype=np.float32)
    for m in range(m_frames):
        ll_tot += score_marginal_log_likelihood(obs_flat[m], hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=spec.dither_bound)
    return [(float(-ll_tot[int(i)]), texts[int(i)]) for i in np.argsort(-ll_tot)]


def _polish_stochastic_canvas_exact(
    init_resc: list[tuple[float, str]], obs_stack: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray,
    sprites: np.ndarray, advances: np.ndarray, base_y: int, x_pad: int,
    charset: str, sx_v: float, br_v: float, spec: DegradationSpec,
    *, prefix: str = "", suffix: str = "", subseq: str = "", not_substr: str = "",
) -> list[tuple[float, str]]:
    if not init_resc:
        return []
    resc, seen, best_nll = list(init_resc), {t for _, t in init_resc}, init_resc[0][0]
    for _ in range(3):
        muts: list[str] = []
        for _, base in resc[:3]:
            for pos in range(len(base)):
                if pos < len(prefix) or (suffix and pos >= len(base) - len(suffix)):
                    continue
                for ch in charset:
                    m = base[:pos] + ch + base[pos + 1 :]
                    if m in seen or (prefix and not m.startswith(prefix)) or (suffix and not m.endswith(suffix)):
                        continue
                    if (subseq and not _is_subseq(subseq, m)) or (not_substr and not_substr in m):
                        continue
                    seen.add(m)
                    muts.append(m)
        if not muts:
            break
        resc = sorted(resc + _rescore_stochastic_canvas_exact(muts, obs_stack, xs_rel, ys_rel, sprites, advances, base_y, x_pad, charset, sx_v, br_v, spec), key=lambda x: x[0])[:64]
        if resc[0][0] >= best_nll - 1e-4:
            break
        best_nll = resc[0][0]
    return resc


def _blur_layouts(font: Path, charset: str, obs: np.ndarray, ys: np.ndarray,
                  kernel: np.ndarray, sigma: float, sizes: list[int], bases: list[int]):
    """Shortlist font sizes and baselines by vertical ink profiles, before any word search."""
    # The horizontal integral is invariant to glyph order. Include an
    # x-height-only profile for lines with few ascenders or descenders.
    templates = ["etaoinshrdlucmfwypvbgkjqxz", "eaoinsrucmwxz", "thelandbikf"]
    groups = ["".join(ch for ch in s if ch in charset) for s in templates]
    groups = [s for s in groups if s] or [charset.replace(" ", "")[:40] or charset]
    sample = "".join(dict.fromkeys("".join(groups)))
    weights = np.array([[group.count(ch) / len(group) for ch in sample] for group in groups], dtype=np.float32)
    target = obs.mean(axis=1)
    normalizer = max(1e-9, float(target @ target))
    base = np.asarray(bases)
    layouts = []
    for sz in sizes:
        sp, _, _, hg, _, by, _ = render_sprite_bank(font, sz, sample, blur_kernel=kernel, blur_sigma=sigma)
        # Sum first to avoid instantiating a 3-D array of glyph copies per baseline.
        profiles = weights @ sp.sum(axis=2)
        rows = by + ys[None, :] - base[:, None]
        profiles = profiles[:, rows.clip(0, hg - 1)] * ((rows >= 0) & (rows < hg))
        similarity = (profiles @ target) ** 2 / np.maximum(1e-12, (profiles ** 2).sum(axis=2) * normalizer)
        quality = similarity.max(axis=0)
        idx = int(quality.argmax())
        layouts.append((float(quality[idx]), sz, int(base[idx])))
    ranked = sorted(layouts, reverse=True)
    # The advance of one hinted font can change at a size where its
    # vertical projection barely changes. Keep a contiguous size window.
    return [item for item in ranked if abs(item[1] - ranked[0][1]) <= 3]


def _extract_blur_alpha_grid(norm_targets: list[np.ndarray], spec: DegradationSpec, effective_sigma: float | None = None) -> tuple[NativeGrid, list[np.ndarray], np.ndarray, np.ndarray]:
    h, w = norm_targets[0].shape[:2]
    sig = max(0.5, effective_sigma or float(spec.sigma_x))
    step = max(2, min(4, int(round(sig * 1.4))))
    fg_v, bg_v = float(spec.fg), float(spec.bg)
    contrast = max(1.0, abs(bg_v - fg_v))
    xs_full, ys_full = np.arange(0, w, step, dtype=np.int32), np.arange(0, h, step, dtype=np.int32)
    full_alphas: list[np.ndarray] = []
    union_act: np.ndarray | None = None
    for arr in norm_targets:
        a = (bg_v - arr) / contrast if fg_v < bg_v else (arr - bg_v) / contrast
        sub = np.clip(a, 0.0, 1.0)[np.ix_(ys_full, xs_full)].astype(np.float32)
        full_alphas.append(sub)
        union_act = (sub > 0.03) if union_act is None else (union_act | (sub > 0.03))
    if union_act is not None and np.any(union_act):
        pad = max(2, int(math.ceil(2.5 * sig / step)))
        ar, ac = np.where(union_act)
        r0, r1 = max(0, int(ar.min()) - pad), min(ys_full.size, int(ar.max()) + pad + 1)
        c0, c1 = max(0, int(ac.min()) - pad), min(xs_full.size, int(ac.max()) + pad + 1)
    else:
        r0, r1, c0, c1 = 0, ys_full.size, 0, xs_full.size
    alphas = [f[r0:r1, c0:c1] for f in full_alphas]
    xs_rel = ((np.arange(c0, c1, dtype=np.int32) - c0) * step).astype(np.int32)
    ys_rel = ((np.arange(r0, r1, dtype=np.int32) - r0) * step).astype(np.int32)
    ng = NativeGrid(obs_alphas=alphas, xs_rel=xs_rel, ys_rel=ys_rel, xs_nat=xs_full[c0:c1], ys_nat=ys_full[r0:r1],
                    scale_x=1.0, scale_y=1.0, b_lo=step, b_hi=step, is_alternating=False, edge_resid=0.0, label=f"blur_sub{step}")
    return ng, alphas, xs_rel, ys_rel


def _render_full_line_alpha(
    text: str, obs_alpha: np.ndarray, sprites: np.ndarray, advances: np.ndarray,
    h_g: int, w_g: int, base_y: int, x_pad: int, charset: str,
    sx0: float, base_rel: float, xs_rel: np.ndarray, ys_rel: np.ndarray, *, additive: bool = False,
    fit: MeanFit | None = None,
) -> tuple[float, np.ndarray]:
    n_rows, n_cols = obs_alpha.shape
    cmap = {ch: i for i, ch in enumerate(charset)}
    if fit is not None:
        # Only the selected glyphs need a full-height rendering for metrics.
        selected = dict.fromkeys(ch for ch in text if ch in cmap)
        ids = [cmap[ch] for ch in selected]
        sprites, advances = fit.transform(sprites[ids]), advances[ids]
        cmap = {ch: i for i, ch in enumerate(selected)}
    xs_int, ys_int = np.round(sx0 + xs_rel).astype(np.int32), np.round(base_y - base_rel + ys_rel).astype(np.int32)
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
                        pred[r, k] = (pred[r, k] + v) if additive else max(pred[r, k], v)
        pen_x += float(advances[ci])
    if additive:
        pred = np.clip(pred, 0.0, 1.0)
    diff = pred - obs_alpha
    return (float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0), pred


def build_col_shortlist(
    obs_alpha: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray, sprites: np.ndarray,
    advances: np.ndarray, base_y: int, x_pad: int, charset: str, sx0: int, br: int,
    *, pert_r: int = 0, m_cjk: int = 64, m_ascii: int = 48,
) -> np.ndarray:
    n_c, h_g, w_g = sprites.shape
    _, n_cols = obs_alpha.shape
    ys_i = base_y - br + ys_rel
    sp_y = sprites[:, np.clip(ys_i, 0, h_g - 1), :] * ((ys_i >= 0) & (ys_i < h_g))[None, :, None]
    sp_pad = np.pad(sp_y, ((0, 0), (0, 0), (pert_r, pert_r)), mode="constant") if pert_r > 0 else sp_y
    cjk_idx = np.array([i for i, ch in enumerate(charset) if ord(ch) > 127], dtype=np.int32)
    asc_idx = np.array([i for i, ch in enumerate(charset) if ord(ch) <= 127], dtype=np.int32)
    kc, ka = min(m_cjk, cjk_idx.size), min(m_ascii, asc_idx.size)
    out = np.full((n_cols, max(1, kc + ka)), -1, dtype=np.int32)
    max_adv = max(4, min(w_g - x_pad - 1, int(math.ceil(float(np.max(advances))))))
    dxs = np.arange(0, max_adv + 1, 1 if max_adv <= 20 else 2, dtype=np.int32)
    for k in range(n_cols):
        o_col = obs_alpha[:, k]
        best_err = np.full(n_c, 1e9, dtype=np.float32)
        for dx in dxs:
            xi = int(x_pad + dx)
            if 0 <= xi < w_g:
                err = (np.min((sp_pad[:, :, xi : xi + 2 * pert_r + 1] - o_col[None, :, None]) ** 2, axis=2).sum(axis=1)
                       if pert_r > 0 else ((sp_y[:, :, xi] - o_col[None, :]) ** 2).sum(axis=1))
                best_err = np.minimum(best_err, err)
        picks: list[int] = []
        # Equal costs keep charset order so ties resolve the same way on every NumPy build.
        if kc > 0:
            ce = best_err[cjk_idx]
            picks.extend(int(v) for v in cjk_idx[np.argsort(ce, kind="stable")[:kc]])
        if ka > 0:
            ae = best_err[asc_idx]
            picks.extend(int(v) for v in asc_idx[np.argsort(ae, kind="stable")[:ka]])
        if picks:
            out[k, : len(picks)] = np.asarray(picks, dtype=np.int32)
    return out


def _excess_psf_floor(obs_stack: np.ndarray, sigma_obs: float) -> float:
    var0 = max(1e-6, max(1e-3, float(sigma_obs)) ** 2)
    return float(obs_stack.size) * 0.5 * math.log(2.0 * math.pi * var0)


def _c1_err_vec(
    sp_p: np.ndarray, ys_i: np.ndarray, hg_p: int, wg_p: int, sx_a: np.ndarray,
    xp_p: int, c1_v: np.ndarray, pert_r: int, *, overshoot_only: bool = False,
) -> np.ndarray:
    if pert_r <= 0:
        gs = sp_p[:, np.clip(ys_i, 0, hg_p - 1), :] * ((ys_i >= 0) & (ys_i < hg_p))[None, :, None]
        diff = gs[:, :, np.clip(sx_a + xp_p, 0, wg_p - 1)] - c1_v[None, :, None]
        if overshoot_only:
            diff = np.maximum(0.0, diff)
        return (diff * diff).sum(axis=1).min(axis=0)
    pad_sp = np.pad(sp_p, ((0, 0), (pert_r, pert_r), (pert_r, pert_r)), mode="constant", constant_values=0.0)
    best_e = np.full(sx_a.size, 999.0, dtype=np.float32)
    for dy in range(-pert_r, pert_r + 1):
        y_d = ys_i + pert_r + dy
        gs = pad_sp[:, np.clip(y_d, 0, hg_p + 2 * pert_r - 1), :] * ((y_d >= 0) & (y_d < hg_p + 2 * pert_r))[None, :, None]
        for dx in range(-pert_r, pert_r + 1):
            e_d = ((gs[:, :, np.clip(sx_a + xp_p + pert_r + dx, 0, wg_p + 2 * pert_r - 1)] - c1_v[None, :, None]) ** 2).sum(axis=1).min(axis=0)
            best_e = np.minimum(best_e, e_d)
    return best_e


def _spread_order(seq: list[tuple[float, float, float, int, int]]) -> list[tuple[float, float, float, int, int]]:
    if len(seq) <= 2:
        return seq
    out, q = [], [(0, len(seq) - 1)]
    while q:
        lo, hi = q.pop(0)
        mid = (lo + hi) // 2
        out.append(seq[mid])
        if lo <= mid - 1:
            q.append((lo, mid - 1))
        if mid + 1 <= hi:
            q.append((mid + 1, hi))
    return out


def _interleave_c1_pairs(c1_pairs: list[tuple[float, float, float, int, int]], limit: int) -> list[tuple[float, float, float, int, int]]:
    by_br: dict[int, list[tuple[float, float, float, int, int]]] = {}
    for item in c1_pairs:
        by_br.setdefault(item[4], []).append(item)
    groups: list[list[tuple[float, float, float, int, int]]] = []
    for raw_g in by_br.values():
        spread_g, i = [], 0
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
    obs_alpha: np.ndarray, sprites: np.ndarray, ys_rel: np.ndarray, base_y: int, h_g: int, cand_brs: list[int],
    *, pert_r: int = 0, check_blank: bool = True, has_descenders: bool = False, diluted: bool = False,
) -> list[int]:
    obs_row_max = obs_alpha.max(axis=1)
    has_blank = check_blank and obs_alpha.shape[0] >= 3 and float(obs_alpha[0].max()) < 0.04 and float(obs_alpha[-1].max()) < 0.04
    sp_rmax = sprites.max(axis=2)
    row_max = sp_rmax.max(axis=0)
    q10_row: np.ndarray | None = None
    if diluted and pert_r <= 0:
        non_empty = sp_rmax.max(axis=1) > 0.05
        q10_row = np.percentile(sp_rmax[non_empty], 10, axis=0) if np.any(non_empty) else row_max
    out: list[int] = []
    for br_i in cand_brs:
        ys_br = base_y - br_i + ys_rel
        ok = True
        if pert_r <= 0:
            if has_blank:
                ym1, yp2 = int(ys_br[0]), int(ys_br[-1])
                ok = (ym1 < 0 or float(row_max[ym1]) < 0.08) and (has_descenders or yp2 >= h_g or float(row_max[yp2]) < 0.08)
            if ok:
                row_thr, min_sp_thr = (0.5, 0.35) if check_blank else (0.15, 0.05)
                for ri in range(obs_alpha.shape[0]):
                    yr, obs_r = int(ys_br[ri]), float(obs_row_max[ri])
                    if obs_r > row_thr:
                        if yr < 0 or yr >= h_g or float(row_max[yr]) <= min_sp_thr:
                            ok = False
                            break
                    elif q10_row is not None and obs_r < 0.03 and 0 <= yr < h_g and float(q10_row[yr]) > obs_r + 0.08:
                        ok = False
                        break
        else:
            for ri in range(obs_alpha.shape[0]):
                if float(obs_row_max[ri]) > 0.6:
                    y0, y1 = max(0, int(ys_br[ri]) - pert_r), min(h_g, int(ys_br[ri]) + pert_r + 1)
                    if y1 <= y0 or float(row_max[y0:y1].max()) <= 0.25:
                        ok = False
                        break
        if ok:
            out.append(br_i)
    return out or cand_brs


def _make_uniform_grid(
    obs_alphas: list[np.ndarray], bx: float, by: float, xs_rel: np.ndarray, ys_rel: np.ndarray, bo: float, *, edge_resid: float = 999.0,
) -> NativeGrid:
    n_rows, n_cols = obs_alphas[0].shape
    if abs(bo - bx) <= 1e-4:
        xr, yr, sy, label = xs_rel.astype(np.int32), ys_rel.astype(np.int32), by, f"obs({bx:.2f}x{by:.2f})"
    else:
        xr = np.round((np.arange(n_cols, dtype=np.float32) - 1.0) * bo).astype(np.int32)
        yr = np.round((np.arange(n_rows, dtype=np.float32) - 1.0) * bo).astype(np.int32)
        sy, label = bo, f"uni({bo:.1f}@{bx / max(1e-6, bo):.4f}x)"
    return NativeGrid(obs_alphas=obs_alphas, xs_rel=xr, ys_rel=yr, xs_nat=xr, ys_nat=yr,
                      scale_x=float(bx / max(1e-6, bo)), scale_y=float(by / max(1e-6, sy)),
                      b_lo=max(1, int(round(bo))), b_hi=max(1, int(round(bo))),
                      is_alternating=False, edge_resid=float(edge_resid), label=label)


def _grid_step(grid: NativeGrid, fallback_bx: float) -> float:
    return 0.5 * float(grid.b_lo + grid.b_hi) if grid.is_alternating else float(grid.b_lo or fallback_bx)


def refine_render_params(
    obs_stack: np.ndarray, grid: NativeGrid, font_path: Path, size: float, charset: str, sx0: int, br: int,
    *, no_hint: bool = False, best_rmse: float, is_cjk: bool = False, n_chars: int = 1,
    adv_override: float | None = None, box_mean: tuple[int, int] | None = None,
) -> tuple[RenderParams, str, int, int, float]:
    """Bounded coordinate descent over (embolden, gamma, subpixel_dx, subpixel_dy) + directwrite."""
    cur_p, cur_backend, cur_sx, cur_br, cur_rmse = RenderParams(), "freetype", int(sx0), int(br), float(best_rmse)
    if cur_rmse <= 0.008:
        return cur_p, cur_backend, cur_sx, cur_br, cur_rmse
    n_pix = max(1, int(obs_stack.size))
    # Box means include the leading half-block before the first glyph.
    min_sx = -(box_mean[1] // 2) if box_mean else 0
    sx_arr = np.array([cur_sx + ds for ds in (-1, 0, 1) if cur_sx + ds >= min_sx], dtype=np.int32)
    br_arr = np.array([cur_br + db for db in (-1, 0, 1) if cur_br + db >= 2], dtype=np.int32)
    if not sx_arr.size or not br_arr.size:
        return cur_p, cur_backend, cur_sx, cur_br, cur_rmse
    sx_grid, br_grid = np.repeat(sx_arr, br_arr.size), np.tile(br_arr, sx_arr.size)
    eval_cs = charset[: min(250, len(charset))] if is_cjk else charset

    def _eval(rp: RenderParams, backend: str) -> tuple[float, int, int]:
        sp, adv, _g2, _hg, _wg, by_g, xp_g = render_sprite_bank(font_path, size, eval_cs, no_hint=no_hint, backend=backend, params=rp, box_mean=box_mean)
        bm_w = int(box_mean[1]) if box_mean is not None else 0
        if is_cjk:
            adv_m = float(adv_override if adv_override is not None else np.median(adv[: min(50, adv.size)]))
            tots, _, _ = cjk_slot_batch(obs_stack, grid.xs_rel, grid.ys_rel, sp, by_g, xp_g, adv_m, sx_grid, br_grid, np.full(sx_grid.size, max(1, int(n_chars)), dtype=np.int32), model=MODEL_EXACT, pert_r=0, box_mean_w=bm_w)
            bi = int(np.argmin(tots))
            return math.sqrt(max(0.0, float(tots[bi])) / n_pix), int(sx_grid[bi]), int(br_grid[bi])
        scores = dp_batch_score(obs_stack, grid.xs_rel, grid.ys_rel, sp, adv, by_g, xp_g, sx_grid, br_grid, model=MODEL_EXACT, q=2 if bm_w > 0 else 4, box_mean_w=bm_w)
        bi = int(np.argmin(scores))
        return (999.0, cur_sx, cur_br) if float(scores[bi]) >= INF_COST * 0.5 else (math.sqrt(max(0.0, float(scores[bi])) / n_pix), int(sx_grid[bi]), int(br_grid[bi]))

    if is_cjk:
        cur_rmse, cur_sx, cur_br = _eval(cur_p, cur_backend)
    if is_cjk and directwrite_family_exact(font_path) is not None and 10 <= int(round(float(size))) <= 42:
        try:
            dw_r, dw_sx, dw_br = _eval(RenderParams(), "directwrite")
            if dw_r + 0.001 < cur_rmse:
                cur_rmse, cur_sx, cur_br, cur_backend, cur_p = dw_r, dw_sx, dw_br, "directwrite", RenderParams()
        except Exception:
            pass
    if cur_backend == "freetype":
        for field_name, vals in (("embolden", (0.0, 0.25, 0.5)), ("gamma", (0.8, 1.0, 1.25)), ("subpixel_dx", (-0.35, 0.0, 0.35)), ("subpixel_dy", (-0.35, 0.0, 0.35))):
            cur_val, best_local = getattr(cur_p, field_name), (cur_rmse, cur_p, cur_sx, cur_br)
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
    targets: list[np.ndarray], spec: DegradationSpec, bx: float, size: float | None, *, allow_alt: bool = True,
) -> tuple[list[NativeGrid], list[np.ndarray], np.ndarray, np.ndarray]:
    obs_alphas, xs_rel, ys_rel, _, _ = extract_active_alpha_grids(targets, spec)
    base_g = _make_uniform_grid(obs_alphas, bx, float(spec.block_y), xs_rel, ys_rel, bx)
    if size is not None:
        return [base_g], obs_alphas, xs_rel, ys_rel
    if 13.5 <= bx <= 17.5:
        bos = [16.0, 18.0] if abs(bx - round(bx)) > 0.05 else [float(bx), 16.0, 18.0]
    elif abs(bx - round(bx)) <= 0.05:
        bos = [float(bx)]
    else:
        bos = [float(round(bx)), float(bx)]
    grids = [_make_uniform_grid(obs_alphas, bx, float(spec.block_y), xs_rel, ys_rel, bo) for bo in bos]
    if allow_alt and spec.kind != "pixel_scatter":
        fitted = fit_native_grid(targets, spec, max_candidates=5)
        base_resid = next((g.edge_resid for g in fitted if not g.is_alternating and abs(g.scale_x - 1.0) < 1e-3), 999.0)
        alt_cands = [fg for fg in fitted if fg.is_alternating and fg.edge_resid <= 0.65 and fg.edge_resid + 0.15 < base_resid]
        if alt_cands:
            alt_cands.sort(key=lambda fg: (0 if (fg.scale_x <= 1.05 and fg.edge_resid <= 0.25) else 1, round(fg.edge_resid, 3)))
            grids.append(alt_cands[0])
    return grids, obs_alphas, xs_rel, ys_rel


def _cand_sizes_for_bo(
    bo: float, bx: float, obs_alpha: np.ndarray, by: float, size: float | None, sizes: list[int] | None, *, is_diluted: bool = False,
) -> list[float]:
    sc = bo / bx if bx > 0 else 1.0
    if size is not None:
        return [float(size)]
    if sizes is not None:
        return [float(int(round(s * sc))) if abs(bo - bx) > 1e-4 else float(s) for s in sizes]
    if 13.5 <= bx <= 17.5:
        base_sizes: tuple[float, ...] = (40.0, 42.0, 44.0, 46.0)
    else:
        act_rows = max(1, int(np.count_nonzero(obs_alpha.max(axis=1) > (0.04 if is_diluted else 0.06))))
        h_ink = max(bx * (1.2 if act_rows <= 2 else 2.0), (act_rows - 0.25) * by)
        if is_diluted:
            lo_sz = max(10, int(round(h_ink * 0.60)))
            # A lowercase line can fill both active rows. Using a reduced
            # ink height for the upper bound then excludes the real size.
            if lo_sz > 18:
                base_sizes = tuple(sorted({max(10.0, float(round(h_ink * m))) for m in (0.75, 0.85, 0.95, 1.05, 1.18, 1.30)}))
            elif act_rows == 2:
                upper = max(lo_sz + 2, round(max(h_ink, act_rows * by) * 1.38))
                base_sizes = tuple(range(lo_sz, upper + 1))
            else:
                hi_sz = max(lo_sz + 2, round(h_ink * 1.38))
                base_sizes = (*range(lo_sz, min(hi_sz, 20) + 1), *range(22, hi_sz + 1, 2))
        elif h_ink <= 18.0:
            lo_sz, hi_sz = max(10, round(h_ink * 0.75)), max(12, round(h_ink * 1.48))
            base_sizes = tuple(float(s) for s in range(lo_sz, hi_sz + 1) if s <= 20 or s % 2 == 0)
        else:
            sz_mults = (0.75, 0.92, 1.1, 1.28, 1.5) if act_rows <= 2 else (0.75, 0.92, 1.1, 1.28)
            base_sizes = tuple(sorted({max(10.0, float(int(round(h_ink * m)))) for m in sz_mults}))
    return sorted({float(int(round(s * sc))) for s in base_sizes}) if abs(bo - bx) > 1e-4 else list(base_sizes)


def _metric_from_cost(cost: float, model: int, n_pix: int) -> float:
    return math.sqrt(max(0.0, cost) / max(1, n_pix)) if model == MODEL_EXACT else float(cost)


def _trie_shortlist(configs: list[dict[str, Any]], first: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Keep two distinct sizes per font/grid, including the refined winner if supplied."""
    ranked = sorted(configs, key=lambda cfg: cfg["score"])
    if first is not None:
        ranked.insert(0, first)
    sizes: dict[tuple[Path, float], set[float]] = {}
    shortlist = []
    for cfg in ranked:
        key = (_resolve_path(cfg["font_path"]), cfg["b_orig"])
        seen = sizes.setdefault(key, set())
        if cfg["size"] in seen or len(seen) >= 2:
            continue
        seen.add(cfg["size"])
        shortlist.append(cfg)
        if len(shortlist) == 8:
            break
    return shortlist


def _compute_positions_0lm(pool: list[tuple[float, float, str]], model: int, n_pix: int, margin: float) -> tuple[list[PositionInfo], str]:
    if not pool:
        return [], ""
    best_text = pool[0][2]
    positions, honest_chars = [], []
    if model == MODEL_EXACT:
        best_rmse = _metric_from_cost(pool[0][1], model, n_pix)
        eff_m = max(float(margin), 0.05 * best_rmse, 0.02)
        tied = [p for p in pool if _metric_from_cost(p[1], model, n_pix) <= best_rmse + eff_m]
        gap = (_metric_from_cost(pool[1][1], model, n_pix) - best_rmse) * 255.0 if len(pool) > 1 else 255.0
        for i, ch in enumerate(best_text):
            alts = list(dict.fromkeys(p[2][i] for p in tied if i < len(p[2])))
            is_u = len(alts) > 1
            disp = "□" if is_u else ch
            honest_chars.append(disp)
            positions.append(PositionInfo(index=i, best_char=ch, phys_char=ch, display_char=disp, tied_best=max(1, len(alts)), local_gap=round(float(gap), 4), is_uncertain=is_u, credible_set_95=alts))
    else:
        nlls = np.array([p[1] for p in pool], dtype=np.float64)
        probs, _order, k_cred = _probs_and_cred(nlls, 1.0)
        cred_texts = [pool[i][2] for i in range(min(k_cred, len(pool)))]
        gap = float(nlls[1] - nlls[0]) if len(nlls) > 1 else 10.0
        for i, ch in enumerate(best_text):
            alts = list(dict.fromkeys(t[i] for t in cred_texts if i < len(t)))
            p_pos = float(sum(probs[k] for k in range(len(probs)) if i < len(pool[k][2]) and pool[k][2][i] == ch))
            is_u = len(alts) > 1 or p_pos < 0.80
            disp = "□" if is_u else ch
            honest_chars.append(disp)
            positions.append(PositionInfo(index=i, best_char=ch, phys_char=ch, display_char=disp, tied_best=max(1, len(alts)), local_gap=round(gap, 4), is_uncertain=is_u, credible_set_95=alts))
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
        cum, cred = 0.0, []
        for k_ch, p_ch in items:
            cred.append(k_ch)
            cum += p_ch
            if cum >= 0.95:
                break
        is_u = len(cred) > 1 or mass.get(ch, 0.0) < 0.80
        out.append(PositionInfo(
            index=i, best_char=ch, phys_char=phys_text[i] if i < len(phys_text) else ch,
            display_char="□" if is_u else ch, tied_best=max(1, len(cred)), local_gap=round(gap, 4),
            is_uncertain=is_u, credible_set_95=cred,
            top=[SlotCandidate(char=k_ch, score=round(float(ranked[0]["phys_cost"]), 4), prob=round(p_ch, 4)) for k_ch, p_ch in items[:6]],
        ))
    return out


def _slot_temp(model: int, sigma_obs: float, fit_alpha_rmse: float, excess_nll: float | None) -> float:
    if model == MODEL_EXACT:
        eff_sig = max(0.06, float(sigma_obs), float(fit_alpha_rmse))
        return 2.0 * eff_sig * eff_sig
    return max(1.0, 1.0 + 2.0 * float(excess_nll)) if excess_nll is not None else 1.0


def _merge_cjk_slot_and_seq_positions(
    best_text: str, phys_only_text: str, ranked: list[dict[str, Any]], slot_costs: list[np.ndarray],
    charset: str, model: int, sigma_obs: float, *, fit_alpha_rmse: float = 0.0, excess_nll: float | None = None,
    posterior_sigma: float | None = None,
) -> tuple[list[PositionInfo], str]:
    """Union full-alphabet per-slot posteriors with sequence posteriors to prevent Viterbi prefix collapse."""
    seq_pos = _positions_from_ranked(ranked, best_text, phys_only_text)
    temp_slot = _slot_temp(model, sigma_obs, fit_alpha_rmse, excess_nll)
    if model == MODEL_EXACT and posterior_sigma is not None:
        temp_slot = 2.0 * posterior_sigma ** 2
    c_to_i = {ch: idx for idx, ch in enumerate(charset)}
    out, honest = [], []
    for t, ch in enumerate(best_text):
        sp = seq_pos[t] if t < len(seq_pos) else PositionInfo(index=t, best_char=ch, phys_char=phys_only_text[t] if t < len(phys_only_text) else ch, display_char="□", tied_best=len(charset), local_gap=0.0, is_uncertain=True)
        if t < len(slot_costs) and slot_costs[t].size > 0:
            sc_t = slot_costs[t].astype(np.float64)
            probs, order, k_slot_cred = _probs_and_cred(sc_t, temp_slot)
            ci = c_to_i.get(ch)
            is_u = sp.is_uncertain or (k_slot_cred > 1) or ((float(probs[ci]) if ci is not None else 0.0) < 0.80)
            tied = max(sp.tied_best, k_slot_cred)
            # The API returns the entire credible set. Only the CLI preview is truncated.
            # A sparse observation can tie hundreds of glyphs at the cutoff.
            support = [charset[int(i)] for i in order[:k_slot_cred]]
            cred = list(dict.fromkeys(sp.credible_set_95 + support))
            gap = float(sc_t[int(order[1])] - sc_t[int(order[0])]) if sc_t.size > 1 else sp.local_gap
            top_items = [SlotCandidate(char=charset[int(i)], score=round(float(sc_t[int(i)]), 4), prob=round(float(probs[int(i)]), 4)) for i in order[:6]]
        else:
            is_u, tied, cred, gap, top_items = True, max(sp.tied_best, len(charset)), sp.credible_set_95, sp.local_gap, sp.top
        disp = "□" if is_u else ch
        honest.append(disp)
        out.append(PositionInfo(index=t, best_char=ch, phys_char=sp.phys_char, display_char=disp, tied_best=tied, local_gap=round(gap, 4), is_uncertain=is_u, credible_set_95=cred, top=top_items))
    return out, "".join(honest)


def _audit_variable_width_positions(
    best_text: str, base_positions: list[PositionInfo], obs_stack: np.ndarray,
    xs_rel: np.ndarray, ys_rel: np.ndarray, sprites: np.ndarray, advances: np.ndarray,
    grad2: np.ndarray | None, base_y: int, x_pad: int, charset: str, sx0: int, br: int,
    *, model: int, pert_r: int, sigma_obs: float, sigma_pos: float,
    subseq: str = "", not_substr: str = "", full_prefix: str = "", full_suffix: str = "",
    fit_alpha_rmse: float = 0.0, excess_nll: float | None = None, additive: bool = False,
    posterior_sigma: float | None = None,
) -> tuple[list[PositionInfo], str]:
    """Fixed-context width-compatible single-position posterior audit to catch K-best prefix collapse."""
    if not best_text:
        return base_positions, ""
    c_to_i = {ch: idx for idx, ch in enumerate(charset)}
    xs_int, ys_int = sx0 + xs_rel, base_y - br + ys_rel
    h_g, w_g = sprites.shape[1], sprites.shape[2]
    valid_y, ys_clip = (ys_int >= 0) & (ys_int < h_g), np.clip(ys_int, 0, h_g - 1)
    _, n_rows, n_cols = obs_stack.shape
    var0 = max(1e-6, float(sigma_obs) ** 2)
    sp2, sig2 = float(sigma_pos) ** 2, max(1e-6, 2.0 * var0)
    temp_slot = _slot_temp(model, sigma_obs, fit_alpha_rmse, excess_nll)
    if model == MODEL_EXACT and posterior_sigma is not None:
        temp_slot = 2.0 * posterior_sigma ** 2
    n_c = len(charset)
    pred_raw = np.zeros((n_rows, n_cols), dtype=np.float32) if additive else None
    g2_raw = np.zeros((n_rows, n_cols), dtype=np.float32) if (additive and model == MODEL_CONTINUOUS_PSF and grad2 is not None) else None
    if pred_raw is not None:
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

    out, honest, pen_x = [], [], 0.0
    for i, ch in enumerate(best_text):
        pos = base_positions[i] if i < len(base_positions) else PositionInfo(index=i, best_char=ch, phys_char=ch, display_char="□", tied_best=1, local_gap=0.0, is_uncertain=True)
        ci0 = c_to_i.get(ch)
        if ci0 is None:
            out.append(pos)
            honest.append(pos.display_char)
            continue
        adv_i, p_int = float(advances[ci0]), int(round(pen_x))
        touched = ([ka for ka in range(n_cols) if 0 <= int(xs_int[ka]) - p_int + x_pad < w_g] if additive
                   else list(range(int(np.searchsorted(xs_int, p_int)), min(int(np.searchsorted(xs_int, int(round(pen_x + adv_i)))), n_cols))))
        tol_w = max(1.5, 0.25 * adv_i)
        compat = [ci for ci in range(n_c) if abs(float(advances[ci]) - adv_i) <= tol_w]
        if len(compat) < min(n_c, 4):
            compat = sorted(range(n_c), key=lambda ci: abs(float(advances[ci]) - adv_i))[: min(n_c, 4)]
        if subseq or not_substr:
            pre, suf = full_prefix + best_text[:i], best_text[i + 1 :] + full_suffix
            compat = [ci for ci in compat if (not subseq or _is_subseq(subseq, pre + charset[ci] + suf)) and (not not_substr or not_substr not in pre + charset[ci] + suf)] or compat
        if ci0 not in compat:
            compat.append(ci0)
        pen_x += adv_i
        if not touched:
            is_u = pos.is_uncertain or (len(compat) > 1)
            disp = "□" if is_u else ch
            honest.append(disp)
            out.append(PositionInfo(index=i, best_char=ch, phys_char=pos.phys_char, display_char=disp, tied_best=max(pos.tied_best, len(compat)), local_gap=pos.local_gap, is_uncertain=is_u, credible_set_95=list(dict.fromkeys(pos.credible_set_95 + [charset[c] for c in compat])), top=pos.top))
            continue
        comp_a = np.asarray(compat, dtype=np.int32)
        costs = np.zeros(comp_a.size, dtype=np.float64)
        for ka in touched:
            xi, o_col = int(xs_int[ka]) - p_int + x_pad, obs_stack[:, :, ka]
            if model == MODEL_GMM_EXACT and not additive:
                pr = max(0, pert_r)
                win_v = np.zeros((comp_a.size, n_rows, (2 * pr + 1) ** 2), dtype=np.float32)
                idx_w = 0
                for dy in range(-pr, pr + 1):
                    y_d = ys_int + dy
                    vy, yc = (y_d >= 0) & (y_d < h_g), np.clip(y_d, 0, h_g - 1)
                    for dx in range(-pr, pr + 1):
                        if 0 <= xi + dx < w_g:
                            win_v[:, :, idx_w] = sprites[comp_a][:, yc, xi + dx] * vy[None, :]
                        idx_w += 1
                d2 = -((win_v[:, None, :, :] - o_col[None, :, :, None]) ** 2) / sig2
                mx = np.max(d2, axis=3)
                costs += -np.sum(mx + np.log(np.mean(np.exp(d2 - mx[:, :, :, None]), axis=3)), axis=(1, 2))
                continue
            in_x = 0 <= xi < w_g
            if additive and pred_raw is not None:
                if in_x:
                    vals = np.clip((pred_raw[:, ka] - sprites[ci0, ys_clip, xi] * valid_y)[None, :] + sprites[comp_a][:, ys_clip, xi] * valid_y[None, :], 0.0, 1.0)
                    g2v = (((g2_raw[:, ka] - grad2[ci0, ys_clip, xi] * valid_y)[None, :] + grad2[comp_a][:, ys_clip, xi] * valid_y[None, :]) if (model == MODEL_CONTINUOUS_PSF and grad2 is not None and g2_raw is not None) else np.zeros_like(vals))
                else:
                    vals = np.clip(np.broadcast_to(pred_raw[:, ka][None, :], (comp_a.size, n_rows)), 0.0, 1.0)
                    g2v = np.zeros_like(vals)
            else:
                vals = (sprites[comp_a][:, ys_clip, xi] * valid_y[None, :]) if in_x else np.zeros((comp_a.size, n_rows), dtype=np.float32)
                g2v = ((grad2[comp_a][:, ys_clip, xi] * valid_y[None, :]) if (in_x and model == MODEL_CONTINUOUS_PSF and grad2 is not None) else np.zeros_like(vals))
            diff = vals[:, None, :] - o_col[None, :, :]
            if model == MODEL_EXACT:
                costs += np.sum(diff * diff, axis=(1, 2))
            elif model == MODEL_CONTINUOUS_PSF:
                var = np.maximum(1e-6, var0 + sp2 * g2v)[:, None, :]
                costs += np.sum(0.5 * ((diff * diff) / var + np.log(2.0 * math.pi * var)), axis=(1, 2))
            else:
                costs += np.sum((diff * diff) / sig2, axis=(1, 2))
        probs, order, k_cred = _probs_and_cred(costs, temp_slot)
        is_u = pos.is_uncertain or (k_cred > 1) or (float(probs[compat.index(ci0)]) < 0.80)
        disp = "□" if is_u else ch
        honest.append(disp)
        out.append(PositionInfo(
            index=i, best_char=ch, phys_char=pos.phys_char, display_char=disp, tied_best=max(pos.tied_best, k_cred),
            local_gap=round(float(costs[int(order[1])] - costs[int(order[0])]) if costs.size > 1 else pos.local_gap, 4),
            is_uncertain=is_u, credible_set_95=list(dict.fromkeys(pos.credible_set_95 + [charset[int(comp_a[int(j)])] for j in order[:k_cred]])),
            top=[SlotCandidate(char=charset[int(comp_a[int(j)])], score=round(float(costs[int(j)]), 4), prob=round(float(probs[int(j)]), 4)) for j in order[:6]],
        ))
    return out, "".join(honest)


_Paths = list[tuple[float, float, list[int], int]]
_MEAN_SEARCH_SIGMA = 0.008


def _refine_mean_trie(
    configs: list[dict[str, Any]], get_sprites: Callable[..., SpriteBank], obs: np.ndarray, trie: dict[str, Any],
    charset: str, initial_sse: float, initial_paths: _Paths, prefix: list[int], suffix: list[int], max_len: int,
    top_k: int, model: int, sigma_obs: float, sigma_pos: float, lm_weight: float, spec: DegradationSpec,
    rescreen: Callable[[MeanFit], list[dict[str, Any]]],
) -> tuple[dict[str, Any], SpriteBank, _Paths, float, float] | None:
    """Propose whole-line transforms, then verify the winning one with a fresh beam."""
    scale = 2.0 * _MEAN_SEARCH_SIGMA ** 2 * lm_weight
    search = MeanSearch(obs, initial_sse, charset)
    cutoff = search.cutoff
    limits = dict(prefix_ids=prefix, suffix_ids=suffix, max_len=max_len)
    rp, backend = configs[0]["render_params"], configs[0]["backend"]

    def candidates():
        yield from configs[:2]
        # If the integer-grid shortlist still fits poorly, screen the original
        # sizes at the complementary half-pixel phase before pruning them.
        for phase in (MeanFit(0.94, 0.5, 0.5), MeanFit(0.94), MeanFit(0.94, -0.3, -0.3),
                      MeanFit(0.94, -0.25, 0.25), MeanFit(0.94, 0.25, -0.25)):
            if (search.best.sse if search.best else initial_sse) > obs.size * 0.0035 ** 2:
                yield from rescreen(phase)[:3]

    origins, seed_windows = set(), set()
    checked_origin = None

    def check_neighbors(anchor):
        grid = anchor.config["native_grid"]
        sp, adv, _, _, _, by, xp = anchor.bank
        trial = anchor.fit.transform(sp)
        for x in (anchor.sx - 1, anchor.sx + 1):
            paths = dp_trie_variable_width(
                obs, grid.xs_rel, grid.ys_rel, trial, adv, by, xp, x, anchor.br, trie, model=MODEL_EXACT,
                box_mean_w=max(1, round(anchor.config["b_orig"])), lm_scale=scale, beam_k=96, top_k=4, **limits,
            )
            search.consider_batch(anchor.config, anchor.bank, x, anchor.br, [p[2] for p in paths],
                                  lambda text: scale * en_word_nll(text))

    for index, cfg in enumerate(candidates()):
        origin = (cfg["font_path"], cfg["size"], cfg["no_hint"], id(cfg["native_grid"]), cfg["sx0"], cfg["base_rel"], cfg.get("phase"))
        if origin in origins:
            continue
        origins.add(origin)
        grid, bw = cfg["native_grid"], max(1, round(cfg["b_orig"]))
        bank = get_sprites(Path(cfg["font_path"]), cfg["size"], cfg["no_hint"], cfg["b_orig"], rp, backend)
        sp, adv, _, _, _, by, xp = bank
        sx0, br0 = round(cfg["sx0"]), round(cfg["base_rel"])
        inputs = (obs, grid.xs_rel, grid.ys_rel)
        # A translation halfway between two pixel centers is independent of
        # direction up to an integer shift. Cover both axes with four phases.
        seeds = (MeanFit(), MeanFit(0.94), MeanFit(0.94, 0.5, 0.5),
                 MeanFit(0.94, 0.5, 0.0), MeanFit(0.94, 0.0, 0.5))

        def proposals_by_origin():
            # A narrow search can lose the original spelling when the first
            # word differs in width. Always fit the original wide beam first.
            if index == 0:
                yield sx0, br0, initial_paths[:5]
            if "phase" in cfg:
                trial = cfg["phase"].transform(sp)
                paths = dp_trie_variable_width(
                    *inputs, trial, adv, by, xp, sx0, br0, trie, model=MODEL_EXACT,
                    box_mean_w=bw, lm_scale=scale, beam_k=80, top_k=5, **limits,
                )
                yield sx0, br0, paths
            # Re-screening can return the same font and origin with a different
            # phase. The local seed beams are independent of that phase.
            if origin[:-1] in seed_windows:
                return
            seed_windows.add(origin[:-1])
            pairs = [(x, y) for x in range(sx0 - 2, sx0 + 3) for y in range(br0 - 1, br0 + 2)]
            xs, ys = np.asarray(pairs, dtype=np.int32).T
            for seed in seeds:
                trial = seed.transform(sp) if seed != MeanFit() else sp
                scores = dp_trie_batch_score(
                    *inputs, trial, adv, by, xp, xs, ys, trie, model=MODEL_EXACT,
                    box_mean_w=bw, lm_scale=scale, beam_k=32,
                )
                idx = int(np.argmin(scores))
                if scores[idx] >= INF_COST * 0.5:
                    continue
                x, y = pairs[idx]
                paths = dp_trie_variable_width(
                    *inputs, trial, adv, by, xp, x, y, trie, model=MODEL_EXACT,
                    box_mean_w=bw, lm_scale=scale, beam_k=80, top_k=5, **limits,
                )
                yield x, y, paths

        for sx, br, proposals in proposals_by_origin():
            search.consider_batch(cfg, bank, sx, br, [p[2] for p in proposals], lambda text: scale * en_word_nll(text))
            if search.at_noise_floor():
                break
            # A one-pixel change in the first word's advance can preserve the
            # entire suffix. Check adjacent origins using the fitted phase
            # before paying for another full font/size sweep.
            anchor = search.best
            if (checked_origin is None and anchor is not None and anchor.config is cfg
                    and anchor.sse <= obs.size * 0.008 ** 2):
                checked_origin = anchor
                check_neighbors(anchor)
                if search.at_noise_floor():
                    break
        if search.at_noise_floor():
            break

    if search.best is None:
        return None
    # A different font may have taken the first local check. Audit the
    # eventual winner once as well, unless the residual already matches noise.
    if search.best is not checked_origin and not search.at_noise_floor():
        check_neighbors(search.best)
    # Fonts with similar metrics may reproduce the same word sequence at a
    # smaller residual. Transfer the spelling without reopening a full beam.
    anchor = search.best
    char_ids = {ch: i for i, ch in enumerate(charset)}
    ids = [char_ids[c] for c in anchor.text]
    width = float(anchor.bank[1][ids].sum())
    checked = {anchor.config["font_path"]}
    for other in configs:
        if other["font_path"] in checked or other["native_grid"] is not anchor.config["native_grid"]:
            continue
        checked.add(other["font_path"])
        if len(checked) > 4:
            break
        alt = dict(anchor.config, font_path=other["font_path"], no_hint=other["no_hint"])
        trial = get_sprites(Path(alt["font_path"]), alt["size"], alt["no_hint"], alt["b_orig"], rp, backend)
        if abs(float(trial[1][ids].sum()) - width) <= 2:
            search.consider(alt, trial, anchor.sx, anchor.br, ids, lambda text: scale * en_word_nll(text))
    cfg, bank, fit, sx, br, sse, _, _ = search.best
    grid, bw = cfg["native_grid"], max(1, round(cfg["b_orig"]))
    sp, adv, g2, hg, wg, by, xp = bank
    sp = fit.transform(sp)
    if model == MODEL_CONTINUOUS_PSF:
        sp, g2 = prep_sprites(sp, compute_grad2=True)
        # A clean, well aligned grid can have much less noise than the PSF
        # screening floor. Retain any explicitly requested noise and jitter.
        measured = math.sqrt(sse / obs.size)
        declared = (spec.noise_std + 0.6 * spec.dither_bound) / 255.0
        sigma_obs = min(sigma_obs, max(1 / 255, declared, 1.5 * measured))
        if not spec.jitter_radius:
            sigma_pos = min(sigma_pos, max(0.05, 10.0 * measured))
    paths = dp_trie_variable_width(
        obs, grid.xs_rel, grid.ys_rel, sp, adv, by, xp, sx, br, trie, grad2=g2,
        model=model, sigma_obs=sigma_obs, sigma_pos=sigma_pos, box_mean_w=bw,
        lm_scale=scale if model == MODEL_EXACT else lm_weight, beam_k=160, top_k=top_k, **limits,
    )
    if model == MODEL_EXACT:
        paths = [p for p in paths if p[1] < cutoff]
    else:
        # PSF returns NLL. Check every path's SSE before the sentence scorer
        # can promote an alternative to first place.
        verified = []
        for path in paths:
            text = "".join(charset[i] for i in path[2])
            _, pred = _render_full_line_alpha(text, obs[0], sp, adv, hg, wg, by, xp, charset,
                                               sx, br, grid.xs_rel, grid.ys_rel, additive=True)
            if float(np.sum((obs - pred) ** 2)) < cutoff:
                verified.append(path)
        paths = verified
    if not paths:
        return None
    calibrated = dict(cfg, sx0=float(sx), base_rel=float(br), mean_fit=fit, font_candidates=search.alternatives(),
                      render_params=rp, backend=backend, search_paths=len(search.seen),
                      score=_metric_from_cost(paths[0][1], model, obs.size))
    return calibrated, (sp, adv, g2, hg, wg, by, xp), paths, sigma_obs, sigma_pos


def solve_proportional_lattice(
    targets: list[np.ndarray], spec: DegradationSpec, *, charset: str,
    font_paths: list[Path] | None = None, size: float | None = None, sizes: list[int] | None = None,
    calibration: dict[str, Any] | None = None, lang: str = "en", lm_weight: float = 0.0,
    beam_width: int = 32, margin: float = 0.0, min_gap: float = 0.5, subseq: str = "",
    not_substr: str = "", prefix: str = "", suffix: str = "", accept_partial_subseq: bool = False,
    rescorer: SentenceRescorer | None = None, phys_gate: float | None = None,
    likelihood_model: str | int | None = None, native_grid: NativeGrid | None = None, _allow_trie: bool = True,
) -> tuple[RegionResult, dict[str, Any]]:
    """Unified Rust-accelerated proportional-font decoder (exact, continuous_psf, gmm_exact, box_hist)."""
    if not targets:
        raise ValueError("targets must contain at least one frame")
    if not charset:
        raise ValueError("charset cannot be empty")
    uniform_grid = False
    if native_grid is None and (calibration is None or calibration.get("native_grid") is None):
        spec, uniform_grid = resolve_grid_phase(targets, spec)
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape[:2]
    bx, by = (4.0, 4.0) if spec.kind == "pixel_scatter" else (float(spec.block_x), float(spec.block_y))
    is_blur = spec.kind in BLUR_KINDS
    blur_kernel, blur_sig = None, 0.0
    if is_blur:
        norm_targets, blur_kernel, blur_sig = prepare_blur(norm_targets, spec)
    is_mean_pert = spec.kind == "jittered_mean"
    use_box_mean = spec.kind in ("mean_srgb", "mean_linear", "jittered_mean")
    use_linear_conv = use_box_mean or is_blur
    is_gmm_spec = (spec.kind == "stochastic_point" and 0.0 < float(spec.jitter_radius) < min(bx, by) * 0.5) or spec.kind in ("jittered_mean", "pixel_scatter")
    is_full_block_stoch = spec.kind == "stochastic_point" and not is_gmm_spec and len(norm_targets) > 1 and likelihood_model is None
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
        sigma_obs, sigma_pos = max(0.08, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0), 0.0
    else:
        sigma_obs, sigma_pos = max(0.04, (float(spec.noise_std) / (3.0 if is_mean_pert else 1.0) + 0.6 * float(spec.dither_bound)) / 255.0), 0.0

    if native_grid is not None:
        obs_alphas, xs_rel, ys_rel, cand_grids = native_grid.obs_alphas, native_grid.xs_rel, native_grid.ys_rel, [native_grid]
    elif calibration is not None and calibration.get("native_grid") is not None:
        ng: NativeGrid = calibration["native_grid"]
        obs_alphas, xs_rel, ys_rel, cand_grids = ng.obs_alphas, ng.xs_rel, ng.ys_rel, [ng]
    elif is_blur:
        ng_b, obs_alphas, xs_rel, ys_rel = _extract_blur_alpha_grid(norm_targets, spec, blur_sig)
        cand_grids = [ng_b]
    else:
        cand_grids, obs_alphas, xs_rel, ys_rel = _candidate_grids_for_spec(targets, spec, bx, size, allow_alt=(not uniform_grid and model != MODEL_GMM_EXACT))
        if is_mean_pert or spec.kind == "pixel_scatter":
            cand_grids = [_make_uniform_grid(obs_alphas, bx, by, xs_rel, ys_rel, bx)]

    obs_alpha = obs_alphas[0]
    obs_stack = np.stack(obs_alphas, axis=0).astype(np.float32)
    n_pix = max(1, int(obs_stack.size))
    h_blk, obs_bits, n_active = _empirical_bit_budget(obs_alpha)
    use_grad2, native_ok = (model == MODEL_CONTINUOUS_PSF), has_native_core()
    cmap = {ch: i for i, ch in enumerate(charset)}
    subseq_ids = [cmap[ch] for ch in subseq if ch in cmap] if subseq else []
    prefix_ids = [cmap[ch] for ch in prefix if ch in cmap] if prefix else []
    suffix_ids = [cmap[ch] for ch in suffix if ch in cmap] if suffix else []
    kmp_np = _kmp_table_np(not_substr, charset) if not_substr else None
    use_rescorer = rescorer if rescorer is not None else build_rescorer(lm_weight=lm_weight, charset=charset)
    en_trie_cand = (
        build_en_word_trie(charset, max_words=10000 if is_blur and blur_sig >= 4.0 else 5000)
        if (_allow_trie and model in (MODEL_EXACT, MODEL_CONTINUOUS_PSF) and lang in ("en", "auto") and lm_weight > 0.0
            and not isinstance(use_rescorer, NullRescorer) and not subseq and not not_substr
            and not is_full_block_stoch and not accept_partial_subseq)
        else None
    )
    # Convolution needs the overlapping-sprite Trie from the start. Point samples
    # use the cheaper character DP for screening and rerank the shortlist below.
    en_trie = en_trie_cand if use_linear_conv else None
    trie_lm_scale = float(lm_weight) * 2.0 * (0.015 if use_box_mean else 0.010) ** 2 if model == MODEL_EXACT else float(lm_weight)

    def _calibration_bound(cost: float) -> float:
        if is_full_block_stoch or cost >= INF_COST * 0.5:
            return INF_COST
        if model == MODEL_CONTINUOUS_PSF:
            # Absolute NLL can be negative. Apply relative slack only to excess NLL.
            return cost + 3.0 + 0.35 * max(0.0, cost - _excess_psf_floor(obs_stack, sigma_obs))
        if en_trie is not None:
            return cost * 1.15 + 0.005
        return cost * 1.35 + (0.015 * n_pix if model == MODEL_EXACT else 3.0)

    uni_arr, in_dp_lm_w = None, 0.0
    if en_trie is None and lm_weight > 0.0 and not isinstance(use_rescorer, NullRescorer) and model != MODEL_EXACT:
        lm_u = LanguageModel(lang if lang in ("zh", "en", "mixed", "auto") else "en")
        uni_arr, in_dp_lm_w = np.array([lm_u.unigram_logp(ch) for ch in charset], dtype=np.float32), lm_weight * 0.1

    sprite_cache: dict[tuple[str, float, bool, float, RenderParams, str], tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int]] = {}

    def _get_sprites(fp_p: Path, sz_p: float, nh_p: bool, bo_p: float, rp: RenderParams = RenderParams(), backend: str = "freetype"):
        key = (str(_resolve_path(str(fp_p))), float(sz_p), bool(nh_p), float(bo_p), rp, backend)
        if key not in sprite_cache:
            bm = (max(1, int(round(bo_p if abs(bo_p - bx) > 1e-4 else by))), max(1, int(round(bo_p)))) if use_box_mean else None
            sprite_cache[key] = render_sprite_bank(fp_p, sz_p, charset, no_hint=nh_p, backend=backend, params=rp, box_mean=bm, blur_sigma=blur_sig, blur_kernel=blur_kernel, compute_grad2=use_grad2)
        return sprite_cache[key]

    def _score_batch(obs_s: np.ndarray, xr_s: np.ndarray, yr_s: np.ndarray, sp_s: np.ndarray, adv_s: np.ndarray,
                     g2_s: np.ndarray | None, by_s: int, xp_s: int, sx_a: np.ndarray, br_a: np.ndarray,
                     *, q: int, bm_w: int, beam_k: int, open_right: bool = False, best_bound: float = INF_COST) -> np.ndarray:
        if en_trie is not None:
            return dp_trie_batch_score(obs_s, xr_s, yr_s, sp_s, adv_s, by_s, xp_s, sx_a, br_a, en_trie,
                                       grad2=g2_s, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                                       q=q, open_right=open_right, lm_scale=trie_lm_scale, box_mean_w=bm_w, beam_k=beam_k, best_bound=best_bound)
        return dp_batch_score(obs_s, xr_s, yr_s, sp_s, adv_s, by_s, xp_s, sx_a, br_a,
                              grad2=g2_s, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
                              q=q, open_right=open_right, box_mean_w=bm_w, beam_k=beam_k, best_bound=best_bound)

    def _local_rp(rsx0: int, rbr0: int, r_bo: float) -> list[tuple[int, int]]:
        rbm_w = blur_bm_w if is_blur else (max(1, int(round(r_bo))) if use_box_mean else 0)
        lo = (rsx0 - 4) if is_blur else (-(rbm_w // 2) if use_box_mean else 0)
        hi = (rsx0 + 5) if is_blur else ((rbm_w - (rbm_w // 2) + 2) if use_box_mean else max(int(round(r_bo)) + 4, rsx0 + 4))
        return [(rsx0 + ds, rbr0 + db) for ds in (-1, 0, 1) for db in (-1, 0, 1) if lo <= rsx0 + ds < hi and rbr0 + db >= 2]

    cfg_specs: list[tuple[Path, float, bool, NativeGrid, list[int], list[int] | None]] = []
    if calibration is not None and calibration.get("top_cals"):
        short_cal, seen_c = int(calibration.get("n_cols", 99)) <= 10, set()
        for idx_tc, tc in enumerate(calibration["top_cals"][:6]):
            fp_tc, sz_tc, nh_tc, bo_tc = Path(tc["font_path"]), float(tc["size"]), bool(tc.get("no_hint", True)), float(tc.get("b_orig", bx))
            g_tc = tc.get("native_grid") or _make_uniform_grid(obs_alphas, bx, by, xs_rel, ys_rel, bo_tc)
            sx_tc = int(round(float(tc["sx0"])))
            sx_g = list(range(max(0, sx_tc - 3), sx_tc + 4))
            for sz_v in ([v for v in (sz_tc - 1.0, sz_tc, sz_tc + 1.0) if v >= 12.0] if (size is None and short_cal and idx_tc < 3) else [sz_tc]):
                kc = (str(_resolve_path(str(fp_tc))), sz_v, nh_tc, bo_tc)
                if kc not in seen_c:
                    seen_c.add(kc)
                    cfg_specs.append((fp_tc, sz_v, nh_tc, g_tc, sx_g, None))
    elif calibration is not None:
        fp_c, sz_c, nh_c, bo_c = Path(calibration["font_path"]), float(calibration["size"]), bool(calibration.get("no_hint", True)), float(calibration.get("b_orig", bx))
        g_c = calibration.get("native_grid") or _make_uniform_grid(obs_alphas, bx, by, xs_rel, ys_rel, bo_c)
        sx_c, bo_i = int(round(float(calibration["sx0"]))), max(1, int(round(bo_c)))
        sx_set = set(range(max(0, sx_c - 2), sx_c + 3))
        if calibration.get("free_baseline"):
            shifts = {-bo_i, bo_i} | ({int(round(float(calibration["sx_shift"])))} if calibration.get("sx_shift") else set())
            for delta_b in shifts:
                if sx_c + delta_b >= -2:
                    sx_set.update(range(max(0, sx_c + delta_b - 2), sx_c + delta_b + 3))
        br_c = calibration.get("base_rel")
        br_g = None if (br_c is None or calibration.get("free_baseline")) else [int(round(float(br_c) + d)) for d in (-2, -1, 0, 1, 2)]
        cfg_specs.append((fp_c, sz_c, nh_c, g_c, sorted(sx_set), br_g))
    else:
        cand_fonts = list(font_paths) if font_paths else list_proportional_fonts(charset=charset)
        for g_cand in cand_grids:
            bo = _grid_step(g_cand, bx)
            if is_blur:
                ar_b, ac_b = np.where(obs_alpha.max(axis=1) > 0.08)[0], np.where(obs_alpha.max(axis=0) > 0.08)[0]
                y0_b, y1_b, x0_b = (int(ys_rel[ar_b[0]]) if ar_b.size else 0), (int(ys_rel[ar_b[-1]]) if ar_b.size else h), (int(xs_rel[ac_b[0]]) if ac_b.size else 0)
                cand_sizes = [float(size)] if size is not None else ([float(s) for s in sizes] if sizes is not None else sorted({max(10.0, float(int(round(max(12.0, float(y1_b - y0_b) - 1.5 * blur_sig) * m)))) for m in (0.85, 1.0, 1.15, 1.3)}))
                bm_b = max(4, int(round(max(1.0, blur_sig) * 3.0)))
                sx_g_i = list(range(-x0_b - bm_b // 2, -x0_b + bm_b // 2 + 4, 2))
                br_est = int(round(y0_b + (y1_b - y0_b) * 0.78))
                br_g_i: list[int] | None = list(range(max(2, br_est - 6), br_est + 7, 2))
            else:
                cand_sizes = _cand_sizes_for_bo(bo, bx, obs_alpha, by, size, sizes, is_diluted=use_box_mean)
                bo_i = max(1, int(round(bo)))
                sx_lo, sx_max = (-(bo_i // 2), bo_i - (bo_i // 2) + 2) if use_box_mean else (0, max(bo_i + 4, int(round(max(cand_sizes) * 0.55))))
                sx_g_i = list(range(sx_lo, max(sx_lo + 2, sx_max), 2 if (en_trie is not None and use_box_mean) else 1))
                br_g_i = None
            for fp in cand_fonts:
                if is_blur and size is None and not sizes and len(charset) <= 128 and en_trie is not None:
                    extent = max(6, y1_b - y0_b)
                    lo = max(9, round((extent - 3 * blur_sig) * 0.9))
                    hi = max(lo + 1, min(80, round(extent * 2.0)))
                    layouts = _blur_layouts(fp, charset, obs_alpha, ys_rel, blur_kernel, blur_sig,
                                            list(range(lo, hi + 1)), list(range(max(2, br_est - 8), br_est + 9)))
                    for rank, (_, sz, base) in enumerate(layouts):
                        bases = [base, base - 1, base + 1] if rank < 2 else [base]
                        cfg_specs.append((fp, float(sz), False, g_cand, sx_g_i, bases))
                    continue
                for nh in ((False,) if use_box_mean else ((True, False) if fp.suffix.lower() == ".otf" else (False,))):
                    for sz in cand_sizes:
                        cfg_specs.append((fp, sz, nh, g_cand, sx_g_i, br_g_i))

    has_desc = any(ch in "gjpqyQ,_;" for ch in charset)
    blur_bm_w = max(4, int(round(max(1.0, blur_sig) * 3.0))) if is_blur else 0

    def _build_pairs(obs_sub: np.ndarray, g_cur: NativeGrid, sp: np.ndarray, adv: np.ndarray, hg: int, wg: int,
                     by_g: int, xp_g: int, sz_v: float, sx_grid: list[int], br_grid: list[int] | None, max_pairs: int) -> list[tuple[int, int]]:
        br_lo = max(2, int(round(sz_v * 0.25)))
        br_hi = max(br_lo + 1, int(round(sz_v * 0.90))) + (max(1, int(round(_grid_step(g_cur, bx) if abs(_grid_step(g_cur, bx) - bx) > 1e-4 else by))) // 2 if use_box_mean else 0)
        cand_brs = br_grid if br_grid is not None else _filter_brs(obs_sub, sp, g_cur.ys_rel, by_g, hg, list(range(br_lo, br_hi + 1)), pert_r=pert_r, check_blank=(model == MODEL_EXACT and not use_linear_conv), has_descenders=has_desc, diluted=use_box_mean)
        sx_arr = np.array(sx_grid, dtype=np.int32)
        sx_center, br_center = (float(sx_arr[sx_arr.size // 2]) if sx_arr.size else 0.0), sz_v * 0.65
        min_adv_i = max(1, int(round(float(np.min(adv)))))
        c1_v = obs_sub[:, 1] if (not is_blur and not is_full_block_stoch and obs_sub.shape[1] >= 2 and float(obs_sub[:, 1].max()) > 0.1 and float(obs_sub[:, 0].max()) <= 0.06) else None
        pairs: list[tuple[float, float, float, int, int]] = []
        for br_i in cand_brs:
            if c1_v is not None and sx_arr.size > 0:
                errs = _c1_err_vec(sp, by_g - br_i + g_cur.ys_rel, hg, wg, sx_arr, xp_g, c1_v, pert_r, overshoot_only=use_linear_conv)
                keep = np.where((errs < (0.08 if model == MODEL_EXACT else 0.12)) | (sx_arr >= min_adv_i))[0]
                if keep.size == 0:
                    keep = np.argsort(errs)[: min(6 if model != MODEL_EXACT else 4, errs.size)]
                for ki in keep:
                    sx_i = int(sx_arr[ki])
                    pairs.append((0.0 if sx_i >= min_adv_i else round(float(errs[ki]), 3), abs(float(sx_i) - sx_center) if calibration is not None else 0.0, abs(float(br_i) - br_center), sx_i, br_i))
            else:
                for sx_i in sx_arr:
                    pairs.append((0.0, abs(float(sx_i) - sx_center) if calibration is not None else 0.0, abs(float(br_i) - br_center), int(sx_i), br_i))
        pairs.sort()
        return [(p[3], p[4]) for p in _interleave_c1_pairs(pairs, max_pairs)]

    unique_fg_count = len({(_resolve_path(str(item[0])), item[2], item[3].label) for item in cfg_specs})
    if calibration is None and len(cfg_specs) > (24 if model == MODEL_EXACT else 12) and not (en_trie is not None and unique_fg_count <= 10):
        screen_cols = min(obs_alpha.shape[1], 14)
        is_prefix, sc_stack = screen_cols < obs_alpha.shape[1], obs_stack[:, :, :screen_cols]
        by_fg: dict[tuple[Path, bool, str], list[tuple[Path, float, bool, NativeGrid, list[int], list[int] | None]]] = {}
        for item in cfg_specs:
            by_fg.setdefault((_resolve_path(str(item[0])), item[2], item[3].label), []).append(item)
        s1_cap = 32 if (en_trie is not None and not use_box_mean) else (64 if native_ok else 10)
        hit_thr = (0.008 * 0.008 * sc_stack[0].size) if model == MODEL_EXACT else 0.5
        s1_rank: list[tuple[float, int, tuple[Path, bool, str]]] = []
        for key_fg, grp in by_fg.items():
            best_g, best_sx = INF_COST, 0
            samples = grp if len(grp) <= 4 else [grp[0], grp[len(grp) // 3], grp[2 * len(grp) // 3], grp[-1]]
            for fp_s, sz_s, nh_s, g_s, sx_g_s, br_g_s in samples:
                bo_s = _grid_step(g_s, bx)
                sp_s, adv_s, g2_s, hg_s, wg_s, by_s, xp_s = _get_sprites(fp_s, sz_s, nh_s, bo_s)
                sc_xr = g_s.xs_rel[:screen_cols]
                g_sub = NativeGrid(obs_alphas=[sc_stack[0]], xs_rel=sc_xr, ys_rel=g_s.ys_rel, xs_nat=sc_xr, ys_nat=g_s.ys_rel, scale_x=g_s.scale_x, scale_y=g_s.scale_y, b_lo=g_s.b_lo, b_hi=g_s.b_hi, is_alternating=g_s.is_alternating, edge_resid=g_s.edge_resid, label=g_s.label)
                ep = _build_pairs(sc_stack[0], g_sub, sp_s, adv_s, hg_s, wg_s, by_s, xp_s, sz_s, sx_g_s, br_g_s, s1_cap)
                if not ep:
                    continue
                sx_a, br_a = np.array([p[0] for p in ep], dtype=np.int32), np.array([p[1] for p in ep], dtype=np.int32)
                scores = _score_batch(sc_stack, sc_xr, g_s.ys_rel, sp_s, adv_s, g2_s, by_s, xp_s, sx_a, br_a, q=2, bm_w=blur_bm_w if is_blur else (max(1, int(round(bo_s))) if use_box_mean else 0), beam_k=20 if en_trie is not None else (8 if use_linear_conv else 12), open_right=is_prefix)
                bi = int(np.argmin(scores))
                if float(scores[bi]) < best_g:
                    best_g, best_sx = float(scores[bi]), int(sx_a[bi])
                if model == MODEL_EXACT and best_g < hit_thr:
                    break
            s1_rank.append((best_g, best_sx, key_fg))
        s1_rank.sort(key=lambda t: t[0])
        keep_k = 4 if (model != MODEL_EXACT and len(cfg_specs) <= 36) else 6
        cfg_specs = [
            (fp_s, sz_s, nh_s, g_s, list(range(max(0, sx_s1 - 3), sx_s1 + 4)) if (model == MODEL_EXACT and r_s1 <= hit_thr) else sx_g_s, br_g_s)
            for r_s1, sx_s1, key_fg in s1_rank[:keep_k] for fp_s, sz_s, nh_s, g_s, sx_g_s, br_g_s in by_fg[key_fg]
        ]

    coarse_q = 2 if (use_linear_conv or en_trie is not None) else (4 if obs_alpha.shape[1] > 16 else 2)
    s2_cap = 48 if (en_trie is not None and not use_box_mean) else (256 if (native_ok and len(cfg_specs) <= 16 and model == MODEL_EXACT) else (160 if (native_ok and use_box_mean) else (64 if native_ok else 20)))
    best_cost, best_by_font, stage2_cfgs, stoch_top_pairs = INF_COST, {}, [], []
    fp0, sz0, nh0, g0, sx0_l, _ = cfg_specs[0]
    best_cfg: dict[str, Any] = {"font_path": str(fp0), "size": int(sz0) if float(sz0).is_integer() else sz0, "no_hint": nh0, "b_orig": _grid_step(g0, bx), "native_grid": g0, "sx0": float(sx0_l[0]), "base_rel": float(round(sz0 * 0.72))}
    for fp, sz, nh, g_cur, sx_g, br_g in cfg_specs:
        bo = _grid_step(g_cur, bx)
        sp, adv, g2, hg, wg, by_g, xp_g = _get_sprites(fp, sz, nh, bo)
        ep = _build_pairs(obs_alpha, g_cur, sp, adv, hg, wg, by_g, xp_g, sz, sx_g, br_g, s2_cap)
        if not ep:
            continue
        sx_a, br_a = np.array([p[0] for p in ep], dtype=np.int32), np.array([p[1] for p in ep], dtype=np.int32)
        bb_s2 = _calibration_bound(best_cost)
        bm_w_c = blur_bm_w if is_blur else (max(1, int(round(bo))) if use_box_mean else 0)
        scores = _score_batch(obs_stack, g_cur.xs_rel, g_cur.ys_rel, sp, adv, g2, by_g, xp_g, sx_a, br_a, q=coarse_q, bm_w=bm_w_c, beam_k=24 if en_trie is not None else (10 if use_linear_conv else 16), best_bound=bb_s2)
        bi = int(np.argmin(scores))
        sc_val = float(scores[bi])
        if sc_val >= INF_COST * 0.5:
            continue
        metric_val = _metric_from_cost(sc_val, model, n_pix)
        cfg_d = {"font_path": str(fp), "size": int(sz) if float(sz).is_integer() else sz, "no_hint": nh, "b_orig": float(bo), "native_grid": g_cur, "sx0": float(sx_a[bi]), "base_rel": float(br_a[bi]), "score": float(metric_val)}
        fk = (str(_resolve_path(str(fp))), float(bo))
        if en_trie_cand is not None:
            stage2_cfgs.append(cfg_d)
        if fk not in best_by_font or metric_val < best_by_font[fk][0]:
            best_by_font[fk] = (metric_val, cfg_d)
        if sc_val < best_cost - 1e-6 or (abs(sc_val - best_cost) <= 1e-6 and abs(float(sx_a[bi])) < abs(float(best_cfg["sx0"]))):
            best_cost, best_cfg = sc_val, dict(cfg_d)
            if is_full_block_stoch:
                ord_s = np.argsort(scores)
                picked: list[tuple[int, int]] = []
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
            if en_trie is not None and model == MODEL_EXACT and calibration is None and metric_val <= 0.012:
                chk_p = dp_trie_variable_width(obs_stack, g_cur.xs_rel, g_cur.ys_rel, sp, adv, by_g, xp_g, int(sx_a[bi]), int(br_a[bi]), en_trie, grad2=g2, model=MODEL_EXACT, q=coarse_q, lm_scale=trie_lm_scale, box_mean_w=bm_w_c, beam_k=48, top_k=1, max_len=max(16, int(obs_alpha.shape[1]) * 2))
                if chk_p and _metric_from_cost(chk_p[0][1], MODEL_EXACT, n_pix) <= 0.0025:
                    break

    win_fp, win_sz, win_nh, win_g, win_bo = Path(best_cfg["font_path"]), float(best_cfg["size"]), bool(best_cfg["no_hint"]), best_cfg["native_grid"], float(best_cfg["b_orig"])
    c_sx, c_br = int(round(float(best_cfg["sx0"]))), int(round(float(best_cfg["base_rel"])))
    bm_w_win = blur_bm_w if is_blur else (max(1, int(round(win_bo))) if use_box_mean else 0)
    sx_lo_r = (c_sx - 4) if is_blur else (-(bm_w_win // 2) if use_box_mean else 0)
    sx_lim = (c_sx + 5) if is_blur else ((bm_w_win - (bm_w_win // 2) + 2) if use_box_mean else max(int(round(win_bo)) + 4, c_sx + 4))
    r_pairs = _local_rp(c_sx, c_br, win_bo)
    pass1_best: list[tuple[float, dict[str, Any]]] = []

    if r_pairs:
        ref_q = 2 if (use_linear_conv or en_trie is not None) else 4
        if en_trie is not None:
            for rc_d in (_trie_shortlist(stage2_cfgs) or [best_cfg]):
                rp_local = _local_rp(int(round(float(rc_d["sx0"]))), int(round(float(rc_d["base_rel"]))), float(rc_d["b_orig"]))
                if not rp_local:
                    continue
                r_fp, r_sz0, r_nh, r_g, r_bo = Path(rc_d["font_path"]), float(rc_d["size"]), bool(rc_d["no_hint"]), rc_d["native_grid"], float(rc_d["b_orig"])
                rsx_u, rbr_u = np.array([p[0] for p in rp_local], dtype=np.int32), np.array([p[1] for p in rp_local], dtype=np.int32)
                sp_r, adv_r, g2_r, _, _, by_r, xp_r = _get_sprites(r_fp, r_sz0, r_nh, r_bo)
                sc_r = _score_batch(obs_stack, r_g.xs_rel, r_g.ys_rel, sp_r, adv_r, g2_r, by_r, xp_r, rsx_u, rbr_u, q=ref_q, bm_w=blur_bm_w if is_blur else (max(1, int(round(r_bo))) if use_box_mean else 0), beam_k=64, best_bound=_calibration_bound(best_cost))
                bi = int(np.argmin(sc_r))
                sc_ri = float(sc_r[bi])
                upd_d = {**rc_d, "size": int(r_sz0) if float(r_sz0).is_integer() else float(r_sz0), "sx0": float(rsx_u[bi]), "base_rel": float(rbr_u[bi]), "score": float(_metric_from_cost(sc_ri, model, n_pix))}
                pass1_best.append((sc_ri, upd_d))
                if sc_ri < best_cost - 1e-6 or (abs(sc_ri - best_cost) <= 1e-6 and abs(float(rsx_u[bi])) < abs(float(best_cfg["sx0"]))):
                    best_cost, best_cfg = sc_ri, upd_d
            if size is None and pass1_best:
                for _, rc_d in sorted(pass1_best, key=lambda t: t[0])[:2]:
                    rp_local = _local_rp(int(round(float(rc_d["sx0"]))), int(round(float(rc_d["base_rel"]))), float(rc_d["b_orig"]))
                    if not rp_local:
                        continue
                    r_fp, r_sz0, r_nh, r_g, r_bo = Path(rc_d["font_path"]), float(rc_d["size"]), bool(rc_d["no_hint"]), rc_d["native_grid"], float(rc_d["b_orig"])
                    rsx_u, rbr_u = np.array([p[0] for p in rp_local], dtype=np.int32), np.array([p[1] for p in rp_local], dtype=np.int32)
                    for r_sz in [v for v in (r_sz0 - 1.0, r_sz0 + 1.0) if v >= 10.0]:
                        sp_r, adv_r, g2_r, _, _, by_r, xp_r = _get_sprites(r_fp, r_sz, r_nh, r_bo)
                        sc_r = _score_batch(obs_stack, r_g.xs_rel, r_g.ys_rel, sp_r, adv_r, g2_r, by_r, xp_r, rsx_u, rbr_u, q=ref_q, bm_w=blur_bm_w if is_blur else (max(1, int(round(r_bo))) if use_box_mean else 0), beam_k=64)
                        bi = int(np.argmin(sc_r))
                        sc_ri = float(sc_r[bi])
                        if sc_ri < best_cost - 1e-6 or (abs(sc_ri - best_cost) <= 1e-6 and abs(float(rsx_u[bi])) < abs(float(best_cfg["sx0"]))):
                            best_cost = sc_ri
                            best_cfg = {**rc_d, "size": int(r_sz) if float(r_sz).is_integer() else float(r_sz), "sx0": float(rsx_u[bi]), "base_rel": float(rbr_u[bi]), "score": float(_metric_from_cost(best_cost, model, n_pix))}
            win_fp, win_sz, win_nh, win_g, win_bo = Path(best_cfg["font_path"]), float(best_cfg["size"]), bool(best_cfg["no_hint"]), best_cfg["native_grid"], float(best_cfg["b_orig"])
            bm_w_win = blur_bm_w if is_blur else (max(1, int(round(win_bo))) if use_box_mean else 0)
        else:
            sz_deltas = (-2.0, -1.0, 0.0, 1.0, 2.0) if use_box_mean else (-1.0, 0.0, 1.0)
            refine_sizes = [v for v in (win_sz + d for d in sz_deltas) if v >= 10.0] if size is None else [win_sz]
            r_pairs_wide = [(sx_i, c_br + db) for sx_i in range(sx_lo_r, sx_lim) for db in (-2, -1, 0, 1, 2) if c_br + db >= 2] if use_box_mean else r_pairs
            for r_sz in refine_sizes:
                use_rp = r_pairs_wide if (use_box_mean and abs(r_sz - win_sz) > 1e-4) else r_pairs
                rsx_u, rbr_u = np.array([p[0] for p in use_rp], dtype=np.int32), np.array([p[1] for p in use_rp], dtype=np.int32)
                sp_r, adv_r, g2_r, _, _, by_r, xp_r = _get_sprites(win_fp, r_sz, win_nh, win_bo)
                sc_r = _score_batch(obs_stack, win_g.xs_rel, win_g.ys_rel, sp_r, adv_r, g2_r, by_r, xp_r, rsx_u, rbr_u, q=ref_q, bm_w=bm_w_win, beam_k=12 if use_linear_conv else 20)
                bi = int(np.argmin(sc_r))
                sc_ri = float(sc_r[bi])
                if sc_ri < best_cost - 1e-6 or (abs(sc_ri - best_cost) <= 1e-6 and abs(float(rsx_u[bi])) < abs(float(best_cfg["sx0"]))):
                    best_cost = sc_ri
                    best_cfg = {**best_cfg, "size": int(r_sz) if float(r_sz).is_integer() else float(r_sz), "sx0": float(rsx_u[bi]), "base_rel": float(rbr_u[bi]), "score": float(_metric_from_cost(best_cost, model, n_pix))}
        if not win_nh and calibration is None:
            sp_nh, adv_nh, g2_nh, _, _, by_nh, xp_nh = _get_sprites(win_fp, float(best_cfg["size"]), True, win_bo)
            sc_nh = _score_batch(obs_stack, win_g.xs_rel, win_g.ys_rel, sp_nh, adv_nh, g2_nh, by_nh, xp_nh, np.array([int(round(best_cfg["sx0"]))], dtype=np.int32), np.array([int(round(best_cfg["base_rel"]))], dtype=np.int32), q=ref_q, bm_w=bm_w_win, beam_k=48 if en_trie is not None else (12 if use_linear_conv else 20))
            nh_metric, cur_metric = _metric_from_cost(float(sc_nh[0]), model, n_pix), _metric_from_cost(best_cost, model, n_pix)
            if nh_metric + (0.005 if model == MODEL_EXACT else 0.5) < cur_metric:
                best_cost, best_cfg["no_hint"], best_cfg["score"] = float(sc_nh[0]), True, float(nh_metric)

    win_rp = calibration.get("render_params", RenderParams()) if (calibration and calibration.get("render_params")) else RenderParams()
    win_backend = str(calibration.get("backend", "freetype")) if calibration else "freetype"
    if model == MODEL_EXACT and calibration is None and not is_blur and en_trie is None:
        cur_rmse = _metric_from_cost(best_cost, MODEL_EXACT, n_pix)
        if cur_rmse > 0.008:
            bm = (max(1, int(round(win_bo if abs(win_bo - bx) > 1e-4 else by))), max(1, int(round(win_bo)))) if use_box_mean else None
            win_rp, win_backend, r_sx, r_br, r_rmse = refine_render_params(obs_stack, win_g, win_fp, float(best_cfg["size"]), charset, int(round(best_cfg["sx0"])), int(round(best_cfg["base_rel"])), no_hint=bool(best_cfg["no_hint"]), best_rmse=cur_rmse, is_cjk=False, box_mean=bm)
            if r_rmse + 0.001 < cur_rmse:
                best_cfg["sx0"], best_cfg["base_rel"], best_cfg["score"], best_cost = float(r_sx), float(r_br), float(r_rmse), r_rmse * r_rmse * n_pix

    best_cfg["render_params"], best_cfg["backend"] = win_rp, win_backend

    dp_sp, dp_adv, dp_g2, dp_hg, dp_wg, dp_by, dp_xp = _get_sprites(win_fp, float(best_cfg["size"]), bool(best_cfg["no_hint"]), win_bo, win_rp, win_backend)
    glass_origins: dict[str, int] = {}
    dp_sx, dp_br = int(round(float(best_cfg["sx0"]))), int(round(float(best_cfg["base_rel"])))
    top_k, dp_q, dp_beam_k, max_len_d = max(32, int(beam_width)), (2 if use_linear_conv else 4), (24 if use_linear_conv else 16), max(16, int(obs_alpha.shape[1]) * 2)
    raw_paths = (
        dp_trie_variable_width(obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, dp_sx, dp_br, en_trie, grad2=dp_g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=dp_q, prefix_ids=prefix_ids, suffix_ids=suffix_ids, lm_scale=trie_lm_scale, box_mean_w=bm_w_win, beam_k=160, top_k=top_k, max_len=max_len_d)
        if en_trie is not None else
        dp_variable_width(obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, dp_sx, dp_br, grad2=dp_g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=dp_q, k_keep=4, subseq_ids=subseq_ids, kmp_table=kmp_np, prefix_ids=prefix_ids, suffix_ids=suffix_ids, accept_any_subseq=accept_partial_subseq, char_unigram=uni_arr, lm_weight=in_dp_lm_w, box_mean_w=bm_w_win, beam_k=dp_beam_k, top_k=top_k, max_len=max_len_d)
    )

    def _rescreen_mean(phase: MeanFit) -> list[dict[str, Any]]:
        screened = []
        bound = INF_COST
        for fp, sz, nh, grid, sx_grid, br_grid in cfg_specs:
            bo = _grid_step(grid, bx)
            sp, adv, _, hg, wg, by_g, xp_g = _get_sprites(fp, sz, nh, bo, win_rp, win_backend)
            trial = phase.transform(sp)
            shifts = list(range(min(sx_grid), max(sx_grid) + 1)) if calibration is None else sx_grid
            ep = _build_pairs(obs_alpha, grid, trial, adv, hg, wg, by_g, xp_g, sz, shifts, br_grid, 160)
            if not ep:
                continue
            xs, ys = np.asarray(ep, dtype=np.int32).T
            scores = dp_trie_batch_score(
                obs_stack, grid.xs_rel, grid.ys_rel, trial, adv, by_g, xp_g, xs, ys, en_trie,
                model=MODEL_EXACT, q=2, lm_scale=2.0 * _MEAN_SEARCH_SIGMA ** 2 * lm_weight,
                box_mean_w=max(1, round(bo)), beam_k=24, best_bound=bound,
            )
            idx = int(np.argmin(scores))
            cost = float(scores[idx])
            if cost < INF_COST * 0.5:
                bound = min(bound, cost * 1.2 + 0.002)
                screened.append(dict(font_path=str(fp), size=int(sz) if float(sz).is_integer() else sz,
                                     no_hint=nh, native_grid=grid, b_orig=bo, sx0=float(xs[idx]),
                                     base_rel=float(ys[idx]), score=cost, phase=phase))
        return _trie_shortlist(screened)

    if (en_trie is not None and use_box_mean and raw_paths and n_active >= 8
            and spec.kind in ("mean_srgb", "mean_linear")):
        # Recheck nearby origins and fonts before committing to a spelling.
        # A one-pixel width change can compensate for a small contrast error.
        if model == MODEL_EXACT:
            initial_sse = min(p[1] for p in raw_paths)
        else:
            initial_text = "".join(charset[i] for i in raw_paths[0][2])
            _, initial_pred = _render_full_line_alpha(
                initial_text, obs_alpha, dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp,
                charset, dp_sx, dp_br, win_g.xs_rel, win_g.ys_rel, additive=True,
            )
            initial_sse = float(np.sum((obs_stack - initial_pred) ** 2))
        if obs_stack.size * 0.0015 ** 2 < initial_sse < obs_stack.size * 0.035 ** 2:
            shortlist = _trie_shortlist([cfg for _, cfg in pass1_best], first=best_cfg)
            result = _refine_mean_trie(
                shortlist, _get_sprites, obs_stack, en_trie, charset, initial_sse, raw_paths,
                prefix_ids, suffix_ids, max_len_d, top_k, model, sigma_obs, sigma_pos, lm_weight, spec, _rescreen_mean,
            )
            if result is not None:
                best_cfg, bank, raw_paths, sigma_obs, sigma_pos = result
                dp_sp, dp_adv, dp_g2, dp_hg, dp_wg, dp_by, dp_xp = bank
                win_fp, win_bo, win_g = Path(best_cfg["font_path"]), best_cfg["b_orig"], best_cfg["native_grid"]
                win_rp, win_backend = best_cfg["render_params"], best_cfg["backend"]
                dp_sx, dp_br = int(best_cfg["sx0"]), int(best_cfg["base_rel"])

    state_pools: dict[int, list[tuple[float, str]]] = {}
    pool_items: list[tuple[float, float, str]] = []
    for tot, phys, ids, ss in raw_paths:
        txt = "".join(charset[i] for i in ids)
        pool_items.append((tot, phys, txt))
        state_pools.setdefault(ss, []).append((_metric_from_cost(phys, model, n_pix), txt))

    if accept_partial_subseq and subseq_ids:
        for ss_req in range(1, len(subseq_ids) + 1):
            if not state_pools.get(ss_req):
                for _t, phys, ids, _ss in dp_variable_width(obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, dp_sx, dp_br, grad2=dp_g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=dp_q, k_keep=4, subseq_ids=subseq_ids[:ss_req], kmp_table=kmp_np, prefix_ids=prefix_ids, suffix_ids=suffix_ids, accept_any_subseq=False, char_unigram=uni_arr, lm_weight=in_dp_lm_w, box_mean_w=bm_w_win, beam_k=dp_beam_k, top_k=16, max_len=max_len_d):
                    state_pools.setdefault(ss_req, []).append((_metric_from_cost(phys, model, n_pix), "".join(charset[i] for i in ids)))

    pool_items.sort(key=lambda t: t[1])
    used_post_trie = False
    if en_trie is None and en_trie_cand is not None and pool_items and n_active:
        # The character optimum can be a poor fit for every dictionary path.
        # Compare the same word-level objective across fonts before decoding.
        best_word_cost = INF_COST
        word_cfg = None
        for cfg in _trie_shortlist(stage2_cfgs, first=best_cfg):
            bo, grid = cfg["b_orig"], cfg["native_grid"]
            offsets = _local_rp(round(cfg["sx0"]), round(cfg["base_rel"]), bo)
            if not offsets:
                continue
            sx_arr, br_arr = np.asarray(offsets, dtype=np.int32).T
            bank = _get_sprites(Path(cfg["font_path"]), cfg["size"], cfg["no_hint"], bo,
                                cfg.get("render_params", RenderParams()), cfg.get("backend", "freetype"))
            sp, adv, g2, _, _, by_g, xp_g = bank
            scores = dp_trie_batch_score(
                obs_stack, grid.xs_rel, grid.ys_rel, sp, adv, by_g, xp_g, sx_arr, br_arr, en_trie_cand,
                grad2=g2, model=model, sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=dp_q,
                lm_scale=trie_lm_scale, beam_k=48, best_bound=best_word_cost,
            )
            bi = int(np.argmin(scores))
            if float(scores[bi]) < min(best_word_cost, INF_COST * 0.5):
                best_word_cost = float(scores[bi])
                word_cfg = cfg, bank, offsets[bi]

        if word_cfg is not None:
            cfg, bank, (sx, br) = word_cfg
            grid = cfg["native_grid"]
            sp, adv, g2, _, _, by_g, xp_g = bank
            paths = dp_trie_variable_width(
                obs_stack, grid.xs_rel, grid.ys_rel, sp, adv, by_g, xp_g, sx, br, en_trie_cand,
                grad2=g2, model=model, sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=dp_q,
                prefix_ids=prefix_ids, suffix_ids=suffix_ids, lm_scale=trie_lm_scale,
                beam_k=128, top_k=top_k, max_len=max_len_d,
            )
            if paths:
                _, char_phys, char_text = pool_items[0]
                # Match the final rescorer's per-active-block normalization. Blank
                # margins belong to the SSE grid but supply no word evidence.
                prior_scale = trie_lm_scale
                if model == MODEL_EXACT:
                    char_rmse = _metric_from_cost(char_phys, model, n_pix)
                    prior_scale *= n_pix / n_active
                    gate = phys_gate if phys_gate is not None else max(0.008, 0.50 * char_rmse)
                    max_phys = n_pix * (char_rmse + gate) ** 2
                else:
                    max_phys = char_phys + (phys_gate if phys_gate is not None else min(12.0, max(2.0, 0.35 * n_active)))
                char_cost = char_phys + prior_scale * len(char_text) * math.log(max(2, len(charset)))
                words = [(tot, ph, "".join(charset[i] for i in ids)) for tot, ph, ids, _ in paths if ph <= max_phys]
                word_cost, word_phys = min(((ph + prior_scale * en_word_nll(txt), ph) for _, ph, txt in words),
                                           default=(INF_COST, INF_COST))
                if word_cost < char_cost:
                    win_fp, win_bo, win_g = Path(cfg["font_path"]), cfg["b_orig"], grid
                    win_rp, win_backend = cfg.get("render_params", RenderParams()), cfg.get("backend", "freetype")
                    dp_sp, dp_adv, dp_g2, dp_hg, dp_wg, dp_by, dp_xp = bank
                    dp_sx, dp_br = sx, br
                    best_cfg.update(cfg, sx0=float(sx), base_rel=float(br), render_params=win_rp, backend=win_backend,
                                    score=_metric_from_cost(word_phys, model, n_pix))
                    pool_items, used_post_trie = words, True
                    state_pools = {0: [(_metric_from_cost(ph, model, n_pix), txt) for _, ph, txt in words]}

    # Snapshot only the final calibration. Never mutate a saved runner-up when
    # the word pass selects a different font, size or rasterization.
    win_key = (str(_resolve_path(str(win_fp))), float(win_bo))
    best_by_font[win_key] = (best_cfg.get("score", INF_COST), dict(best_cfg))
    best_cfg["top_cals"] = [v[1] for v in sorted(best_by_font.values(), key=lambda t: t[0])[:6]]
    best_cfg["n_cols"], best_cfg["n_active"] = int(obs_alpha.shape[1]), int(n_active)
    best_cfg["state_pools"], best_cfg["model"], best_cfg["is_mean"] = state_pools, model, bool(use_box_mean)
    if model != MODEL_EXACT:
        best_cfg["pert_r"], best_cfg["sigma_alpha"], best_cfg["sigma_pos"] = int(pert_r), float(sigma_obs), float(sigma_pos)

    if is_full_block_stoch and pool_items:
        cand_pairs_s = list(dict.fromkeys([(dp_sx, dp_br)] + stoch_top_pairs))[:8]
        best_stoch: tuple[float, int, int, list[tuple[float, str]]] | None = None
        for sx_t, br_t in cand_pairs_s:
            txts_t = [t[2] for t in pool_items[:32]] if (sx_t, br_t) == (dp_sx, dp_br) else ["".join(charset[i] for i in ids) for _, _, ids, _ in dp_variable_width(obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, sx_t, br_t, grad2=dp_g2, model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=dp_q, k_keep=6, subseq_ids=subseq_ids, kmp_table=kmp_np, prefix_ids=prefix_ids, suffix_ids=suffix_ids, accept_any_subseq=accept_partial_subseq, char_unigram=uni_arr, lm_weight=in_dp_lm_w, box_mean_w=bm_w_win, beam_k=dp_beam_k, top_k=32, max_len=max_len_d)]
            if txts_t:
                resc_t = _rescore_stochastic_canvas_exact(txts_t, obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, charset, float(sx_t), float(br_t), spec)
                if resc_t and (best_stoch is None or resc_t[0][0] < best_stoch[0]):
                    best_stoch = (resc_t[0][0], sx_t, br_t, resc_t)
        if best_stoch is not None:
            _, dp_sx, dp_br, resc_s = best_stoch
            top16_txts = [t for _, t in resc_s[:16]]
            for ds_f in (-1, 0, 1):
                for db_f in (-1, 0, 1):
                    if (ds_f or db_f) and dp_br + db_f >= 2:
                        r_f = _rescore_stochastic_canvas_exact(top16_txts, obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, charset, float(dp_sx + ds_f), float(dp_br + db_f), spec)
                        if r_f and r_f[0][0] < resc_s[0][0]:
                            dp_sx, dp_br, resc_s = dp_sx + ds_f, dp_br + db_f, r_f
            best_cfg["sx0"], best_cfg["base_rel"] = float(dp_sx), float(dp_br)
            resc_s = _polish_stochastic_canvas_exact(resc_s, obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_by, dp_xp, charset, float(dp_sx), float(dp_br), spec, prefix=prefix, suffix=suffix, subseq=subseq, not_substr=not_substr)
            pool_items = [(nll_s, nll_s, txt_s) for nll_s, txt_s in resc_s]
    elif model == MODEL_EXACT and use_linear_conv and pool_items:
        rescored = []
        seqs = [[cmap[ch] for ch in text] for _, _, text in pool_items[:32]]
        check_obs, check_x, check_y = obs_stack, win_g.xs_rel, win_g.ys_rel
        if spec.kind == "frosted_glass" and spec.scatter_radius >= 3 and win_g.label.startswith("blur_sub"):
            # Use every denoised pixel for close spellings. A sparse search
            # grid may entirely miss a difference in a narrow Latin stroke.
            xs, ys = win_g.xs_nat, win_g.ys_nat
            roi = norm_targets[0][ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
            contrast = float(spec.bg - spec.fg) or 1.
            check_obs = np.clip((spec.bg - roi) / contrast, 0., 1.)[None, ...]
            check_x, check_y = np.arange(roi.shape[1]), np.arange(roi.shape[0])
        starts = (dp_sx,) if check_obs is obs_stack else (dp_sx, dp_sx - 1, dp_sx + 1)
        errors = []
        for start in starts:
            scores = line_batch(check_obs, seqs, dp_sp, dp_adv, check_x + start + dp_xp,
                                check_y + dp_by - dp_br, fit=False)
            if scores is not None:
                errors.append(scores[:, 3])
            else:
                reference = []
                for _, _, txt in pool_items[:32]:
                    _, pred = _render_full_line_alpha(txt, check_obs[0], dp_sp, dp_adv, dp_hg, dp_wg,
                        dp_by, dp_xp, charset, float(start), float(dp_br), check_x, check_y, additive=True)
                    reference.append(float(np.sum((check_obs - pred) ** 2, dtype=np.float64)))
                errors.append(reference)
        nearest = np.argmin(errors, axis=0)
        for idx, (tot_p, _ph_p, txt_p) in enumerate(pool_items[:32]):
            phys_true = float(errors[nearest[idx]][idx]) * obs_stack.size / check_obs.size
            if check_obs is not obs_stack:
                glass_origins[txt_p] = starts[nearest[idx]]
            rescored.append(((phys_true + trie_lm_scale * en_word_nll(txt_p)) if en_trie is not None else tot_p, phys_true, txt_p))
        rescored.sort(key=lambda t: t[0] if en_trie is not None else t[1])
        pool_items = rescored if check_obs is not obs_stack else rescored + pool_items[32:]

    phys_only_text = min(pool_items, key=lambda t: t[1])[2] if pool_items else ""
    notes = [
        f"font={win_fp.name}", f"size={best_cfg['size']}", f"no_hint={bool(best_cfg['no_hint'])}",
        f"sx0={best_cfg['sx0']:.1f}", f"base_rel={best_cfg['base_rel']:.1f}",
        f"grid={obs_alpha.shape[0]}x{obs_alpha.shape[1]}", f"native_grid={win_g.label}",
        f"likelihood_model={_MODEL_NAMES[model]}", f"rescorer={use_rescorer.name}",
        f"native_core={'rust' if native_ok else 'numpy'}", f"H_block={h_blk:.2f}b",
        f"obs_bits={obs_bits:.1f}b/{n_active}blk", f"charset={len(charset)}",
    ]
    if en_trie is not None or used_post_trie:
        notes.append(f"en_word_trie={(en_trie or en_trie_cand)['n_words']}")
    if use_box_mean:
        notes.append(f"box_mean={max(1, int(round(win_bo)))}x{max(1, int(round(win_bo if abs(win_bo - bx) > 1e-4 else by)))}")
    if "mean_fit" in best_cfg:
        notes.append(f"mean_search_paths={best_cfg['search_paths']}")
        fit = best_cfg["mean_fit"]
        notes.append(f"mean_fit=gain:{fit.gain:.5f},dx:{fit.dx:.3f},dy:{fit.dy:.3f}")
        if model == MODEL_CONTINUOUS_PSF:
            notes.append(f"psf_sigma=obs:{sigma_obs:.5f},pos:{sigma_pos:.3f}")
    if win_rp != RenderParams():
        notes.append(f"render_params=emb:{win_rp.embolden:.2f},gam:{win_rp.gamma:.2f},dx:{win_rp.subpixel_dx:.2f},dy:{win_rp.subpixel_dy:.2f}")
    if model == MODEL_CONTINUOUS_PSF and pool_items:
        ex_per = (pool_items[0][1] - _excess_psf_floor(obs_stack, sigma_obs)) / max(1, n_active * obs_stack.shape[0])
        best_cfg["excess_nll_per_active"] = float(ex_per)
        notes.append(f"excess_nll={ex_per:.3f}/blk")

    posterior_sigma = None
    if lm_weight > 0.0 and not isinstance(use_rescorer, NullRescorer) and pool_items:
        in_cands = [{"text": txt, "phys_cost": phys, **({"alpha_rmse": _metric_from_cost(phys, MODEL_EXACT, n_pix)} if model == MODEL_EXACT else {})} for _, phys, txt in pool_items]
        min_rmse_p = _metric_from_cost(min(t[1] for t in pool_items), MODEL_EXACT, n_pix) if model == MODEL_EXACT else 0.0
        eff_pg = phys_gate if phys_gate is not None else (max(0.008, 0.50 * min_rmse_p) if (model == MODEL_EXACT and (en_trie is not None or used_post_trie)) else (max(0.003, 0.35 * min_rmse_p) if (model == MODEL_EXACT and use_box_mean) else None))
        if model == MODEL_EXACT and use_box_mean and en_trie is not None and n_active >= 8:
            active_rmse = min_rmse_p * math.sqrt(obs_alpha.size / n_active)
            declared = (spec.noise_std + 0.6 * spec.dither_bound) / 255.0
            # A well-fitted mean grid has quantization and camera noise, while
            # a poor fit also carries font and phase uncertainty.
            posterior_sigma = max(0.006, 1.6 * active_rmse, declared)
            if active_rmse > 0.010:
                posterior_sigma = max(posterior_sigma, 2.5 * active_rmse)
            notes.append(f"posterior_sigma={posterior_sigma:.5f}")
        ranked, honest_text, _ = rescore_with_physical_gate(
            in_cands, model=model, n_active_blocks=max(1, n_active), lm_weight=lm_weight,
            rescorer=use_rescorer, lang=lang, phys_gate=eff_pg, notes=notes, posterior_sigma=posterior_sigma,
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
    if best_text in glass_origins:
        dp_sx = glass_origins[best_text]
        best_cfg["sx0"] = float(dp_sx)
        notes = [f"sx0={dp_sx:.1f}" if note.startswith("sx0=") else note for note in notes]
        notes.append("glass_dense_audit=true")
    if best_text and positions:
        positions, honest_text = _audit_variable_width_positions(
            best_text, positions, obs_stack, win_g.xs_rel, win_g.ys_rel, dp_sp, dp_adv, dp_g2, dp_by, dp_xp, charset, dp_sx, dp_br,
            model=model, pert_r=pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, subseq=subseq, not_substr=not_substr,
            full_prefix=prefix, full_suffix=suffix, fit_alpha_rmse=(_metric_from_cost(best_phys, MODEL_EXACT, n_pix) if model == MODEL_EXACT else 0.0),
            excess_nll=best_cfg.get("excess_nll_per_active"), additive=use_linear_conv,
            posterior_sigma=posterior_sigma,
        )

    if model == MODEL_EXACT:
        best_rmse = _metric_from_cost(best_phys, MODEL_EXACT, n_pix) if pool_items else 999.0
        engine = "unmosaic.proportional_blur" if is_blur else "unmosaic.proportional_point"
        metrics = ResidualMetrics(rmse=round(best_rmse * 255.0, 4), mae=round(best_rmse * 178.5, 4), max_err=round(best_rmse * 255.0, 4))
        cands = [CandidateResult(text=txt, score=round(_metric_from_cost(ph, MODEL_EXACT, n_pix) * 255.0, 4), engine=engine) for ph, txt in cand_list]
        notes.append(f"alpha_rmse={best_rmse:.4f}")
        best_cfg["alpha_rmse"] = float(best_rmse)
    else:
        det_rmse = _render_full_line_alpha(best_text, obs_alpha, dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp, charset, float(dp_sx), float(dp_br), win_g.xs_rel, win_g.ys_rel, additive=use_linear_conv)[0] if best_text else 0.0
        engine = "unmosaic.proportional_stochastic" if is_full_block_stoch else "unmosaic.proportional_perturbed"
        metrics = ResidualMetrics(rmse=round(det_rmse * 255.0, 4), mae=round(det_rmse * 178.5, 4), max_err=round(det_rmse * 255.0, 4), log_likelihood=round(-float(best_phys), 4))
        cands = [CandidateResult(text=txt, score=round(-float(ph), 4), engine=engine, is_log_lik=True) for ph, txt in cand_list]
        best_cfg["nll"] = float(best_phys)
        notes.extend([f"pert_r={pert_r}", f"nll={best_phys:.2f}", f"frames={len(norm_targets)}"])

    if subseq:
        notes.append(f"subseq={subseq}")
    if not_substr:
        notes.append(f"not_substr={not_substr}")
    if (subseq or not_substr) and not pool_items:
        notes.append("constraint_unsatisfied=true")
    if abs(win_bo - bx) > 0.05:
        notes.append(f"b_orig={win_bo:.1f}")

    if en_trie is not None:
        trie_ok = bool(pool_items) and ((best_rmse <= (0.025 if use_linear_conv else 0.012)) if model == MODEL_EXACT else (float(best_cfg.get("excess_nll_per_active", 99.0)) <= 1.8))
        if not trie_ok:
            char_reg, char_cal = solve_proportional_lattice(
                targets, spec, charset=charset, font_paths=font_paths, size=size, sizes=sizes, calibration=calibration,
                lang=lang, lm_weight=lm_weight, beam_width=beam_width, margin=margin, min_gap=min_gap,
                subseq=subseq, not_substr=not_substr, prefix=prefix, suffix=suffix, accept_partial_subseq=accept_partial_subseq,
                rescorer=rescorer, phys_gate=phys_gate, likelihood_model=likelihood_model, native_grid=native_grid, _allow_trie=False,
            )
            if not pool_items:
                return char_reg, char_cal
            if model == MODEL_EXACT:
                char_rmse = float(char_reg.metrics.rmse) / 255.0
                sig_c = 0.015 if use_linear_conv else 0.010
                if (best_rmse > max(0.035, 3.0 * char_rmse) or
                        (n_pix * char_rmse ** 2) / (2.0 * sig_c ** 2) + float(lm_weight) * len(char_reg.best_text) * math.log(max(2, len(charset)))
                        < (n_pix * best_rmse ** 2) / (2.0 * sig_c ** 2) + float(lm_weight) * en_word_nll(best_text)):
                    return char_reg, char_cal
            else:
                char_phys = -(float(char_reg.metrics.log_likelihood) if char_reg.metrics.log_likelihood is not None else -1e9)
                if best_phys > char_phys + 12.0 or char_phys + float(lm_weight) * len(char_reg.best_text) * math.log(max(2, len(charset))) < best_phys + float(lm_weight) * en_word_nll(best_text):
                    return char_reg, char_cal

    return (
        RegionResult(region_id=1, box=RegionBox(x=0, y=0, w=w, h=h), spec=spec, engine=engine,
                     best_text=best_text, phys_only_text=phys_only_text, honest_text=honest_text,
                     metrics=metrics, positions=positions, candidates=cands, notes=notes,
                     raw_engine_meta={"font_candidates": best_cfg["font_candidates"]} if "font_candidates" in best_cfg else {}),
        best_cfg,
    )


def _cjk_point_fonts(font_paths: list[Path] | None) -> list[Path]:
    if font_paths:
        return [Path(fp) for fp in font_paths if Path(fp).is_file()]
    preferred = (
        LOCAL_FONTS_DIR / "PingFangSC-Regular.otf", FONTS_DIR / "msyh.ttc",
        LOCAL_FONTS_DIR / "WeChatSansStd-Regular.ttf", LOCAL_FONTS_DIR / "MiSans-Regular.otf",
        FONTS_DIR / "simhei.ttf", FONTS_DIR / "Deng.ttf", FONTS_DIR / "simsun.ttc",
        LOCAL_FONTS_DIR / "NotoSansCJKsc-Regular.otf",
    )
    out, seen = [], set()
    for fp in preferred:
        if fp.is_file() and fp.resolve() not in seen:
            seen.add(fp.resolve())
            out.append(fp.resolve())
    return out or [resolve_font("zh")]


def _context_shortlist(costs: list[np.ndarray], uni: np.ndarray, pairs: dict[tuple[int, int], float],
                       weight: float, k: int) -> list[list[int]]:
    """Rank every glyph by its cheapest complete path through both neighbors.

    Missing edges have zero bonus. A sparse min reduction avoids a dense
    alphabet-squared matrix. These messages only prune, so Viterbi counts
    each actual transition once and reports the original physical loss.
    """
    unary = np.asarray(costs, dtype=np.float64) - weight * uni
    if weight and pairs and len(costs) > 1:
        edges = np.asarray(list(pairs), dtype=np.int32)
        bonus = weight * np.fromiter(pairs.values(), dtype=np.float64)
        score = unary.copy()
        for direction in (1, -1):
            src, dst = edges.T[::direction]
            order = range(len(costs))[::direction]
            prev = unary[order[0]]
            for t in order[1:]:
                msg = np.full(len(uni), prev.min())
                np.minimum.at(msg, dst, prev[src] - bonus)
                score[t] += msg
                prev = unary[t] + msg
    else:
        score = unary
    return np.argsort(score, axis=1, kind="stable")[:, :k].tolist()


def _viterbi_topk_cjk(
    slot_costs: list[np.ndarray], charset: str, uni: np.ndarray, bg_idx: dict[tuple[int, int], float],
    *, eff_lm_w: float, uni_bias: float, k_slot: int = 24, top_k: int = 32, histories: int = 2,
) -> tuple[list[tuple[float, str]], str]:
    if not slot_costs:
        return [], ""
    phys_ids = [int(np.argmin(sc)) if sc.size > 0 else 0 for sc in slot_costs]
    phys_only = "".join(charset[i] for i in phys_ids)
    ks = min(k_slot, len(charset))
    slot_tops = (_context_shortlist(slot_costs, uni, bg_idx, eff_lm_w, ks) if histories > 2 and eff_lm_w
                 else [np.argsort(sc - (eff_lm_w * uni_bias) * uni, kind="stable")[:ks].tolist() for sc in slot_costs])
    slot_phys = [[float(slot_costs[t][i]) for i in slot_tops[t]] for t in range(len(slot_costs))]
    dp_paths = [(slot_phys[0][j] - eff_lm_w * float(uni[slot_tops[0][j]]), slot_phys[0][j], [slot_tops[0][j]]) for j in range(len(slot_tops[0]))]
    for t in range(1, len(slot_tops)):
        nxt: list[tuple[float, float, list[int]]] = []
        for j, cj in enumerate(slot_tops[t]):
            u_pen = -eff_lm_w * float(uni[cj])
            cands_j = sorted(((ps + slot_phys[t][j] + u_pen - eff_lm_w * bg_idx.get((seq[-1], cj), 0.0), pp + slot_phys[t][j], seq + [cj]) for ps, pp, seq in dp_paths), key=lambda item: item[0])
            nxt.extend(cands_j[:histories])
        nxt.sort(key=lambda item: item[0])
        dp_paths = nxt[: max(top_k, ks * 2)]
    dp_paths.sort(key=lambda item: item[0])
    out, seen = [], set()
    for _, ph, seq in dp_paths:
        txt = "".join(charset[i] for i in seq)
        if txt not in seen:
            seen.add(txt)
            out.append((float(ph), txt))
            if len(out) >= top_k:
                break
    if phys_only not in seen:
        out.append((float(sum(float(slot_costs[t][phys_ids[t]]) for t in range(len(phys_ids)))), phys_only))
    return out, phys_only


def _decode_mixed_candidate(
    obs_stack: np.ndarray, grid: NativeGrid, font_path: Path, size: int, no_hint: bool, rp: RenderParams,
    backend: str, sx0: int, br: int, *, model: int, pert_r: int, sigma_obs: float, sigma_pos: float,
    lm_weight: float, rescorer: SentenceRescorer, phys_gate: float | None, n_active: int, box_mean: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], str, float, np.ndarray, np.ndarray, int, int, int, int, str] | None:
    mixed_cs = build_mixed_charset("mixed", top_n_cjk=1500)
    sp, adv, g2, hg, wg, by_g, xp_g = render_sprite_bank(font_path, float(size), mixed_cs, no_hint=no_hint, backend=backend, params=rp, box_mean=box_mean, compute_grad2=(model == MODEL_CONTINUOUS_PSF))
    cand_ids = build_col_shortlist(obs_stack[0], grid.xs_rel, grid.ys_rel, sp, adv, by_g, xp_g, mixed_cs, sx0, br, pert_r=pert_r, m_cjk=64, m_ascii=48)
    lm_m = LanguageModel("mixed")
    uni = np.array([lm_m.unigram_logp(ch) for ch in mixed_cs], dtype=np.float32)
    paths = dp_variable_width(
        obs_stack, grid.xs_rel, grid.ys_rel, sp, adv, by_g, xp_g, sx0, br, grad2=g2, model=model, pert_r=pert_r,
        sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=2, k_keep=3, col_cand_ids=cand_ids, char_unigram=uni,
        lm_weight=(lm_weight * 0.015 * 0.25) if model == MODEL_EXACT else (lm_weight * 0.1),
        box_mean_w=int(box_mean[1]) if box_mean is not None else 0, beam_k=16, top_k=24, max_len=max(12, int(obs_stack.shape[2]) + 2),
    )
    if not paths:
        return None
    n_pix = max(1, int(obs_stack.size))
    in_cands = [{"text": "".join(mixed_cs[i] for i in ids), "phys_cost": float(ph), **({"alpha_rmse": math.sqrt(max(0.0, float(ph)) / n_pix)} if model == MODEL_EXACT else {})} for _, ph, ids, _ in paths]
    ranked, honest, _ = rescore_with_physical_gate(in_cands, model=model, n_active_blocks=max(1, n_active), lm_weight=lm_weight, rescorer=rescorer, lang="mixed", phys_gate=phys_gate)
    return (ranked, honest, float(ranked[0]["phys_cost"]), sp, adv, hg, wg, by_g, xp_g, mixed_cs) if ranked else None


def _decode_cjk_box_mean_final(
    obs_stack: np.ndarray, xs_rel: np.ndarray, ys_rel: np.ndarray, sprites: np.ndarray, grad2: np.ndarray | None,
    base_y: int, x_pad: int, adv: float, sx0: int, br: int, n_chars: int, charset: str, uni: np.ndarray,
    bg_idx: dict[tuple[int, int], float], *, model: int, sigma_obs: float, sigma_pos: float,
    eff_lm_w: float, uni_bias: float, box_mean_w: int, k_slot: int = 80, top_k: int = 32,
    fit: MeanFit | None = None,
) -> tuple[list[tuple[float, str]], str, float, Callable[[str], list[np.ndarray]]]:
    """Pairwise CJK decoding with a deferred full-alphabet audit of the chosen line."""
    n_c, h_g, w_g = sprites.shape
    _, n_rows, n_cols = obs_stack.shape
    var0, sp2, adv_f = max(1e-6, float(sigma_obs) ** 2), float(sigma_pos) ** 2, max(1.0, float(adv))
    ys_int = base_y - br + ys_rel
    valid_y, ys_clip = (ys_int >= 0) & (ys_int < h_g), np.clip(ys_int, 0, h_g - 1)
    sp_y = fit.transform_rows(sprites, ys_int) if fit is not None else sprites[:, ys_clip, :] * valid_y[None, :, None]
    use_g2 = model == MODEL_CONTINUOUS_PSF
    g2_y = (grad2[:, ys_clip, :] * valid_y[None, :, None]) if (use_g2 and grad2 is not None) else None
    nz = np.where(sp_y.max(axis=(0, 1)) > 1e-6)[0]
    g_min_l, g_max_r = (int(nz[0]) - x_pad, int(nz[-1]) - x_pad) if nz.size > 0 else (-(box_mean_w // 2), box_mean_w // 2)
    p_slots = [int(round(t * adv_f)) for t in range(n_chars)]
    unary_cols: list[list[tuple[int, int]]] = [[] for _ in range(n_chars)]
    pair_cols: list[list[tuple[int, int, int]]] = [[] for _ in range(max(0, n_chars - 1))]
    unc_cols: list[int] = []
    for k in range(n_cols):
        xk = sx0 + int(xs_rel[k])
        touch = [(t, xk - p_slots[t] + x_pad) for t in range(n_chars) if g_min_l <= xk - p_slots[t] <= g_max_r and 0 <= xk - p_slots[t] + x_pad < w_g]
        if not touch:
            unc_cols.append(k)
        elif len(touch) == 1:
            unary_cols[touch[0][0]].append((k, touch[0][1]))
        else:
            best_i = min((i for i in range(len(touch) - 1) if touch[i + 1][0] == touch[i][0] + 1), key=lambda i: abs(xk - p_slots[touch[i][0]]) + abs(xk - p_slots[touch[i + 1][0]]), default=0) if len(touch) > 2 else 0
            t_l, xi_l = touch[best_i]
            if t_l < len(pair_cols):
                pair_cols[t_l].append((k, xi_l, touch[best_i + 1][1]))
            else:
                unary_cols[t_l].append((k, xi_l))

    unc_cost = sum(float(np.sum(obs_stack[:, :, k] ** 2)) if model == MODEL_EXACT else float(np.sum(0.5 * ((obs_stack[:, :, k] ** 2) / var0 + math.log(2.0 * math.pi * var0)))) for k in unc_cols)
    col_max = sp_y.max(axis=0) if model == MODEL_EXACT else None
    k_eff = max(1, min(int(k_slot), n_c))
    unary, tops = np.zeros((n_chars, n_c), dtype=np.float32), []
    for t in range(n_chars):
        for k, xi in unary_cols[t]:
            vc = np.clip(sp_y[:, :, xi], 0.0, 1.0)
            d = vc[:, None, :] - obs_stack[None, :, :, k]
            if model == MODEL_EXACT:
                unary[t] += np.sum(d * d, axis=(1, 2)).astype(np.float32)
            else:
                var = np.maximum(1e-6, var0 + sp2 * (g2_y[:, :, xi] if g2_y is not None else 0.0))[:, None, :]
                unary[t] += np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var)), axis=(1, 2)).astype(np.float32)
        lb = unary[t].copy()
        if model == MODEL_EXACT and col_max is not None:
            for k, xi_self, xi_oth in ([(k, xr, xl) for k, xl, xr in pair_cols[t - 1]] if t > 0 else []) + (list(pair_cols[t]) if t + 1 < n_chars else []):
                v, mo, o = sp_y[:, :, xi_self], col_max[:, xi_oth][None, :], obs_stack[None, :, :, k]
                over, under = np.maximum(0.0, v[:, None, :] - o), np.maximum(0.0, o - v[:, None, :] - mo[:, None, :])
                lb += np.sum(over * over + under * under, axis=(1, 2)).astype(np.float32)
        tops.append(np.argsort(lb - eff_lm_w * uni_bias * uni if eff_lm_w > 0.0 else lb, kind="stable")[:k_eff])

    dp_paths = [(float(unary[0, ci]) - eff_lm_w * float(uni[ci]), float(unary[0, ci]), [int(ci)]) for ci in tops[0]]
    for t in range(n_chars - 1):
        c_r, c_l_arr = tops[t + 1], np.asarray([p[2][-1] for p in dp_paths], dtype=np.int32)
        left, inverse = np.unique(c_l_arr, return_inverse=True)
        if model == MODEL_EXACT and pair_cols[t]:
            # Two histories with the same last glyph share all pixel costs.
            cols, xl, xr = np.asarray(pair_cols[t], dtype=np.int32).T
            pw = overlap_scores(sp_y[left[:, None], :, xl], sp_y[c_r[:, None], :, xr],
                                obs_stack[:, :, cols].transpose(0, 2, 1))[inverse]
        else:
            pw = np.zeros((len(dp_paths), k_eff), dtype=np.float32)
            for k, xi_l, xi_r in pair_cols[t]:
                pred = np.clip(sp_y[c_l_arr, :, xi_l][:, None, :] + sp_y[c_r, :, xi_r][None, :, :], 0.0, 1.0)
                d = pred[:, :, None, :] - obs_stack[None, None, :, :, k]
                gv = (g2_y[c_l_arr, :, xi_l][:, None, :] + g2_y[c_r, :, xi_r][None, :, :]) if g2_y is not None else 0.0
                var = np.maximum(1e-6, var0 + sp2 * gv)[:, :, None, :]
                pw += np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var)), axis=(2, 3)).astype(np.float32)
        # Extend only the two winning histories per right-hand glyph. Creating
        # every history here made a quadratic number of temporary Python lists.
        prev_cost = np.asarray([p[0] for p in dp_paths], dtype=np.float64)
        u = unary[t + 1, c_r].astype(np.float64)
        scores = prev_cost[:, None] + pw + u - eff_lm_w * uni[c_r].astype(np.float64)
        if eff_lm_w:
            right = c_r.tolist()
            bonus = np.asarray([[bg_idx.get((cl, cr), 0.0) for cr in right] for cl in left.tolist()])
            scores -= eff_lm_w * bonus[inverse]
        winners = np.argsort(scores, axis=0, kind="stable")[:2].T
        nxt: list[tuple[float, float, list[int]]] = []
        for j, cj in enumerate(c_r.tolist()):
            for i in winners[j]:
                _, ph, seq = dp_paths[i]
                nxt.append((float(scores[i, j]), ph + float(pw[i, j]) + float(u[j]), seq + [cj]))
        nxt.sort(key=lambda item: item[0])
        dp_paths = nxt[: max(top_k, k_eff * 2)]
    dp_paths.sort(key=lambda item: item[0])
    out, seen = [], set()
    for _, ph, seq in dp_paths:
        s = "".join(charset[i] for i in seq)
        if s not in seen:
            seen.add(s)
            out.append((float(ph), s))
            if len(out) >= top_k:
                break
    phys_only_text = "".join(charset[i] for i in (min(dp_paths, key=lambda item: item[1])[2] if dp_paths else []))

    def audit_slots(text: str) -> list[np.ndarray]:
        # Reuse the projected glyph bank, but condition the audit on the
        # final spelling after full-frame verification and LM reranking.
        if len(text) != n_chars:
            raise ValueError("Audited line must have the decoded number of slots")
        indices = {char: i for i, char in enumerate(charset)}
        best_ids = [indices[char] for char in text]
        pred_raw = np.zeros((n_rows, n_cols), dtype=np.float32)
        g2_raw = np.zeros((n_rows, n_cols), dtype=np.float32) if use_g2 else None
        for t, ci_t in enumerate(best_ids):
            for k in range(n_cols):
                xi = sx0 + int(xs_rel[k]) - p_slots[t] + x_pad
                if 0 <= xi < w_g:
                    pred_raw[:, k] += sp_y[ci_t, :, xi]
                    if g2_raw is not None and g2_y is not None:
                        g2_raw[:, k] += g2_y[ci_t, :, xi]
        slot_costs: list[np.ndarray] = []
        for t, ci_t in enumerate(best_ids):
            sc_t = np.zeros(n_c, dtype=np.float64)
            for k in range(n_cols):
                xi = sx0 + int(xs_rel[k]) - p_slots[t] + x_pad
                if 0 <= xi < w_g:
                    vals = np.clip((pred_raw[:, k] - sp_y[ci_t, :, xi])[None, :] + sp_y[:, :, xi], 0.0, 1.0)
                    d = vals[:, None, :] - obs_stack[None, :, :, k]
                    if model == MODEL_EXACT:
                        sc_t += np.sum(d * d, axis=(1, 2))
                    else:
                        gv = ((g2_raw[:, k] - g2_y[ci_t, :, xi])[None, :] + g2_y[:, :, xi]) if (g2_raw is not None and g2_y is not None) else 0.0
                        var = np.maximum(1e-6, var0 + sp2 * gv)[:, None, :]
                        sc_t += np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var)), axis=(1, 2))
            slot_costs.append(sc_t)
        return slot_costs

    return out, phys_only_text, float(unc_cost), audit_slots


class _CjkConfig(NamedTuple):
    font: Path
    size: int
    no_hint: bool
    grid: NativeGrid
    sx: int
    baseline: int
    count: int
    advance: float
    obs: np.ndarray
    params: RenderParams
    backend: str


def _sparse_layouts(cfg: _CjkConfig, charset: str, anchor: tuple[int, int], width: int, height: int):
    """Score full-line origins, including leading or trailing unsampled glyphs.

    Blank cells inside the crop are evidence. Do not assume the first ink
    sample belongs to character zero. Compare layouts by pixel loss first,
    then by how well a line fits inside the crop and by nominal tracking.
    """
    fp, sz, nh, grid, _, _, count, adv, obs, rp, backend = cfg
    sp, _, _, hg, _, by, xp = render_sprite_bank(fp, sz, charset, no_hint=nh, backend=backend, params=rp)
    ax, ay = anchor
    candidates = []
    active = np.flatnonzero(obs.max(axis=(0, 1)) > 0.06)
    if not active.size or count < 2:
        return []
    x1, x2 = (int(grid.xs_rel[k]) for k in (active[0], active[-1]))
    # Blank top and bottom samples may still fall inside a glyph's face.
    brs = _filter_brs(obs[0], sp, grid.ys_rel, by, hg,
                      list(range(round(0.65 * sz) - ay, height - ay + 1)), check_blank=False)
    radius = min(3, max(1, round(0.06 * adv)))
    bound = INF_COST
    for delta in sorted(range(-radius, radius + 1), key=abs):
        step = adv + delta
        span = (count - 1) * step + adv
        pad = max(2, round(0.1 * sz))
        left = max(-x1, math.ceil(ax + span - width - pad))
        right = min(math.ceil(count * step) - x2 - 1, ax + pad)
        if right < left or not brs:
            continue
        center = ax - (width - span) / 2
        # Bound by actual ink, not the middle of a potentially wide crop.
        starts = np.arange(left, right + 1, dtype=np.int32)
        if not starts.size:
            continue
        sx = np.tile(starts, len(brs))
        br = np.repeat(np.asarray(brs, dtype=np.int32), len(starts))
        scores, _, _ = cjk_slot_batch(obs, grid.xs_rel, grid.ys_rel, sp, by, xp, step,
                                      sx, br, np.full_like(sx, count), best_bound=bound)
        bound = min(bound, float(scores.min()))
        for i in np.flatnonzero(scores <= bound + 1e-9):
            # A weak alignment prior only breaks indistinguishable fits.
            dx, dy = (sx[i] - center) / adv, (br[i] + ay - height / 2 - 0.37 * sz) / sz
            prior = dx ** 2 + dy ** 2 + 0.004 * delta ** 2
            candidates.append((float(scores[i]), prior, cfg._replace(
                sx=int(sx[i]), baseline=int(br[i]), advance=step)))
    tied = sorted((c for c in candidates if c[0] <= bound + 1e-9), key=lambda c: c[1])
    # A layout explaining detail in several slots is more useful than
    # one leaving most of them blank. Audit only a bounded set of ties.
    if 1 < len(tied) <= 64:
        def ambiguity(item):
            _, prior, layout = item
            _, matrix, _ = _point_matrix(layout, sp, by, xp)
            widths = (matrix <= matrix.min(axis=1, keepdims=True) + 1e-8).sum(axis=1)
            return float(np.log(widths).sum()) + 4. * prior
        tied.sort(key=ambiguity)
    return tied


def _point_matrix(layout, sprites, base_y, x_pad):
    return cjk_slot_batch(layout.obs, layout.grid.xs_rel, layout.grid.ys_rel, sprites,
                          base_y, x_pad, layout.advance, np.array([layout.sx]), np.array([layout.baseline]),
                          np.array([layout.count]), return_matrix=True)


def _joint_point_frames(targets, specs, font, size, count, charset, lm_weight, rescorer, phys_gate):
    """Intersect exact glyph matches from independently phased, aligned crops.

    Every frame must admit the same origin, baseline and tracking. A candidate
    is valid only when one complete layout explains every character at once.
    """
    h, w = targets[0].shape[:2]
    if any(image.shape[:2] != (h, w) for image in targets):
        raise ValueError("Point frames must have matching dimensions")
    frames = {}
    for image, current in zip(targets, specs):
        phase = (current.offset_x, current.offset_y)
        if phase in frames and not np.array_equal(frames[phase][0], image):
            return None
        frames.setdefault(phase, (image, current))
    if len(frames) < 2:
        return None
    sp, adv, _, hg, wg, by, xp = render_sprite_bank(font, size, charset)
    step = float(np.median(adv[:50]))
    common = None
    for image, current in frames.values():
        obs, x, y, xc, yc = extract_active_alpha_grids([image], current, keep_blank=True)
        if min(len(xc), len(yc)) < 2:
            return None
        ix = _sample_indices(xc, current.block_x, current.sample_dx, current.kind, clipped_length=w)
        iy = _sample_indices(yc, current.block_y, current.sample_dy, current.kind, clipped_length=h)
        fits = {}
        # Partial blocks on either side may have been sampled before cropping.
        # If needed, test both conventions against the shared geometry.
        for cropped in (False, True):
            if cropped:
                if fits and (common is None or common.keys() & fits.keys()):
                    break
                for coords, centers, pitch, fraction, limit in ((ix, xc, current.block_x, current.sample_dx, w),
                                                                 (iy, yc, current.block_y, current.sample_dy, h)):
                    edge = (centers < pitch / 2) | (centers > limit - pitch / 2)
                    coords[edge] = _sample_indices(centers[edge], pitch, fraction, current.kind)
                if np.array_equal(ix - ix[1], x) and np.array_equal(iy - iy[1], y):
                    break
            ax, ay = int(ix[1]), int(iy[1])
            grid = _make_uniform_grid(obs, current.block_x, current.block_y, ix - ax, iy - ay, current.block_x)
            prototype = _CjkConfig(font, size, False, grid, 0, 0, count, step, np.stack(obs), RenderParams(), "freetype")
            options = _sparse_layouts(prototype, charset, (ax, ay), w, h)
            fits.update({(ax - c.sx, ay + c.baseline, c.advance): c for loss, _, c in options if loss < 1e-9})
        if common is None:
            common = {key: [c] for key, c in fits.items()}
        else:
            common = {key: configs + [fits[key]] for key, configs in common.items() if key in fits}
        if not common:
            return None
    if len(common) > 64:
        return None
    _, uni, pairs = _cjk_priors(charset)
    paths, support, layouts = {}, np.zeros((count, len(charset)), dtype=bool), {}
    for configs in common.values():
        costs = sum(_point_matrix(c, sp, by, xp)[1] for c in configs)
        exact = costs <= 1e-9 * len(configs)
        if not exact.any(axis=1).all():
            continue
        support |= exact
        candidates, _ = _viterbi_topk_cjk(list(np.where(exact, 0., INF_COST)), charset, uni, pairs,
                                         eff_lm_w=lm_weight, uni_bias=.5, k_slot=24, top_k=32, histories=8)
        for loss, text in candidates:
            if loss >= 1e-9 or text in paths:
                continue
            # Check the entire line, including any overhang into another
            # cell, before reporting a zero-residual multi-frame result.
            advances = np.full_like(adv, configs[0].advance)
            if all(_render_full_line_alpha(text, c.obs[0], sp, advances, hg, wg, by, xp, charset,
                                           c.sx, c.baseline, c.grid.xs_rel, c.grid.ys_rel)[0] < 1e-6
                   for c in configs):
                paths[text] = dict(text=text, phys_cost=0., alpha_rmse=0.)
                layouts[text] = configs
    if not paths:
        return None
    notes = [f"font={font.name}", f"size={size}", f"point_phases={len(frames)}", f"shared_layouts={len(common)}"]
    ranked, _, _ = rescore_with_physical_gate(list(paths.values()), model=MODEL_EXACT,
        n_active_blocks=1, lm_weight=lm_weight, rescorer=rescorer or build_rescorer(lm_weight=lm_weight),
        lang="zh", phys_gate=phys_gate, notes=notes, posterior_sigma=.005)
    text = ranked[0]["text"]
    cfg = layouts[text][0]
    errors = []
    for c in layouts[text]:
        _, predicted = _render_full_line_alpha(text, c.obs[0], sp, np.full_like(adv, c.advance),
            hg, wg, by, xp, charset, c.sx, c.baseline, c.grid.xs_rel, c.grid.ys_rel)
        errors.append((predicted - c.obs[0]).ravel())
    err = np.abs(np.concatenate(errors)) * 255.
    metrics = ResidualMetrics(float(np.sqrt(np.mean(err ** 2))), float(err.mean()), float(err.max()))
    positions, honest = _merge_cjk_slot_and_seq_positions(
        text, text, ranked, list(np.where(support, 0., INF_COST)), charset, MODEL_EXACT, .005)
    engine = "unmosaic.cjk_point"
    meta = dict(font_path=str(font), size=size, no_hint=False, sx0=cfg.sx, base_rel=cfg.baseline,
                advance=cfg.advance, n_chars=count, alpha_rmse=metrics.rmse / 255., native_grid=cfg.grid, model=MODEL_EXACT)
    return RegionResult(region_id=1, box=RegionBox(0, 0, w, h), spec=next(iter(frames.values()))[1],
                        engine=engine, best_text=text, phys_only_text=text, honest_text=honest,
                        metrics=metrics, positions=positions, notes=notes,
                        candidates=[CandidateResult(c["text"], 0., engine) for c in ranked[:8]],
                        raw_engine_meta={"point_phases": [list(p) for p in frames],
                                         "frame_specs": [s.to_dict() for s in specs]}), meta


def _refine_point_spacing(cfg: _CjkConfig, charset: str, sse: float) -> tuple[_CjkConfig, float]:
    """Check small tracking changes when only a few points cover each glyph."""
    fp, sz, nh, grid, _, _, n, adv, obs, rp, backend = cfg
    if n < 2 or sse <= obs.size * (0.5 / 255) ** 2:
        return cfg, sse
    active = np.flatnonzero(obs.max(axis=(0, 1)) > 0.06)
    if active.size < 2 or not np.any((obs > 0.04) & (obs < 0.96)):
        return cfg, sse
    sp, _, _, h, _, by, xp = render_sprite_bank(fp, float(sz), charset, no_hint=nh, backend=backend, params=rp)
    brs = _filter_brs(obs[0], sp, grid.ys_rel, by, h, list(range(max(2, round(sz * 0.35)), sz + 1)))
    # The first and last nonblank columns must both be inside the line.
    # Explore the nominal width too, using the full alphabet at every origin.
    first, last = int(grid.xs_rel[active[0]]), int(grid.xs_rel[active[-1]])
    radius = min(3, max(1, round(0.06 * adv)))
    best, bound = cfg, sse
    for delta in sorted(range(-radius, radius + 1), key=abs):
        step = adv + delta
        starts = np.arange(-first, min(math.ceil(step) - first, math.ceil(n * step) - last), dtype=np.int32)
        if not starts.size:
            continue
        sx = np.tile(starts, len(brs))
        br = np.repeat(np.asarray(brs, dtype=np.int32), len(starts))
        scores, _, _ = cjk_slot_batch(obs, grid.xs_rel, grid.ys_rel, sp, by, xp, step,
                                      sx, br, np.full_like(sx, n), best_bound=bound)
        i = int(np.argmin(scores))
        if scores[i] < bound:
            best = cfg._replace(sx=int(sx[i]), baseline=int(br[i]), advance=step)
            bound = float(scores[i])
            if bound <= 1e-10:
                break
    return (best, bound) if bound < 0.75 * sse else (cfg, sse)


@lru_cache(maxsize=8)
def _cjk_priors(charset: str, *, context: bool = True):
    lm = LanguageModel("zh")
    factor = 0.45 if context else 1.0
    uni = np.array([factor * lm.unigram_logp(ch) for ch in charset], dtype=np.float32)
    index = {ch: i for i, ch in enumerate(charset)}
    keys = lm._zh_bigrams.keys() | _ZH_COMMON_BIGRAMS if context else lm._zh_bigrams.keys()
    pairs = {(index[p[0]], index[p[1]]): (lm.zh_association(p) if context else 0.25 * lm._zh_bigrams[p]) for p in keys
             if len(p) == 2 and p[0] in index and p[1] in index}
    return lm, uni, pairs


def _refine_cjk_means(winners: list[tuple[float, _CjkConfig]], runners: list[tuple[float, _CjkConfig]], obs: np.ndarray,
                      charset: str, uni: np.ndarray, bg_idx: dict[tuple[int, int], float],
                      lm: LanguageModel, lm_weight: float, initial_sse: float, pen_n: float,
                      bm_for_grid: Callable[[NativeGrid], tuple[int, int]]) -> MeanSearch:
    """Fit the shortlisted fonts on the same grid before committing to a CJK spelling."""
    search = MeanSearch(obs, initial_sse, charset)
    cmap = {ch: i for i, ch in enumerate(charset)}
    scale = 2.0 * _MEAN_SEARCH_SIGMA ** 2 * lm_weight

    def propose(cfg, bank, sx, br, n, adv, fit=None):
        grid = cfg["native_grid"]
        # A smaller typeface can fit noise by inserting extra characters.
        # Keep the batch length penalty for those extra degrees of freedom.
        extra = pen_n * max(0, n - initial_count)
        if extra >= search.cutoff:
            return
        paths, _, _, _ = _decode_cjk_box_mean_final(
            obs, grid.xs_rel, grid.ys_rel, bank[0], None, bank[5], bank[6], adv, sx, br, n,
            charset, uni, bg_idx, model=MODEL_EXACT, sigma_obs=0, sigma_pos=0,
            eff_lm_w=scale, uni_bias=0.5, box_mean_w=bm_for_grid(grid)[1], k_slot=48, top_k=6, fit=fit,
        )
        source = cfg["source"]._replace(sx=sx, baseline=br, count=n, advance=adv)
        search.consider_batch(dict(cfg, source=source), bank, sx, br,
                              [[cmap[ch] for ch in text] for _, text in paths],
                              lambda t: -scale * lm.score_sequence(t), advance=adv, length_cost=extra)

    # Reserve slots for distinct sizes before comparing other origins. Small
    # perturbations can swap the first two integer origins of the same size.
    ranked = sorted(winners, key=lambda pair: pair[0])
    grid0 = ranked[0][1].grid
    initial_count = ranked[0][1].count
    shortlist = [item for item in ranked if item[1].grid is grid0][:4]
    extras = [item for item in runners if item[1].grid is grid0 and item[0] <= ranked[0][0] + obs.size * 0.01 ** 2]
    seeds = []
    for _, source in shortlist + sorted(extras, key=lambda item: item[0])[:2]:
        fp, sz, nh, grid, sx, br, n, adv, _, rp, backend = source
        bank = render_sprite_bank(fp, float(sz), charset, no_hint=nh, backend=backend, params=rp,
                                  box_mean=bm_for_grid(grid))
        cfg = dict(font_path=str(fp), size=sz, no_hint=nh, native_grid=grid, source=source)
        seeds.append((cfg, bank))
        propose(cfg, bank, sx, br, n, adv)
        if search.at_noise_floor():
            break
    # When the original contrast yielded no convincing spelling, supply a
    # lower-contrast seed before iterative fitting. Only the two strongest
    # candidates pay for additional phase checks.
    if search.best is None or search.best.sse > obs.size * 0.005 ** 2:
        for cfg, bank in seeds[:2]:
            c = cfg["source"]
            for dx, dy in ((0, 0), (-0.4, -0.4), (0.4, 0.4), (-0.4, 0.4), (0.4, -0.4)):
                propose(cfg, bank, c.sx, c.baseline, c.count, c.advance, MeanFit(0.91, dx, dy))
                if search.at_noise_floor():
                    break
            if search.at_noise_floor():
                break
    # On a large pitch, tiny phase changes can exchange several glyphs
    # at once. Try adjacent origins only if the line still exceeds the
    # quantization floor. The original, unshifted bank scores every path.
    if (seeds and initial_count > 1 and bm_for_grid(grid0)[1] * 2.6 >= ranked[0][1].advance
            and (search.best is None or search.best.sse > obs.size * .0038 ** 2)):
        for cfg, bank in seeds[:2]:
            c = cfg["source"]
            seed = search.by_font.get(cfg["font_path"])
            gain = seed.fit.gain if seed is not None else 1.
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, 1), (1, 1), (-1, -1), (1, -1)):
                # Do not prepend a glyph to explain a blank margin.
                if c.sx + dx >= c.advance:
                    continue
                propose(cfg, bank, c.sx + dx, c.baseline + dy, c.count, c.advance,
                        MeanFit(gain) if gain < .98 else None)
                if search.at_noise_floor():
                    break
            if search.at_noise_floor():
                break
    # Refine close competitors independently. A first-pass advantage for one
    # font can disappear when another gets to decode in its own fitted frame.
    contenders = sorted(search.by_font.items(), key=lambda item: item[1].cost)
    for font, candidate in contenders[:2]:
        if search.at_noise_floor() or candidate.cost > search.best.cost + obs.size * 0.01 ** 2:
            break
        for _ in range(2):
            propose(candidate.config, candidate.bank, candidate.sx, candidate.br, len(candidate.text),
                    candidate.config["source"].advance, candidate.fit)
            improved = search.by_font[font]
            if improved is candidate or search.at_noise_floor():
                break
            candidate = improved
    # A wrong glyph can trap the continuous fit near the starting origin.
    # Try a single half-pixel interpolation in its fitted direction. Every
    # spelling still has to pass the same all-frame SSE test on the raw bank.
    best = search.best
    if best is not None and best.sse > obs.size * 0.004 ** 2:
        seed = MeanFit(best.fit.gain, math.copysign(0.5, best.fit.dx), math.copysign(0.5, best.fit.dy))
        propose(best.config, best.bank, best.sx, best.br, len(best.text), best.config["source"].advance, seed)
    return search


def solve_cjk_or_mixed_lattice(
    targets: list[np.ndarray], spec: DegradationSpec, *, font_paths: list[Path] | None = None,
    size: int | None = None, count: int | None = None, pert_r: int | None = None,
    lm_weight: float = 0.25, top_n_chars: int | None = None, margin: float = 0.0,
    calibration: dict[str, Any] | None = None, allow_mixed: bool = False,
    likelihood_model: str | int | None = None, rescorer: SentenceRescorer | None = None,
    phys_gate: float | None = None, native_grid: NativeGrid | None = None,
    cjk_onnx: Path | str | None = None,
) -> tuple[RegionResult, dict[str, Any]]:
    """Unified CJK slot / mixed CJK+ASCII+punct lattice decoder backed by Rust cjk_slot_batch."""
    auto_charset = top_n_chars is None
    if auto_charset:
        top_n_chars = 2000
    if not targets:
        raise ValueError("targets must contain at least one frame")
    if (spec.kind == "point_sample" and len(targets) > 1 and count and size and font_paths
            and len(font_paths) == 1 and not allow_mixed and not calibration and native_grid is None
            and not pert_r and likelihood_model in (None, MODEL_EXACT, "exact")):
        specs = [resolve_grid_phase([frame], spec, independent_frame=i > 0)[0]
                 for i, frame in enumerate(targets)]
        if len({(s.offset_x, s.offset_y) for s in specs}) > 1:
            joint = _joint_point_frames(targets, specs, Path(font_paths[0]), int(size), int(count),
                                        build_mixed_charset("zh", top_n_cjk=top_n_chars), lm_weight, rescorer, phys_gate)
            if joint is not None:
                return joint
            # Never pool incompatible grids. Label the first frame hypothesis
            # and keep all positions uncertain when the joint fit fails.
            first, meta = solve_cjk_or_mixed_lattice(
                targets[:1], specs[0], font_paths=font_paths, size=size, count=count,
                lm_weight=lm_weight, top_n_chars=top_n_chars, margin=margin, rescorer=rescorer, phys_gate=phys_gate)
            first.notes.extend(["joint_point=declined", "first_frame_only=true"])
            first.raw_engine_meta["frame_specs"] = [s.to_dict() for s in specs]
            for pos in first.positions:
                pos.is_uncertain, pos.display_char = True, "□"
            first.honest_text = "□" * len(first.best_text)
            return first, meta
    if spec.kind in BLUR_KINDS:
        from unmosaic.cjk_blur import solve_cjk_blur_line
        cal = calibration or {}
        fonts = [Path(cal["font_path"])] if cal.get("font_path") else font_paths
        region = solve_cjk_blur_line(
            targets[0], frames=targets, spec=spec, font_path=fonts[0] if fonts else resolve_font("zh"),
            font_paths=fonts, search_fonts=not fonts, size=size or cal.get("size"), count=count,
            x=cal.get("x"), baseline=cal.get("baseline"), advance=cal.get("advance"),
            alphabet_name="custom", extra_chars=build_mixed_charset("zh", top_n_cjk=top_n_chars),
            lm_weight=lm_weight, margin=margin, rescorer=rescorer, phys_gate=phys_gate)
        return region, dict(region.raw_engine_meta)
    uniform_grid = False
    if native_grid is None and (calibration is None or calibration.get("native_grid") is None):
        spec, uniform_grid = resolve_grid_phase(targets, spec)
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape[:2]
    bx = float(spec.block_x)
    if likelihood_model in (MODEL_CONTINUOUS_PSF, "continuous_psf"):
        model, use_pert_r = MODEL_CONTINUOUS_PSF, 0
        sigma_obs, sigma_pos = default_psf_sigmas(spec, auto_escalated=True)
    elif likelihood_model in (MODEL_GMM_EXACT, "gmm_exact") or (pert_r is not None and int(pert_r) > 0) or spec.kind == "stochastic_point":
        model, use_pert_r = MODEL_GMM_EXACT, max(1, int(pert_r)) if pert_r is not None else max(1, int(math.ceil(spec.jitter_radius or 1.0)))
        sigma_obs, sigma_pos = max(0.055, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0), 0.0
    else:
        model, use_pert_r = MODEL_EXACT, 0
        sigma_obs, sigma_pos = max(0.055, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0), 0.0

    point_anchor = None
    if native_grid is not None:
        cand_grids = [native_grid]
    elif calibration is not None and calibration.get("native_grid") is not None:
        cand_grids = [calibration["native_grid"]]
    else:
        keep_blank = (calibration is None and model == MODEL_EXACT and spec.kind == "point_sample"
                      and count is not None and size is not None and size <= 3.5 * bx)
        obs_alphas, xs_rel, ys_rel, xc, yc = extract_active_alpha_grids(targets, spec, keep_blank=keep_blank)
        if keep_blank and min(len(xc), len(yc)) >= 2:
            point_anchor = (int(_sample_indices(xc, bx, spec.sample_dx, spec.kind, clipped_length=w)[1]),
                            int(_sample_indices(yc, spec.block_y, spec.sample_dy, spec.kind, clipped_length=h)[1]))
        cand_grids = [_make_uniform_grid(obs_alphas, bx, float(spec.block_y), xs_rel, ys_rel, bx)]
        if calibration is None and not uniform_grid and spec.kind != "pixel_scatter":
            fitted = fit_native_grid(targets, spec, max_candidates=5)
            base_resid = next((g.edge_resid for g in fitted if not g.is_alternating and abs(g.scale_x - 1.0) < 1e-3), 999.0)
            alt_cands = sorted((fg for fg in fitted if fg.is_alternating and fg.edge_resid <= 0.65 and fg.edge_resid + 0.15 < base_resid), key=lambda fg: (0 if (fg.scale_x <= 1.05 and fg.edge_resid <= 0.25) else 1, round(fg.edge_resid, 3)))
            if alt_cands:
                ba = alt_cands[0]
                cand_grids = [ba] if (ba.scale_x <= 1.05 and ba.edge_resid <= 0.18 and ba.edge_resid + 0.20 < base_resid) else (cand_grids + [ba])

    obs_alpha0 = cand_grids[0].obs_alphas[0]
    n_pix = max(1, int(obs_alpha0.size))
    h_blk, obs_bits, n_active = _empirical_bit_budget(obs_alpha0)
    charset = build_mixed_charset("zh", top_n_cjk=top_n_chars)
    lm, uni, bg_idx = _cjk_priors(charset)
    use_grad2, use_box_mean = (model == MODEL_CONTINUOUS_PSF), spec.kind in ("mean_srgb", "mean_linear", "jittered_mean")
    use_rescorer = rescorer if rescorer is not None else build_rescorer(lm_weight=lm_weight)
    pen_n, native_ok = (0.8 if model != MODEL_EXACT else (0.001 if use_box_mean else 0.015)), has_native_core()
    point_spacing = calibration.get("advance") if calibration and spec.kind == "point_sample" else None

    def _bm_for_grid(g_ref: NativeGrid) -> tuple[int, int] | None:
        if not use_box_mean:
            return None
        step_n = _grid_step(g_ref, bx)
        return (max(1, int(round(float(spec.block_y) if abs(step_n - bx) <= 1e-4 else step_n))), max(1, int(round(step_n))))

    cand_fonts = [Path(calibration["font_path"])] if calibration is not None else ([fp for fp in _cjk_point_fonts(font_paths) if float(render_sprite_bank(fp, 24.0, "中", no_hint=False)[0].max()) > 0.1] or _cjk_point_fonts(None)[:1])
    s1_budget = min(500 if model == MODEL_EXACT else 250, len(charset))
    s1_chars = charset[:s1_budget]
    onnx_info: dict[str, Any] | None = None
    onnx_evidence: dict[str, Any] = {}
    if cjk_onnx is not None:
        if len(targets) != 1 or spec.kind not in ("mean_srgb", "mean_linear", "point_sample", "stochastic_point"):
            onnx_info = {"status": "skipped", "reason": "unsupported_input"}
        else:
            from unmosaic.cjk_topk import screen_charset
            screened, onnx_info = screen_charset(cjk_onnx, norm_targets[0], charset=charset, budget=s1_budget,
                                                size=size, count=count, spec=spec, evidence=onnx_evidence)
            if screened is not None and onnx_info.get("status") == "ok":
                s1_chars = screened
    # Random-block decoding has its own full-alphabet pass after alignment.
    # Limit the intermediate GMM origin search to the screened bank when the
    # line geometry is supplied and the network provided real slot evidence.
    origin_ids = None
    if ("logits" in onnx_evidence and size is not None and count is not None and not allow_mixed
            and spec.kind == "stochastic_point" and model == MODEL_GMM_EXACT
            and len(onnx_evidence["slots"]) == count and len(cand_grids) == 1
            and not cand_grids[0].is_alternating and spec.block_x == round(spec.block_x)
            and spec.block_y == round(spec.block_y) and min(spec.block_x, spec.block_y) >= 2
            and size > 4 * max(spec.block_x, spec.block_y)):
        keep = set(s1_chars)
        origin_ids = np.array([i for i, ch in enumerate(charset) if ch in keep], dtype=np.int32)
    # A single explicit font at a known size on one grid must reach the same
    # full-scope sprite bank in S2. Render it once here so the S1 subset is a
    # plain index instead of a second render of overlapping characters.
    reuse_full_bank = (len(cand_fonts) == 1 and len(cand_grids) == 1
                       and (size is not None or calibration is not None)
                       and s1_chars != charset[:s1_budget])
    s1_cmap = {ch: i for i, ch in enumerate(charset)} if reuse_full_bank else {}
    s1_ranked: list[tuple[float, Path, int, float, NativeGrid, int, int, int]] = []
    s1_top3: list[float] = []
    for g_cur in cand_grids:
        obs_st = np.stack(g_cur.obs_alphas, axis=0).astype(np.float32)
        oa, step_nat = obs_st[0], _grid_step(g_cur, bx)
        act_cols = np.where(np.any(np.any(obs_st > 0.02, axis=0), axis=0))[0]
        active_span = float(g_cur.xs_rel[int(act_cols[-1])] - g_cur.xs_rel[int(act_cols[0])] + step_nat) if act_cols.size > 0 else float(oa.shape[1]) * step_nat
        c1_v = oa[:, 1] if (oa.shape[1] >= 2 and float(oa[:, 1].max()) > 0.1 and float(oa[:, 0].max()) <= 0.06) else None
        strong_rows = max(1, int(np.count_nonzero(oa.max(axis=1) > 0.10)))
        small_ok = strong_rows <= 2
        if calibration is not None:
            cand_sizes = [int(calibration["size"])]
        elif size is not None:
            cand_sizes = [int(size)]
        elif model == MODEL_EXACT:
            lo_sz = max(10, (int(round(step_nat * (1.1 if small_ok else 1.8))) // 2) * 2)
            hi_sz = max(lo_sz + 2, int(round(max(step_nat * (2.6 if small_ok else 3.3), (strong_rows + 0.5) * step_nat))))
            cand_sizes = list(range(lo_sz, hi_sz + 1, 2))
        else:
            c_set = {max(10, int(round(step_nat * m))) for m in ((1.2, 1.5, 1.9, 2.3, 2.7) if small_ok else (1.9, 2.3, 2.7, 3.1))}
            if strong_rows >= 4:
                c_set.add(int(round(strong_rows * step_nat)))
            cand_sizes = sorted(c_set)
        bm_s1 = _bm_for_grid(g_cur)
        bm_h1, bm_w1 = (int(bm_s1[0]), int(bm_s1[1])) if bm_s1 is not None else (0, 0)
        for fp in cand_fonts:
            nh_s1 = bool(calibration["no_hint"]) if calibration is not None else (fp.suffix.lower() == ".otf")
            rp_s1 = calibration.get("render_params", RenderParams()) if (calibration and calibration.get("render_params")) else RenderParams()
            bk_s1 = str(calibration.get("backend", "freetype")) if calibration else "freetype"
            for sz in cand_sizes:
                if reuse_full_bank:
                    full = render_sprite_bank(fp, float(sz), charset, no_hint=nh_s1, backend=bk_s1, params=rp_s1, box_mean=bm_s1, compute_grad2=use_grad2)
                    ids = np.array([s1_cmap[ch] for ch in s1_chars], dtype=np.int64)
                    sp_s, adv_s = full[0][ids], full[1][ids]
                    g2_s = None if full[2] is None else full[2][ids]
                    hg_s, wg_s, by_s, xp_s = full[3], full[4], full[5], full[6]
                else:
                    sp_s, adv_s, g2_s, hg_s, wg_s, by_s, xp_s = render_sprite_bank(fp, float(sz), s1_chars, no_hint=nh_s1, backend=bk_s1, params=rp_s1, box_mean=bm_s1, compute_grad2=use_grad2)
                adv = float(point_spacing or np.median(adv_s[: min(50, len(adv_s))]))
                c_est = max(1, int(round(active_span / max(1.0, adv))))
                n_list = [int(count)] if count is not None else sorted({max(1, c_est - 1), c_est, c_est + 1})
                br_lo = max(2, int(round(sz * 0.25))) if use_box_mean else max(4, int(round(sz * 0.45)))
                cand_brs = _filter_brs(oa, sp_s, g_cur.ys_rel, by_s, hg_s, list(range(br_lo, max(br_lo + 1, int(round(sz * 0.95))) + bm_h1 // 2 + 1, 1 if model == MODEL_EXACT else 2)), pert_r=use_pert_r, check_blank=(model == MODEL_EXACT and not use_box_mean), diluted=use_box_mean)
                sx_arr = np.arange(-(bm_w1 // 2), max(2, int(round(adv))), 1 if model == MODEL_EXACT else 2, dtype=np.int32)
                jobs_sx, jobs_br, jobs_nc = [], [], []
                for br_i in cand_brs:
                    if model == MODEL_EXACT and c1_v is not None and sx_arr.size > 0:
                        # This filter only needs to know whether the minimum is
                        # below threshold. A passing prefix proves acceptance.
                        ys_i = by_s - br_i + g_cur.ys_rel
                        errs = _c1_err_vec(sp_s[:16] if use_box_mean else sp_s, ys_i, hg_s, wg_s, sx_arr, xp_s, c1_v, 0, overshoot_only=use_box_mean)
                        if use_box_mean and len(sp_s) > 16 and np.any(errs >= 0.12):
                            check = errs >= 0.12
                            errs[check] = np.minimum(errs[check], _c1_err_vec(sp_s[16:], ys_i, hg_s, wg_s, sx_arr[check], xp_s, c1_v, 0, overshoot_only=True))
                        keep = np.where(errs < 0.12)[0]
                        sx_iter = [int(sx_arr[k]) for k in (keep if keep.size > 0 else np.argsort(errs)[: min(6, errs.size)])]
                    else:
                        sx_iter = [int(v) for v in sx_arr]
                    for sx0 in sx_iter:
                        for n_ch in n_list:
                            jobs_sx.append(sx0)
                            jobs_br.append(br_i)
                            jobs_nc.append(n_ch)
                if jobs_sx:
                    bb_s1 = (s1_top3[2] + 1e-3) if len(s1_top3) >= 3 else INF_COST
                    tots, _, _ = cjk_slot_batch(obs_st, g_cur.xs_rel, g_cur.ys_rel, sp_s, by_s, xp_s, adv, np.array(jobs_sx, dtype=np.int32), np.array(jobs_br, dtype=np.int32), np.array(jobs_nc, dtype=np.int32), grad2=g2_s, model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, pen_n=pen_n, box_mean_w=bm_w1, k_slot=24, best_bound=bb_s1)
                    bi = int(np.argmin(tots))
                    tv = float(tots[bi])
                    if tv < INF_COST * 0.5:
                        s1_top3.append(tv)
                        s1_top3.sort()
                        del s1_top3[3:]
                    s1_ranked.append((tv, fp, sz, adv, g_cur, jobs_sx[bi], jobs_br[bi], jobs_nc[bi]))

    s1_ranked.sort(key=lambda t: t[0])
    best_cfg_score, best_tuple, seen_s2 = INF_COST, None, set()
    size_winners, origin_runners = [], []
    coarse = s1_ranked[: (1 if calibration is not None else 3)]
    if (calibration is None and count is None and size is None and model == MODEL_EXACT and use_box_mean
            and coarse and n_active < 4 * coarse[0][-1]):
        # Sparse lines often have several close fits at tiny sizes. Reserve
        # one place for a near-tied hypothesis with fewer, wider characters.
        shortest = min(c[-1] for c in coarse)
        for item in s1_ranked[len(coarse):]:
            if item[0] > coarse[0][0] + 2 * pen_n:
                break
            if item[-1] < shortest:
                coarse.append(item)
                break
    for _, fp, sz, coarse_adv, g_cur, sx0_c, br_c, n_ch_c in coarse:
        obs_st = np.stack(g_cur.obs_alphas, axis=0).astype(np.float32)
        nh_opts = (bool(calibration["no_hint"]),) if calibration is not None else ((False, True) if fp.suffix.lower() == ".otf" else (False,))
        sz_opts = [sz] if (size is not None or calibration is not None) else sorted({max(10, sz + d) for d in (-1, 0, 1)})
        rp_c = calibration.get("render_params", RenderParams()) if (calibration and calibration.get("render_params")) else RenderParams()
        bk_c = str(calibration.get("backend", "freetype")) if calibration else "freetype"
        bm_s2 = _bm_for_grid(g_cur)
        bm_w2 = int(bm_s2[1]) if bm_s2 is not None else 0
        for nh in nh_opts:
            for r_sz in sz_opts:
                key_s2 = (_resolve_path(str(fp)), r_sz, nh, g_cur.label)
                if key_s2 in seen_s2:
                    continue
                seen_s2.add(key_s2)
                sp_f, adv_f, g2_f, _, _, by_f, xp_f = render_sprite_bank(fp, float(r_sz), charset, no_hint=nh, backend=bk_c, params=rp_c, box_mean=bm_s2, compute_grad2=use_grad2)
                adv = float(point_spacing or np.median(adv_f[: min(50, len(adv_f))]))
                n_opts = [int(count)] if count is not None else sorted({max(1, n_ch_c - 1), n_ch_c, n_ch_c + 1})
                # Preserve the line midpoint when a different size changes
                # glyph advance. Also keep the original window for short or
                # clipped lines, where the first glyph may be better anchored.
                starts = list(range(sx0_c - 2, sx0_c + 3))
                if use_box_mean and model == MODEL_EXACT and r_sz != sz:
                    shift = round((adv - coarse_adv) * (n_ch_c - 1) / 2)
                    starts = sorted(set(starts).union(x + shift for x in starts))
                if use_box_mean and count is None and calibration is None:
                    # The first active column lies at zero. A full advance
                    # before it can introduce a completely hidden leading glyph.
                    starts = list(dict.fromkeys(v - round(adv) if v >= adv else v for v in starts))
                j_sx, j_br, j_nc = zip(*[(sx0, br, n_ch) for br in range(max(4, br_c - 2), br_c + 3)
                                        for sx0 in starts if sx0 >= -(bm_w2 // 2) for n_ch in n_opts])
                origin_bank = sp_f if origin_ids is None else sp_f[origin_ids]
                tots, _, _ = cjk_slot_batch(obs_st, g_cur.xs_rel, g_cur.ys_rel, origin_bank, by_f, xp_f, adv, np.array(j_sx, dtype=np.int32), np.array(j_br, dtype=np.int32), np.array(j_nc, dtype=np.int32), grad2=g2_f, model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, pen_n=pen_n, box_mean_w=bm_w2, k_slot=64, best_bound=(best_cfg_score + (0.015 if use_box_mean else 1e-3) if best_cfg_score < INF_COST * 0.5 else INF_COST))
                bi = int(np.argmin(tots))
                score = float(tots[bi])
                if score >= INF_COST * 0.5:
                    continue
                cfg = _CjkConfig(fp, r_sz, nh, g_cur, j_sx[bi], j_br[bi], j_nc[bi], adv, obs_st, rp_c, bk_c)
                size_winners.append((score, cfg))
                if model == MODEL_EXACT and use_box_mean and len(tots) > 1:
                    for j in np.argsort(tots, kind="stable")[1:3]:
                        if tots[j] < INF_COST * 0.5:
                            other = cfg._replace(sx=j_sx[j], baseline=j_br[j], count=j_nc[j])
                            origin_runners.append((float(tots[j]), other))
                if score < best_cfg_score:
                    best_cfg_score, best_tuple = score, cfg

    assert best_tuple is not None
    raw_sse = max(0.0, best_cfg_score - pen_n * best_tuple.count)
    sparse_point = (model == MODEL_EXACT and spec.kind == "point_sample"
                    and best_tuple.advance <= 3.5 * _grid_step(best_tuple.grid, bx))
    layouts = []
    if sparse_point and point_anchor and best_tuple.grid is cand_grids[0] and not best_tuple.grid.is_alternating:
        layouts = _sparse_layouts(best_tuple, charset, point_anchor, w, h)
    if layouts:
        raw_sse, _, best_tuple = layouts[0]
    elif sparse_point and calibration is None:
        best_tuple, raw_sse = _refine_point_spacing(best_tuple, charset, raw_sse)
    win_fp, win_sz, win_nh, win_g, win_sx0, win_br, win_n, win_adv, win_obs_st, win_rp, win_backend = best_tuple
    n_pix, win_bm = max(1, int(win_obs_st.size)), _bm_for_grid(win_g)
    raw_rmse = math.sqrt(raw_sse / n_pix)
    search = None
    if (model == MODEL_EXACT and spec.kind in ("mean_srgb", "mean_linear") and n_active >= 8
            and 0.0015 < raw_rmse < 0.06):
        # Use the frequency prior during layout fitting. The stronger pair
        # association belongs to the final context pass, after geometry is fixed.
        _, seed_uni, seed_pairs = _cjk_priors(charset, context=False)
        search = _refine_cjk_means(size_winners, origin_runners, win_obs_st, charset, seed_uni, seed_pairs, lm,
                                   lm_weight, raw_sse, pen_n, _bm_for_grid)
    proposal = search.best if search is not None else None
    if proposal is not None:
        win_fp, win_sz, win_nh, win_g, win_sx0, win_br, win_n, win_adv, win_obs_st, win_rp, win_backend = proposal.config["source"]
    elif model == MODEL_EXACT and calibration is None and raw_rmse > 0.008:
        rp_r, bk_r, sx_r, br_r, r_rmse = refine_render_params(win_obs_st, win_g, win_fp, float(win_sz), charset, win_sx0, win_br, no_hint=win_nh, best_rmse=raw_rmse, is_cjk=True, n_chars=win_n, adv_override=win_adv, box_mean=win_bm)
        if r_rmse + 0.001 < raw_rmse:
            win_rp, win_backend, win_sx0, win_br = rp_r, bk_r, sx_r, br_r

    sp_w, adv_w, g2_w, hg_w, wg_w, by_w, xp_w = render_sprite_bank(win_fp, float(win_sz), charset, no_hint=win_nh, backend=win_backend, params=win_rp, box_mean=win_bm, compute_grad2=use_grad2)
    if sparse_point:
        adv_w = np.full_like(adv_w, win_adv)
    else:
        win_adv = float(np.median(adv_w[: min(50, len(adv_w))]))
    eff_lm_w = (float(lm_weight) * 2.0 * (0.005 ** 2)) if (model == MODEL_EXACT and use_box_mean) else (lm_weight if model != MODEL_EXACT else lm_weight * 0.015)
    if sparse_point and model == MODEL_EXACT:
        # Match the final sentence objective. An outsized LM in the first
        # beam can hide all zero-residual continuations of a rare character.
        eff_lm_w = lm_weight * 2.0 * max(0.005, raw_rmse) ** 2 * n_pix / max(1, n_active)
    uni_bias = 0.15 if model != MODEL_EXACT else 0.5
    joint = None
    audit_slots = None
    if win_bm is not None and model != MODEL_GMM_EXACT:
        v_cands, phys_only_text, win_unc, audit_slots = _decode_cjk_box_mean_final(
            win_obs_st, win_g.xs_rel, win_g.ys_rel, sp_w, g2_w, by_w, xp_w, win_adv, win_sx0, win_br,
            win_n, charset, uni, bg_idx, model=model, sigma_obs=sigma_obs, sigma_pos=sigma_pos,
            eff_lm_w=eff_lm_w, uni_bias=uni_bias, box_mean_w=int(win_bm[1]), k_slot=80, top_k=32,
            fit=proposal.fit if proposal is not None else None,
        )
    else:
        def slot_matrix(ids=None):
            _, mat, outside = cjk_slot_batch(
                win_obs_st, win_g.xs_rel, win_g.ys_rel, sp_w if ids is None else sp_w[ids],
                by_w, xp_w, win_adv, np.array([win_sx0], dtype=np.int32), np.array([win_br], dtype=np.int32),
                np.array([win_n], dtype=np.int32), grad2=g2_w, model=model, pert_r=use_pert_r,
                sigma_obs=sigma_obs, sigma_pos=sigma_pos, pen_n=pen_n, return_matrix=True)
            assert mat is not None
            if ids is not None:
                full = np.full((win_n, len(charset)), INF_COST, dtype=np.float32)
                full[:, ids] = mat
                mat = full
            return mat, outside

        slot_mat, win_unc = slot_matrix(origin_ids)
        if (cjk_onnx is not None and onnx_info is not None and not allow_mixed
                and model == MODEL_GMM_EXACT and spec.kind == "stochastic_point" and len(targets) == 1
                and ("logits" in onnx_evidence or onnx_info.get("reason") == "sparse_grid")):
            from unmosaic.cjk_joint import fit_joint
            from unmosaic.cjk_topk import CjkModelError

            # The CNN can nominate glyphs beyond the default frequency head.
            # Reuse one larger, cacheable bank for those lines. Never expand
            # an explicit caller limit or trust arbitrary model metadata as text.
            joint_charset = charset
            model_chars = onnx_evidence.get("charset", "")
            # Equal frequencies can change order across NumPy releases, even
            # at the 3500th entry. Validate against the training pool instead.
            if auto_charset and len(model_chars) == 3500 and set(model_chars) <= set(_load_top_cjk_chars(4000)):
                joint_charset = "".join(dict.fromkeys(charset + model_chars))
            joint_coarse = slot_mat
            if len(joint_charset) > len(charset):
                joint_coarse = np.pad(slot_mat, ((0, 0), (0, len(joint_charset) - len(charset))),
                                      constant_values=INF_COST)
            hints = (win_nh, False) if win_nh and calibration is None else (win_nh,)
            banks = {nh: render_sprite_bank(win_fp, float(win_sz), joint_charset, no_hint=nh,
                                            backend=win_backend, params=win_rp) for nh in hints}
            try:
                joint = fit_joint(cjk_onnx, spec, win_g, banks={nh: bank[0] for nh, bank in banks.items()},
                                  base_y=by_w, x_pad=xp_w,
                                  size=win_sz, advance=win_adv, sx=win_sx0, baseline=win_br,
                                  charset=joint_charset, coarse=joint_coarse, evidence=onnx_evidence)
            except CjkModelError as exc:
                onnx_info["joint"] = dict(status="error", reason=str(exc)[:160])
            if joint is not None:
                onnx_info["joint"] = dict(status="ok", **joint.diagnostics,
                                          coarse_text="".join(charset[i] for i in slot_mat.argmin(axis=1)),
                                          coarse_nll=float(win_unc + slot_mat.min(axis=1).sum(dtype=np.float64)))
                onnx_evidence = joint.evidence
                win_nh, win_sx0, win_br = joint.no_hint, joint.sx, joint.baseline
                if joint_charset != charset:
                    charset = joint_charset
                    _, uni, bg_idx = _cjk_priors(charset)
                sp_w, adv_w, _, hg_w, wg_w, by_w, xp_w = banks[win_nh]
                win_unc = joint.outside
                slot_mat = joint.physical
            else:
                onnx_info.setdefault("joint", dict(status="skipped", reason="unsupported_layout"))
                if origin_ids is not None:
                    slot_mat, win_unc = slot_matrix()
        slot_costs = list(slot_mat)
        if sparse_point and raw_sse < 1e-9:
            # On a lossless point grid, an observed antialiased level can
            # disprove a character even if its neighbors form a common word.
            # Prune only the Viterbi paths. Keep raw costs for confidence.
            decode_costs = [np.where(row <= row.min() + 1e-9, row, INF_COST) for row in slot_costs]
        elif joint is not None:
            decode_costs = list(joint.physical + joint.penalty)
        else:
            decode_costs = slot_costs
        v_cands, phys_only_text = _viterbi_topk_cjk(decode_costs, charset, uni, bg_idx, eff_lm_w=eff_lm_w,
                                                   uni_bias=uni_bias, k_slot=24, top_k=32, histories=8 if sparse_point else 2)

    notes = [
        f"font={win_fp.name}", f"size={win_sz}", f"no_hint={win_nh}", f"sx0={win_sx0}", f"base_rel={win_br}",
        f"grid={win_obs_st.shape[1]}x{win_obs_st.shape[2]}", f"native_grid={win_g.label}",
        f"likelihood_model={'random_block' if joint is not None else _MODEL_NAMES[model]}",
        f"rescorer={use_rescorer.name}", f"native_core={'rust' if native_ok else 'numpy'}", f"backend={win_backend}",
        f"H_block={h_blk:.2f}b", f"obs_bits={obs_bits:.1f}b/{n_active}blk", f"pert_r={use_pert_r}", f"n_chars={win_n}", f"charset={len(charset)}",
    ]
    if joint is not None:
        notes.append("cjk_joint=random_block")
    if win_bm is not None:
        notes.append(f"box_mean={win_bm[1]}x{win_bm[0]}")
    if onnx_info is not None:
        onnx_note = f"cjk_onnx={onnx_info.get('status')} s1={len(s1_chars)}/{len(charset)}"
        if onnx_info.get("reason"):
            onnx_note += f" reason={onnx_info['reason']}"
        notes.append(onnx_note)
    if sparse_point:
        notes.append(f"point_advance={win_adv:g}")
        if layouts:
            notes.append(f"tied_layouts={len(layouts)}")
    if proposal is not None:
        notes.append(f"mean_fit=gain:{proposal.fit.gain:.5f},dx:{proposal.fit.dx:.3f},dy:{proposal.fit.dy:.3f}")
        notes.append(f"mean_search_paths={len(search.seen)}")
    if win_rp != RenderParams():
        notes.append(f"render_params=emb:{win_rp.embolden:.2f},gam:{win_rp.gamma:.2f},dx:{win_rp.subpixel_dx:.2f},dy:{win_rp.subpixel_dy:.2f}")

    if joint is not None:
        in_cands, phys_only_text = joint.candidates(v_cands, charset)
    else:
        in_cands = [{"text": txt, "phys_cost": float(win_unc + ph), **({"alpha_rmse": math.sqrt(max(0.0, float(win_unc + ph)) / n_pix)} if model == MODEL_EXACT else {})} for ph, txt in v_cands]
    if proposal is not None:
        # Verify the fitted spelling independently of top-k truncation and keep
        # all subsequent sentence rescoring inside the full-observation gate.
        limit = search.cutoff - pen_n * max(0, win_n - best_tuple.count)
        in_cands = [c for c in in_cands if c["phys_cost"] < limit and c["text"] != proposal.text]
        in_cands.append(dict(text=proposal.text, phys_cost=proposal.sse, alpha_rmse=math.sqrt(proposal.sse / n_pix)))
        phys_only_text = min(in_cands, key=lambda c: c["phys_cost"])["text"]
    if sparse_point and raw_sse < 1e-9:
        in_cands = [c for c in in_cands if c["phys_cost"] < INF_COST * .5]
    best_exact_rmse = min((float(c["alpha_rmse"]) for c in in_cands), default=0.0) if (model == MODEL_EXACT and in_cands) else 0.0
    eff_zh_pg = phys_gate if phys_gate is not None else (max(0.003, 0.35 * best_exact_rmse) if (model == MODEL_EXACT and use_box_mean and in_cands) else None)
    posterior_sigma = None
    if sparse_point and layouts and raw_sse < 1e-9:
        # Exact 8-bit samples still allow for quantization and slight ink
        # variations. Preserve all genuine ties across compatible layouts.
        posterior_sigma = max(2., spec.noise_std) / 255.
        notes.append(f"posterior_sigma={posterior_sigma:.5f}")
    if model == MODEL_EXACT and use_box_mean and n_active >= max(8, 4 * win_n):
        declared = (spec.noise_std + 0.6 * spec.dither_bound) / 255.0
        posterior_sigma = max(0.020, 2.5 * best_exact_rmse * math.sqrt(win_obs_st[0].size / n_active), declared)
        notes.append(f"posterior_sigma={posterior_sigma:.5f}")
    ranked, honest_text, _ = rescore_with_physical_gate(
        in_cands, model=model, n_active_blocks=max(1, n_active), lm_weight=lm_weight,
        rescorer=use_rescorer, lang="zh", phys_gate=eff_zh_pg, notes=notes, posterior_sigma=posterior_sigma,
    )
    best_text = ranked[0]["text"] if ranked else phys_only_text
    best_phys_total = float(ranked[0]["phys_cost"]) if ranked else float(win_unc)
    best_total_cost = float(ranked[0]["total_cost"]) if ranked else best_phys_total
    psf_floor = _excess_psf_floor(win_obs_st, sigma_obs) if model == MODEL_CONTINUOUS_PSF else 0.0
    cjk_ex_nll = (best_phys_total - psf_floor) / max(1, n_active * win_obs_st.shape[0]) if model == MODEL_CONTINUOUS_PSF else None
    if audit_slots is not None:
        slot_costs = audit_slots(best_text)
    positions, honest_text = _merge_cjk_slot_and_seq_positions(best_text, phys_only_text, ranked, slot_costs, charset, model, sigma_obs, fit_alpha_rmse=math.sqrt(max(0.0, best_phys_total) / n_pix) if model == MODEL_EXACT else 0.0, excess_nll=cjk_ex_nll, posterior_sigma=posterior_sigma)
    if sparse_point and (len(layouts) > 1 or raw_rmse > 1. / 255):
        # Do not splice characters from incompatible alignments. Union
        # their exact ties for uncertainty only, never for the path score.
        ambiguous = len(layouts) > 64 or raw_rmse > 1. / 255
        for _, _, layout in layouts[1:64] if not ambiguous else ():
            _, alt, _ = _point_matrix(layout, sp_w, by_w, xp_w)
            for pos, costs in zip(positions, alt):
                tied_chars = [charset[i] for i in np.flatnonzero(costs <= costs.min() + 1e-8)]
                pos.credible_set_95 = list(dict.fromkeys(pos.credible_set_95 + tied_chars))
                pos.tied_best = max(pos.tied_best, len(pos.credible_set_95))
        for pos in positions:
            if ambiguous or len(pos.credible_set_95) > 1:
                pos.is_uncertain, pos.display_char = True, "□"
        honest_text = "".join(p.display_char for p in positions)
    used_mixed = False
    if allow_mixed:
        m_res = _decode_mixed_candidate(win_obs_st, win_g, win_fp, win_sz, win_nh, win_rp, win_backend, win_sx0, win_br, model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, lm_weight=lm_weight, rescorer=use_rescorer, phys_gate=phys_gate, n_active=n_active, box_mean=win_bm)
        if m_res is not None:
            m_ranked, _, m_phys, sp_m, adv_m, hg_m, wg_m, by_m, xp_m, mixed_cs = m_res
            m_best, m_tot = str(m_ranked[0]["text"]), float(m_ranked[0]["total_cost"])
            phys_ok = (math.sqrt(max(0.0, m_phys) / n_pix) <= math.sqrt(max(0.0, best_phys_total) / n_pix) + 0.005) if model == MODEL_EXACT else (m_phys <= best_phys_total + 1.0)
            if _has_mixed_scripts(m_best) and phys_ok and m_tot < best_total_cost:
                ranked, best_text, best_phys_total = m_ranked, m_best, m_phys
                m_ex_nll = (m_phys - psf_floor) / max(1, n_active * win_obs_st.shape[0]) if model == MODEL_CONTINUOUS_PSF else None
                positions, honest_text = _audit_variable_width_positions(best_text, _positions_from_ranked(ranked, best_text, m_best), win_obs_st, win_g.xs_rel, win_g.ys_rel, sp_m, adv_m, None, by_m, xp_m, mixed_cs, int(win_sx0), int(win_br), model=model, pert_r=use_pert_r, sigma_obs=sigma_obs, sigma_pos=sigma_pos, fit_alpha_rmse=math.sqrt(max(0.0, m_phys) / n_pix) if model == MODEL_EXACT else 0.0, excess_nll=m_ex_nll, additive=use_box_mean)
                sp_w, adv_w, hg_w, wg_w, by_w, xp_w, charset, used_mixed = sp_m, adv_m, hg_m, wg_m, by_m, xp_m, mixed_cs, True

    det_rmse, prediction = _render_full_line_alpha(
        best_text, win_obs_st[0], sp_w, adv_w, hg_w, wg_w, by_w, xp_w, charset, float(win_sx0), float(win_br),
        win_g.xs_rel, win_g.ys_rel, additive=use_box_mean, fit=proposal.fit if proposal and not used_mixed else None,
    )
    if model == MODEL_EXACT:
        det_rmse = math.sqrt(float(np.mean((win_obs_st - prediction) ** 2)))
    if sparse_point and not used_mixed and det_rmse > 1. / 255:
        # A glyph can extend beyond its nominal cell. A slotwise match
        # is insufficient when the complete rendered line disagrees.
        for pos in positions:
            pos.is_uncertain, pos.display_char = True, "□"
        honest_text = "□" * len(positions)
    engine = (("unmosaic.mixed_point" if model == MODEL_EXACT else "unmosaic.mixed_perturbed") if used_mixed else ("unmosaic.cjk_point" if model == MODEL_EXACT else "unmosaic.cjk_perturbed"))
    is_ll = model != MODEL_EXACT
    cands = [CandidateResult(text=str(c["text"]), score=round(-float(c["phys_cost"]) if is_ll else 255.0 * math.sqrt(max(0.0, c["phys_cost"]) / n_pix), 4), engine=engine, is_log_lik=is_ll) for c in ranked[:8]]
    metrics = ResidualMetrics(rmse=round(det_rmse * 255.0, 4), mae=round(det_rmse * 178.5, 4), max_err=round(det_rmse * 255.0, 4), log_likelihood=round(-best_phys_total, 4) if is_ll else None)
    notes.append(f"alpha_rmse={det_rmse:.4f}")
    excess_nll_per_active = ((best_phys_total - _excess_psf_floor(win_obs_st, sigma_obs)) / max(1, n_active * win_obs_st.shape[0])) if model == MODEL_CONTINUOUS_PSF else None
    if excess_nll_per_active is not None:
        notes.append(f"excess_nll={excess_nll_per_active:.3f}/blk")
    elif is_ll:
        notes.append(f"nll={best_phys_total:.2f}")
    meta = {
        "font_path": str(win_fp), "size": win_sz, "no_hint": win_nh, "sx0": float(win_sx0), "base_rel": float(win_br),
        "n_chars": win_n, "pert_r": use_pert_r, "nll": float(best_phys_total) if is_ll else None,
        "excess_nll_per_active": excess_nll_per_active, "alpha_rmse": float(det_rmse), "n_active": int(n_active),
        "native_grid": win_g, "render_params": win_rp, "backend": win_backend, "model": model,
    }
    if sparse_point and not used_mixed:
        meta["advance"] = win_adv
    if proposal is not None and not used_mixed:
        meta.update(mean_fit=proposal.fit, font_candidates=search.alternatives())
    if (onnx_info is not None and (onnx_info.get("status") == "ok" or joint is not None) and not used_mixed
            and len(targets) == 1 and spec.kind == "stochastic_point"):
        conflicts = _cjk_onnx_conflicts(best_text, positions, onnx_evidence)
        if conflicts is None:
            onnx_info["conflict_calibration"] = "skipped:evidence_shape"
        else:
            onnx_info["conflicts"] = conflicts
            if conflicts:
                honest_text = "".join(pos.display_char for pos in positions)
                notes.append(f"cjk_onnx_conflicts={len(conflicts)}")
    raw_meta: dict[str, Any] = {}
    if "font_candidates" in meta:
        raw_meta["font_candidates"] = meta["font_candidates"]
    if onnx_info is not None:
        raw_meta["cjk_onnx"] = onnx_info
    return (
        RegionResult(region_id=1, box=RegionBox(x=0, y=0, w=w, h=h), spec=spec, engine=engine,
                     best_text=best_text, phys_only_text=phys_only_text, honest_text=honest_text,
                     metrics=metrics, positions=positions, candidates=cands, variants=get_variants(best_text), notes=notes,
                     raw_engine_meta=raw_meta),
        meta,
    )


def _cjk_onnx_conflicts(best_text: str, positions: list[Any], evidence: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Mark slots whose decided glyph is absent from the coarse model's Top-K.

    Only used for single-frame stochastic point lines. A position already
    flagged uncertain, a blank model slot, or a glyph outside the model
    alphabet carries no evidence, so those are left untouched. ``best_text``,
    physical costs, credible sets and ordering are never modified here.
    """
    slots = evidence.get("slots")
    model_cs = evidence.get("charset")
    if not isinstance(slots, list) or not isinstance(model_cs, str) or not model_cs:
        return None
    if len(slots) != len(positions) or len(best_text) != len(positions):
        return None
    alphabet = set(model_cs)
    conflicts: list[dict[str, Any]] = []
    for index, pos in enumerate(positions):
        if pos.is_uncertain:
            continue
        top, char = slots[index], best_text[index]
        if not isinstance(top, str) or not top or char not in alphabet or char in top:
            continue
        pos.is_uncertain, pos.display_char = True, "□"
        conflicts.append({"index": index, "top5": top[:5]})
    return conflicts


def rerank_and_join_lines(
    prepared: list[tuple[int, RegionBox, DegradationSpec, dict[str, Any]]], i1: int, i2: int, all_rgb: list[np.ndarray],
    results_by_orig: dict[int, RegionResult], prop_cals: dict[int, dict[str, Any]],
    prop_meta: dict[int, tuple[str, list[Path] | None, str]], *, subseq: str = "", not_substr: str = "",
    lm_weight: float = 0.0, margin: float = 0.0, min_gap: float = 0.5, font_locked: bool = False,
    rescorer: SentenceRescorer | None = None, phys_gate: float | None = None, allow_rerank: bool = True,
    specs_override: dict[int, DegradationSpec] | None = None, notes_out: list[str] | None = None,
) -> float | None:
    """Jointly re-rank top-4 fonts on (long, short) lines and enforce cross-line DFA constraints."""
    o1, b1, s1_0, _ = prepared[i1]
    o2, b2, s2_0, _ = prepared[i2]
    s1 = specs_override[o1] if (specs_override and o1 in specs_override) else s1_0
    s2 = specs_override[o2] if (specs_override and o2 in specs_override) else s2_0
    if o1 not in prop_cals or o2 not in prop_cals or int(prop_cals[o1].get("model", MODEL_EXACT)) != int(prop_cals[o2].get("model", MODEL_EXACT)):
        return None
    model = int(prop_cals[o1].get("model", MODEL_EXACT))
    is_nll = model != MODEL_EXACT
    (long_o, long_b, long_s), (short_o, short_b, short_s) = ((o1, b1, s1), (o2, b2, s2)) if b1.w >= b2.w else ((o2, b2, s2), (o1, b1, s1))
    lc, sc = prop_cals[long_o], prop_cals[short_o]

    def _lock_cal(c_ref: dict[str, Any], s_ref: DegradationSpec, sx_shift: int = 0) -> dict[str, Any]:
        return {"font_path": c_ref["font_path"], "size": c_ref["size"], "b_orig": c_ref.get("b_orig", s_ref.block_x), "no_hint": c_ref.get("no_hint", False), "sx0": c_ref["sx0"], "free_baseline": True, "sx_shift": sx_shift, "render_params": c_ref.get("render_params"), "backend": c_ref.get("backend", "freetype")}

    def _eval_short(c_ref: dict[str, Any]) -> tuple[RegionResult, dict[str, Any]]:
        s_frames = [rgb[short_b.y : short_b.y + short_b.h, short_b.x : short_b.x + short_b.w] for rgb in all_rgb]
        s_cs, s_fonts, s_lang = prop_meta[short_o]
        s_bx_ref = 4.0 if long_s.kind == "pixel_scatter" else float(long_s.block_x)
        s_shift = int(round((short_b.x - long_b.x) / max(1.0, s_bx_ref))) * int(round(float(c_ref.get("b_orig", s_bx_ref))))
        return solve_proportional_lattice(s_frames, short_s, charset=s_cs, font_paths=s_fonts, size=c_ref["size"], calibration=_lock_cal(c_ref, short_s, sx_shift=s_shift), lang=s_lang, lm_weight=lm_weight, margin=margin, min_gap=min_gap, subseq=subseq if (subseq or not_substr) else "", not_substr=not_substr, accept_partial_subseq=bool(subseq or not_substr), rescorer=rescorer, phys_gate=phys_gate, likelihood_model=model)

    def _same_cfg(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
        return Path(ca["font_path"]).resolve() == Path(cb["font_path"]).resolve() and float(ca["size"]) == float(cb["size"]) and float(ca.get("b_orig", long_s.block_x)) == float(cb.get("b_orig", short_s.block_x)) and bool(ca.get("no_hint", False)) == bool(cb.get("no_hint", False))

    if not _same_cfg(lc, sc):
        was_esc = results_by_orig[short_o].escalated_to_stochastic
        res_s, cal_s = _eval_short(lc)
        res_s.region_id, res_s.box, res_s.escalated_to_stochastic = short_o + 1, short_b, was_esc
        results_by_orig[short_o], prop_cals[short_o], sc = res_s, cal_s, cal_s

    if allow_rerank and not font_locked and len(lc.get("top_cals") or []) > 1:
        def _lscore(c_d: dict[str, Any], reg_d: RegionResult) -> float:
            return float(c_d.get("nll", -(reg_d.metrics.log_likelihood or -9999.0))) if is_nll else (float(reg_d.metrics.rmse) / 255.0)
        n_l, n_s = max(1.0, float(lc.get("n_cols", 1) * 4)), max(1.0, float(sc.get("n_cols", 1) * 5))
        cur_ls, cur_ss = _lscore(lc, results_by_orig[long_o]), _lscore(sc, results_by_orig[short_o])
        best_j = (cur_ls + cur_ss) if is_nll else math.sqrt((cur_ls ** 2 * n_l + cur_ss ** 2 * n_s) / (n_l + n_s))
        best_tc = best_tc_s = None
        if is_nll or best_j >= 0.008:
            for tc in (lc.get("top_cals") or [])[:4]:
                if _same_cfg(tc, lc) or "score" not in tc:
                    continue
                res_t, cal_t = _eval_short(tc)
                tc_ls, tc_ss = float(tc["score"]), _lscore(cal_t, res_t)
                jv = (tc_ls + tc_ss) if is_nll else math.sqrt((tc_ls ** 2 * n_l + tc_ss ** 2 * n_s) / (n_l + n_s))
                if jv + (0.5 if is_nll else 0.0005) < best_j:
                    best_j, best_tc, best_tc_s = jv, tc, (res_t, cal_t)
        if best_tc is not None and best_tc_s is not None:
            l_frames = [rgb[long_b.y : long_b.y + long_b.h, long_b.x : long_b.x + long_b.w] for rgb in all_rgb]
            l_cs, l_fonts, l_lang = prop_meta[long_o]
            res_l, cal_l = solve_proportional_lattice(l_frames, long_s, charset=l_cs, font_paths=l_fonts, size=best_tc["size"], calibration=_lock_cal(best_tc, long_s), lang=l_lang, lm_weight=lm_weight, margin=margin, min_gap=min_gap, subseq=subseq if (subseq or not_substr) else "", not_substr=not_substr, accept_partial_subseq=bool(subseq or not_substr), rescorer=rescorer, phys_gate=phys_gate, likelihood_model=model)
            for reg_o, b_ref, res_n, cal_n in ((long_o, long_b, res_l, cal_l), (short_o, short_b, best_tc_s[0], best_tc_s[1])):
                res_n.region_id, res_n.box, res_n.escalated_to_stochastic = reg_o + 1, b_ref, results_by_orig[reg_o].escalated_to_stochastic
                results_by_orig[reg_o], prop_cals[reg_o] = res_n, cal_n

    best_fit_alpha = (
        math.sqrt(((float(results_by_orig[o1].metrics.rmse) / 255.0) ** 2 * max(1.0, float(prop_cals[o1].get("n_cols", 1) * 4)) + (float(results_by_orig[o2].metrics.rmse) / 255.0) ** 2 * max(1.0, float(prop_cals[o2].get("n_cols", 1) * 5))) / (max(1.0, float(prop_cals[o1].get("n_cols", 1) * 4)) + max(1.0, float(prop_cals[o2].get("n_cols", 1) * 5))))
        if not is_nll else None
    )
    if not (subseq or not_substr):
        return best_fit_alpha

    c1, c2 = prop_cals[o1], prop_cals[o2]
    l1_cs, l2_cs = prop_meta[o1][0], prop_meta[o2][0]
    g1, g2_grid = c1["native_grid"], c2["native_grid"]
    if not g1.obs_alphas:
        oa1_l, xr1, yr1, _, _ = extract_active_alpha_grids([rgb[b1.y : b1.y + b1.h, b1.x : b1.x + b1.w] for rgb in all_rgb], s1)
        g1 = _make_uniform_grid(oa1_l, float(s1.block_x), float(s1.block_y), xr1, yr1, float(c1.get("b_orig", s1.block_x)))
    if not g2_grid.obs_alphas:
        oa2_l, xr2, yr2, _, _ = extract_active_alpha_grids([rgb[b2.y : b2.y + b2.h, b2.x : b2.x + b2.w] for rgb in all_rgb], s2)
        g2_grid = _make_uniform_grid(oa2_l, float(s2.block_x), float(s2.block_y), xr2, yr2, float(c2.get("b_orig", s2.block_x)))
    oa1_st, oa2_st = np.stack(g1.obs_alphas, axis=0).astype(np.float32), np.stack(g2_grid.obs_alphas, axis=0).astype(np.float32)
    n1, n2 = float(oa1_st[0].size), float(oa2_st[0].size)
    is_mean1, is_mean2 = bool(c1.get("is_mean", False)), bool(c2.get("is_mean", False))
    bm1 = (max(1, int(round(float(c1.get("b_orig", s1.block_x))))),) * 2 if is_mean1 else None
    bm2 = (max(1, int(round(float(c2.get("b_orig", s2.block_x))))),) * 2 if is_mean2 else None
    use_g2 = model == MODEL_CONTINUOUS_PSF
    sp1, adv1, gr1, _, _, by1, xp1 = render_sprite_bank(Path(c1["font_path"]), float(c1["size"]), l1_cs, no_hint=bool(c1.get("no_hint", False)), backend=str(c1.get("backend", "freetype")), params=c1.get("render_params") or RenderParams(), box_mean=bm1, compute_grad2=use_g2)
    sp2, adv2, gr2, _, _, by2, xp2 = render_sprite_bank(Path(c2["font_path"]), float(c2["size"]), l2_cs, no_hint=bool(c2.get("no_hint", False)), backend=str(c2.get("backend", "freetype")), params=c2.get("render_params") or RenderParams(), box_mean=bm2, compute_grad2=use_g2)
    cmap1, cmap2 = {ch: i for i, ch in enumerate(l1_cs)}, {ch: i for i, ch in enumerate(l2_cs)}
    kmp1, kmp2 = (_kmp_table_np(not_substr, l1_cs) if not_substr else None), (_kmp_table_np(not_substr, l2_cs) if not_substr else None)
    pr1, pr2, sa1, sa2, sp_p1, sp_p2 = int(c1.get("pert_r", 0)), int(c2.get("pert_r", 0)), float(c1.get("sigma_alpha", 0.04)), float(c2.get("sigma_alpha", 0.04)), float(c1.get("sigma_pos", 0.0)), float(c2.get("sigma_pos", 0.0))
    bm_w1, bm_w2 = (int(bm1[1]) if bm1 is not None else 0), (int(bm2[1]) if bm2 is not None else 0)
    pools1 = c1.get("state_pools") or {}
    if not pools1:
        sub1 = [cmap1[ch] for ch in subseq if ch in cmap1] if subseq else []
        pools1 = {}
        for _, ph, ids, ss in dp_variable_width(oa1_st, g1.xs_rel, g1.ys_rel, sp1, adv1, by1, xp1, int(round(c1["sx0"])), int(round(c1["base_rel"])), grad2=gr1, model=model, pert_r=pr1, sigma_obs=sa1, sigma_pos=sp_p1, q=2 if bm_w1 > 0 else 4, k_keep=4, subseq_ids=sub1, kmp_table=kmp1, accept_any_subseq=True, box_mean_w=bm_w1, beam_k=24, top_k=32, max_len=max(16, int(oa1_st.shape[2]) * 2)):
            pools1.setdefault(ss, []).append((_metric_from_cost(ph, model, int(n1)), "".join(l1_cs[i] for i in ids)))

    pairs: list[tuple[float, float, float, str, str]] = []
    for ss, items1 in pools1.items():
        if not items1:
            continue
        rem_ids = [cmap2[ch] for ch in (subseq[ss:] if ss <= len(subseq) else "") if ch in cmap2] if subseq else []
        pool2 = [(_metric_from_cost(ph, model, int(n2)), "".join(l2_cs[i] for i in ids)) for _, ph, ids, _ in dp_variable_width(oa2_st, g2_grid.xs_rel, g2_grid.ys_rel, sp2, adv2, by2, xp2, int(round(c2["sx0"])), int(round(c2["base_rel"])), grad2=gr2, model=model, pert_r=pr2, sigma_obs=sa2, sigma_pos=sp_p2, q=2 if bm_w2 > 0 else 4, k_keep=4, subseq_ids=rem_ids, kmp_table=kmp2, accept_any_subseq=False, box_mean_w=bm_w2, beam_k=24, top_k=16, max_len=max(16, int(oa2_st.shape[2]) * 2))]
        for v1, t1 in items1[:16]:
            for v2, t2 in pool2[:16]:
                joined = t1 + t2
                if (not subseq or _is_subseq(subseq, joined)) and (not not_substr or not_substr not in joined):
                    pairs.append(((v1 + v2) if is_nll else math.sqrt((v1 * v1 * n1 + v2 * v2 * n2) / max(1.0, n1 + n2)), v1, v2, t1, t2))

    if not pairs:
        if notes_out is not None:
            notes_out.append("joined_constraint=unsatisfied")
        return best_fit_alpha
    pairs.sort(key=lambda t: t[0])
    best_j, bv1, bv2, bt1, bt2 = pairs[0]
    if is_nll:
        nlls_arr = np.array([p[0] for p in pairs[:32]], dtype=np.float64)
        probs, _, k_cred = _probs_and_cred(nlls_arr, 1.0)
        cred_pairs, gap_j = pairs[: min(k_cred, len(nlls_arr))], float(nlls_arr[1] - nlls_arr[0]) if len(nlls_arr) > 1 else 10.0
    else:
        best_fit_alpha, probs = best_j, None
        cred_pairs, gap_j = [p for p in pairs if p[0] <= best_j + max(float(margin), 0.05 * best_j, 0.02)], 1.0
    for reg_o, b_txt, b_v, p_idx in ((o1, bt1, bv1, 3), (o2, bt2, bv2, 4)):
        reg = results_by_orig[reg_o]
        reg.best_text = reg.phys_only_text = b_txt
        pos_l = []
        for ci, ch in enumerate(b_txt):
            alts = list(dict.fromkeys(p[p_idx][ci] for p in cred_pairs if ci < len(p[p_idx])))
            is_u = (len(alts) > 1) or (is_nll and float(sum(probs[k] for k in range(len(probs)) if ci < len(pairs[k][p_idx]) and pairs[k][p_idx][ci] == ch)) < 0.80)
            pos_l.append(PositionInfo(index=ci, best_char=ch, phys_char=ch, display_char="□" if is_u else ch, tied_best=max(1, len(alts)), local_gap=round(gap_j if is_nll else (0.0 if is_u else 1.0), 4), is_uncertain=is_u, credible_set_95=alts))
        j_oa, j_g, (j_sp, j_adv, j_gr, j_by, j_xp, j_cs), j_c, (j_pr, j_sa, j_sp_p), (j_pre, j_suf) = (
            (oa1_st, g1, (sp1, adv1, gr1, by1, xp1, l1_cs), c1, (pr1, sa1, sp_p1), ("", bt2)) if p_idx == 3 else (oa2_st, g2_grid, (sp2, adv2, gr2, by2, xp2, l2_cs), c2, (pr2, sa2, sp_p2), (bt1, ""))
        )
        reg.positions, reg.honest_text = _audit_variable_width_positions(
            b_txt, pos_l, j_oa, j_g.xs_rel, j_g.ys_rel, j_sp, j_adv, j_gr, j_by, j_xp, j_cs, int(round(j_c["sx0"])), int(round(j_c["base_rel"])),
            model=model, pert_r=j_pr if is_nll else 0, sigma_obs=j_sa if is_nll else 0.04, sigma_pos=j_sp_p if is_nll else 0.0,
            subseq=subseq, not_substr=not_substr, full_prefix=j_pre, full_suffix=j_suf,
            fit_alpha_rmse=0.0 if is_nll else b_v, excess_nll=j_c.get("excess_nll_per_active") if is_nll else None, additive=is_mean1 if p_idx == 3 else is_mean2,
        )
        uniq = list(dict.fromkeys(p[p_idx] for p in pairs))[:8]
        if is_nll:
            reg.metrics.log_likelihood = round(-float(b_v), 4)
            reg.candidates = [CandidateResult(text=t, score=round(-b_v, 4), engine=reg.engine, is_log_lik=True) for t in uniq]
            reg.notes.append(f"joined_nll={best_j:.2f}")
        else:
            reg.metrics = ResidualMetrics(rmse=round(b_v * 255.0, 4), mae=round(b_v * 178.5, 4), max_err=round(b_v * 255.0, 4))
            reg.candidates = [CandidateResult(text=t, score=round(b_v * 255.0, 4), engine=reg.engine) for t in uniq]
            if not any(n.startswith("alpha_rmse=") for n in reg.notes):
                reg.notes.append(f"alpha_rmse={b_v:.4f}")
            reg.notes.append(f"joined_rmse={best_j:.4f}")
    if notes_out is not None:
        notes_out.append(f"joined_constraint=ok ({'cred_pairs' if is_nll else 'tied_pairs'}={len(cred_pairs)})")
    return best_fit_alpha
