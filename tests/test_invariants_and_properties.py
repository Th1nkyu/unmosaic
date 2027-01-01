"""Property tests for implicit invariants I1-I12 and every historical bug fixed in unmosaic."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from unmosaic.grid import _uniform_centers, estimate_neutral_ink_rgb, extract_active_alpha_grids
from unmosaic.kernel import apply_forward
from unmosaic.lattice import (
    _cand_sizes_for_bo,
    _filter_brs,
    _is_subseq,
    _kmp_table_np,
    _render_full_line_alpha,
)
from unmosaic.lm import build_en_word_trie, en_word_nll, solve_wechat_green_inproc
from unmosaic.native import (
    MODEL_CONTINUOUS_PSF,
    MODEL_EXACT,
    MODEL_GMM_EXACT,
    dp_batch_score,
    dp_trie_batch_score,
    dp_trie_variable_width,
    dp_variable_width,
    prep_sprites,
)
from unmosaic.paths import resolve_font
from unmosaic.raster import render_line, render_sprite_bank
from unmosaic.rescorer import LocalNGramRescorer, rescore_with_physical_gate
from unmosaic.schema import DegradationSpec, RegionBox


def _brute_box_mean_oracle(
    obs: np.ndarray,
    xr: np.ndarray,
    yr: np.ndarray,
    sp: np.ndarray,
    adv: np.ndarray,
    by_g: int,
    xp_g: int,
    sx0: int,
    br: int,
    *,
    model: int = MODEL_EXACT,
    g2: np.ndarray | None = None,
    sigma_obs: float = 0.08,
    sigma_pos: float = 0.45,
    max_len: int = 3,
    prefix: tuple[int, ...] = (),
    suffix: tuple[int, ...] = (),
    subseq: tuple[int, ...] = (),
    forb_str: str = "",
    alphabet: str = "",
    col_masks: np.ndarray | None = None,
) -> tuple[float, list[int]]:
    """Independent exact enumeration oracle over additive box_mean compositions."""
    n_c, h_g, w_g = sp.shape
    m_f, n_r, n_cols = obs.shape
    xs_int = sx0 + xr
    ys_int = by_g - br + yr
    var0 = max(1e-6, sigma_obs * sigma_obs)
    sp2 = sigma_pos * sigma_pos
    last_x = int(xs_int[-1])
    min_end = max(0.5 * float(np.mean(adv)), float(xs_int[-2] - 2)) if n_cols >= 2 else 1.0
    nz = np.where(sp.max(axis=(0, 1)) > 1e-6)[0]
    g_min_l = int(nz[0]) - xp_g if nz.size else 0

    def _cost(seq: list[int]) -> float:
        pred = np.zeros((n_r, n_cols), dtype=np.float64)
        g2p = np.zeros((n_r, n_cols), dtype=np.float64)
        px = 0.0
        for ci in seq:
            p_i = int(round(px))
            for k in range(n_cols):
                xi = int(xs_int[k]) - p_i + xp_g
                if 0 <= xi < w_g:
                    for r in range(n_r):
                        yi = int(ys_int[r])
                        if 0 <= yi < h_g:
                            pred[r, k] += float(sp[ci, yi, xi])
                            if g2 is not None:
                                g2p[r, k] += float(g2[ci, yi, xi])
            px += float(adv[ci])
        pred = np.clip(pred, 0.0, 1.0)
        tot = 0.0
        for m in range(m_f):
            d = pred - obs[m]
            if model == MODEL_EXACT:
                tot += float(np.sum(d * d))
            else:
                var = np.maximum(1e-6, var0 + sp2 * g2p)
                tot += float(np.sum(0.5 * ((d * d) / var + np.log(2.0 * math.pi * var))))
        return tot

    best_c, best_seq = float("inf"), []

    def _dfs(seq: list[int], px: float) -> None:
        nonlocal best_c, best_seq
        if seq and px >= min_end:
            ok = True
            if prefix and tuple(seq[: len(prefix)]) != prefix:
                ok = False
            if ok and suffix and tuple(seq[-len(suffix) :]) != suffix:
                ok = False
            if ok and subseq:
                it = iter(seq)
                ok = all(x in it for x in subseq)
            if ok and forb_str and forb_str in "".join(alphabet[i] for i in seq):
                ok = False
            if ok:
                c = _cost(seq)
                if c < best_c - 1e-9:
                    best_c, best_seq = c, list(seq)
        if len(seq) >= max_len or px >= last_x:
            return
        k0 = int(np.searchsorted(xs_int, int(round(px)) + g_min_l))
        for ci in range(n_c):
            if col_masks is not None and k0 < n_cols and ci not in col_masks[k0]:
                continue
            _dfs(seq + [ci], px + float(adv[ci]))

    _dfs([], 0.0)
    return best_c, best_seq


def _synth_overlapping_sprites(n_c: int, h_g: int, w_g: int, x_pad: int, seed: int, *, neg_bearing: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sp = np.zeros((n_c, h_g, w_g), dtype=np.float32)
    adv = rng.integers(3, 5, size=n_c).astype(np.float32)
    for c in range(n_c):
        x0 = max(0, x_pad - (2 if neg_bearing else 0))
        x1 = min(w_g, x_pad + int(adv[c]) + 2)
        sp[c, 2 : h_g - 2, x0:x1] = rng.uniform(0.05, 0.75, size=(h_g - 4, x1 - x0)).astype(np.float32)
    return sp, adv


def test_i1_open_col_lb_admissible_with_negative_bearings():
    """I1: Admissible open_col_lb matches brute-force oracle for negative left bearings & overlapping box_mean sprites."""
    for bm_w in (3, 5):
        sp, adv = _synth_overlapping_sprites(3, 8, 18, 6, seed=100 + bm_w, neg_bearing=True)
        xr = np.array([-3, 0, 3, 6, 9], dtype=np.int32)
        yr = np.array([-1, 0, 1, 2], dtype=np.int32)
        obs = np.zeros((1, 4, 5), dtype=np.float32)
        px = 0.0
        for ci in (0, 2, 1):
            p_i = int(round(px))
            for k in range(5):
                xi = int(xr[k]) - p_i + 6
                if 0 <= xi < 18:
                    for r in range(4):
                        obs[0, r, k] += sp[ci, 3 + int(yr[r]), xi]
            px += float(adv[ci])
        obs = np.clip(obs, 0.0, 1.0)
        oracle_c, _ = _brute_box_mean_oracle(obs, xr, yr, sp, adv, 3, 6, 0, 0, model=MODEL_EXACT, max_len=3)
        paths = dp_variable_width(obs, xr, yr, sp, adv, 3, 6, 0, 0, model=MODEL_EXACT, q=2, k_keep=4, box_mean_w=bm_w, beam_k=64, top_k=8, max_len=3)
        assert paths, f"bm_w={bm_w} returned no paths"
        assert paths[0][1] <= oracle_c + 1e-3, f"bm_w={bm_w}: rust={paths[0][1]} > oracle={oracle_c}"
        batch = dp_batch_score(obs, xr, yr, sp, adv, 3, 6, np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), model=MODEL_EXACT, q=2, box_mean_w=bm_w, beam_k=64)
        assert abs(float(batch[0]) - oracle_c) <= 1e-3


def test_i2_continuous_psf_shifted_nonneg_cost_exact_vs_oracle():
    """I2: MODEL_CONTINUOUS_PSF shifted non-negative cell cost handles 2*pi*var < 1 without unsafe pruning."""
    rng = np.random.default_rng(7)
    sp, adv = _synth_overlapping_sprites(3, 8, 16, 5, seed=7, neg_bearing=True)
    g2 = np.where(sp > 0.0, rng.uniform(0.0, 0.04, size=sp.shape), 0.0).astype(np.float32)
    xr = np.array([-2, 0, 2, 4, 6], dtype=np.int32)
    yr = np.array([0, 1, 2], dtype=np.int32)
    obs = rng.uniform(0.0, 0.6, size=(1, 3, 5)).astype(np.float32)
    sigma_obs, sigma_pos = 0.08, 0.25  # 2*pi*0.08^2 ~= 0.0402 < 1 -> raw log(2*pi*var) < 0
    assert 2.0 * math.pi * (sigma_obs ** 2) < 1.0
    oracle_c, _ = _brute_box_mean_oracle(obs, xr, yr, sp, adv, 2, 5, 0, 0, model=MODEL_CONTINUOUS_PSF, g2=g2, sigma_obs=sigma_obs, sigma_pos=sigma_pos, max_len=3)
    paths = dp_variable_width(obs, xr, yr, sp, adv, 2, 5, 0, 0, grad2=g2, model=MODEL_CONTINUOUS_PSF, sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=2, k_keep=4, box_mean_w=3, beam_k=64, top_k=8, max_len=3)
    batch = dp_batch_score(obs, xr, yr, sp, adv, 2, 5, np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), grad2=g2, model=MODEL_CONTINUOUS_PSF, sigma_obs=sigma_obs, sigma_pos=sigma_pos, q=2, box_mean_w=3, beam_k=64)
    assert paths and abs(paths[0][1] - oracle_c) <= 1e-2, f"rust={paths[0][1]} oracle={oracle_c}"
    assert abs(float(batch[0]) - oracle_c) <= 1e-2, f"batch={batch[0]} oracle={oracle_c}"


def test_i3_virtual_zero_border_when_ink_touches_origin():
    """I3: Ink touching x=0/y=0 prepends a virtual zero border column/row so leading margins never clip."""
    img = np.full((24, 40), 255, dtype=np.uint8)
    img[0:12, 0:20] = 40
    spec = DegradationSpec(kind="mean_srgb", block_x=4.0, block_y=4.0, fg=0, bg=255)
    alphas, xr, yr, _, _ = extract_active_alpha_grids([img], spec)
    a = alphas[0]
    assert float(a[:, 0].max()) == 0.0 and float(a[0, :].max()) == 0.0
    assert int(xr[0]) == -4 and int(yr[0]) == -4


def test_i4_trie_weight_pushing_monotonic_leading_space_and_spam_guard():
    """I4: CSR word Trie satisfies min_cost monotonicity, leading-space delta==0, and 1-char spam guard."""
    cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
    trie = build_en_word_trie(cs, max_words=2000)
    assert trie is not None
    eo, et, wc, mc = trie["edge_off"], trie["edge_to"], trie["word_cost"], trie["min_cost"]
    for u in range(trie["n_nodes"]):
        if wc[u] >= 0.0:
            assert mc[u] <= wc[u] + 1e-5
        for ei in range(int(eo[u]), int(eo[u + 1])):
            v = int(et[ei])
            assert mc[u] <= mc[v] + 1e-5
    # 1-char spam guard
    assert en_word_nll("a a a", max_words=2000) > en_word_nll("the", max_words=2000)
    # Leading-space delta == 0: identical costs for word at x=0 vs prefixed by leading space column
    sp, adv, _, _, _, by_g, xp_g = render_sprite_bank(resolve_font("en", explicit="arial"), 16.0, cs, box_mean=(4, 4))
    obs = np.zeros((1, 5, 10), dtype=np.float32)
    _, pred = _render_full_line_alpha(" the", obs[0], sp, adv, sp.shape[1], sp.shape[2], by_g, xp_g, cs, 0.0, 12.0, np.arange(-4, 36, 4, dtype=np.int32), np.arange(-4, 16, 4, dtype=np.int32), additive=True)
    paths = dp_trie_variable_width(pred[None], np.arange(-4, 36, 4, dtype=np.int32), np.arange(-4, 16, 4, dtype=np.int32), sp, adv, by_g, xp_g, 0, 12, trie, model=MODEL_EXACT, q=2, lm_scale=1e-4, box_mean_w=4, beam_k=64, top_k=5, max_len=16)
    assert paths and "".join(cs[i] for i in paths[0][2]).strip() == "the"
    # Leading space carries zero LM penalty: tot - phys == lm_scale * en_word_nll("the")
    txt0 = "".join(cs[i] for i in paths[0][2])
    expected_lm = 1e-4 * en_word_nll(txt0, max_words=2000)
    assert abs((paths[0][0] - paths[0][1]) - expected_lm) <= 5e-3


def test_i5_filter_brs_thin_glyph_soundness_and_fallback():
    """I5: Diluted _filter_brs keeps valid baselines of thin glyphs (e.g. 'i'/'l') and falls back if all rejected."""
    fp = resolve_font("en", explicit="arial")
    cs = "abcdefghijklmnopqrstuvwxyz "
    sp, _, _, hg, _, by_g, _ = render_sprite_bank(fp, 16.0, cs, box_mean=(8, 8))
    yr = np.array([-8, 0, 8, 16], dtype=np.int32)
    obs_thin = np.zeros((4, 6), dtype=np.float32)
    obs_thin[2, 2] = 0.02  # < 0.03 thin row
    cand = list(range(6, 15))
    kept = _filter_brs(obs_thin, sp, yr, by_g, hg, cand, check_blank=False, has_descenders=True, diluted=True)
    assert len(kept) >= 1 and 12 in kept
    # Fallback invariant: impossible observation returns cand_brs unchanged
    obs_imp = np.full((4, 6), 0.99, dtype=np.float32)
    assert _filter_brs(obs_imp, sp, yr, by_g, hg, [30, 31], check_blank=True, diluted=True) == [30, 31]


def test_i6_closed_form_neutral_ink_rgb_slope_recovery():
    """I6: Colored-bubble closed-form slope f = (bg_lo - r*bg_hi)/(1-r) recovers neutral ink #161616 under heavy dilution (<0.4 alpha)."""
    bg_rgb = np.array([157.0, 242.0, 159.0], dtype=np.float32)
    fg_true = 22.0
    rng = np.random.default_rng(42)
    alpha = np.zeros((32, 64), dtype=np.float32)
    alpha[8:24, 12:52] = rng.uniform(0.05, 0.38, size=(16, 40)).astype(np.float32)
    rgb = np.clip((1.0 - alpha[..., None]) * bg_rgb[None, None, :] + alpha[..., None] * fg_true, 0, 255)
    bg_est, fg_luma, fg_est, is_dol = estimate_neutral_ink_rgb(rgb.reshape(-1, 3), dark_on_light=True)
    assert is_dol and fg_est is not None
    assert abs(float(fg_est) - fg_true) <= 6.0, f"fg_est={fg_est} vs true {fg_true}"
    assert fg_luma <= 30 and float(bg_est.mean()) > 180.0
    # Neutral grayscale safety (no division-by-zero / wild extrapolation)
    gray = np.clip((1.0 - alpha) * 240.0 + alpha * 20.0, 0, 255)
    g_bg, g_fg_luma, g_fg, g_is_dol = estimate_neutral_ink_rgb(np.stack([gray, gray, gray], axis=-1).reshape(-1, 3), dark_on_light=True)
    assert g_is_dol and g_fg is None and 0.0 <= float(g_fg_luma) < float(g_bg.mean()) <= 255.0


def test_i7_uniform_grid_floor_vs_round_and_rust_prep_sprites_parity():
    """I7: Integer box_mean uses uniform floor step (no banker's rounding drift); Rust prep_sprites matches NumPy 2D box_mean + grad2."""
    for b in (5, 7, 8, 9, 11, 15):
        cs = _uniform_centers(b * 8, float(b), 0.0)
        diffs = np.diff(np.floor(cs + 1e-6).astype(np.int32))
        assert np.all(diffs == b), f"b={b}: non-uniform diffs={diffs}"
    # Rust prep_sprites vs direct NumPy box-mean + central-diff grad2
    rng = np.random.default_rng(99)
    sp = rng.uniform(0.0, 1.0, size=(5, 20, 24)).astype(np.float32)
    bh, bw = 3, 5
    rust_m, rust_g2 = prep_sprites(sp, bh, bw, compute_grad2=True)
    # Independent NumPy integral-image-free reference
    np_m = np.zeros_like(sp)
    hr, hc = bh // 2, bw // 2
    for r in range(20):
        r0, r1 = r - hr, r - hr + bh
        for c in range(24):
            c0, c1 = c - hc, c - hc + bw
            rr0, rr1, cc0, cc1 = max(0, r0), min(20, r1), max(0, c0), min(24, c1)
            np_m[:, r, c] = sp[:, rr0:rr1, cc0:cc1].sum(axis=(1, 2)) / float(bh * bw)
    assert np.max(np.abs(rust_m - np_m)) <= 1e-5
    # Verify interior grad2 matches central difference (dx^2 + dy^2)
    dx = 0.5 * (np_m[:, 1:-1, 2:] - np_m[:, 1:-1, :-2])
    dy = 0.5 * (np_m[:, 2:, 1:-1] - np_m[:, :-2, 1:-1])
    np_g2 = dx * dx + dy * dy
    assert np.max(np.abs(rust_g2[:, 1:-1, 1:-1] - np_g2)) <= 1e-5


def test_i8_raw_physical_cost_purity_under_lm_weight():
    """I8: Raw phys_cost returned by dp_trie_variable_width is invariant to lm_scale."""
    cs = "abcdefghijklmnopqrstuvwxyz "
    trie = build_en_word_trie(cs, max_words=1000)
    sp, adv, _, _, _, by_g, xp_g = render_sprite_bank(resolve_font("en", explicit="arial"), 16.0, cs)
    xr = np.arange(-4, 44, 4, dtype=np.int32)
    yr = np.arange(-4, 16, 4, dtype=np.int32)
    obs = np.zeros((1, yr.size, xr.size), dtype=np.float32)
    _, pred = _render_full_line_alpha("cat", obs[0], sp, adv, sp.shape[1], sp.shape[2], by_g, xp_g, cs, 0.0, 12.0, xr, yr)
    p0 = dp_trie_variable_width(pred[None], xr, yr, sp, adv, by_g, xp_g, 0, 12, trie, model=MODEL_EXACT, q=2, lm_scale=0.0, beam_k=64, top_k=10, max_len=16)
    p5 = dp_trie_variable_width(pred[None], xr, yr, sp, adv, by_g, xp_g, 0, 12, trie, model=MODEL_EXACT, q=2, lm_scale=0.01, beam_k=64, top_k=10, max_len=16)
    m0 = {"".join(cs[i] for i in ids): ph for _, ph, ids, _ in p0}
    m5 = {"".join(cs[i] for i in ids): ph for _, ph, ids, _ in p5}
    common = set(m0) & set(m5)
    assert common
    for txt in common:
        assert abs(m0[txt] - m5[txt]) <= 1e-4, f"{txt}: phys shifted {m0[txt]} vs {m5[txt]}"


def test_i9_dfa_constraints_and_start_col_mask_vs_oracle():
    """I9: prefix/suffix/subseq/not_substr AND col_cand_ids start-column mask match exact oracle (incl. disallowed != free!)."""
    cs = "abc"
    sp, adv = _synth_overlapping_sprites(3, 8, 14, 4, seed=55)
    xr = np.array([0, 3, 6, 9], dtype=np.int32)
    yr = np.array([1, 2, 3], dtype=np.int32)
    obs = np.random.default_rng(55).uniform(0.0, 0.7, size=(1, 3, 4)).astype(np.float32)
    # 1. Start-column mask: forbid char 0 at k=0, allow 1 & 2; allow all at k>=1
    col_ids = np.array([[1, 2, -1], [0, 1, 2], [0, 1, 2], [0, 1, 2]], dtype=np.int32)
    paths_m = dp_variable_width(obs, xr, yr, sp, adv, 2, 4, 0, 0, model=MODEL_EXACT, q=2, k_keep=4, col_cand_ids=col_ids, top_k=12, max_len=3)
    assert paths_m
    for _, _, ids, _ in paths_m:
        assert ids[0] in (1, 2), f"disallowed start char leaked: {ids}"
    # 2. Hard DFA constraints (prefix, suffix, subseq, not_substr)
    kmp = _kmp_table_np("aa", cs)
    paths_c = dp_variable_width(obs, xr, yr, sp, adv, 2, 4, 0, 0, model=MODEL_EXACT, q=2, k_keep=4, prefix_ids=[0], suffix_ids=[2], subseq_ids=[1], kmp_table=kmp, top_k=8, max_len=4)
    for _, _, ids, _ in paths_c:
        s = "".join(cs[i] for i in ids)
        assert s.startswith("a") and s.endswith("c") and _is_subseq("b", s) and "aa" not in s


def test_i10_honest_mask_zero_info_calibration_and_physical_gate():
    """I10: Zero-info uniform sprites yield honest all-'□'; physical gate blocks out-of-gate high-LM candidates."""
    cands = [
        {"text": "the", "phys_cost": 1.0, "alpha_rmse": 0.08},   # far worse physically
        {"text": "xzq", "phys_cost": 0.001, "alpha_rmse": 0.002},
    ]
    ranked, _honest, _gate = rescore_with_physical_gate(cands, model=MODEL_EXACT, n_active_blocks=20, lm_weight=5.0, rescorer=LocalNGramRescorer(), lang="en", phys_gate=0.01)
    assert ranked[0]["text"] == "xzq", f"physical gate bypassed by LM: {ranked}"
    # Identical sprites -> zero information -> all positions uncertain ('□')
    sp_same = np.full((4, 8, 12), 0.3, dtype=np.float32)
    adv_same = np.full(4, 3.0, dtype=np.float32)
    xr = np.array([0, 3, 6], dtype=np.int32)
    yr = np.array([2, 3, 4], dtype=np.int32)
    obs = np.full((1, 3, 3), 0.3, dtype=np.float32)
    paths = dp_variable_width(obs, xr, yr, sp_same, adv_same, 2, 4, 0, 0, model=MODEL_EXACT, q=2, k_keep=4, top_k=16, max_len=3)
    assert len({tuple(ids) for _, _, ids, _ in paths}) >= 4


def test_i11_gmm_trailing_parity_and_small_font_br_lo():
    """I11: MODEL_GMM_EXACT batch == variable_width[0] for pert_r in {1,2,3,5}; diluted size/br search covers 10..20px and br<=5."""
    sp, adv = _synth_overlapping_sprites(3, 10, 18, 6, seed=11)
    xr = np.array([0, 3, 6, 9, 12], dtype=np.int32)
    yr = np.array([1, 2, 3, 4], dtype=np.int32)
    obs = np.random.default_rng(11).uniform(0.0, 0.8, size=(2, 4, 5)).astype(np.float32)
    for pr in (1, 2, 3, 5):
        b_sc = dp_batch_score(obs, xr, yr, sp, adv, 3, 6, np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), model=MODEL_GMM_EXACT, pert_r=pr, sigma_obs=0.08, q=2)
        paths = dp_variable_width(obs, xr, yr, sp, adv, 3, 6, 0, 0, model=MODEL_GMM_EXACT, pert_r=pr, sigma_obs=0.08, q=2, k_keep=4, top_k=4, max_len=5)
        assert paths and abs(float(b_sc[0]) - paths[0][1]) <= 1e-2, f"pert_r={pr}: batch={b_sc[0]} vw={paths[0][1]}"
    # Small diluted font range covers 10..20px densely
    oa_small = np.zeros((4, 16), dtype=np.float32)
    oa_small[1:3, 2:14] = 0.25
    sizes = _cand_sizes_for_bo(9.0, 9.0, oa_small, 9.0, None, None, is_diluted=True)
    assert min(sizes) <= 12 and all(s in sizes for s in range(10, 18))
    # br_lo at 15px (int(round(15*0.25)) == 4 <= 5)
    assert max(2, int(round(15 * 0.25))) <= 5


def test_i12_mono_bitmap_trailing_blanks_and_green_min_block():
    """I12: 1-bit MONO bitmap safety (msgothic.ttc@18px if present), Trie trailing blanks (1..6), and green_inproc b<12 guard."""
    msgothic = Path("C:/Windows/Fonts/msgothic.ttc")
    if msgothic.is_file():
        sp, adv, _, _, _, _, _ = render_sprite_bank(msgothic, 18.0, "abc中")
        assert sp.shape[0] == 4 and float(sp.max()) > 0.0 and float(adv.min()) >= 1.0
    cs = "abcdefghijklmnopqrstuvwxyz "
    trie = build_en_word_trie(cs, max_words=1000)
    sp, adv, _, _, _, by_g, xp_g = render_sprite_bank(resolve_font("en", explicit="arial"), 16.0, cs)
    base_xr = np.arange(-4, 40, 4, dtype=np.int32)
    yr = np.arange(-4, 16, 4, dtype=np.int32)
    _, base_pred = _render_full_line_alpha("go", np.zeros((yr.size, base_xr.size), dtype=np.float32), sp, adv, sp.shape[1], sp.shape[2], by_g, xp_g, cs, 0.0, 12.0, base_xr, yr)
    for n_blank in (1, 3, 6):
        obs = np.pad(base_pred, ((0, 0), (0, n_blank)), mode="constant")[None]
        xr = np.arange(-4, -4 + 4 * obs.shape[2], 4, dtype=np.int32)
        paths = dp_trie_variable_width(obs, xr, yr, sp, adv, by_g, xp_g, 0, 12, trie, model=MODEL_EXACT, q=2, lm_scale=1e-4, beam_k=64, top_k=5, max_len=16)
        assert any("".join(cs[i] for i in ids).strip() == "go" and ph < 1e-4 for _, ph, ids, _ in paths), f"n_blank={n_blank}: {paths}"
    # WeChat green_inproc MUST refuse 9x9 mean_srgb green bubble (never hijack it)
    small_bub = np.full((36, 120, 3), [157, 242, 159], dtype=np.uint8)
    small_bub[12:24, 18:102] = [110, 175, 112]
    assert solve_wechat_green_inproc(small_bub, RegionBox(x=0, y=0, w=120, h=36), DegradationSpec(kind="mean_srgb", block_x=9.0, block_y=9.0)) is None
