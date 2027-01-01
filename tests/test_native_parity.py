"""Independent brute-force exact-enumeration oracle tests for the Rust native core."""

from __future__ import annotations

import itertools
import math

import numpy as np

from unmosaic.native import (
    MODEL_CONTINUOUS_PSF,
    MODEL_EXACT,
    MODEL_GMM_EXACT,
    cjk_slot_batch,
    dp_batch_score,
    dp_trie_batch_score,
    dp_trie_variable_width,
    dp_variable_width,
    has_native_core,
    native_core_version,
    prep_sprites,
    reset_native_loader,
)


def _round_even(x: float) -> int:
    return int(round(x))


def _synth_problem(seed: int = 7, n_c: int = 4, n_rows: int = 3, n_cols: int = 4, m_frames: int = 2):
    rng = np.random.default_rng(seed)
    h_g, w_g = 24, 24
    base_y, x_pad = 16, 6
    sprites = np.clip(rng.uniform(0.0, 0.7, size=(n_c, h_g, w_g)), 0.0, 1.0).astype(np.float32)
    gy, gx = np.gradient(sprites, axis=(1, 2))
    grad2 = (gx * gx + gy * gy).astype(np.float32)
    advances = rng.uniform(5.2, 8.8, size=n_c).astype(np.float32)
    obs = np.clip(rng.uniform(0.0, 0.7, size=(m_frames, n_rows, n_cols)), 0.0, 1.0).astype(np.float32)
    xs_rel = np.arange(-5, -5 + n_cols * 5, 5, dtype=np.int32)
    ys_rel = np.arange(-4, -4 + n_rows * 4, 4, dtype=np.int32)
    unigram = rng.uniform(-5.0, -1.0, size=n_c).astype(np.float32)
    return obs, xs_rel, ys_rel, sprites, grad2, advances, base_y, x_pad, unigram


def _cell_nll(obs: np.ndarray, sp: np.ndarray, g2: np.ndarray | None, ci: int, yi: int, xi: int, ri: int, ka: int, model: int, pr: int, so: float, sp_pos: float) -> float:
    m_f, _, _ = obs.shape
    h_g, w_g = sp.shape[1], sp.shape[2]
    var0 = max(1e-6, so * so)
    sig2 = max(1e-6, 2.0 * so * so)

    def _a(y: int, x: int) -> float:
        return float(sp[ci, y, x]) if (0 <= y < h_g and 0 <= x < w_g) else 0.0

    def _g(y: int, x: int) -> float:
        return float(g2[ci, y, x]) if (g2 is not None and 0 <= y < h_g and 0 <= x < w_g) else 0.0

    if model == MODEL_EXACT:
        v = _a(yi, xi)
        return sum((v - float(obs[m, ri, ka])) ** 2 for m in range(m_f))
    if model == MODEL_CONTINUOUS_PSF:
        v = _a(yi, xi)
        var = max(1e-6, var0 + (sp_pos * sp_pos) * max(0.0, _g(yi, xi)))
        lt = math.log(2.0 * math.pi * var)
        return sum(0.5 * (((v - float(obs[m, ri, ka])) ** 2) / var + lt) for m in range(m_f))
    # MODEL_GMM_EXACT
    if 0 <= yi < h_g and 0 <= xi < w_g:
        step = max(1, pr // 2) if pr > 2 else 1
        offs = [(dy, dx) for dy in range(-pr, pr + 1, step) for dx in range(-pr, pr + 1, step)]
        acc = 0.0
        for m in range(m_f):
            o = float(obs[m, ri, ka])
            ds = [-((_a(yi + dy, xi + dx) - o) ** 2) / sig2 for dy, dx in offs]
            mx = max(ds)
            acc -= mx + math.log(sum(math.exp(d - mx) for d in ds) / len(ds))
        return max(0.0, acc)
    return sum((float(obs[m, ri, ka]) ** 2) / sig2 for m in range(m_f))


def _col_nll_additive(obs: np.ndarray, k: int, pred: np.ndarray, g2: np.ndarray | None, model: int, so: float, sp_pos: float) -> float:
    m_f, n_r, _ = obs.shape
    var0 = max(1e-6, so * so)
    sig2 = max(1e-6, 2.0 * so * so)
    acc = 0.0
    for r in range(n_r):
        vc = float(np.clip(pred[r], 0.0, 1.0))
        if model == MODEL_EXACT:
            for m in range(m_f):
                d = vc - float(obs[m, r, k])
                acc += d * d
        elif model == MODEL_CONTINUOUS_PSF:
            gv = float(max(0.0, g2[r])) if g2 is not None else 0.0
            var = max(1e-6, var0 + (sp_pos * sp_pos) * gv)
            lt = math.log(2.0 * math.pi * var)
            for m in range(m_f):
                d = vc - float(obs[m, r, k])
                acc += 0.5 * ((d * d) / var + lt)
        else:
            for m in range(m_f):
                d = vc - float(obs[m, r, k])
                acc += (d * d) / sig2
    return acc


def _bruteforce_point_seq(
    obs: np.ndarray, xr: np.ndarray, yr: np.ndarray, sp: np.ndarray, g2: np.ndarray | None, adv: np.ndarray,
    by: int, xp: int, sx0: int, br: int, seq: list[int], model: int, pr: int, so: float, sp_pos: float,
    open_right: bool = False,
) -> float:
    _, n_r, n_c = obs.shape
    xs_int = [int(sx0 + v) for v in xr]
    ys_int = [int(by - br + v) for v in yr]
    pen = 0.0
    pos_x: list[tuple[int, int]] = []
    for ci in seq:
        p0 = _round_even(pen)
        pen += max(1.0, float(adv[ci]))
        pos_x.append((p0, ci))
    end_x = _round_even(pen)
    total = 0.0
    for k in range(n_c):
        xk = xs_int[k]
        if open_right and xk >= end_x:
            continue
        owner: tuple[int, int] | None = None
        for idx, (p0, ci) in enumerate(pos_x):
            p1 = pos_x[idx + 1][0] if idx + 1 < len(pos_x) else end_x
            if p0 <= xk < p1:
                owner = (p0, ci)
                break
        if owner is None and model == MODEL_GMM_EXACT and pr > 0 and pos_x and end_x <= xk <= end_x + pr:
            owner = pos_x[-1]
        for r in range(n_r):
            if owner is None:
                total += _cell_nll(obs, sp, g2, 0, -999, -999, r, k, model, pr, so, sp_pos)
            else:
                total += _cell_nll(obs, sp, g2, owner[1], ys_int[r], xk - owner[0] + xp, r, k, model, pr, so, sp_pos)
    return total


def _bruteforce_box_mean_seq(
    obs: np.ndarray, xr: np.ndarray, yr: np.ndarray, sp: np.ndarray, g2: np.ndarray | None, adv: np.ndarray,
    by: int, xp: int, sx0: int, br: int, seq: list[int], model: int, so: float, sp_pos: float,
) -> float:
    _, n_r, n_c = obs.shape
    h_g, w_g = sp.shape[1], sp.shape[2]
    xs_int = [int(sx0 + v) for v in xr]
    ys_int = [int(by - br + v) for v in yr]
    pen = 0.0
    pos_x: list[tuple[int, int]] = []
    for ci in seq:
        pos_x.append((_round_even(pen), ci))
        pen += max(1.0, float(adv[ci]))
    total = 0.0
    for k in range(n_c):
        pred = np.zeros(n_r, dtype=np.float32)
        gv = np.zeros(n_r, dtype=np.float32)
        for p0, ci in pos_x:
            xi = xs_int[k] - p0 + xp
            if 0 <= xi < w_g:
                for r in range(n_r):
                    yi = ys_int[r]
                    if 0 <= yi < h_g:
                        pred[r] += sp[ci, yi, xi]
                        if g2 is not None:
                            gv[r] += g2[ci, yi, xi]
        total += _col_nll_additive(obs, k, pred, gv if model == MODEL_CONTINUOUS_PSF else None, model, so, sp_pos)
    return total


def _bruteforce_cjk_exact(obs: np.ndarray, xr: np.ndarray, yr: np.ndarray, sp: np.ndarray, g2: np.ndarray | None, by: int, xp: int, adv: float, sx0: int, br: int, n_chars: int, model: int, pr: int, so: float, sp_pos: float, pen_n: float) -> tuple[float, float]:
    n_c, _, w_g = sp.shape
    _, n_r, n_cols = obs.shape
    covered = [False] * n_cols
    sum_min = 0.0
    for pos in range(n_chars):
        p0, p1 = pos * adv, (pos + 1) * adv
        p0_i = _round_even(p0)
        pairs = []
        for k, xrv in enumerate(xr):
            xk = sx0 + int(xrv)
            ix = xk - p0_i + xp
            if p0 <= xk < p1 and 0 <= ix < w_g:
                covered[k] = True
                pairs.append((k, ix))
        if pairs:
            best = min(
                sum(_cell_nll(obs, sp, g2, ci, by - br + int(yr[ri]), ix, ri, k, model, pr, so, sp_pos) for ri in range(n_r) for k, ix in pairs)
                for ci in range(n_c)
            )
            sum_min += best
    unc = sum(
        _cell_nll(obs, sp, g2, 0, -999, -999, ri, k, model, pr, so, sp_pos)
        for k in range(n_cols) if not covered[k] for ri in range(n_r)
    )
    return unc + sum_min + pen_n * n_chars, unc


def _kmp_int(pattern: list[int], n_c: int) -> np.ndarray:
    n = len(pattern)
    tbl = np.zeros((n, n_c), dtype=np.int32)
    for st in range(n):
        for ci in range(n_c):
            s = pattern[:st] + [ci]
            ns = min(len(s), n)
            while ns > 0 and s[-ns:] != pattern[:ns]:
                ns -= 1
            tbl[st, ci] = ns
    return tbl


def test_native_core_loads_and_version_matches():
    reset_native_loader()
    assert has_native_core() is True
    assert native_core_version() == 1


def test_prep_sprites_matches_numpy_box_mean_and_gradient():
    rng = np.random.default_rng(17)
    sp = rng.uniform(0.0, 1.0, size=(8, 25, 29)).astype(np.float32)
    for bh, bw in ((1, 1), (8, 8), (9, 9), (5, 7)):
        out_sp, out_g2 = prep_sprites(sp, bh, bw, compute_grad2=True)
        if bh > 1 or bw > 1:
            py0, py1 = bh // 2, bh - 1 - bh // 2
            px0, px1 = bw // 2, bw - 1 - bw // 2
            p = np.pad(sp, ((0, 0), (py0 + 1, py1), (px0 + 1, px1)), mode="constant")
            cs = p.cumsum(axis=1).cumsum(axis=2)
            ref = (cs[:, bh:, bw:] - cs[:, :-bh, bw:] - cs[:, bh:, :-bw] + cs[:, :-bh, :-bw]) / float(bh * bw)
        else:
            ref = sp
        gy, gx = np.gradient(ref, axis=(1, 2))
        ref_g2 = (gx * gx + gy * gy).astype(np.float32)
        assert np.allclose(out_sp, ref, rtol=1e-5, atol=1e-5), f"box_mean mismatch {(bh, bw)}"
        assert out_g2 is not None and np.allclose(out_g2, ref_g2, rtol=1e-4, atol=1e-5), f"grad2 mismatch {(bh, bw)}"


def test_dp_point_and_box_mean_match_bruteforce_oracle_all_models():
    obs, xr, yr, sp, g2, adv, by, xp, uni = _synth_problem(seed=11, n_c=3, n_rows=2, n_cols=4, m_frames=2)
    sx0, br = 0, 10
    so, sp_pos = 0.08, 0.45

    # Enumerate valid point sequences reaching min_end
    min_end = max(0.5 * float(np.mean(adv)), float(sx0 + xr[-2] - 2))
    all_seqs: list[list[int]] = []
    def _gen(cur: list[int], pen: float) -> None:
        if pen >= min_end:
            all_seqs.append(cur)
        if pen >= float(sx0 + xr[-1]) or len(cur) >= 6:
            return
        for ci in range(3):
            np_x = pen + max(1.0, float(adv[ci]))
            if pen >= min_end and int(np.searchsorted(sx0 + xr, _round_even(np_x))) <= int(np.searchsorted(sx0 + xr, _round_even(pen))):
                continue
            _gen(cur + [ci], np_x)
    _gen([], 0.0)

    for model, pr in ((MODEL_EXACT, 0), (MODEL_CONTINUOUS_PSF, 0), (MODEL_GMM_EXACT, 1)):
        bf_min = min(
            _bruteforce_point_seq(obs, xr, yr, sp, g2, adv, by, xp, sx0, br, s, model, pr, so, sp_pos) - 0.15 * sum(float(uni[c]) for c in s)
            for s in all_seqs
        )
        rust_batch = dp_batch_score(obs, xr, yr, sp, adv, by, xp, np.array([sx0], dtype=np.int32), np.array([br], dtype=np.int32), grad2=g2, model=model, pert_r=pr, sigma_obs=so, sigma_pos=sp_pos, q=8, char_unigram=uni, lm_weight=0.15)
        rust_vw = dp_variable_width(obs, xr, yr, sp, adv, by, xp, sx0, br, grad2=g2, model=model, pert_r=pr, sigma_obs=so, sigma_pos=sp_pos, q=8, k_keep=16, char_unigram=uni, lm_weight=0.15, top_k=16, max_len=6)
        assert abs(float(rust_batch[0]) - bf_min) <= 1e-3, f"model={model} batch={rust_batch[0]} bf={bf_min}"
        assert rust_vw and abs(rust_vw[0][0] - bf_min) <= 1e-3, f"model={model} vw={rust_vw[0]} bf={bf_min}"
        # Verify returned physical cost matches brute-force for that exact sequence
        for tot, phys, seq, _ in rust_vw[:4]:
            bf_p = _bruteforce_point_seq(obs, xr, yr, sp, g2, adv, by, xp, sx0, br, seq, model, pr, so, sp_pos)
            assert abs(phys - bf_p) <= 1e-3, f"phys mismatch model={model} seq={seq}: {phys} vs {bf_p}"
            assert abs(tot - (bf_p - 0.15 * sum(float(uni[c]) for c in seq))) <= 1e-3

    # Verify box_mean additive superposition matches brute-force full-line evaluation
    xr_bm = np.arange(-5, -5 + 4 * 5, 5, dtype=np.int32)
    for model in (MODEL_EXACT, MODEL_CONTINUOUS_PSF):
        rust_bm = dp_variable_width(obs, xr_bm, yr, sp, adv, by, xp, sx0, br, grad2=g2, model=model, sigma_obs=so, sigma_pos=sp_pos, q=4, box_mean_w=5, beam_k=64, top_k=6, max_len=6)
        assert rust_bm
        for _, phys, seq, _ in rust_bm[:4]:
            bf_p = _bruteforce_box_mean_seq(obs, xr_bm, yr, sp, g2, adv, by, xp, sx0, br, seq, model, so, sp_pos)
            assert abs(phys - bf_p) <= 1e-3, f"box_mean mismatch model={model} seq={seq}: {phys} vs {bf_p}"


def test_cjk_slot_batch_matches_bruteforce_oracle():
    obs, xr, yr, sp, g2, _adv, by, xp, _uni = _synth_problem(seed=31, n_c=5, n_rows=3, n_cols=6, m_frames=2)
    for model, pr in ((MODEL_EXACT, 0), (MODEL_CONTINUOUS_PSF, 0), (MODEL_GMM_EXACT, 1)):
        bf_tot, bf_unc = _bruteforce_cjk_exact(obs, xr, yr, sp, g2, by, xp, 10.0, 0, 10, 3, model, pr, 0.07, 0.4, 0.25)
        t_r, mat_r, unc_r = cjk_slot_batch(obs, xr, yr, sp, by, xp, 10.0, np.array([0], dtype=np.int32), np.array([10], dtype=np.int32), np.array([3], dtype=np.int32), grad2=g2, model=model, pert_r=pr, sigma_obs=0.07, sigma_pos=0.4, pen_n=0.25, return_matrix=True)
        assert abs(float(t_r[0]) - bf_tot) <= 1e-3, f"cjk model={model} {t_r[0]} vs {bf_tot}"
        assert abs(unc_r - bf_unc) <= 1e-3
        assert mat_r is not None and abs(float(np.sum(mat_r.min(axis=1)) + unc_r + 0.75) - bf_tot) <= 1e-3


def test_dp_trie_matches_bruteforce_and_edge_cases():
    obs, xr, yr, sp, g2, adv, by, xp, _ = _synth_problem(seed=89, n_c=4, n_rows=2, n_cols=5, m_frames=1)
    # Words over 0..2, space_id=3: [0,1](1.5), [2](2.0), [0](2.5)
    trie = {
        "edge_off": np.array([0, 2, 3, 3, 3], dtype=np.int32),
        "edge_ch": np.array([0, 2, 1], dtype=np.int32),
        "edge_to": np.array([1, 3, 2], dtype=np.int32),
        "word_cost": np.array([-1.0, 2.5, 1.5, 2.0], dtype=np.float32),
        "min_cost": np.array([1.5, 1.5, 1.5, 2.0], dtype=np.float32),
        "space_id": 3,
        "n_nodes": 4,
        "n_words": 3,
    }
    for bw in (0, 5):
        xr_u = np.arange(-5, -5 + 5 * 5, 5, dtype=np.int32) if bw > 0 else xr
        kw = dict(grad2=g2, model=MODEL_EXACT, sigma_obs=0.07, q=4, lm_scale=0.05, box_mean_w=bw, beam_k=48)
        vw = dp_trie_variable_width(obs, xr_u, yr, sp, adv, by, xp, 0, 10, trie, top_k=8, max_len=8, **kw)
        sc = dp_trie_batch_score(obs, xr_u, yr, sp, adv, by, xp, np.array([0], dtype=np.int32), np.array([10], dtype=np.int32), trie, **kw)
        assert vw and abs(float(sc[0]) - vw[0][0]) <= 1e-3
        for _, phys, seq, _ in vw[:3]:
            bf = (
                _bruteforce_box_mean_seq(obs, xr_u, yr, sp, g2, adv, by, xp, 0, 10, seq, MODEL_EXACT, 0.07, 0.4)
                if bw > 0
                else _bruteforce_point_seq(obs, xr_u, yr, sp, g2, adv, by, xp, 0, 10, seq, MODEL_EXACT, 0, 0.07, 0.4)
            )
            assert abs(phys - bf) <= 1e-3, f"trie bw={bw} seq={seq}: {phys} vs {bf}"

    # Edge cases: empty 0-col obs, impossible subseq, all-forbidden KMP
    empty_obs = np.zeros((1, 2, 0), dtype=np.float32)
    assert dp_variable_width(empty_obs, np.zeros(0, dtype=np.int32), yr, sp, adv, by, xp, 0, 10, top_k=4, max_len=6) == []
    assert float(dp_batch_score(empty_obs, np.zeros(0, dtype=np.int32), yr, sp, adv, by, xp, np.array([0], dtype=np.int32), np.array([10], dtype=np.int32))[0]) >= 1e29
    assert dp_variable_width(obs, xr, yr, sp, adv, by, xp, 0, 10, subseq_ids=[0] * 30, top_k=4, max_len=40) == []
    assert dp_variable_width(obs, xr, yr, sp, adv, by, xp, 0, 10, kmp_table=np.ones((1, 4), dtype=np.int32), top_k=4, max_len=8) == []
    assert list(itertools.product([0, 1], repeat=2))  # smoke
