import time

import numpy as np

from unmosaic.native import (
    MODEL_CONTINUOUS_PSF,
    MODEL_EXACT,
    MODEL_GMM_EXACT,
    cjk_slot_batch,
    dp_batch_score,
    dp_variable_width,
    has_native_core,
    native_core_version,
    reset_native_loader,
)


def _synth_problem(seed: int = 7, n_c: int = 12, n_rows: int = 4, n_cols: int = 10, m_frames: int = 3):
    rng = np.random.default_rng(seed)
    h_g, w_g = 36, 30
    base_y, x_pad = 26, 6
    sprites = np.clip(rng.uniform(0.0, 1.0, size=(n_c, h_g, w_g)), 0.0, 1.0).astype(np.float32)
    gy, gx = np.gradient(sprites, axis=(1, 2))
    grad2 = (gx * gx + gy * gy).astype(np.float32)
    advances = rng.uniform(7.2, 16.4, size=n_c).astype(np.float32)
    obs = np.clip(rng.uniform(0.0, 1.0, size=(m_frames, n_rows, n_cols)), 0.0, 1.0).astype(np.float32)
    xs_rel = np.arange(-10, -10 + n_cols * 10, 10, dtype=np.int32)
    ys_rel = np.arange(-8, -8 + n_rows * 8, 8, dtype=np.int32)
    unigram = rng.uniform(-6.0, -1.0, size=n_c).astype(np.float32)
    return obs, xs_rel, ys_rel, sprites, grad2, advances, base_y, x_pad, unigram


def _kmp_int(pattern: list[int], n_c: int) -> np.ndarray:
    n = len(pattern)
    tbl = np.zeros((n, n_c), dtype=np.int32)
    for st in range(n):
        pref = pattern[:st]
        for ci in range(n_c):
            s = pref + [ci]
            ns = min(len(s), n)
            while ns > 0 and s[-ns:] != pattern[:ns]:
                ns -= 1
            tbl[st, ci] = ns
    return tbl


def test_native_core_loads_and_version_matches(monkeypatch):
    reset_native_loader()
    assert has_native_core() is True
    assert native_core_version() == 1

    monkeypatch.setenv("UNMOSAIC_NO_NATIVE", "1")
    reset_native_loader()
    assert has_native_core() is False
    assert native_core_version() is None

    monkeypatch.delenv("UNMOSAIC_NO_NATIVE", raising=False)
    reset_native_loader()
    assert has_native_core() is True


def test_dp_batch_score_parity_all_three_models():
    obs, xr, yr, sp, g2, adv, by, xp, uni = _synth_problem(seed=11, n_c=10, n_rows=4, n_cols=8, m_frames=3)
    sx_arr = np.array([0, 2, 4, 6, 8, 10, 12, 14] * 2, dtype=np.int32)
    br_arr = np.array([10] * 8 + [14] * 8, dtype=np.int32)

    for model, pr in ((MODEL_EXACT, 0), (MODEL_CONTINUOUS_PSF, 0), (MODEL_GMM_EXACT, 1)):
        for open_r in (False, True):
            r_rust = dp_batch_score(
                obs, xr, yr, sp, adv, by, xp, sx_arr, br_arr,
                grad2=g2, model=model, pert_r=pr, sigma_obs=0.06, sigma_pos=0.45,
                q=2, open_right=open_r, char_unigram=uni, lm_weight=0.2,
            )
            r_py = dp_batch_score(
                obs, xr, yr, sp, adv, by, xp, sx_arr, br_arr,
                grad2=g2, model=model, pert_r=pr, sigma_obs=0.06, sigma_pos=0.45,
                q=2, open_right=open_r, char_unigram=uni, lm_weight=0.2,
                force_python=True,
            )
            assert np.allclose(r_rust, r_py, rtol=1e-5, atol=1e-4), (
                f"model={model} open_r={open_r} max_diff={float(np.max(np.abs(r_rust - r_py)))}"
            )


def test_dp_variable_width_parity_dfa_unigram_and_col_shortlist():
    obs, xr, yr, sp, g2, adv, by, xp, uni = _synth_problem(seed=23, n_c=8, n_rows=3, n_cols=7, m_frames=2)
    subseq = [1, 3]
    kmp = _kmp_int([2, 4], 8)
    col_cands = np.array([[0, 1, 2, 3, 4, 5, 6] for _ in range(obs.shape[2])], dtype=np.int32)

    for model, pr in ((MODEL_EXACT, 0), (MODEL_CONTINUOUS_PSF, 0), (MODEL_GMM_EXACT, 1)):
        kw = dict(
            grad2=g2, model=model, pert_r=pr, sigma_obs=0.07, sigma_pos=0.4,
            q=2, k_keep=3, subseq_ids=subseq, kmp_table=kmp,
            prefix_ids=[1], suffix_ids=[3], accept_any_subseq=False,
            col_cand_ids=col_cands, char_unigram=uni, lm_weight=0.35,
            top_k=12, max_len=16,
        )
        rust_out = dp_variable_width(obs, xr, yr, sp, adv, by, xp, 4, 12, **kw)
        py_out = dp_variable_width(obs, xr, yr, sp, adv, by, xp, 4, 12, force_python=True, **kw)
        assert len(rust_out) == len(py_out) and len(rust_out) > 0
        for (rt, rp, rs, rss), (pt, pp, ps, pss) in zip(rust_out, py_out):
            assert rs == ps and rss == pss
            assert abs(rt - pt) <= 1e-4
            assert abs(rp - pp) <= 1e-4
            # Verify raw physical cost is uncontaminated by char_unigram prior.
            expected_tot = rp - 0.35 * float(sum(uni[c] for c in rs))
            assert abs(rt - expected_tot) <= 1e-4


def test_cjk_slot_batch_parity_and_full_matrix():
    obs, xr, yr, sp, g2, _adv, by, xp, _uni = _synth_problem(seed=31, n_c=16, n_rows=4, n_cols=9, m_frames=2)
    sx_arr = np.array([0, 4, 8, 12, 16, 20], dtype=np.int32)
    br_arr = np.array([12, 12, 14, 14, 16, 16], dtype=np.int32)
    nc_arr = np.array([4, 5, 4, 5, 4, 5], dtype=np.int32)

    for model, pr in ((MODEL_EXACT, 0), (MODEL_CONTINUOUS_PSF, 0), (MODEL_GMM_EXACT, 1)):
        t_r, _, _ = cjk_slot_batch(obs, xr, yr, sp, by, xp, 20.0, sx_arr, br_arr, nc_arr, grad2=g2, model=model, pert_r=pr, sigma_obs=0.06, sigma_pos=0.45, pen_n=0.25)
        t_p, _, _ = cjk_slot_batch(obs, xr, yr, sp, by, xp, 20.0, sx_arr, br_arr, nc_arr, grad2=g2, model=model, pert_r=pr, sigma_obs=0.06, sigma_pos=0.45, pen_n=0.25, force_python=True)
        assert float(np.max(np.abs(t_r - t_p))) <= 1e-4

        st_r, mat_r, unc_r = cjk_slot_batch(obs, xr, yr, sp, by, xp, 20.0, sx_arr[:1], br_arr[:1], nc_arr[:1], grad2=g2, model=model, pert_r=pr, sigma_obs=0.06, sigma_pos=0.45, pen_n=0.25, return_matrix=True)
        st_p, mat_p, unc_p = cjk_slot_batch(obs, xr, yr, sp, by, xp, 20.0, sx_arr[:1], br_arr[:1], nc_arr[:1], grad2=g2, model=model, pert_r=pr, sigma_obs=0.06, sigma_pos=0.45, pen_n=0.25, return_matrix=True, force_python=True)
        assert abs(float(st_r[0] - st_p[0])) <= 1e-4
        assert abs(unc_r - unc_p) <= 1e-4
        assert mat_r is not None and mat_p is not None
        assert float(np.max(np.abs(mat_r - mat_p))) <= 1e-4


def test_edge_cases_empty_grid_and_impossible_dfa():
    obs, xr, yr, sp, g2, adv, by, xp, _uni = _synth_problem(seed=41, n_c=6, n_rows=3, n_cols=1, m_frames=1)
    zero_obs = np.zeros_like(obs)
    zr_r = dp_variable_width(zero_obs, xr, yr, sp, adv, by, xp, 0, 10, top_k=4, max_len=8)
    zr_p = dp_variable_width(zero_obs, xr, yr, sp, adv, by, xp, 0, 10, top_k=4, max_len=8, force_python=True)
    assert zr_r == zr_p
    # Empty 0-col observation returns empty cleanly without crashing
    empty_obs = np.zeros((1, 3, 0), dtype=np.float32)
    assert dp_variable_width(empty_obs, np.zeros(0, dtype=np.int32), yr, sp, adv, by, xp, 0, 10, top_k=4, max_len=8) == []
    assert float(dp_batch_score(empty_obs, np.zeros(0, dtype=np.int32), yr, sp, adv, by, xp, np.array([0], dtype=np.int32), np.array([10], dtype=np.int32))[0]) >= 1e29

    # Impossible subseq longer than grid width
    obs2, xr2, yr2, sp2, _g2, adv2, by2, xp2, _u = _synth_problem(seed=42, n_c=6, n_rows=3, n_cols=5, m_frames=1)
    out_imp = dp_variable_width(obs2, xr2, yr2, sp2, adv2, by2, xp2, 0, 10, subseq_ids=[0] * 30, top_k=8, max_len=40)
    assert out_imp == []

    # KMP forbidding every single char (1-char forbidden cycle via prefix check)
    kmp_all = np.ones((1, 6), dtype=np.int32)
    out_forb = dp_variable_width(obs2, xr2, yr2, sp2, adv2, by2, xp2, 0, 10, kmp_table=kmp_all, top_k=8, max_len=16)
    assert out_forb == []


def test_rust_core_speedup_over_numpy():
    obs, xr, yr, sp, g2, adv, by, xp, _uni = _synth_problem(seed=99, n_c=16, n_rows=4, n_cols=10, m_frames=2)
    sx_arr = np.tile(np.arange(0, 12, 2, dtype=np.int32), 4)
    br_arr = np.repeat(np.array([10, 12, 14, 16], dtype=np.int32), 6)

    t0 = time.perf_counter()
    r_rust = dp_batch_score(obs, xr, yr, sp, adv, by, xp, sx_arr, br_arr, model=MODEL_GMM_EXACT, pert_r=1, sigma_obs=0.06, q=2)
    dt_rust = time.perf_counter() - t0

    t1 = time.perf_counter()
    r_py = dp_batch_score(obs, xr, yr, sp, adv, by, xp, sx_arr, br_arr, model=MODEL_GMM_EXACT, pert_r=1, sigma_obs=0.06, q=2, force_python=True)
    dt_py = time.perf_counter() - t1

    assert np.allclose(r_rust, r_py, rtol=1e-5, atol=1e-4)
    speedup = dt_py / max(1e-6, dt_rust)
    print(f"\n[SPEEDUP] 24x GMM_EXACT: rust={dt_rust*1000:.2f}ms vs numpy={dt_py*1000:.2f}ms ({speedup:.1f}x)")
    assert speedup >= 5.0, f"expected >=5x speedup, got {speedup:.1f}x (rust={dt_rust:.4f}s, py={dt_py:.4f}s)"


def test_box_mean_superposition_kernels_parity_rust_vs_numpy():
    obs, xr, yr, sp, g2, adv, by, xp, uni = _synth_problem(seed=53, n_c=8, n_rows=3, n_cols=7, m_frames=2)
    xr = np.arange(-9, -9 + 7 * 9, 9, dtype=np.int32)
    yr = np.arange(-9, -9 + 3 * 9, 9, dtype=np.int32)
    sx_arr = np.array([-3, 0, 3, 6], dtype=np.int32)
    br_arr = np.array([10, 12, 10, 12], dtype=np.int32)
    nc_arr = np.array([3, 3, 4, 4], dtype=np.int32)
    subseq = [1, 3]
    kmp = _kmp_int([2, 4], 8)

    for model in (MODEL_EXACT, MODEL_CONTINUOUS_PSF):
        for open_r in (False, True):
            r_rust = dp_batch_score(
                obs, xr, yr, sp, adv, by, xp, sx_arr, br_arr,
                grad2=g2, model=model, sigma_obs=0.06, sigma_pos=0.45,
                q=2, open_right=open_r, char_unigram=uni, lm_weight=0.2,
                box_mean_w=9, beam_k=12,
            )
            r_py = dp_batch_score(
                obs, xr, yr, sp, adv, by, xp, sx_arr, br_arr,
                grad2=g2, model=model, sigma_obs=0.06, sigma_pos=0.45,
                q=2, open_right=open_r, char_unigram=uni, lm_weight=0.2,
                box_mean_w=9, beam_k=12, force_python=True,
            )
            assert np.allclose(r_rust, r_py, rtol=1e-4, atol=1e-4), (
                f"dp_batch_score bm model={model} open_r={open_r} max_diff={float(np.max(np.abs(r_rust - r_py)))}"
            )

        kw = dict(
            grad2=g2, model=model, sigma_obs=0.06, sigma_pos=0.45,
            q=2, k_keep=4, subseq_ids=subseq, kmp_table=kmp,
            char_unigram=uni, lm_weight=0.15,
            box_mean_w=9, beam_k=12, top_k=8, max_len=12,
        )
        vw_r = dp_variable_width(obs, xr, yr, sp, adv, by, xp, 2, 12, **kw)
        vw_p = dp_variable_width(obs, xr, yr, sp, adv, by, xp, 2, 12, force_python=True, **kw)
        assert len(vw_r) == len(vw_p) and len(vw_r) > 0
        for (rt, rp, rs, rss), (pt, pp, ps, pss) in zip(vw_r, vw_p):
            assert rs == ps and rss == pss
            assert abs(rt - pt) <= 1e-4 and abs(rp - pp) <= 1e-4

        t_r, _, _ = cjk_slot_batch(
            obs, xr, yr, sp, by, xp, 16.0, sx_arr, br_arr, nc_arr,
            grad2=g2, model=model, sigma_obs=0.06, sigma_pos=0.45, pen_n=0.15,
            box_mean_w=9, k_slot=6,
        )
        t_p, _, _ = cjk_slot_batch(
            obs, xr, yr, sp, by, xp, 16.0, sx_arr, br_arr, nc_arr,
            grad2=g2, model=model, sigma_obs=0.06, sigma_pos=0.45, pen_n=0.15,
            box_mean_w=9, k_slot=6, force_python=True,
        )
        assert float(np.max(np.abs(t_r - t_p))) <= 1e-4, (
            f"cjk_box_mean model={model} max_diff={float(np.max(np.abs(t_r - t_p)))}"
        )


def test_strided_gmm_exact_and_trailing_tail_parity_rust_vs_numpy():
    obs, xr, yr, sp, _g2, adv, by, xp, uni = _synth_problem(seed=71, n_c=8, n_rows=4, n_cols=9, m_frames=3)
    sx_arr = np.array([0, 4, 8, 12], dtype=np.int32)
    br_arr = np.array([12, 14, 12, 14], dtype=np.int32)
    r_rust = dp_batch_score(
        obs, xr, yr, sp, adv, by, xp, sx_arr, br_arr,
        model=MODEL_GMM_EXACT, pert_r=5, sigma_obs=0.08, q=2, char_unigram=uni, lm_weight=0.1,
    )
    r_py = dp_batch_score(
        obs, xr, yr, sp, adv, by, xp, sx_arr, br_arr,
        model=MODEL_GMM_EXACT, pert_r=5, sigma_obs=0.08, q=2, char_unigram=uni, lm_weight=0.1,
        force_python=True,
    )
    assert np.allclose(r_rust, r_py, rtol=1e-4, atol=1e-4), (
        f"strided GMM_EXACT dp_batch_score max_diff={float(np.max(np.abs(r_rust - r_py)))}"
    )

    kw = dict(
        model=MODEL_GMM_EXACT, pert_r=5, sigma_obs=0.08, q=2, k_keep=4,
        char_unigram=uni, lm_weight=0.1, top_k=8, max_len=12,
    )
    vw_r = dp_variable_width(obs, xr, yr, sp, adv, by, xp, 4, 12, **kw)
    vw_p = dp_variable_width(obs, xr, yr, sp, adv, by, xp, 4, 12, force_python=True, **kw)
    assert len(vw_r) == len(vw_p) and len(vw_r) > 0
    for (rt, rp, rs, rss), (pt, pp, ps, pss) in zip(vw_r, vw_p):
        assert rs == ps and rss == pss
        assert abs(rt - pt) <= 1e-4 and abs(rp - pp) <= 1e-4


def test_dp_trie_parity_rust_vs_numpy():
    from unmosaic.native import dp_trie_batch_score, dp_trie_variable_width

    obs, xr, yr, sp, g2, adv, by, xp, _uni = _synth_problem(seed=89, n_c=6, n_rows=3, n_cols=8, m_frames=2)
    # Build tiny weight-pushed CSR Trie over ids 0..4 with space_id=5
    # Words: [0,1] (cost=1.5), [0,2] (cost=2.0), [3,4] (cost=1.8), [0] (cost=2.5)
    # Nodes: 0(root), 1(0), 2(0,1), 3(0,2), 4(3), 5(3,4)
    trie = {
        "edge_off": np.array([0, 2, 4, 4, 4, 5, 5], dtype=np.int32),
        "edge_ch": np.array([0, 3, 1, 2, 4], dtype=np.int32),
        "edge_to": np.array([1, 4, 2, 3, 5], dtype=np.int32),
        "word_cost": np.array([-1.0, 2.5, 1.5, 2.0, -1.0, 1.8], dtype=np.float32),
        "min_cost": np.array([1.5, 1.5, 1.5, 2.0, 1.8, 1.8], dtype=np.float32),
        "space_id": 5,
        "n_nodes": 6,
        "n_words": 4,
    }
    sx_arr = np.array([-4, 0, 4], dtype=np.int32)
    br_arr = np.array([10, 12, 10], dtype=np.int32)
    cases = [
        (9, MODEL_EXACT, 0),
        (9, MODEL_CONTINUOUS_PSF, 0),
        (0, MODEL_EXACT, 0),
        (0, MODEL_GMM_EXACT, 2),
    ]
    for bw, model, pr in cases:
        xr_use = np.arange(-9, -9 + 8 * 9, 9, dtype=np.int32) if bw > 0 else xr
        kw = dict(grad2=g2, model=model, pert_r=pr, sigma_obs=0.07, sigma_pos=0.4, q=2, lm_scale=0.08, box_mean_w=bw, beam_k=24)
        sc_r = dp_trie_batch_score(obs, xr_use, yr, sp, adv, by, xp, sx_arr, br_arr, trie, **kw)
        sc_p = dp_trie_batch_score(obs, xr_use, yr, sp, adv, by, xp, sx_arr, br_arr, trie, force_python=True, **kw)
        assert np.allclose(sc_r, sc_p, rtol=1e-4, atol=1e-4), (
            f"trie batch bw={bw} model={model} r={sc_r} p={sc_p}"
        )
        vw_r = dp_trie_variable_width(obs, xr_use, yr, sp, adv, by, xp, 0, 12, trie, top_k=8, max_len=14, **kw)
        vw_p = dp_trie_variable_width(obs, xr_use, yr, sp, adv, by, xp, 0, 12, trie, top_k=8, max_len=14, force_python=True, **kw)
        assert len(vw_r) == len(vw_p), f"trie vw len bw={bw} model={model}: {len(vw_r)} vs {len(vw_p)}"
        for (rt, rp, rs, _), (pt, pp, ps, _) in zip(vw_r, vw_p):
            assert rs == ps, f"trie vw seq bw={bw} model={model}: {rs} vs {ps}"
            assert abs(rt - pt) <= 1e-4 and abs(rp - pp) <= 1e-4

    # Trailing blank column exercises active-ink min_end parity in both box_mean and point kernels.
    obs_pad = obs.copy()
    obs_pad[:, :, -1] = 0.0
    for bw in (9, 0):
        xr_use = np.arange(-9, -9 + 8 * 9, 9, dtype=np.int32) if bw > 0 else xr
        kw = dict(grad2=g2, model=MODEL_EXACT, pert_r=0, sigma_obs=0.07, sigma_pos=0.4, q=2, lm_scale=0.08, box_mean_w=bw, beam_k=24)
        sc_r = dp_trie_batch_score(obs_pad, xr_use, yr, sp, adv, by, xp, sx_arr, br_arr, trie, **kw)
        sc_p = dp_trie_batch_score(obs_pad, xr_use, yr, sp, adv, by, xp, sx_arr, br_arr, trie, force_python=True, **kw)
        assert np.allclose(sc_r, sc_p, rtol=1e-4, atol=1e-4), f"trailing blank bw={bw} r={sc_r} p={sc_p}"
