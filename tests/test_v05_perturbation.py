from pathlib import Path

import numpy as np
from PIL import Image

from unmosaic.kernel import apply_forward
from unmosaic.paths import FONTS_DIR, resolve_font
from unmosaic.pipeline import solve
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec
from unmosaic.stochastic import _is_subseq, solve_proportional_line


def _char_acc(pred: str, truth: str) -> float:
    from difflib import SequenceMatcher

    if not truth:
        return 1.0 if not pred else 0.0
    return max(
        sum(1 for a, b in zip(pred, truth) if a == b) / len(truth),
        SequenceMatcher(None, pred, truth).ratio(),
    )


def test_single_and_multiframe_micro_jitter_native_calibration_beats_deterministic():
    fp = FONTS_DIR / "MiSans-Regular.otf"
    if not fp.is_file():
        fp = resolve_font("zh")
    truth = "4a7f2b90c1e5d836"
    clean = render_line(
        truth, fp, size=42, width=440, height=90, x=24.0, baseline=60.0,
        advance=None, fg=0, bg=255, backend="freetype",
    )
    j_spec = DegradationSpec(
        kind="stochastic_point", block_x=10.0, block_y=10.0,
        jitter_radius=1.0, sample_dx=0.5, sample_dy=0.5,
    )

    f1 = [apply_forward(clean, j_spec, rng=np.random.default_rng(10))]
    res1, _ = solve_proportional_line(
        f1, j_spec, charset="0123456789abcdef", font_paths=[fp], size=42, beam_width=24,
    )
    assert res1.engine == "unmosaic.proportional_perturbed"
    assert res1.metrics.log_likelihood is not None
    assert _char_acc(res1.best_text, truth) >= 0.55, f"M=1 got {res1.best_text} vs {truth}"
    assert any(ch != "□" for ch in res1.honest_text), f"M=1 honest_text all blank: {res1.honest_text}"

    f3 = [apply_forward(clean, j_spec, rng=np.random.default_rng(10 + m)) for m in range(3)]
    res3, _ = solve_proportional_line(
        f3, j_spec, charset="0123456789abcdef", font_paths=[fp], size=42, beam_width=24,
    )
    assert res3.engine == "unmosaic.proportional_perturbed"
    assert _char_acc(res3.best_text, truth) >= 0.75, f"M=3 got {res3.best_text} vs {truth}"
    assert any(ch != "□" for ch in res3.honest_text), f"M=3 honest_text all blank: {res3.honest_text}"


def test_proportional_jittered_mean_and_pixel_scatter_obfuscation(tmp_path: Path):
    fp = FONTS_DIR / "MiSans-Regular.otf"
    if not fp.is_file():
        fp = resolve_font("zh")

    # 1. jittered_mean + noise
    truth_jm = "a9f0c3"
    clean_jm = render_line(
        truth_jm, fp, size=42, width=220, height=90, x=24.0, baseline=60.0,
        advance=None, fg=0, bg=255, backend="freetype",
    )
    jm_spec = DegradationSpec(kind="jittered_mean", block_x=8.0, block_y=8.0, jitter_radius=2.0, noise_std=4.0)
    jm_obs = [apply_forward(clean_jm, jm_spec, rng=np.random.default_rng(42 + m)) for m in range(3)]
    jm_paths = []
    for m, arr in enumerate(jm_obs):
        p = tmp_path / f"jm_{m}.png"
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(p)
        jm_paths.append(p)
    rep_jm = solve(jm_paths, mode="jittered_mean", font=fp, size=42, block=8.0, jitter=2.0, noise_std=4.0, charset="0123456789abcdef")
    r_jm = rep_jm.regions[0]
    assert r_jm.engine == "unmosaic.proportional_perturbed"
    best_jm = max(_char_acc(c.text, truth_jm) for c in r_jm.candidates)
    assert max(_char_acc(r_jm.best_text, truth_jm), best_jm) >= 0.60, f"jm got {r_jm.best_text} cands={[c.text for c in r_jm.candidates[:4]]}"

    # 2. pixel_scatter (frosted glass)
    truth_sc = "4a7f2b"
    clean_sc = render_line(
        truth_sc, fp, size=42, width=220, height=90, x=24.0, baseline=60.0,
        advance=None, fg=0, bg=255, backend="freetype",
    )
    sc_spec = DegradationSpec(kind="pixel_scatter", scatter_radius=2)
    sc_obs = apply_forward(clean_sc, sc_spec, rng=np.random.default_rng(77))
    p_sc = tmp_path / "scatter.png"
    Image.fromarray(np.clip(sc_obs, 0, 255).astype(np.uint8)).save(p_sc)
    rep_sc = solve([p_sc], mode="pixel_scatter", font=fp, size=42, scatter=2, charset="0123456789abcdef")
    r_sc = rep_sc.regions[0]
    assert r_sc.engine == "unmosaic.proportional_perturbed"
    best_sc = max(_char_acc(c.text, truth_sc) for c in r_sc.candidates)
    assert max(_char_acc(r_sc.best_text, truth_sc), best_sc) >= 0.60, f"scatter got {r_sc.best_text} cands={[c.text for c in r_sc.candidates[:4]]}"


def test_auto_mode_escalates_on_perturbed_point_sample_and_enforces_cross_line_constraints(tmp_path: Path):
    fp = FONTS_DIR / "MiSans-Regular.otf"
    if not fp.is_file():
        fp = resolve_font("zh")
    line1 = "a0b1c2d3e5f6789a0b1f"
    line2 = "4c9"
    w0, h0 = 758, 206
    bub = np.full((h0 - 33, w0 - 43), 255.0, dtype=np.float32)
    l1 = render_line(line1, fp, size=44, width=bub.shape[1], height=64, x=28.0, baseline=48.0, advance=None, fg=0, bg=255, backend="freetype")
    l2 = render_line(line2, fp, size=44, width=bub.shape[1], height=64, x=28.0, baseline=48.0, advance=None, fg=0, bg=255, backend="freetype")
    bub[16:80, :] = np.minimum(bub[16:80, :], l1)
    bub[88:152, :] = np.minimum(bub[88:152, :], l2)

    mos = apply_forward(
        bub,
        DegradationSpec(kind="stochastic_point", block_x=16.0, block_y=16.0, jitter_radius=1.0, sample_dx=0.5, sample_dy=0.5),
        rng=np.random.default_rng(99),
    )
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([149.0, 236.0, 105.0], dtype=np.float32)
    canvas = np.full((h0, w0, 3), 238, dtype=np.uint8)
    canvas[32 : h0 - 1, 41 : w0 - 2] = np.clip((1.0 - 0.9 * alpha[..., None]) * green[None, None, :], 0, 255).astype(np.uint8)
    scale = 15.21 / 16.0
    im = Image.fromarray(canvas).resize((int(round(w0 * scale)), int(round(h0 * scale))), Image.Resampling.NEAREST)
    p = tmp_path / "jitter_bubble.png"
    im.save(p)

    rep = solve(
        [p], lang="auto", mode="auto", font=fp, charset="0123456789abcdef",
        subseq="01f4", not_substr="01f4",
    )
    assert len(rep.regions) == 2
    assert any(r.escalated_to_stochastic for r in rep.regions), f"expected auto-escalation: notes={rep.notes} r0={rep.regions[0].notes}"
    joined = rep.regions[0].best_text + rep.regions[1].best_text
    assert _is_subseq("01f4", joined), f"joined={joined!r} missing subseq '01f4'"
    assert "01f4" not in joined, f"joined={joined!r} illegally contains '01f4'"
    assert any("joined_constraint=ok" in n for n in rep.notes), f"notes={rep.notes}"
    assert any(ch != "□" for ch in rep.regions[0].honest_text), f"all blank honest_text: {rep.regions[0].honest_text}"


def test_joint_multiline_font_reranking_picks_joint_winner(tmp_path: Path):
    fp = FONTS_DIR / "MiSans-Regular.otf"
    if not fp.is_file():
        fp = resolve_font("zh")
    line1 = "a1b2c3d4e5f60789a1b2c3"
    line2 = "a9f0"
    w0, h0 = 758, 206
    bub = np.full((h0 - 33, w0 - 43), 255.0, dtype=np.float32)
    l1 = render_line(line1, fp, size=44, width=bub.shape[1], height=64, x=28.0, baseline=48.0, advance=None, fg=0, bg=255, backend="freetype")
    l2 = render_line(line2, fp, size=44, width=bub.shape[1], height=64, x=28.0, baseline=48.0, advance=None, fg=0, bg=255, backend="freetype")
    bub[16:80, :] = np.minimum(bub[16:80, :], l1)
    bub[88:152, :] = np.minimum(bub[88:152, :], l2)
    mos = apply_forward(bub, DegradationSpec(kind="point_sample", block_x=16.0, block_y=16.0, sample_dx=0.5, sample_dy=0.5))
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([149.0, 236.0, 105.0], dtype=np.float32)
    canvas = np.full((h0, w0, 3), 238, dtype=np.uint8)
    canvas[32 : h0 - 1, 41 : w0 - 2] = np.clip((1.0 - 0.9 * alpha[..., None]) * green[None, None, :], 0, 255).astype(np.uint8)
    scale = 15.21 / 16.0
    im = Image.fromarray(canvas).resize((int(round(w0 * scale)), int(round(h0 * scale))), Image.Resampling.NEAREST)
    p = tmp_path / "joint_rerank.png"
    im.save(p)

    # Auto font bank search across all 68 fonts: joint L1+L2 re-rank must keep L2 clean (no Candara-like L2 blowup!)
    rep = solve([p], lang="auto", mode="auto", charset="0123456789abcdef")
    assert len(rep.regions) == 2
    assert rep.regions[0].metrics.rmse < 5.0, f"L1 rmse={rep.regions[0].metrics.rmse} notes={rep.regions[0].notes}"
    assert rep.regions[1].metrics.rmse < 8.0, f"L2 rmse={rep.regions[1].metrics.rmse} notes={rep.regions[1].notes}"
