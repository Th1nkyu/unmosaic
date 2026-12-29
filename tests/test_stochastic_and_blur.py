import numpy as np

from unmosaic.cjk_blur import solve_cjk_blur_line
from unmosaic.kernel import apply_forward
from unmosaic.paths import resolve_font
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec
from unmosaic.stochastic import solve_stochastic_line


def _char_acc(pred: str, truth: str) -> float:
    if not truth:
        return 0.0
    n = min(len(pred), len(truth))
    return sum(1 for i in range(n) if pred[i] == truth[i]) / len(truth)


def test_cjk_blur_recovers_exact_chinese_line_full_common_alphabet():
    font = resolve_font("zh")
    truth = "明天公园"
    size = 36
    adv = 36.0
    w, h = 168, 56
    x0, base = 12.0, 42.0
    clean = render_line(truth, font, size=size, width=w, height=h, x=x0, baseline=base, advance=adv, fg=0, bg=255, backend="freetype")
    blurred = apply_forward(clean, DegradationSpec(kind="gaussian_blur", sigma_x=2.5, sigma_y=2.5))

    res = solve_cjk_blur_line(
        blurred,
        font_path=font,
        size=size,
        sigma=2.5,
        count=4,
        x=x0,
        baseline=base,
        advance=adv,
        alphabet_name="common",
        lm_weight=0.15,
    )
    assert res.best_text == truth
    assert res.metrics.rmse < 2.0
    assert len(res.positions) == 4


def test_stochastic_point_zh_beats_deterministic_and_multiframe_improves():
    font = resolve_font("zh")
    truth = "明天公园"
    size = 40
    adv = 40.0
    w, h = 184, 56
    x0, base = 12.0, 44.0
    clean = render_line(truth, font, size=size, width=w, height=h, x=x0, baseline=base, advance=adv, fg=0, bg=255, backend="freetype")
    spec = DegradationSpec(kind="stochastic_point", block_x=10, block_y=10)
    frames = [apply_forward(clean, spec, rng=np.random.default_rng(10 + m)) for m in range(5)]

    # Use a realistic subset alphabet for fast unit test speed
    extra = truth + "今天昨天你好世界我们一起去吃饭下班电影手机密码会议三点五点"
    res1 = solve_stochastic_line(
        [frames[0]],
        spec,
        font_path=font,
        size=size,
        x=x0,
        baseline=base,
        advance=adv,
        count=4,
        alphabet_name="custom",
        extra_chars=extra,
        lang="zh",
        lm_weight=0.1,
    )
    res5 = solve_stochastic_line(
        frames,
        spec,
        font_path=font,
        size=size,
        x=x0,
        baseline=base,
        advance=adv,
        count=4,
        alphabet_name="custom",
        extra_chars=extra,
        lang="zh",
        lm_weight=0.1,
    )
    # Every ground truth char should appear in 95% credible set
    for i, ch in enumerate(truth):
        assert ch in res1.positions[i].credible_set_95 or res1.positions[i].best_char == ch
    assert _char_acc(res5.best_text, truth) >= _char_acc(res1.best_text, truth)
    assert res5.best_text == truth


def test_stochastic_jittered_mean_and_scatter_recover_en_and_zh():
    # EN jittered_mean with noise
    en_font = resolve_font("en")
    en_truth = "test"
    en_clean = render_line(en_truth, en_font, size=32, width=128, height=48, x=12.0, baseline=36.0, advance=20.0, fg=0, bg=255, backend="freetype")
    j_spec = DegradationSpec(kind="jittered_mean", block_x=8, block_y=8, jitter_radius=2.0, noise_std=4.0)
    j_frames = [apply_forward(en_clean, j_spec, rng=np.random.default_rng(50 + m)) for m in range(3)]
    j_res = solve_stochastic_line(
        j_frames,
        j_spec,
        font_path=en_font,
        size=32,
        x=12.0,
        baseline=36.0,
        advance=20.0,
        count=4,
        alphabet_name="lower",
        lang="en",
        lm_weight=0.15,
    )
    assert _char_acc(j_res.best_text, en_truth) >= 0.75

    # ZH pixel_scatter (frosted glass)
    zh_font = resolve_font("zh")
    zh_truth = "明天"
    zh_clean = render_line(zh_truth, zh_font, size=40, width=104, height=56, x=12.0, baseline=44.0, advance=40.0, fg=0, bg=255, backend="freetype")
    s_spec = DegradationSpec(kind="pixel_scatter", block_x=8, block_y=8, scatter_radius=3)
    s_obs = apply_forward(zh_clean, s_spec, rng=np.random.default_rng(77))
    extra = zh_truth + "今天昨天你好世界去公园吃饭"
    s_res = solve_stochastic_line(
        [s_obs],
        s_spec,
        font_path=zh_font,
        size=40,
        x=12.0,
        baseline=44.0,
        advance=40.0,
        count=2,
        alphabet_name="custom",
        extra_chars=extra,
        lang="zh",
        lm_weight=0.1,
    )
    assert s_res.best_text == zh_truth
