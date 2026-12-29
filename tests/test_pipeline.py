from pathlib import Path

import numpy as np
from PIL import Image

from unmosaic.detect import probe_region_degradation
from unmosaic.kernel import apply_forward
from unmosaic.paths import UNPIXEL_DIR, WECHAT_MOSAIC_DIR, resolve_font
from unmosaic.pipeline import cross_script_score, solve, verify
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec


def test_probe_distinguishes_mosaic_blur_scatter():
    font = resolve_font("zh")
    clean = render_line("明天公园", font, size=40, width=184, height=56, x=12.0, baseline=44.0, advance=40.0, fg=0, bg=255, backend="freetype")

    mos = apply_forward(clean, DegradationSpec(kind="mean_srgb", block_x=8, block_y=8))
    blur = apply_forward(clean, DegradationSpec(kind="gaussian_blur", sigma_x=2.5, sigma_y=2.5))
    scat = apply_forward(clean, DegradationSpec(kind="pixel_scatter", scatter_radius=3), rng=np.random.default_rng(7))

    s_mos = probe_region_degradation(mos)
    s_blur = probe_region_degradation(blur)
    s_scat = probe_region_degradation(scat)

    assert s_mos.kind in ("mean_srgb", "jittered_mean")
    assert round(s_mos.block_x) == 8
    assert s_blur.kind == "gaussian_blur"
    assert s_blur.sigma_x > 0.5
    assert s_scat.kind == "pixel_scatter"


def test_auto_lang_does_not_hijack_english_with_cjk():
    # BIC-like complexity penalty keeps small Latin alphabet ahead when residuals tie
    en_score = cross_script_score(local_rmse=1.0, alphabet_size=27, blocks_per_char=4.0)
    zh_score = cross_script_score(local_rmse=0.8, alphabet_size=20992, blocks_per_char=4.0)
    assert en_score < zh_score

    # End-to-end on real unpixel fixture
    img = UNPIXEL_DIR / "testdata" / "fixtures" / "text_hello.png"
    report = solve([img], lang="auto", mode="auto", block=8)
    assert len(report.regions) >= 1
    assert report.regions[0].best_text == "hello"


def test_wechat_to_mosaic_lens_synergy_and_no_regression():
    img = WECHAT_MOSAIC_DIR / "tests" / "green.png"
    report = solve([img], lang="zh", mode="auto")
    assert len(report.regions) >= 1
    reg = report.regions[0]
    assert reg.best_text == "明天去公园"
    assert reg.phys_only_text != ""
    assert reg.honest_text != ""


def test_auto_escalation_to_stochastic_solver(tmp_path: Path):
    font = resolve_font("zh")
    truth = "明天公园"
    clean = render_line(truth, font, size=40, width=184, height=56, x=12.0, baseline=44.0, advance=40.0, fg=0, bg=255, backend="freetype")
    spec = DegradationSpec(kind="stochastic_point", block_x=10, block_y=10)
    obs = apply_forward(clean, spec, rng=np.random.default_rng(123))
    p = tmp_path / "随机 扰动.png"
    Image.fromarray(np.clip(obs, 0, 255).astype(np.uint8)).save(p)

    report = solve(
        [p],
        lang="zh",
        mode="stochastic_point",
        font=font,
        size=40,
        block=10,
        x=12.0,
        baseline=44.0,
        advance=40.0,
        count=4,
        alphabet="custom",
        extra_chars=truth + "今天昨天你好世界去吃饭下班电影",
    )
    assert len(report.regions) == 1
    reg = report.regions[0]
    assert reg.engine == "unmosaic.stochastic"
    assert len(reg.positions) == 4
    assert all(len(pos.credible_set_95) >= 1 for pos in reg.positions)


def test_true_auto_escalation_mode_auto_on_stochastic_zh(tmp_path: Path):
    font = resolve_font("zh")
    truth = "明天公园"
    clean = render_line(truth, font, size=40, width=184, height=56, x=12.0, baseline=44.0, advance=40.0, fg=0, bg=255, backend="freetype")
    spec = DegradationSpec(kind="stochastic_point", block_x=10, block_y=10)
    obs = apply_forward(clean, spec, rng=np.random.default_rng(123))
    p = tmp_path / "自动升级.png"
    Image.fromarray(np.clip(obs, 0, 255).astype(np.uint8)).save(p)

    report = solve(
        [p],
        lang="zh",
        mode="auto",
        font=font,
        size=40,
        block=10,
        x=12.0,
        baseline=44.0,
        advance=40.0,
        count=4,
        alphabet="custom",
        extra_chars=truth + "今天昨天你好世界去吃饭下班电影",
    )
    assert len(report.regions) == 1
    reg = report.regions[0]
    assert reg.engine == "unmosaic.stochastic"
    assert reg.escalated_to_stochastic is True


def test_verify_competing_chinese_and_blur_readings_with_diff(tmp_path: Path):
    font = resolve_font("zh")
    truth = "明天去公园"
    clean = render_line(truth, font, size=36, width=204, height=56, x=12.0, baseline=42.0, advance=36.0, fg=0, bg=255, backend="freetype")
    blur = apply_forward(clean, DegradationSpec(kind="gaussian_blur", sigma_x=2.5, sigma_y=2.5))
    img_path = tmp_path / "模糊 核对.png"
    diff_path = tmp_path / "差异 图.png"
    Image.fromarray(np.clip(blur, 0, 255).astype(np.uint8)).save(img_path)

    rep = verify(
        img_path,
        candidates=["明天去公园", "昨天去医院", "今天吃米饭"],
        mode="gaussian_blur",
        font=font,
        size=36,
        sigma=2.5,
        x=12.0,
        baseline=42.0,
        advance=36.0,
        diff_out=diff_path,
    )
    assert len(rep.regions) == 1
    assert rep.regions[0].best_text == truth
    assert rep.regions[0].metrics.rmse < 1.5
    assert diff_path.is_file() and diff_path.stat().st_size > 200
