from pathlib import Path

import numpy as np
from PIL import Image

from unmosaic.detect import detect_regions, find_bubble_interiors, probe_region_degradation
from unmosaic.kernel import apply_forward, to_luma
from unmosaic.lm import LanguageModel
from unmosaic.paths import UNPIXEL_DIR, WECHAT_MOSAIC_DIR, resolve_font
from unmosaic.pipeline import solve
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec


def _make_green_bubble_point_sample(
    text: str,
    font_path: Path,
    *,
    size: int = 36,
    block: float = 12.0,
    x: float = 20.0,
    baseline: float = 42.0,
    width: int = 200,
    height: int = 60,
    sample_dx: float = 0.5,
    sample_dy: float = 0.5,
) -> np.ndarray:
    clean = render_line(
        text, font_path, size=size, width=width, height=height,
        x=x, baseline=baseline, advance=None, fg=0, bg=255, backend="freetype",
    )
    mos = apply_forward(
        clean,
        DegradationSpec(kind="point_sample", block_x=block, block_y=block, sample_dx=sample_dx, sample_dy=sample_dy),
    )
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([157.0, 242.0, 159.0], dtype=np.float32)
    ink = np.array([22.0, 22.0, 22.0], dtype=np.float32)
    rgb = (1.0 - alpha[..., None]) * green[None, None, :] + alpha[..., None] * ink[None, None, :]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def test_zh_lm_loads_49k_bigrams_from_wechat_mosaic():
    lm = LanguageModel("zh")
    assert len(lm._zh_bigrams) >= 40000
    assert lm.bigram_logp("明", "天") > lm.bigram_logp("苯", "靶")
    assert lm.score_sequence("明天公园") > lm.score_sequence("苯靶鹅怠")


def test_detect_multiple_green_bubbles_and_point_sample_classification(tmp_path: Path):
    font = resolve_font("zh")
    canvas = np.full((220, 340, 3), 248, dtype=np.uint8)
    b1 = _make_green_bubble_point_sample("明天公园", font, size=34, block=12.0, width=168, height=58, x=12.0, baseline=42.0)
    b2 = _make_green_bubble_point_sample("今天你好", font, size=34, block=12.0, width=168, height=58, x=12.0, baseline=42.0)
    canvas[20:78, 150:318] = b1
    canvas[130:188, 22:190] = b2

    # Both bubbles occupy < 35% of the full frame combined
    bubbles = find_bubble_interiors(canvas)
    assert len(bubbles) == 2
    assert bubbles[0].x > 130 and bubbles[1].x < 40

    p = tmp_path / "two_green_point.png"
    Image.fromarray(canvas).save(p)
    regs = detect_regions(p)
    assert len(regs) == 2
    for box, spec, meta in regs:
        assert meta.get("bubble_cropped") is True
        assert spec.kind == "point_sample", f"expected point_sample, got {spec}"
        assert 10.5 <= spec.block_x <= 13.5
        assert 180 <= spec.bg <= 225
        assert box.w < 200 and box.h < 80

    # Zero regression: existing mean_srgb fixtures stay mean_srgb
    hello_sp = probe_region_degradation(to_luma(np.asarray(Image.open(UNPIXEL_DIR / "testdata/fixtures/text_hello.png").convert("RGB"))))
    wm_sp = probe_region_degradation(to_luma(np.asarray(Image.open(WECHAT_MOSAIC_DIR / "tests/green.png").convert("RGB"))[35:90, 40:260]))
    assert hello_sp.kind == "mean_srgb"
    assert wm_sp.kind == "mean_srgb"


def test_blind_auto_point_sample_cross_script_selects_cjk_and_latin_correctly(tmp_path: Path):
    zh_font = resolve_font("zh")
    en_font = resolve_font("en", explicit="arial")

    # 1. Chinese point_sample green bubble: blind auto must select CJK engine and attach Latin alt_script
    zh_bub = _make_green_bubble_point_sample("明天公园", zh_font, size=32, block=10.0, x=14.0, baseline=40.0, width=164, height=58)
    zh_canvas = np.full((90, 220, 3), 248, dtype=np.uint8)
    zh_canvas[16:74, 28:192] = zh_bub
    p_zh = tmp_path / "zh_point.png"
    Image.fromarray(zh_canvas).save(p_zh)

    rep_zh = solve([p_zh], lang="auto", mode="auto", font=zh_font)
    assert len(rep_zh.regions) == 1
    r_zh = rep_zh.regions[0]
    assert r_zh.engine in ("unmosaic.cjk_point", "unmosaic.cjk_perturbed"), f"expected CJK engine, got {r_zh.engine} alt={r_zh.alt_script_hypothesis}"
    assert r_zh.alt_script_hypothesis is not None
    assert r_zh.best_text == "明天公园" or sum(1 for a, b in zip(r_zh.best_text, "明天公园") if a == b) >= 2

    # 2. English point_sample: blind auto must keep Latin engine winning and recover most of "hello world"
    en_clean = render_line("hello", en_font, size=38, width=148, height=64, x=18.0, baseline=46.0, advance=None, fg=0, bg=255, backend="freetype")
    en_mos = apply_forward(en_clean, DegradationSpec(kind="point_sample", block_x=8.0, block_y=8.0, sample_dx=0.5, sample_dy=0.5))
    p_en = tmp_path / "en_point.png"
    Image.fromarray(np.clip(en_mos, 0, 255).astype(np.uint8)).save(p_en)

    rep_en = solve([p_en], lang="auto", mode="auto", font=en_font)
    assert len(rep_en.regions) == 1
    r_en = rep_en.regions[0]
    assert r_en.engine.startswith("unmosaic.proportional_"), f"expected Latin engine, got {r_en.engine} alt={r_en.alt_script_hypothesis}"
    assert r_en.alt_script_hypothesis is not None or (r_en.metrics.rmse / 255.0 <= 0.012 and any(n.startswith("en_word_trie=") for n in r_en.notes))
    assert "hello" in r_en.best_text or sum(1 for a, b in zip(r_en.best_text.strip(), "hello") if a == b) >= 3


def test_unpixel_fallback_crops_subregions_cleanly(tmp_path: Path):
    font = resolve_font("en", explicit="arial")
    canvas = np.full((150, 220), 255.0, dtype=np.float32)
    l1 = render_line("hello", font, size=32, width=140, height=48, x=16.0, baseline=36.0, advance=None, fg=0, bg=255, backend="freetype")
    l2 = render_line("world", font, size=32, width=140, height=48, x=16.0, baseline=36.0, advance=None, fg=0, bg=255, backend="freetype")
    canvas[12:60, 20:160] = np.minimum(canvas[12:60, 20:160], l1)
    canvas[88:136, 40:180] = np.minimum(canvas[88:136, 40:180], l2)
    mos = apply_forward(canvas, DegradationSpec(kind="mean_srgb", block_x=8.0, block_y=8.0))
    p = tmp_path / "two_mean.png"
    Image.fromarray(np.clip(mos, 0, 255).astype(np.uint8)).save(p)

    rep = solve([p], lang="en", mode="mean_srgb", font=font, block=8.0)
    assert len(rep.regions) == 2
    assert all(r.engine == "unmosaic.proportional_point" for r in rep.regions)
    assert any(r.best_text != "" for r in rep.regions)
