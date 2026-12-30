import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from unmosaic.detect import detect_regions
from unmosaic.kernel import apply_forward
from unmosaic.paths import UNPIXEL_DIR, VENV_PYTHON, WECHAT_MOSAIC_DIR, resolve_font, utf8_env
from unmosaic.pipeline import solve
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec
from unmosaic.stochastic import solve_proportional_line


def _make_2line_green_bubble_hex(path: Path, line1: str, line2: str, *, scale: float = 15.21 / 16.0) -> Path:
    """Create a realistic gray-bordered WeChat green-bubble 2-line rescaled point-sample hex PNG."""
    zh_font = resolve_font("zh")
    w0, h0 = 758, 206
    canvas = np.full((h0, w0, 3), 238, dtype=np.uint8)
    # Bubble area (green #95EC69 -> RGB 149, 236, 105)
    bx0, by0, bx1, by1 = 41, 32, 756, 205
    bub_luma = np.full((by1 - by0, bx1 - bx0), 255.0, dtype=np.float32)

    l1_arr = render_line(line1, zh_font, size=44, width=bub_luma.shape[1], height=64, x=28.0, baseline=48.0, advance=None, fg=0, bg=255, backend="freetype")
    l2_arr = render_line(line2, zh_font, size=44, width=bub_luma.shape[1], height=64, x=28.0, baseline=48.0, advance=None, fg=0, bg=255, backend="freetype")
    bub_luma[16:80, :] = np.minimum(bub_luma[16:80, :], l1_arr)
    bub_luma[88:152, :] = np.minimum(bub_luma[88:152, :], l2_arr)

    # Point sample on exact 16x16 grid at block center (0.5, 0.5)
    mos = apply_forward(bub_luma, DegradationSpec(kind="point_sample", block_x=16.0, block_y=16.0, sample_dx=0.5, sample_dy=0.5))
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([149.0, 236.0, 105.0], dtype=np.float32)
    bub_rgb = np.clip((1.0 - alpha[..., None]) * green[None, None, :], 0, 255).astype(np.uint8)
    canvas[by0:by1, bx0:bx1] = bub_rgb

    im = Image.fromarray(canvas)
    new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
    im = im.resize((new_w, new_h), Image.Resampling.NEAREST)
    im.save(path)
    return path


def test_bubble_autocrop_float_grid_multiline_and_point_sample_detection(tmp_path: Path):
    p = _make_2line_green_bubble_hex(tmp_path / "bubble_hex.png", "a1b2c3d4e5f60789a1b2c3d4", "a9f0")
    regions = detect_regions(p)
    assert len(regions) == 2, f"Expected 2 lines, got {len(regions)}: {regions}"
    b1, s1, _ = regions[0]
    b2, s2, _ = regions[1]
    # Cropped inside green bubble, NOT full image
    im_w, im_h = Image.open(p).size
    assert b1.w < im_w and b1.h < im_h
    assert b2.y > b1.y
    assert s1.kind == "point_sample"
    assert s2.kind == "point_sample"
    assert abs(s1.block_x - 15.21) < 0.35
    assert abs(s1.block_y - 15.21) < 0.35
    assert 180 <= s1.bg <= 210


def test_proportional_point_sample_and_multiframe_stochastic_hex():
    font = resolve_font("zh")
    truth = "a9f0"
    clean = render_line(truth, font, size=42, width=160, height=90, x=24.0, baseline=60.0, advance=None, fg=0, bg=255, backend="freetype")

    # Deterministic point sample (10px blocks, offset 0.3 so all 4 glyphs leave visible ink)
    pt_spec = DegradationSpec(kind="point_sample", block_x=10.0, block_y=10.0, sample_dx=0.3, sample_dy=0.5)
    pt_obs = apply_forward(clean, pt_spec)
    res_pt, cal = solve_proportional_line(
        [pt_obs], pt_spec, charset="0123456789abcdef", font_paths=[font], size=42, beam_width=32,
    )
    assert res_pt.engine == "unmosaic.proportional_point"
    assert res_pt.best_text == truth or any(c.text == truth for c in res_pt.candidates)
    assert any("obs_bits=" in n for n in res_pt.notes)
    assert cal["size"] == 42

    # Multi-frame M=6 stochastic_point (separate block size -> calibrate independently)
    st_spec = DegradationSpec(kind="stochastic_point", block_x=12.0, block_y=12.0)
    frames = [apply_forward(clean, st_spec, rng=np.random.default_rng(100 + m)) for m in range(6)]
    res_st, _ = solve_proportional_line(
        frames, st_spec, charset="0123456789abcdef", font_paths=[font], size=42, beam_width=24,
    )
    assert res_st.engine == "unmosaic.proportional_stochastic"
    acc = sum(1 for a, b in zip(res_st.best_text, truth) if a == b) / len(truth)
    assert acc >= 0.50 or any(c.text == truth for c in res_st.candidates)


def test_cli_solve_charset_multiline_json_and_zero_regression(tmp_path: Path):
    p = _make_2line_green_bubble_hex(tmp_path / "cli_hex.png", "a1b2c3d4e5f60789a1b2c3d4", "a9f0")
    proc = subprocess.run(
        [str(VENV_PYTHON), "-m", "unmosaic.cli", "solve", str(p), "--charset", "0123456789abcdef", "--format", "json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=utf8_env(),
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert len(data["regions"]) == 2
    allowed = set("0123456789abcdef□")
    for reg in data["regions"]:
        assert set(reg["honest_text"]).issubset(allowed)
        assert any("obs_bits=" in n for n in reg["notes"])

    # Zero regression on classic upstream fixtures
    en_rep = solve([UNPIXEL_DIR / "testdata" / "fixtures" / "text_hello.png"], lang="auto", mode="auto", block=8)
    assert en_rep.regions[0].best_text == "hello"
    zh_rep = solve([WECHAT_MOSAIC_DIR / "tests" / "green.png"], lang="zh", mode="auto")
    assert zh_rep.regions[0].best_text == "明天去公园"
