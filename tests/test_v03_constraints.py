import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from unmosaic.kernel import apply_forward
from unmosaic.paths import VENV_PYTHON, resolve_font, utf8_env
from unmosaic.pipeline import solve
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec
from unmosaic.stochastic import _is_subseq, solve_proportional_line


def _make_2line_green_bubble_hex(path: Path, line1: str, line2: str, *, scale: float = 15.21 / 16.0) -> Path:
    """Create a gray-bordered WeChat green-bubble 2-line rescaled point-sample hex PNG."""
    zh_font = resolve_font("zh")
    w0, h0 = 758, 206
    canvas = np.full((h0, w0, 3), 238, dtype=np.uint8)
    bx0, by0, bx1, by1 = 41, 32, 756, 205
    bub_luma = np.full((by1 - by0, bx1 - bx0), 255.0, dtype=np.float32)

    l1_arr = render_line(line1, zh_font, size=44, width=bub_luma.shape[1], height=64, x=28.0, baseline=48.0, advance=None, fg=0, bg=255, backend="freetype")
    l2_arr = render_line(line2, zh_font, size=44, width=bub_luma.shape[1], height=64, x=28.0, baseline=48.0, advance=None, fg=0, bg=255, backend="freetype")
    bub_luma[16:80, :] = np.minimum(bub_luma[16:80, :], l1_arr)
    bub_luma[88:152, :] = np.minimum(bub_luma[88:152, :], l2_arr)

    mos = apply_forward(bub_luma, DegradationSpec(kind="point_sample", block_x=16.0, block_y=16.0, sample_dx=0.5, sample_dy=0.5))
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([149.0, 236.0, 105.0], dtype=np.float32)
    bub_rgb = np.clip((1.0 - alpha[..., None]) * green[None, None, :], 0, 255).astype(np.uint8)
    canvas[by0:by1, bx0:bx1] = bub_rgb

    im = Image.fromarray(canvas)
    im = im.resize((int(round(w0 * scale)), int(round(h0 * scale))), Image.Resampling.NEAREST)
    im.save(path)
    return path


def test_subseq_and_not_substr_single_line_dp():
    font = resolve_font("zh")
    pt_spec = DegradationSpec(kind="point_sample", block_x=10.0, block_y=10.0, sample_dx=0.3, sample_dy=0.5)

    # Case 1: valid non-substring subsequence "a0b1f4c"
    truth_ok = "a0b1f4c"
    clean_ok = render_line(truth_ok, font, size=42, width=220, height=90, x=24.0, baseline=60.0, advance=None, fg=0, bg=255, backend="freetype")
    obs_ok = apply_forward(clean_ok, pt_spec)
    res_ok, _ = solve_proportional_line(
        [obs_ok], pt_spec, charset="0123456789abcdef", font_paths=[font], size=42, beam_width=32,
        subseq="01f4", not_substr="01f4",
    )
    assert _is_subseq("01f4", res_ok.best_text)
    assert "01f4" not in res_ok.best_text
    assert res_ok.best_text == truth_ok or any(c.text == truth_ok for c in res_ok.candidates)
    assert res_ok.metrics.rmse < 1.0 or any(c.text == truth_ok for c in res_ok.candidates)

    # Case 2: rendered string contains forbidden substring "01f4" -> solver must exclude it
    clean_forb = render_line("a01f4c", font, size=42, width=200, height=90, x=24.0, baseline=60.0, advance=None, fg=0, bg=255, backend="freetype")
    obs_forb = apply_forward(clean_forb, pt_spec)
    res_forb, _ = solve_proportional_line(
        [obs_forb], pt_spec, charset="0123456789abcdef", font_paths=[font], size=42, beam_width=32,
        not_substr="01f4",
    )
    assert res_forb.best_text
    assert "01f4" not in res_forb.best_text
    assert all("01f4" not in c.text for c in res_forb.candidates)


def test_multiline_cross_wrap_subseq_and_boundary_not_substr(tmp_path: Path):
    p = _make_2line_green_bubble_hex(
        tmp_path / "wrap_hex.png",
        "a0b1c2d3e5f6789a0b1f",
        "4c9",
    )
    rep = solve(
        [p],
        lang="auto",
        mode="auto",
        charset="0123456789abcdef",
        subseq="01f4",
        not_substr="01f4",
    )
    assert len(rep.regions) == 2
    joined = rep.regions[0].best_text + rep.regions[1].best_text
    assert _is_subseq("01f4", joined), f"joined={joined!r} missing subseq '01f4'"
    assert "01f4" not in joined, f"joined={joined!r} illegally contains substr '01f4'"
    assert any("joined_constraint=ok" in n for n in rep.notes)


def test_cli_solve_subseq_not_substr_json(tmp_path: Path):
    p = _make_2line_green_bubble_hex(tmp_path / "cli_v03.png", "a0b1c2d3e5f6789a1b2c3d4f", "49a")
    proc = subprocess.run(
        [
            str(VENV_PYTHON), "-m", "unmosaic.cli", "solve", str(p),
            "--charset", "0123456789abcdef",
            "--subseq", "01f4",
            "--not-substr", "01f4",
            "--format", "json",
        ],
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
    joined = data["regions"][0]["best_text"] + data["regions"][1]["best_text"]
    assert _is_subseq("01f4", joined), f"joined={joined!r}"
    assert "01f4" not in joined, f"joined={joined!r}"
    assert any("joined_constraint=ok" in n for n in data["notes"])
