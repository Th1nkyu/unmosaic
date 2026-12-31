"""v1.0 integration tests for unified mixed CJK+ASCII lattice, alternating NativeGrid, cross-bubble grouping, and CLI flags."""

from __future__ import annotations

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


def _make_green_point_bubble(
    text: str,
    font_path: Path,
    *,
    size: int = 32,
    block: float = 10.0,
    x: float = 14.0,
    baseline: float = 40.0,
    width: int = 160,
    height: int = 58,
) -> np.ndarray:
    clean = render_line(
        text, font_path, size=size, width=width, height=height,
        x=x, baseline=baseline, advance=None, fg=0, bg=255, backend="freetype",
    )
    mos = apply_forward(
        clean,
        DegradationSpec(kind="point_sample", block_x=block, block_y=block, sample_dx=0.5, sample_dy=0.5),
    )
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([157.0, 242.0, 159.0], dtype=np.float32)
    ink = np.array([22.0, 22.0, 22.0], dtype=np.float32)
    return np.clip((1.0 - alpha[..., None]) * green[None, None, :] + alpha[..., None] * ink[None, None, :], 0, 255).astype(np.uint8)


def _make_alternating_point_bubble(text: str, font_path: Path, *, size: int = 40, b_lo: int = 16, b_hi: int = 18, scale: float = 45.0 / 64.0) -> np.ndarray:
    # Build crisp text on native pixel grid, point-sample alternating (b_lo, b_hi) blocks, then resize by scale.
    n_cols = 28
    n_rows = 7
    xs = [0]
    for c in range(n_cols):
        xs.append(xs[-1] + (b_lo if c % 2 == 0 else b_hi))
    ys = [0]
    for r in range(n_rows):
        ys.append(ys[-1] + (b_lo if r % 2 == 0 else b_hi))
    w_nat, h_nat = xs[-1], ys[-1]
    clean = render_line(
        text, font_path, size=size, width=w_nat, height=h_nat,
        x=float(b_lo + 4), baseline=float(ys[4] - 4), advance=None, fg=0, bg=255, backend="freetype",
    )
    mos = np.full((h_nat, w_nat), 255.0, dtype=np.float32)
    for r in range(n_rows):
        y0, y1 = ys[r], ys[r + 1]
        yc = (y0 + y1) // 2
        for c in range(n_cols):
            x0, x1 = xs[c], xs[c + 1]
            xc = (x0 + x1) // 2
            mos[y0:y1, x0:x1] = clean[yc, xc]
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([157.0, 242.0, 159.0], dtype=np.float32)
    ink = np.array([22.0, 22.0, 22.0], dtype=np.float32)
    rgb = np.clip((1.0 - alpha[..., None]) * green[None, None, :] + alpha[..., None] * ink[None, None, :], 0, 255).astype(np.uint8)
    out_w = max(1, int(round(w_nat * scale)))
    out_h = max(1, int(round(h_nat * scale)))
    return np.asarray(Image.fromarray(rgb).resize((out_w, out_h), Image.Resampling.BILINEAR), dtype=np.uint8)


def test_mixed_cjk_ascii_point_sample_lattice(tmp_path: Path):
    font = resolve_font("zh")
    truth = "明天3点"
    # Fine 6px point-sample gives crisp evidence for both full-width CJK and narrow digit '3'
    bub = _make_green_point_bubble(truth, font, size=30, block=6.0, x=10.0, baseline=38.0, width=140, height=54)
    canvas = np.full((86, 180, 3), 248, dtype=np.uint8)
    canvas[16:70, 20:160] = bub
    p = tmp_path / "mixed_3.png"
    Image.fromarray(canvas).save(p)

    rep = solve([p], lang="mixed", mode="auto", font=font, size=30)
    assert len(rep.regions) == 1
    reg = rep.regions[0]
    assert reg.engine in ("unmosaic.mixed_point", "unmosaic.mixed_perturbed", "unmosaic.cjk_point", "unmosaic.cjk_perturbed")
    # If mixed won, it must genuinely mix CJK and ASCII/digit
    if reg.engine.startswith("unmosaic.mixed_"):
        assert any(ord(c) > 127 for c in reg.best_text)
        assert any(ord(c) <= 127 for c in reg.best_text)
    assert reg.metrics.rmse / 255.0 < 0.08


def test_alternating_native_grid_bubble_lock_in_pipeline(tmp_path: Path):
    font = resolve_font("zh")
    bub = _make_alternating_point_bubble("4a7f2b90c1e5d836", font, size=40, b_lo=16, b_hi=18, scale=45.0 / 64.0)
    canvas = np.full((bub.shape[0] + 40, bub.shape[1] + 40, 3), 248, dtype=np.uint8)
    canvas[20 : 20 + bub.shape[0], 20 : 20 + bub.shape[1]] = bub
    p = tmp_path / "alt_16_18.png"
    Image.fromarray(canvas).save(p)

    rep = solve([p], charset="0123456789abcdef", font=font, mode="auto")
    assert len(rep.regions) == 1
    reg = rep.regions[0]
    assert any("native_grid=alt(" in n for n in reg.notes), f"expected alternating NativeGrid in notes={reg.notes}"
    assert reg.metrics.rmse / 255.0 < 0.05 or reg.escalated_to_stochastic


def test_cross_bubble_shared_calibration_and_split_guard(tmp_path: Path):
    zh_font = resolve_font("zh")
    b1 = _make_green_point_bubble("明天公园", zh_font, size=32, block=10.0, x=14.0, baseline=40.0, width=164, height=58)
    b2 = _make_green_point_bubble("今天你好", zh_font, size=32, block=10.0, x=14.0, baseline=40.0, width=164, height=58)
    canvas = np.full((200, 260, 3), 248, dtype=np.uint8)
    canvas[20:78, 40:204] = b1
    canvas[112:170, 40:204] = b2
    p = tmp_path / "two_shared.png"
    Image.fromarray(canvas).save(p)

    rep = solve([p], lang="auto", mode="auto", font=zh_font, block=10.0)
    assert len(rep.regions) == 2
    assert any("group_cal_shared=true" in n or "group_cal_split=true" in n for n in rep.regions[1].notes)


def test_cli_no_native_and_phys_gate_flags(tmp_path: Path):
    font = resolve_font("zh")
    bub = _make_green_point_bubble("a9f0", font, size=36, block=10.0, x=14.0, baseline=44.0, width=140, height=60)
    canvas = np.full((92, 180, 3), 248, dtype=np.uint8)
    canvas[16:76, 20:160] = bub
    p = tmp_path / "cli_v1.png"
    Image.fromarray(canvas).save(p)

    proc = subprocess.run(
        [
            str(VENV_PYTHON), "-m", "unmosaic.cli", "solve", str(p),
            "--charset", "0123456789abcdef",
            "--font", str(font),
            "--size", "36",
            "--phys-gate", "0.05",
            "--no-native",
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
    assert len(data["regions"]) == 1
    assert any("native_core=numpy" in n for n in data["regions"][0]["notes"])
    assert any("rescorer=null" in n for n in data["regions"][0]["notes"])


def _make_green_mean_bubble(
    text: str,
    font_path: Path,
    *,
    size: int = 34,
    block: float = 8.0,
    x: float = 14.0,
    baseline: float = 42.0,
    width: int = 160,
    height: int = 58,
) -> np.ndarray:
    clean = render_line(
        text, font_path, size=size, width=width, height=height,
        x=x, baseline=baseline, advance=None, fg=0, bg=255, backend="freetype",
    )
    mos = apply_forward(clean, DegradationSpec(kind="mean_srgb", block_x=block, block_y=block))
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([157.0, 242.0, 159.0], dtype=np.float32)
    ink = np.array([22.0, 22.0, 22.0], dtype=np.float32)
    return np.clip((1.0 - alpha[..., None]) * green[None, None, :] + alpha[..., None] * ink[None, None, :], 0, 255).astype(np.uint8)


def test_unmatched_mean_srgb_bubble_routes_to_rust_box_mean(tmp_path: Path, monkeypatch):
    import unmosaic.detect as detect_mod

    monkeypatch.setattr(detect_mod, "run_wechat_mosaic", lambda *a, **kw: {"ok": True, "rows": [{"status": "unmatched", "text": ""}]})
    zh_font = resolve_font("zh")
    bub = _make_green_mean_bubble("a9f0", zh_font, size=34, block=8.0, x=14.0, baseline=42.0, width=140, height=58)
    canvas = np.full((90, 180, 3), 248, dtype=np.uint8)
    canvas[16:74, 20:160] = bub
    p = tmp_path / "unmatched_mean_bubble.png"
    Image.fromarray(canvas).save(p)

    rep = solve([p], lang="auto", mode="auto", font=zh_font, size=34)
    assert len(rep.regions) == 1
    reg = rep.regions[0]
    assert reg.engine != "unpixel.mosaic"
    assert any(n.startswith("box_mean=") for n in reg.notes), f"notes={reg.notes}"
    assert reg.best_text != ""
    assert len(reg.honest_text) == len(reg.best_text)


def test_unpixel_empty_fallback_routes_to_rust_box_mean(tmp_path: Path, monkeypatch):
    import unmosaic.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "run_unpixel", lambda *a, **kw: {"ok": False, "best_guess": "", "top": [], "error": "timeout"})
    en_font = resolve_font("en", explicit="arial")
    clean = render_line("hello", en_font, size=36, width=140, height=56, x=16.0, baseline=42.0, advance=None, fg=0, bg=255, backend="freetype")
    mos = apply_forward(clean, DegradationSpec(kind="mean_srgb", block_x=8.0, block_y=8.0))
    p = tmp_path / "mean_en_fallback.png"
    Image.fromarray(np.clip(mos, 0, 255).astype(np.uint8)).save(p)

    rep = solve([p], lang="en", mode="mean_srgb", font=en_font, size=36, block=8.0)
    assert len(rep.regions) == 1
    reg = rep.regions[0]
    assert reg.engine != "unpixel.mosaic"
    assert "unpixel_fallback=box_mean_lattice" in reg.notes
    assert any(n.startswith("box_mean=") for n in reg.notes)
    assert reg.best_text != ""
