"""v1.0 integration tests for unified mixed CJK+ASCII lattice, alternating NativeGrid, cross-bubble grouping, and CLI flags."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from unmosaic.kernel import apply_forward
from unmosaic.paths import FONTS_DIR, VENV_PYTHON, resolve_font, utf8_env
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
    assert any("native_core=rust" in n for n in data["regions"][0]["notes"])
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


def test_unmatched_mean_srgb_bubble_routes_to_rust_box_mean(tmp_path: Path):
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


def test_unpixel_empty_fallback_routes_to_rust_box_mean(tmp_path: Path):
    en_font = resolve_font("en", explicit="arial")
    clean = render_line("hello", en_font, size=36, width=140, height=56, x=16.0, baseline=42.0, advance=None, fg=0, bg=255, backend="freetype")
    mos = apply_forward(clean, DegradationSpec(kind="mean_srgb", block_x=8.0, block_y=8.0))
    p = tmp_path / "mean_en_fallback.png"
    Image.fromarray(np.clip(mos, 0, 255).astype(np.uint8)).save(p)

    rep = solve([p], lang="en", mode="mean_srgb", font=en_font, size=36, block=8.0)
    assert len(rep.regions) == 1
    reg = rep.regions[0]
    assert reg.engine != "unpixel.mosaic"
    assert any(n.startswith("box_mean=") for n in reg.notes)
    assert reg.best_text != ""


def test_mean_srgb_9px_small_font_no_alpha_inflation_and_honest_cjk_mask(tmp_path: Path):
    from unmosaic.detect import probe_region_degradation

    zh_font = resolve_font("zh")
    truth = "明天去公园吃饭"
    # Small 12px CJK text on a 9x9 mean_srgb green bubble (RGB=[157,242,159], ink=[22,22,22])
    clean = render_line(truth, zh_font, size=12, width=162, height=36, x=18.0, baseline=24.0, advance=None, fg=0, bg=255, backend="freetype")
    mos = apply_forward(clean, DegradationSpec(kind="mean_srgb", block_x=9.0, block_y=9.0))
    alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
    green = np.array([157.0, 242.0, 159.0], dtype=np.float32)
    ink = np.array([22.0, 22.0, 22.0], dtype=np.float32)
    bub = np.clip((1.0 - alpha[..., None]) * green[None, None, :] + alpha[..., None] * ink[None, None, :], 0, 255).astype(np.uint8)
    canvas = np.full((72, 200, 3), 248, dtype=np.uint8)
    canvas[18:54, 18:180] = bub

    # 1. probe_region_degradation must recover dark neutral ink, NOT diluted min_luma (~140+)
    sp = probe_region_degradation(bub)
    assert sp.kind == "mean_srgb"
    assert sp.fg <= 35, f"expected fg<=35, got {sp.fg}"

    # 2. Full solve must find small font (10..14px) with low alpha_rmse and honestly mask ambiguous slots
    p = tmp_path / "mean9_cjk_small.png"
    Image.fromarray(canvas).save(p)
    rep = solve([p], lang="zh", mode="auto", font=zh_font)
    assert len(rep.regions) == 1
    reg = rep.regions[0]
    assert reg.metrics.rmse / 255.0 < 0.06, f"rmse={reg.metrics.rmse} notes={reg.notes}"
    assert reg.honest_text.count("□") >= max(1, len(reg.honest_text) // 2), f"expected honest masking, got {reg.honest_text!r} tied={[pos.tied_best for pos in reg.positions]}"
    assert max(pos.tied_best for pos in reg.positions) > 10


def test_variable_width_prefix_collapse_audit_honest_mask():
    from unmosaic.lattice import _audit_variable_width_positions
    from unmosaic.native import MODEL_EXACT
    from unmosaic.raster import render_sprite_bank
    from unmosaic.schema import PositionInfo

    en_font = resolve_font("en", explicit="arial")
    cs = "0123456789abcdef"
    sp, adv, g2, hg, wg, by_g, xp_g = render_sprite_bank(en_font, 18.0, cs, box_mean=(9, 9))
    # Construct a heavily diluted/ambiguous 1-row observation where all digits look similar
    obs = np.full((1, 3, 6), 0.15, dtype=np.float32)
    xr = np.array([-9, 0, 9, 18, 27, 36], dtype=np.int32)
    yr = np.array([-9, 0, 9], dtype=np.int32)
    # Pretend K-best sequence posterior collapsed to prob=1.0 (is_uncertain=False) on every char
    collapsed = [
        PositionInfo(index=i, best_char=ch, phys_char=ch, display_char=ch, tied_best=1, local_gap=10.0, is_uncertain=False)
        for i, ch in enumerate("aaaa")
    ]
    audited, honest = _audit_variable_width_positions(
        "aaaa", collapsed, obs, xr, yr, sp, adv, g2, by_g, xp_g, cs, 0, 12,
        model=MODEL_EXACT, pert_r=0, sigma_obs=0.05, sigma_pos=0.0,
    )
    assert "□" in honest, f"expected audit to mask collapsed prefix positions, got {honest!r}"
    assert any(p.tied_best > 1 for p in audited)


def test_unique_width_audit_and_overdispersion_tempering():
    from unmosaic.lattice import _audit_variable_width_positions, _merge_cjk_slot_and_seq_positions
    from unmosaic.native import MODEL_CONTINUOUS_PSF
    from unmosaic.raster import render_sprite_bank
    from unmosaic.schema import PositionInfo, SlotCandidate

    # 1. Unique-width proportional chars ('l', 'w') must still be audited against >=4 nearest-width neighbors
    en_font = resolve_font("en", explicit="arial")
    cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
    sp, adv, g2, hg, wg, by_g, xp_g = render_sprite_bank(en_font, 24.0, cs, compute_grad2=True)
    obs = np.full((1, 3, 6), 0.25, dtype=np.float32)
    xr = np.array([-8, 0, 8, 16, 24, 32], dtype=np.int32)
    yr = np.array([-8, 0, 8], dtype=np.int32)
    collapsed = [
        PositionInfo(
            index=i, best_char=ch, phys_char=ch, display_char=ch, tied_best=1, local_gap=20.0,
            is_uncertain=False, top=[SlotCandidate(char=ch, score=0.0, prob=1.0)],
        )
        for i, ch in enumerate("lw")
    ]
    audited, honest = _audit_variable_width_positions(
        "lw", collapsed, obs, xr, yr, sp, adv, g2, by_g, xp_g, cs, 0, 16,
        model=MODEL_CONTINUOUS_PSF, pert_r=0, sigma_obs=0.05, sigma_pos=0.5, excess_nll=2.0,
    )
    assert len(audited[0].top) >= 4 and len(audited[1].top) >= 4
    assert honest == "□□"

    # 2. Overdispersion tempering masks false-confident CJK slot when excess_nll=2.0, preserves when excess_nll=0.0
    cjk_cs = "甲乙丙丁"
    ranked = [{"text": "甲", "phys_cost": 0.0, "total_cost": 0.0, "prob": 1.0}]
    slot_costs = [np.array([0.0, 4.0, 5.5, 6.5], dtype=np.float64)]
    pos_clean, honest_clean = _merge_cjk_slot_and_seq_positions(
        "甲", "甲", ranked, slot_costs, cjk_cs, MODEL_CONTINUOUS_PSF, 0.05, excess_nll=0.0,
    )
    pos_mis, honest_mis = _merge_cjk_slot_and_seq_positions(
        "甲", "甲", ranked, slot_costs, cjk_cs, MODEL_CONTINUOUS_PSF, 0.05, excess_nll=2.0,
    )
    assert honest_clean == "甲" and not pos_clean[0].is_uncertain
    assert honest_mis == "□" and pos_mis[0].is_uncertain and pos_mis[0].tied_best > 1


def test_mean_srgb_cross_block_superposition_end_to_end(tmp_path: Path):
    import re
    from unmosaic.grid import extract_active_alpha_grids

    green = np.array([157.0, 242.0, 159.0], dtype=np.float32)
    ink = np.array([22.0, 22.0, 22.0], dtype=np.float32)
    en_f = resolve_font("en", explicit="arial")
    zh_f = resolve_font("zh")

    cases = [
        ("EN-arial-28px-b8", "hello world", en_f, 28, 8, "en", "exact"),
        ("EN-arial-18px-b8", "hello world", en_f, 18, 8, "en", "exact"),
        ("EN-arial-14px-b9", "hello world", en_f, 14, 9, "en", "prefix9"),
        ("CJK-msyh-28px-b8", "明天去公园", zh_f, 28, 8, "zh", "exact"),
        ("CJK-msyh-16px-b9", "明天去公园", zh_f, 16, 9, "zh", "exact"),
    ]
    for label, truth, fp, sz, bx, lang, check in cases:
        h, w = max(48, sz * 2 + 16), max(220, int(len(truth) * sz * 1.1) + 48)
        clean = render_line(truth, fp, size=sz, width=w, height=h, x=18.0, baseline=float(int(h * 0.68)), fg=0, bg=255)
        mos = apply_forward(clean, DegradationSpec(kind="mean_srgb", block_x=float(bx), block_y=float(bx)))
        alpha = np.clip((255.0 - mos) / 255.0, 0.0, 1.0)
        bub = np.clip((1.0 - alpha[..., None]) * green + alpha[..., None] * ink, 0, 255).astype(np.uint8)
        canvas = np.full((h + 40, w + 40, 3), 248, dtype=np.uint8)
        canvas[20 : 20 + h, 20 : 20 + w] = bub
        p = tmp_path / f"{label}.png"
        Image.fromarray(canvas).save(p)

        rep = solve([p], lang=lang, mode="auto", font=fp)
        assert len(rep.regions) == 1, f"{label}: got {len(rep.regions)} regions"
        reg = rep.regions[0]
        m_sz = next((int(round(float(n.split("=", 1)[1]))) for n in reg.notes if n.startswith("size=")), -1)
        alpha_rmse = reg.metrics.rmse / 255.0
        assert m_sz == sz, f"{label}: expected size={sz}, got {m_sz}, best={reg.best_text!r} notes={reg.notes}"
        assert alpha_rmse < 0.005, f"{label}: alpha_rmse={alpha_rmse:.4f} best={reg.best_text!r} notes={reg.notes}"
        if check == "exact":
            assert reg.best_text.strip() == truth, f"{label}: got {reg.best_text!r} expected {truth!r}"
        else:
            bt = reg.best_text.strip()
            matches = sum(1 for a, b in zip(bt, truth) if a == b)
            assert matches >= 9, f"{label}: got {bt!r} expected {truth!r} ({matches}/{len(truth)})"

        # Whole-line RMSE integrity check against real render_line + mean_srgb forward model
        m_sx = next((float(n.split("=", 1)[1]) for n in reg.notes if n.startswith("sx0=")), 0.0)
        m_br = next((float(n.split("=", 1)[1]) for n in reg.notes if n.startswith("base_rel=")), 0.0)
        bx_s = re.search(r"(\d+)x(\d+)", next(n for n in reg.notes if n.startswith("box_mean=")))
        assert bx_s is not None and int(bx_s.group(1)) == bx
        sp_det = DegradationSpec(kind="mean_srgb", block_x=float(bx), block_y=float(bx))
        obs_a, xs_rel, ys_rel, _, _ = extract_active_alpha_grids([bub], sp_det)
        oa = obs_a[0]
        pad = bx * 4
        # Place reported text with first active grid center at pad + m_sx, baseline at pad + m_br
        x_start = float(pad)
        y_base = float(pad + m_br)
        c_w = max(w + pad * 2, int(pad + len(reg.best_text) * m_sz * 1.3 + pad))
        c_h = max(h + pad * 2, int(pad + m_sz * 2 + pad))
        c_full = render_line(
            reg.best_text, fp, size=m_sz, width=c_w, height=c_h,
            x=x_start, baseline=y_base, fg=0, bg=255,
        )
        m_full = apply_forward(c_full, sp_det)
        a_full = np.clip((255.0 - m_full) / 255.0, 0.0, 1.0)
        ys_samp = np.clip(pad + int(round(m_sx * 0)) + ys_rel, 0, c_h - 1)
        xs_samp = np.clip(pad + int(round(m_sx)) + xs_rel, 0, c_w - 1)
        # Re-align block grid phase to exact (x_start, y_base) using floor block box
        pred_real = np.zeros_like(oa)
        hl, hr = bx // 2, bx - bx // 2
        for ri, yr in enumerate(ys_rel):
            yc = int(pad + yr)
            for ki, xr in enumerate(xs_rel):
                xc = int(pad + int(round(m_sx)) + xr)
                y0, y1 = max(0, yc - hl), min(c_h, yc + hr)
                x0, x1 = max(0, xc - hl), min(c_w, xc + hr)
                if y1 > y0 and x1 > x0:
                    pred_real[ri, ki] = float(np.mean(np.clip((255.0 - c_full[y0:y1, x0:x1]) / 255.0, 0.0, 1.0)))
        real_alpha_rmse = float(np.sqrt(np.mean((pred_real - oa) ** 2)))
        assert abs(real_alpha_rmse - alpha_rmse) < 0.005, (
            f"{label}: real_alpha_rmse={real_alpha_rmse:.4f} != reported={alpha_rmse:.4f}"
        )
        _ = (a_full, ys_samp, xs_samp)


def test_proportional_en_gaussian_blur_fast():
    import time
    from unmosaic.lattice import solve_proportional_lattice

    en_font = FONTS_DIR / "arial.ttf"
    if not en_font.is_file():
        en_font = resolve_font("en")
    clean = render_line("hello world", en_font, size=28, width=180, height=48, x=12.0, baseline=34.0, fg=0, bg=255, backend="freetype")
    spec = DegradationSpec(kind="gaussian_blur", sigma_x=2.5, sigma_y=2.5, fg=0, bg=255)
    blurred = apply_forward(clean, spec)

    t0 = time.perf_counter()
    reg, _ = solve_proportional_lattice(
        [blurred], spec, charset="abcdefghijklmnopqrstuvwxyz ", font_paths=[en_font], size=28, lang="en", lm_weight=0.2,
    )
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"EN blur too slow: {dt:.2f}s"
    assert any(n.startswith("en_word_trie=") for n in reg.notes), f"expected Trie blur decode, notes={reg.notes}"
    assert reg.best_text == "hello world", f"got {reg.best_text!r}"
    assert reg.metrics.rmse / 255.0 < 0.01


def test_cjk_msyh_12px_b9_selects_size_12_and_honest_masks():
    from unmosaic.lattice import solve_cjk_or_mixed_lattice

    zh_font = FONTS_DIR / "msyh.ttc"
    if not zh_font.is_file():
        zh_font = resolve_font("zh")
    clean = render_line("明天去公园", zh_font, size=12, width=100, height=28, x=14.0, baseline=20.0, fg=20, bg=245, backend="freetype")
    spec = DegradationSpec(kind="mean_srgb", block_x=9.0, block_y=9.0, fg=20, bg=245)
    obs = apply_forward(clean, spec)

    reg, meta = solve_cjk_or_mixed_lattice([obs], spec, font_paths=[zh_font], lm_weight=0.25)
    assert meta["size"] == 12, f"expected size=12, got {meta['size']} (rmse={reg.metrics.rmse/255:.4f} best={reg.best_text!r})"
    assert reg.metrics.rmse / 255.0 < 0.02
    assert "□" in reg.honest_text, f"expected honest masking on 12px/9px mean_srgb, got {reg.honest_text!r}"


def test_en_seguivar_15px_br5_box_mean_recovers_sentence():
    from unmosaic.lattice import solve_proportional_lattice
    from unmosaic.pipeline import _en_ui_fonts

    cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
    fonts = _en_ui_fonts(cs, None)
    assert any(p.name.lower() == "seguivar.ttf" for p in fonts), f"SegUIVar.ttf missing from {[p.name for p in fonts]}"
    seg_font = resolve_font("en", family_hint="segoe ui variable")
    clean = render_line("this is a test example", seg_font, size=15, width=190, height=32, x=13.0, baseline=18.0, fg=0, bg=255, backend="freetype")
    spec = DegradationSpec(kind="mean_srgb", block_x=9.0, block_y=9.0, fg=0, bg=255)
    obs = apply_forward(clean, spec)

    reg, cal = solve_proportional_lattice([obs], spec, charset=cs, font_paths=fonts, size=None, lang="en", lm_weight=0.2)
    assert int(round(float(cal["size"]))) == 15, f"got size={cal['size']} font={cal['font_path']} best={reg.best_text!r}"
    assert int(round(float(cal["base_rel"]))) == 5, f"got br={cal['base_rel']} best={reg.best_text!r}"
    assert reg.best_text.strip() == "this is a test example", f"got {reg.best_text!r}"

    # Realistic subpixel + gray-ink mismatch (fg=10 rendered vs spec fg=0)
    clean_sp = render_line("this is a test example", seg_font, size=15, width=190, height=32, x=13.4, baseline=18.3, fg=10, bg=255, backend="freetype")
    obs_sp = apply_forward(clean_sp, spec)
    reg_sp, cal_sp = solve_proportional_lattice([obs_sp], spec, charset=cs, font_paths=fonts, size=None, lang="en", lm_weight=0.2)
    assert int(round(float(cal_sp["size"]))) == 15, f"subpix size={cal_sp['size']} font={cal_sp['font_path']} best={reg_sp.best_text!r}"
    assert int(round(float(cal_sp["base_rel"]))) == 5, f"subpix br={cal_sp['base_rel']} best={reg_sp.best_text!r}"
    assert reg_sp.best_text.strip() == "this is a test example", f"subpix got {reg_sp.best_text!r} rmse={reg_sp.metrics.rmse/255:.4f}"


def test_en_seguivar_14_16px_box_mean_recovers_sentence():
    from unmosaic.lattice import solve_proportional_lattice
    from unmosaic.pipeline import _en_ui_fonts

    cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
    fonts = _en_ui_fonts(cs, None)
    seg_font = resolve_font("en", family_hint="segoe ui variable")
    spec = DegradationSpec(kind="mean_srgb", block_x=9.0, block_y=9.0, fg=0, bg=255)
    for sz in (14, 16):
        clean = render_line("this is a test example", seg_font, size=sz, width=200, height=34, x=13.0, baseline=18.0, fg=0, bg=255, backend="freetype")
        obs = apply_forward(clean, spec)
        reg, cal = solve_proportional_lattice([obs], spec, charset=cs, font_paths=fonts, size=None, lang="en", lm_weight=0.2)
        assert reg.best_text.strip() == "this is a test example", f"sz={sz}: got {reg.best_text!r} font={cal['font_path']} size={cal['size']} rmse={reg.metrics.rmse/255:.4f}"


def test_auto_blind_small_english_bubble_recovers_sentence(tmp_path: Path):
    truth = "text it is a example words"
    fp = resolve_font("en", family_hint="segoe ui variable")
    clean = render_line(truth, fp, size=15, width=234, height=36, x=13, baseline=18)
    spec = DegradationSpec(kind="mean_srgb", block_x=9, block_y=9)
    alpha = (1.0 - apply_forward(clean, spec) / 255.0)[..., None]
    canvas = np.full((76, 274, 3), 248, dtype=np.uint8)
    canvas[20:56, 20:254] = (1.0 - alpha) * [157, 242, 159] + alpha * 22
    path = tmp_path / "blind.png"
    Image.fromarray(canvas).save(path)

    reg, = solve([path], lang="auto", mode="auto").regions
    assert reg.best_text.strip() == truth
    assert {"font=SegUIVar.ttf", "size=15", "box_mean=9x9", "en_word_trie=5000"} <= set(reg.notes)
    assert reg.metrics.rmse < 1.0


def test_en_trie_reranks_point_sample_sizes_and_obeys_physical_gate():
    from unmosaic.lattice import solve_proportional_lattice

    truth = "the quick brown fox"
    fp = resolve_font("en", family_hint="segoe ui variable")
    clean = render_line(truth, fp, size=15, width=240, height=36, x=15, baseline=19, fg=12)
    spec = DegradationSpec(kind="point_sample", block_x=6, block_y=6)
    obs = apply_forward(clean, spec)
    kwargs = dict(charset="abcdefghijklmnopqrstuvwxyz0123456789 ",
                  font_paths=[resolve_font("en", family_hint="segoe ui"), fp], lang="en")
    raw, raw_cal = solve_proportional_lattice([obs], spec, lm_weight=0.0, **kwargs)
    reg, cal = solve_proportional_lattice([obs], spec, lm_weight=0.2, **kwargs)
    assert raw_cal["size"] != 15 and "en_word_trie=5000" not in raw.notes
    assert raw.metrics.rmse < reg.metrics.rmse < 3.0
    assert reg.best_text.strip() == truth
    assert Path(cal["font_path"]) == fp and cal["size"] == 15
    assert any(txt == reg.best_text for _, txt in cal["state_pools"][0])
    assert any(Path(c["font_path"]) == fp and c["size"] == 15 for c in cal["top_cals"])

    gated, _ = solve_proportional_lattice([obs], spec, lm_weight=0.2, phys_gate=0.0, **kwargs)
    assert gated.metrics.rmse == raw.metrics.rmse and "en_word_trie=5000" not in gated.notes


def test_en_psf_mean_compares_negative_costs_across_fonts():
    from unmosaic.lattice import solve_proportional_lattice

    truth = "text it is a example words"
    fp = resolve_font("en", family_hint="segoe ui variable")
    clean = render_line(truth, fp, size=15, width=230, height=36, x=13, baseline=18)
    spec = DegradationSpec(kind="mean_srgb", block_x=6, block_y=6)
    reg, cal = solve_proportional_lattice(
        [apply_forward(clean, spec)], spec, charset="abcdefghijklmnopqrstuvwxyz0123456789 ",
        font_paths=[resolve_font("en", explicit="arial"), fp], size=15,
        lang="en", lm_weight=0.2, likelihood_model="continuous_psf",
    )
    assert cal["score"] < 0 and Path(cal["font_path"]) == fp
    assert reg.best_text.strip() == truth
    assert reg.metrics.rmse < 0.01 and "en_word_trie=5000" in reg.notes


def test_en_arial_14px_b9_trie_recovers_hello_world():
    from unmosaic.lattice import solve_proportional_lattice

    en_font = FONTS_DIR / "arial.ttf"
    if not en_font.is_file():
        en_font = resolve_font("en")
    cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
    clean = render_line("hello world", en_font, size=14, width=120, height=36, x=12.0, baseline=22.0, fg=20, bg=245, backend="freetype")
    spec = DegradationSpec(kind="mean_srgb", block_x=9.0, block_y=9.0, fg=20, bg=245)
    obs = apply_forward(clean, spec)

    reg, _ = solve_proportional_lattice([obs], spec, charset=cs, font_paths=[en_font], size=None, lang="en", lm_weight=0.2)
    assert reg.best_text.strip() == "hello world", f"got {reg.best_text!r} rmse={reg.metrics.rmse/255:.4f}"


def test_en_oov_random_string_falls_back_cleanly():
    from unmosaic.lattice import solve_proportional_lattice

    en_font = FONTS_DIR / "arial.ttf"
    if not en_font.is_file():
        en_font = resolve_font("en")
    cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
    clean = render_line("k7x2m9", en_font, size=24, width=120, height=40, x=4.0, baseline=28.0, fg=0, bg=255, backend="freetype")
    spec = DegradationSpec(kind="point_sample", block_x=4.0, block_y=4.0, fg=0, bg=255)
    obs = apply_forward(clean, spec)

    reg, _ = solve_proportional_lattice([obs], spec, charset=cs, font_paths=[en_font], size=24, lang="en", lm_weight=0.2)
    assert not any(n.startswith("en_word_trie=") for n in reg.notes), f"expected OOV fallback, notes={reg.notes}"
    assert "k7x2m9" in reg.best_text.strip(), f"got {reg.best_text!r} notes={reg.notes}"
    assert reg.metrics.rmse / 255.0 < 0.01
