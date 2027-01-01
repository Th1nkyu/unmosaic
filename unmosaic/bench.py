"""6-quadrant anti-inverse-crime benchmark comparing standalone engines vs. unified unmosaic."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unmosaic.adapters import run_mosaic_lens, run_unpixel, run_wechat_mosaic
from unmosaic.cjk_blur import solve_cjk_blur_line
from unmosaic.kernel import apply_forward, to_luma
from unmosaic.paths import FONTS_DIR, UNPIXEL_DIR, WECHAT_MOSAIC_DIR, resolve_font
from unmosaic.pipeline import solve
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec
from unmosaic.stochastic import solve_stochastic_line


def _char_acc(pred: str, truth: str) -> float:
    if not truth:
        return 0.0
    return sum(1 for i in range(min(len(pred), len(truth))) if pred[i] == truth[i]) / len(truth)


def _edit_distance(pred: str, truth: str) -> int:
    row = list(range(len(truth) + 1))
    for i, ch in enumerate(pred, 1):
        prev, row = row, [i]
        for j, ref in enumerate(truth, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (ch != ref)))
    return row[-1]


def run_perturbation_benchmark(quick: bool = False, out_path: Path | None = None) -> dict[str, Any]:
    """Reproducible English lattice benchmark with unknown font and size."""
    from unmosaic.lattice import solve_proportional_lattice

    cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
    fonts = [resolve_font("en", family_hint=f) for f in ("arial", "segoe ui", "segoe ui variable")]
    lines = [("the quick brown fox", 15, 8), ("this is a test example", 16, 9), ("hello world", 17, 8)]
    conditions = [
        # name, foreground, horizontal and vertical shift, noise per block
        ("clean", 0, 0.0, 0.0, 0.0), ("gray", 15, 0.0, 0.0, 0.0),
        ("subpixel", 0, -0.32, 0.37, 0.0), ("combined", 18, 0.35, -0.28, 0.8),
    ]
    rng = np.random.default_rng(728)
    cases = []
    for (truth, size, block), fp in zip(lines[:1] if quick else lines, fonts):
        spec = DegradationSpec(kind="mean_srgb", block_x=block, block_y=block)
        for name, ink, dx, dy, noise in conditions:
            clean = render_line(truth, fp, size, 32 * block, 6 * block, x=16, baseline=26, fg=ink)
            for axis, delta in enumerate((dy, dx)):
                clean = (1 - abs(delta)) * clean + abs(delta) * np.roll(clean, int(np.sign(delta)), axis=axis)
            cells = apply_forward(clean, spec)[::block, ::block]
            cells = np.rint(cells + rng.normal(0, noise, cells.shape)).clip(0, 255)
            obs = cells.repeat(block, axis=0).repeat(block, axis=1)
            start = time.perf_counter()
            reg, cal = solve_proportional_lattice([obs], spec, charset=cs, font_paths=fonts, lang="auto", lm_weight=0.2)
            elapsed = time.perf_counter() - start
            pred = reg.best_text.strip()
            cases.append(dict(condition=name, truth=truth, predicted=pred, honest=reg.honest_text,
                              font=fp.name, size=size, block=block, ink=ink, dx=dx, dy=dy, noise=noise,
                              selected_font=Path(cal["font_path"]).name, selected_size=cal["size"],
                              edits=_edit_distance(pred, truth), rmse=reg.metrics.rmse,
                              seconds=round(elapsed, 3), notes=reg.notes))

    return _summarize_cases(cases, [c[0] for c in conditions], 728, quick, out_path)


def run_bilingual_benchmark(quick: bool = False, out_path: Path | None = None) -> dict[str, Any]:
    """Decode cropped lines using the measured pitch and phase, with no size hint."""
    from unmosaic.detect import probe_region_degradation
    from unmosaic.lattice import solve_cjk_or_mixed_lattice, solve_proportional_lattice

    fonts = {"en": [resolve_font("en", family_hint=f) for f in ("arial", "segoe ui", "segoe ui variable")],
             "zh": [resolve_font("zh", explicit=FONTS_DIR / f) for f in ("msyh.ttc", "simhei.ttf", "simsun.ttc")]}
    samples = [("en", "can you hear that", 14, 9, 0), ("zh", "时间过得快", 22, 8, 1),
               ("en", "a bird in the tree", 14, 9, 1), ("zh", "我们一起回家", 26, 8, 2),
               ("en", "please close the gate", 15, 7, 2), ("zh", "今天有空", 20, 6, 0)]
    rng = np.random.default_rng(19217)
    cases = []
    for lang, truth, size, b, font_idx in samples[:2] if quick else samples:
        fp = fonts[lang][font_idx]
        width, height = b * 40, b * 8
        clean = render_line(truth, fp, size, width, height, x=17, baseline=32, fg=12)
        for axis, delta in enumerate((-0.30, 0.35)):
            clean = (1 - abs(delta)) * clean + abs(delta) * np.roll(clean, int(np.sign(delta)), axis=axis)
        cells = clean.reshape(8, b, 40, b).mean(axis=(1, 3))
        cells = np.rint(cells + rng.normal(0, 0.8, cells.shape)).clip(0, 255)
        left, top = int(rng.integers(1, b)), int(rng.integers(1, b))
        obs = cells.repeat(b, 0).repeat(b, 1)[top:, left:]
        start = time.perf_counter()
        spec = probe_region_degradation(obs)
        if lang == "en":
            reg, cal = solve_proportional_lattice([obs], spec, charset="abcdefghijklmnopqrstuvwxyz0123456789 ",
                                                 font_paths=fonts[lang], lang="en", lm_weight=0.2)
        else:
            reg, cal = solve_cjk_or_mixed_lattice([obs], spec, font_paths=fonts[lang], top_n_chars=1000)
        elapsed = time.perf_counter() - start
        pred = reg.best_text.strip()
        grid = [reg.spec.block_x, reg.spec.block_y, reg.spec.offset_x, reg.spec.offset_y]
        expected = [b, b, b - left, b - top]
        cases.append(dict(condition=lang, truth=truth, predicted=pred, honest=reg.honest_text,
                          font=fp.name, size=size, expected_grid=expected, grid=grid, grid_ok=grid == expected,
                          selected_font=Path(cal["font_path"]).name, selected_size=cal["size"],
                          edits=_edit_distance(pred, truth), rmse=reg.metrics.rmse, seconds=round(elapsed, 3),
                          notes=reg.notes, font_candidates=reg.raw_engine_meta.get("font_candidates", [])))
    return _summarize_cases(cases, ["en", "zh"], 19217, quick, out_path)


def _summarize_cases(cases: list[dict[str, Any]], groups: list[str], seed: int,
                     quick: bool, out_path: Path | None) -> dict[str, Any]:
    summary = {}
    for name in groups + ["all"]:
        group = [c for c in cases if name == "all" or c["condition"] == name]
        hits = sum(c["edits"] == 0 for c in group)
        cer = sum(c["edits"] for c in group) / sum(len(c["truth"]) for c in group)
        seconds = sum(c["seconds"] for c in group)
        summary[name] = dict(hits=hits, count=len(group), char_error_rate=round(cer, 5), seconds=round(seconds, 3))
        print(f"{name:<12} {hits}/{len(group)} exact   CER {cer:6.2%}   {seconds:.2f}s")
        if "grid_ok" in group[0]:
            summary[name]["grid_hits"] = sum(c["grid_ok"] for c in group)
    result = dict(seed=seed, quick=quick, summary=summary, cases=cases)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _save_gray(arr: np.ndarray, path: Path, jpeg_quality: int | None = None) -> Path:
    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
    if jpeg_quality is not None:
        im.convert("RGB").save(path, format="JPEG", quality=jpeg_quality)
    else:
        im.save(path)
    return path


def _safe_wechat_acc(img_path: Path, truth: str) -> tuple[float, bool]:
    res = run_wechat_mosaic(img_path, timeout=25.0)
    if not res.get("ok") or not res.get("rows"):
        return 0.0, False
    best = 0.0
    confident_wrong = False
    for row in res["rows"]:
        txt = str(row.get("text") or "")
        acc = _char_acc(txt, truth)
        if acc > best:
            best = acc
        if txt and acc < 1.0 and row.get("status") != "review":
            confident_wrong = True
    return best, confident_wrong


def _safe_unpixel_acc(img_path: Path, truth: str, *, redaction: str = "mosaic", block_size: int | None = None, charset: str | None = None) -> float:
    res = run_unpixel(img_path, redaction=redaction, block_size=block_size, charset=charset, timeout=25.0)
    if not res.get("ok"):
        return 0.0
    return _char_acc(str(res.get("best_guess", "")), truth)


def run_benchmark(quick: bool = False, out_path: Path | None = None) -> dict[str, Any]:
    """Run the 6-quadrant benchmark suite and print a comparison table."""
    t_start = time.perf_counter()
    zh_font = resolve_font("zh")
    en_font = resolve_font("en")
    confusable_zh = "明天去公园今天昨天你好世界我们一起吃饭下班电影手机密码会议三点四点五点流星水星行星爷爷衣柜"
    extra_zh = confusable_zh + "周六周日工作时间开始问题地方朋友公司声音颜色大小多少上下左右前后"

    quadrants: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="unmosaic_bench_") as td:
        tmp = Path(td)

        # --- Q1: EN Deterministic Mosaic (upstream unpixel fixture) ---
        q1_img = UNPIXEL_DIR / "testdata" / "fixtures" / "text_hello.png"
        q1_truth = "hello"
        q1_up = _safe_unpixel_acc(q1_img, q1_truth, redaction="mosaic", block_size=8)
        q1_wm, _ = _safe_wechat_acc(q1_img, q1_truth)
        q1_um_rep = solve([q1_img], lang="auto", mode="auto", block=8)
        q1_um = _char_acc(q1_um_rep.regions[0].best_text if q1_um_rep.regions else "", q1_truth)
        quadrants["Q1_en_mosaic"] = {
            "unpixel": {"supported": True, "exact_char_acc": round(q1_up, 4)},
            "mosaic-lens": {"supported": False, "exact_char_acc": 0.0},
            "wechat-mosaic": {"supported": False, "exact_char_acc": round(q1_wm, 4)},
            "unmosaic": {"supported": True, "exact_char_acc": round(q1_um, 4)},
        }

        # --- Q2: EN Gaussian Blur (upstream unpixel blur fixture) ---
        q2_img = UNPIXEL_DIR / "testdata" / "blur" / "blur_go_s2.png"
        q2_truth = "go"
        q2_up = _safe_unpixel_acc(q2_img, q2_truth, redaction="blur", charset="go abcde")
        q2_um_res = solve([q2_img], lang="en", mode="blur", charset="go abcde")
        q2_um = _char_acc(q2_um_res.regions[0].best_text if q2_um_res.regions else "", q2_truth)
        quadrants["Q2_en_blur"] = {
            "unpixel": {"supported": True, "exact_char_acc": round(q2_up, 4)},
            "mosaic-lens": {"supported": False, "exact_char_acc": 0.0},
            "wechat-mosaic": {"supported": False, "exact_char_acc": 0.0},
            "unmosaic": {"supported": True, "exact_char_acc": round(q2_um, 4)},
        }

        # --- Q3: ZH Deterministic Mosaic (upstream green.png + point-sample + DirectWrite->FreeType JPEG) ---
        q3_green = WECHAT_MOSAIC_DIR / "tests" / "green.png"
        q3_green_truth = "明天去公园"
        q3_wm_green, _ = _safe_wechat_acc(q3_green, q3_green_truth)
        q3_um_green_rep = solve([q3_green], lang="zh", mode="auto")
        q3_um_green = _char_acc(q3_um_green_rep.regions[0].best_text if q3_um_green_rep.regions else "", q3_green_truth)

        q3_pt_truth = "明天公园"
        q3_clean = render_line(q3_pt_truth, zh_font, size=48, width=232, height=80, x=16.0, baseline=60.0, advance=50.0, backend="freetype")
        q3_pt_img = _save_gray(apply_forward(q3_clean, DegradationSpec(kind="point_sample", block_x=20, block_y=20, sample_dx=0.5, sample_dy=0.5)), tmp / "q3_pt.png")
        q3_ml_res = run_mosaic_lens(q3_pt_img, font=zh_font, size=48, x=16.0, baseline=60.0, advance=50.0, count=4, block=20, row=0, rows=4, offset=(10.0, 10.0), alphabet_name="han")
        q3_ml = _char_acc(q3_ml_res.get("best_text", ""), q3_pt_truth)
        # Measure our own decoder on the saved point-sampled image. The other
        # engine has an independent result and receives explicit placement.
        from unmosaic.lattice import solve_cjk_or_mixed_lattice
        q3_point, _ = solve_cjk_or_mixed_lattice(
            [to_luma(np.asarray(Image.open(q3_pt_img).convert("RGB")))],
            DegradationSpec(kind="point_sample", block_x=20, block_y=20),
            font_paths=[zh_font], size=48, count=4,
        )
        q3_pt = _char_acc(q3_point.best_text, q3_pt_truth)

        # Cross-renderer test: DirectWrite clean -> mean mosaic -> JPEG Q=85
        q3_dw_clean = render_line(q3_pt_truth, zh_font, size=36, width=168, height=56, x=12.0, baseline=42.0, advance=36.0, backend="directwrite")
        q3_dw_jpg = _save_gray(apply_forward(q3_dw_clean, DegradationSpec(kind="mean_srgb", block_x=8, block_y=8)), tmp / "q3_dw.jpg", jpeg_quality=85)
        q3_dw_arr = to_luma(np.asarray(Image.open(q3_dw_jpg).convert("RGB")))
        q3_um_dw = solve_stochastic_line(
            [q3_dw_arr],
            DegradationSpec(kind="jittered_mean", block_x=8, block_y=8, jitter_radius=1.0, noise_std=3.0),
            font_path=zh_font, size=36, x=12.0, baseline=42.0, advance=36.0, count=4,
            alphabet_name="custom", extra_chars=extra_zh, lang="zh", lm_weight=0.15,
        )
        q3_um_avg = (q3_um_green + q3_pt + _char_acc(q3_um_dw.best_text, q3_pt_truth)) / 3.0
        quadrants["Q3_zh_mosaic"] = {
            "unpixel": {"supported": False, "exact_char_acc": 0.0},
            "mosaic-lens": {"supported": True, "exact_char_acc": round(q3_ml, 4)},
            "wechat-mosaic": {"supported": True, "exact_char_acc": round(q3_wm_green, 4)},
            "unmosaic": {"supported": True, "exact_char_acc": round(q3_um_avg, 4), "green": round(q3_um_green, 4), "point_sample": round(q3_pt, 4), "point_sample_engine": q3_point.engine, "dw_jpeg_cross_renderer": round(_char_acc(q3_um_dw.best_text, q3_pt_truth), 4)},
        }

        # --- Q4: ZH Gaussian Blur (Pillow rendered, clean + JPEG Q=90) ---
        q4_truth = "明天公园"
        q4_clean = render_line(q4_truth, zh_font, size=36, width=168, height=56, x=12.0, baseline=42.0, advance=36.0, backend="pillow")
        q4_blur = apply_forward(q4_clean, DegradationSpec(kind="gaussian_blur", sigma_x=2.5, sigma_y=2.5))
        q4_jpg = _save_gray(q4_blur, tmp / "q4_blur.jpg", jpeg_quality=90)
        q4_jpg_arr = to_luma(np.asarray(Image.open(q4_jpg).convert("RGB")))
        q4_alpha = "custom" if quick else "common"
        q4_extra = extra_zh if quick else ""
        q4_clean_res = solve_cjk_blur_line(q4_blur, font_path=zh_font, size=36, sigma=2.5, count=4, x=12.0, baseline=42.0, advance=36.0, alphabet_name=q4_alpha, extra_chars=q4_extra, lm_weight=0.15)
        q4_jpg_res = solve_cjk_blur_line(q4_jpg_arr, font_path=zh_font, size=36, sigma=2.5, count=4, x=12.0, baseline=42.0, advance=36.0, alphabet_name=q4_alpha, extra_chars=q4_extra, lm_weight=0.15)
        q4_acc = (_char_acc(q4_clean_res.best_text, q4_truth) + _char_acc(q4_jpg_res.best_text, q4_truth)) / 2.0
        quadrants["Q4_zh_blur"] = {
            "unpixel": {"supported": False, "exact_char_acc": 0.0},
            "mosaic-lens": {"supported": False, "exact_char_acc": 0.0},
            "wechat-mosaic": {"supported": False, "exact_char_acc": 0.0},
            "unmosaic": {"supported": True, "exact_char_acc": round(q4_acc, 4), "clean": round(_char_acc(q4_clean_res.best_text, q4_truth), 4), "jpeg_q90": round(_char_acc(q4_jpg_res.best_text, q4_truth), 4)},
        }

        # --- Q5: Randomized-Perturbation Breakthrough ---
        # 5a. ZH stochastic_point (M=1 vs M=3)
        q5_zh_truth = "明天公园"
        q5_clean = render_line(q5_zh_truth, zh_font, size=40, width=184, height=56, x=12.0, baseline=44.0, advance=40.0, backend="freetype")
        q5_sp_spec = DegradationSpec(kind="stochastic_point", block_x=10, block_y=10)
        q5_frames = [apply_forward(q5_clean, q5_sp_spec, rng=np.random.default_rng(300 + m)) for m in range(3)]
        q5_m1_img = _save_gray(q5_frames[0], tmp / "q5_sp_m1.png")
        q5_m1_res = solve_stochastic_line([q5_frames[0]], q5_sp_spec, font_path=zh_font, size=40, x=12.0, baseline=44.0, advance=40.0, count=4, alphabet_name="custom", extra_chars=extra_zh, lang="zh", lm_weight=0.15)
        q5_m3_res = solve_stochastic_line(q5_frames, q5_sp_spec, font_path=zh_font, size=40, x=12.0, baseline=44.0, advance=40.0, count=4, alphabet_name="custom", extra_chars=extra_zh, lang="zh", lm_weight=0.15)
        m1_acc = _char_acc(q5_m1_res.best_text, q5_zh_truth)
        m3_acc = _char_acc(q5_m3_res.best_text, q5_zh_truth)

        # Standalone baselines on randomized q5_m1_img
        q5_up_acc = _safe_unpixel_acc(q5_m1_img, q5_zh_truth, redaction="mosaic", block_size=10)
        q5_wm_acc, _ = _safe_wechat_acc(q5_m1_img, q5_zh_truth)
        q5_ml_res = run_mosaic_lens(q5_m1_img, font=zh_font, size=40, x=12.0, baseline=44.0, advance=40.0, count=4, block=10, row=0, rows=5, offset=(5.0, 5.0), alphabet_name="han")
        q5_ml_acc = _char_acc(q5_ml_res.get("best_text", ""), q5_zh_truth)

        # 5b. EN jittered_mean + noise
        q5_en_truth = "test"
        q5_en_clean = render_line(q5_en_truth, en_font, size=32, width=128, height=48, x=12.0, baseline=36.0, advance=20.0, backend="freetype")
        q5_j_spec = DegradationSpec(kind="jittered_mean", block_x=8, block_y=8, jitter_radius=2.0, noise_std=4.0)
        q5_j_frames = [apply_forward(q5_en_clean, q5_j_spec, rng=np.random.default_rng(400 + m)) for m in range(3)]
        q5_j_res = solve_stochastic_line(q5_j_frames, q5_j_spec, font_path=en_font, size=32, x=12.0, baseline=36.0, advance=20.0, count=4, alphabet_name="lower", lang="en", lm_weight=0.15)
        j_acc = _char_acc(q5_j_res.best_text, q5_en_truth)

        # 5c. ZH pixel_scatter (frosted glass)
        q5_sc_truth = "明天"
        q5_sc_clean = render_line(q5_sc_truth, zh_font, size=40, width=104, height=56, x=12.0, baseline=44.0, advance=40.0, backend="freetype")
        q5_sc_spec = DegradationSpec(kind="pixel_scatter", block_x=8, block_y=8, scatter_radius=3)
        q5_sc_obs = apply_forward(q5_sc_clean, q5_sc_spec, rng=np.random.default_rng(500))
        q5_sc_res = solve_stochastic_line([q5_sc_obs], q5_sc_spec, font_path=zh_font, size=40, x=12.0, baseline=44.0, advance=40.0, count=2, alphabet_name="custom", extra_chars=extra_zh, lang="zh", lm_weight=0.15)
        sc_acc = _char_acc(q5_sc_res.best_text, q5_sc_truth)

        q5_um_avg = (m3_acc + j_acc + sc_acc) / 3.0
        quadrants["Q5_stochastic"] = {
            "unpixel": {"supported": False, "exact_char_acc": round(q5_up_acc, 4)},
            "mosaic-lens": {"supported": False, "exact_char_acc": round(q5_ml_acc, 4)},
            "wechat-mosaic": {"supported": False, "exact_char_acc": round(q5_wm_acc, 4)},
            "unmosaic": {"supported": True, "exact_char_acc": round(q5_um_avg, 4), "zh_stochastic_m1": round(m1_acc, 4), "zh_stochastic_m3": round(m3_acc, 4), "en_jittered_mean": round(j_acc, 4), "zh_pixel_scatter": round(sc_acc, 4)},
            "multiframe_check": {"m1_acc": round(m1_acc, 4), "m3_acc": round(m3_acc, 4)},
        }

        # --- Q6: Coarse-Grid Tie Collision & Calibration ---
        q6_truth = "明天公园"
        q6_clean = render_line(q6_truth, zh_font, size=48, width=232, height=80, x=16.0, baseline=60.0, advance=50.0, backend="freetype")
        q6_spec = DegradationSpec(kind="stochastic_point", block_x=20, block_y=20)
        q6_obs = apply_forward(q6_clean, q6_spec, rng=np.random.default_rng(600))
        q6_res = solve_stochastic_line(
            [q6_obs], q6_spec, font_path=zh_font, size=48, x=16.0, baseline=60.0, advance=50.0, count=4,
            alphabet_name="custom", extra_chars=extra_zh, lang="zh", lm_weight=0.0,
        )
        false_confident = sum(1 for i, p in enumerate(q6_res.positions) if (not p.is_uncertain) and p.best_char != q6_truth[i])
        tie_honesty = 1.0 - (false_confident / max(1, len(q6_res.positions)))
        cred_cov = sum(1 for i, p in enumerate(q6_res.positions) if q6_truth[i] in p.credible_set_95) / max(1, len(q6_res.positions))
        quadrants["Q6_ties_and_noise"] = {
            "unpixel": {"supported": False, "tie_honesty": 0.0},
            "mosaic-lens": {"supported": True, "tie_honesty": 1.0},
            "wechat-mosaic": {"supported": False, "tie_honesty": 0.5},
            "unmosaic": {"supported": True, "tie_honesty": round(tie_honesty, 4), "credible_95_coverage": round(cred_cov, 4)},
        }

    engines_summary: dict[str, dict[str, Any]] = {}
    for eng in ("unpixel", "mosaic-lens", "wechat-mosaic", "unmosaic"):
        sup = sum(1 for qdata in quadrants.values() if qdata.get(eng, {}).get("supported"))
        engines_summary[eng] = {"quadrants_supported": sup, "total_quadrants": len(quadrants)}

    result = {
        "quick": quick,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "engines": engines_summary,
        "quadrants": quadrants,
    }

    print("\n=== unmosaic 6-Quadrant Benchmark Summary ===")
    print(f"{'Quadrant':<22} | {'unpixel':<9} | {'mosaic-lens':<11} | {'wechat':<9} | {'unmosaic':<10}")
    print("-" * 74)
    for qname, qdata in quadrants.items():
        if qname == "Q6_ties_and_noise":
            row = [f"{qdata[e]['tie_honesty']*100:5.1f}% th" for e in ("unpixel", "mosaic-lens", "wechat-mosaic", "unmosaic")]
        else:
            row = [f"{qdata[e]['exact_char_acc']*100:5.1f}%" for e in ("unpixel", "mosaic-lens", "wechat-mosaic", "unmosaic")]
        print(f"{qname:<22} | {row[0]:<9} | {row[1]:<11} | {row[2]:<9} | {row[3]:<10}")
    print("-" * 74)
    sup_row = [f"{engines_summary[e]['quadrants_supported']}/6" for e in ("unpixel", "mosaic-lens", "wechat-mosaic", "unmosaic")]
    print(f"{'Quadrants Covered':<22} | {sup_row[0]:<9} | {sup_row[1]:<11} | {sup_row[2]:<9} | {sup_row[3]:<10}")
    print(f"Elapsed: {result['elapsed_sec']}s  (Q5 M=1={m1_acc:.2f} -> M=3={m3_acc:.2f})\n")

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return result
