"""Unified 4-stage operator pipeline: Detect -> Decode -> Verify -> Calibrate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unmosaic.adapters import run_mosaic_lens, run_unpixel, run_wechat_mosaic
from unmosaic.cjk_blur import solve_cjk_blur_line
from unmosaic.detect import detect_regions, probe_region_degradation
from unmosaic.kernel import (
    apply_forward,
    build_block_distributions,
    calibrate_ties,
    extract_block_values,
    render_diff_image,
    score_marginal_log_likelihood,
    score_residual,
    to_luma,
)
from unmosaic.paths import resolve_font
from unmosaic.raster import get_variants, render_line
from unmosaic.schema import (
    CandidateResult,
    DegradationSpec,
    PositionInfo,
    RegionBox,
    RegionResult,
    ResidualMetrics,
    SlotCandidate,
    UnmosaicReport,
)
from unmosaic.stochastic import (
    _dp_point_sample_dfa,
    _extract_active_alpha_grids_with_coords,
    _is_subseq,
    _render_proportional_sprites,
    estimate_stochastic_spec,
    solve_proportional_line,
    solve_stochastic_line,
)


def cross_script_score(local_rmse: float, alphabet_size: int, blocks_per_char: float) -> float:
    """BIC-like complexity-penalized score preventing large CJK sets from hijacking short Latin."""
    return float(local_rmse) + 1.8 * math.log2(max(2, alphabet_size)) / max(1.0, float(blocks_per_char))


def _load_luma(path: Path) -> np.ndarray:
    return to_luma(np.asarray(Image.open(path).convert("RGB")))


def _region_from_unpixel(
    box: RegionBox,
    spec: DegradationSpec,
    up_res: dict[str, Any],
    *,
    engine_label: str = "unpixel",
) -> RegionResult:
    best = str(up_res.get("best_guess", ""))
    best_score_norm = float(up_res.get("best_score", 1.0))
    # unpixel's score is normalized [0, 1]; map roughly onto [0, 255] RMSE scale for cross-engine comparison
    rmse_est = best_score_norm * 255.0
    top_items = up_res.get("top") or []
    tied_count = sum(1 for item in top_items if float(item.get("score", 1.0)) <= best_score_norm + 1e-6)
    is_tied = tied_count > 1 or not bool(up_res.get("trustworthy", False))

    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for idx, ch in enumerate(best):
        alt_chars = list(dict.fromkeys(item["guess"][idx] for item in top_items if len(item.get("guess", "")) > idx and float(item.get("score", 1.0)) <= best_score_norm + 1e-6))
        slot_tied = len(alt_chars) > 1
        disp = "□" if slot_tied else ch
        honest_chars.append(disp)
        positions.append(
            PositionInfo(
                index=idx,
                best_char=ch,
                phys_char=ch,
                display_char=disp,
                tied_best=max(1, len(alt_chars)),
                local_gap=0.0 if slot_tied else 1.0,
                is_uncertain=slot_tied,
                credible_set_95=alt_chars or [ch],
                top=[SlotCandidate(char=c, score=rmse_est) for c in (alt_chars or [ch])[:6]],
            )
        )

    cands = [
        CandidateResult(
            text=str(item.get("guess", "")),
            score=round(float(item.get("score", 1.0)) * 255.0, 4),
            engine=engine_label,
        )
        for item in top_items[:8]
    ]
    return RegionResult(
        region_id=1,
        box=box,
        spec=spec,
        engine=engine_label,
        best_text=best,
        phys_only_text=best,
        honest_text="".join(honest_chars) if best else "",
        metrics=ResidualMetrics(rmse=rmse_est, mae=rmse_est * 0.8, max_err=rmse_est),
        positions=positions,
        candidates=cands,
        notes=[f"font={up_res.get('font', '')}", f"tied_full={tied_count}"] if is_tied else [f"font={up_res.get('font', '')}"],
        raw_engine_meta={"unpixel_trustworthy": bool(up_res.get("trustworthy", False)), "unpixel_confidence": float(up_res.get("confidence", 0.0))},
    )


def _region_from_wechat_row(
    box: RegionBox,
    spec: DegradationSpec,
    row: dict[str, Any],
    *,
    region_id: int = 1,
) -> RegionResult:
    text = str(row.get("text") or "")
    char_opts = row.get("charOptions") or []
    err = float(row.get("error", 0.0))
    # wechat-mosaic's green_mae / error is usually on [0, 255] or normalized; keep native meta
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for i, ch in enumerate(text):
        opts = char_opts[i] if i < len(char_opts) else ch
        opt_list = list(opts) if opts else [ch]
        is_unc = row.get("status") == "review" and len(opt_list) > 1
        disp = "□" if is_unc else ch
        honest_chars.append(disp)
        positions.append(
            PositionInfo(
                index=i,
                best_char=ch,
                phys_char=opt_list[0],
                display_char=disp,
                tied_best=1,
                local_gap=0.5,
                is_uncertain=is_unc,
                credible_set_95=opt_list[:8],
                top=[SlotCandidate(char=c, score=err) for c in opt_list[:6]],
            )
        )
    return RegionResult(
        region_id=region_id,
        box=box,
        spec=spec,
        engine="wechat-mosaic",
        best_text=text,
        phys_only_text=text,
        honest_text="".join(honest_chars),
        metrics=ResidualMetrics(rmse=err, mae=err, max_err=err),
        positions=positions,
        candidates=[CandidateResult(text=text, score=round(err, 4), engine="wechat-mosaic", note=str(row.get("metric", "")))],
        variants=get_variants(text),
        notes=[str(row.get("status", "")), str(row.get("fontFamily", ""))],
        raw_engine_meta=row,
    )


def _try_mosaic_lens_handoff(
    crop_path: Path,
    wechat_region: RegionResult,
    *,
    font_path: Path | None,
    size: int | None,
    x: float | None,
    baseline: float | None,
    advance: float | None,
    margin: float,
) -> RegionResult:
    """Optionally chain wechat-mosaic geometry into mosaic-lens for tie/variant auditing.

    Never regresses below wechat-mosaic: only overrides best_text if mosaic-lens achieves
    strictly better residual by > 1.0 grayscale RMSE under explicit calibrated geometry.
    """
    row = wechat_region.raw_engine_meta
    text = wechat_region.best_text
    grid = row.get("grid") or {}
    block = float(grid.get("block", wechat_region.spec.block_x))
    rows = max(1, int(grid.get("rows", 2)))
    if not text or font_path is None or size is None or x is None or baseline is None or advance is None:
        return wechat_region

    ml = run_mosaic_lens(
        crop_path,
        font=font_path,
        size=size,
        x=x,
        baseline=baseline,
        advance=advance,
        count=len(text),
        block=block,
        row=0,
        rows=rows,
        offset=(0.5, 0.5),
        alphabet_name="han",
        compare=[text],
        margin=margin,
    )
    if not ml.get("ok"):
        return wechat_region

    ml_rmse = float(ml.get("best_grid_rmse", 999.0))
    wechat_region.notes.append(f"mosaic_lens_rmse={ml_rmse:.3f}")
    wechat_region.variants = ml.get("variants") or wechat_region.variants
    if ml_rmse + 1.0 < wechat_region.metrics.rmse and ml.get("best_text"):
        wechat_region.engine = "wechat-mosaic+mosaic-lens"
        wechat_region.best_text = ml["best_text"]
        wechat_region.phys_only_text = ml["best_text"]
        wechat_region.honest_text = ml["honest_text"]
        wechat_region.metrics = ResidualMetrics(rmse=ml_rmse, mae=ml_rmse, max_err=ml_rmse)
    return wechat_region


def solve(
    image_paths: list[Path],
    *,
    lang: str = "auto",
    mode: str = "auto",
    font: Path | None = None,
    size: int | None = None,
    block: float | None = None,
    sigma: float | None = None,
    jitter: float | None = None,
    scatter: int | None = None,
    noise_std: float | None = None,
    rect: tuple[int, int, int, int] | None = None,
    count: int | None = None,
    x: float | None = None,
    baseline: float | None = None,
    advance: float | None = None,
    alphabet: str = "common",
    extra_chars: str = "",
    prefix: str = "",
    suffix: str = "",
    charset: str | None = None,
    subseq: str = "",
    not_substr: str = "",
    rectify: str | None = None,
    compare: list[str] | None = None,
    margin: float = 0.0,
    min_gap: float = 0.5,
    diff_out: Path | None = None,
    scan_all: bool = False,
    lm_weight: float | None = None,
    backend: str = "freetype",
) -> UnmosaicReport:
    """Run the unified 4-stage de-redaction pipeline on one image (or multiple frames)."""
    if not image_paths:
        raise ValueError("image_paths cannot be empty")
    primary = Path(image_paths[0])
    extra_frames = [Path(p) for p in image_paths[1:]]
    report = UnmosaicReport(images=[str(p) for p in image_paths], mode="solve")

    # Auto-disable language model prior for uniform hex/numeric charsets
    if lm_weight is None:
        is_hex_or_digit = bool(charset) and set(charset).issubset(set("0123456789abcdefABCDEF -_:"))
        use_lm_weight = 0.0 if is_hex_or_digit else 0.2
    else:
        use_lm_weight = float(lm_weight)

    # Pass-through special routes
    if rectify:
        up = run_unpixel(primary, rectify=rectify, font=font, font_size=size, block_size=int(block) if block else None, charset=charset, prefix=prefix or None)
        img_arr = _load_luma(primary)
        box = RegionBox(0, 0, img_arr.shape[1], img_arr.shape[0])
        spec = DegradationSpec(kind="mean_srgb", block_x=float(block or 8.0), block_y=float(block or 8.0))
        report.regions.append(_region_from_unpixel(box, spec, up, engine_label="unpixel.rectify"))
        return report

    detected = detect_regions(primary, rect=rect, scan_all=scan_all, mode_override=mode)
    all_rgb = [np.asarray(Image.open(p).convert("RGB")) for p in image_paths]
    all_arrs = [to_luma(rgb) for rgb in all_rgb]
    primary_arr = all_arrs[0]

    # Apply explicit CLI overrides up front so multi-line calibration ordering sees final specs
    prepared: list[tuple[int, RegionBox, DegradationSpec, dict[str, Any]]] = []
    for orig_idx, (box, spec, wm_row) in enumerate(detected):
        if block is not None and block > 0:
            spec.block_x = float(block)
            spec.block_y = float(block)
        if sigma is not None and sigma > 0:
            spec.sigma_x = float(sigma)
            spec.sigma_y = float(sigma)
        if jitter is not None and jitter >= 0:
            spec.jitter_radius = float(jitter)
        if scatter is not None and scatter >= 0:
            spec.scatter_radius = int(scatter)
        if noise_std is not None and noise_std >= 0:
            spec.noise_std = float(noise_std)
        if mode not in ("auto", "mosaic", "red"):
            spec.kind = "gaussian_blur" if mode == "blur" else mode
        prepared.append((orig_idx, box, spec, wm_row))

    def _is_proportional_target(s: DegradationSpec, wm_row: dict[str, Any]) -> bool:
        has_wm = bool(wm_row and wm_row.get("text") and wm_row.get("status") not in ("unmatched", "error"))
        if has_wm:
            return False
        if s.kind not in ("point_sample", "stochastic_point"):
            return False
        return bool(charset) or lang in ("en", "mixed", "auto")

    # Multi-line long-to-short calibration: solve the widest line first to anchor font/size/b_orig/sx0
    prop_indices = [i for i, (_, _b, s, w) in enumerate(prepared) if _is_proportional_target(s, w)]
    solve_order = sorted(prop_indices, key=lambda i: -prepared[i][1].w) + [i for i in range(len(prepared)) if i not in prop_indices]
    shared_cal: dict[str, Any] | None = None
    prop_cals: dict[int, dict[str, Any]] = {}
    prop_meta: dict[int, tuple[str, list[Path] | None, str]] = {}
    results_by_orig: dict[int, RegionResult] = {}

    for idx_in_prep in solve_order:
        orig_idx, box, spec, wm_row = prepared[idx_in_prep]
        rid = orig_idx + 1
        crop_arr = primary_arr[box.y : box.y + box.h, box.x : box.x + box.w]
        crop_frames = [a[box.y : box.y + box.h, box.x : box.x + box.w] for a in all_arrs]

        # Red-pen pass-through
        if mode == "red" and wm_row:
            results_by_orig[orig_idx] = _region_from_wechat_row(box, spec, wm_row, region_id=rid)
            continue

        # Matched WeChat bubble takes priority over generic stochastic/point fallback in auto/mosaic mode
        has_matched_wm = bool(wm_row and wm_row.get("text") and wm_row.get("status") not in ("unmatched", "error"))
        if has_matched_wm and lang in ("auto", "zh", "mixed") and mode in ("auto", "mosaic"):
            reg = _region_from_wechat_row(box, spec, wm_row, region_id=rid)
            reg = _try_mosaic_lens_handoff(
                primary, reg, font_path=font, size=size, x=x, baseline=baseline, advance=advance, margin=margin
            )
            if mode == "auto" and reg.metrics.rmse > 18.0 and reg.best_text:
                s_spec = estimate_stochastic_spec(crop_arr, DegradationSpec(kind="stochastic_point", block_x=spec.block_x, block_y=spec.block_y, offset_x=spec.offset_x, offset_y=spec.offset_y, fg=spec.fg, bg=spec.bg))
                use_font = resolve_font("zh", explicit=font)
                est_size = int(size) if size is not None else max(16, int(round(crop_arr.shape[0] * 0.65)))
                est_adv = float(advance) if advance is not None else float(est_size)
                s_reg = solve_stochastic_line(
                    crop_frames, s_spec, font_path=use_font, size=est_size, x=float(x or 4.0), baseline=float(baseline or crop_arr.shape[0] * 0.78), advance=est_adv, count=int(count or len(reg.best_text)), alphabet_name=alphabet, extra_chars=extra_chars, lang="zh", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap, backend=backend
                )
                s_reg.region_id = rid
                s_reg.box = box
                s_reg.escalated_to_stochastic = True
                results_by_orig[orig_idx] = s_reg
                continue
            results_by_orig[orig_idx] = reg
            continue

        # Proportional point-sample / stochastic_point route (supports --charset, --subseq, --not-substr, multi-line calibration)
        if _is_proportional_target(spec, wm_row):
            use_charset = charset
            if not use_charset:
                if alphabet == "numeric":
                    use_charset = "0123456789.-+:"
                elif alphabet == "lower":
                    use_charset = "abcdefghijklmnopqrstuvwxyz "
                else:
                    use_charset = "0123456789abcdef" if lang == "mixed" else "abcdefghijklmnopqrstuvwxyz0123456789 "
            use_fonts = [resolve_font("en" if lang == "en" else "zh", explicit=font)] if font is not None else None
            use_lang = "en" if lang in ("en", "auto", "mixed") else "zh"
            is_ml_constrained = len(prop_indices) == 2 and bool(subseq or not_substr) and spec.kind == "point_sample"
            is_single_prop = len(prop_indices) == 1
            use_subseq = subseq if (is_single_prop or is_ml_constrained) else ""
            use_not_substr = not_substr if (is_single_prop or is_ml_constrained) else ""
            rgb_crop_frames = [rgb[box.y : box.y + box.h, box.x : box.x + box.w] for rgb in all_rgb]
            p_reg, cal = solve_proportional_line(
                rgb_crop_frames,
                spec,
                charset=use_charset,
                font_paths=use_fonts,
                size=size,
                calibration=shared_cal,
                lang=use_lang,
                lm_weight=use_lm_weight,
                margin=margin,
                min_gap=min_gap,
                subseq=use_subseq,
                not_substr=use_not_substr,
                accept_partial_subseq=is_ml_constrained,
            )
            prop_cals[orig_idx] = cal
            prop_meta[orig_idx] = (use_charset, use_fonts, use_lang)
            if shared_cal is None and len(prop_indices) > 1:
                if int(cal.get("n_cols", 0)) > 12:
                    shared_cal = {
                        "font_path": cal["font_path"],
                        "size": cal["size"],
                        "b_orig": cal.get("b_orig", spec.block_x),
                        "no_hint": cal.get("no_hint", False),
                        "sx0": cal["sx0"],
                        "free_baseline": True,
                    }
                else:
                    shared_cal = cal
            p_reg.region_id = rid
            p_reg.box = box
            results_by_orig[orig_idx] = p_reg
            continue

        # Stochastic / randomized-perturbation monospace route
        if spec.is_stochastic:
            s_spec = estimate_stochastic_spec(crop_arr, spec)
            use_lang = "en" if lang == "en" else "zh"
            use_font = resolve_font(use_lang, explicit=font)
            est_size = int(size) if size is not None else max(16, int(round(crop_arr.shape[0] * 0.65)))
            est_adv = float(advance) if advance is not None else float(est_size if use_lang == "zh" else round(est_size * 0.62))
            est_x = float(x) if x is not None else 4.0
            est_base = float(baseline) if baseline is not None else float(int(round(crop_arr.shape[0] * 0.78)))
            est_count = int(count) if count is not None else max(1, int(round((crop_arr.shape[1] - est_x * 2) / max(1.0, est_adv))))
            use_alpha = "custom" if charset else (alphabet if alphabet != "common" or use_lang == "zh" else "lower")
            use_extra = charset if charset else extra_chars
            reg = solve_stochastic_line(
                crop_frames,
                s_spec,
                font_path=use_font,
                size=est_size,
                x=est_x,
                baseline=est_base,
                advance=est_adv,
                count=est_count,
                alphabet_name=use_alpha,
                extra_chars=use_extra,
                lang=use_lang,
                lm_weight=use_lm_weight,
                prefix=prefix,
                suffix=suffix,
                margin=margin,
                min_gap=min_gap,
                backend=backend,
            )
            reg.region_id = rid
            reg.box = box
            results_by_orig[orig_idx] = reg
            continue

        # Gaussian blur route
        if spec.kind == "gaussian_blur":
            if lang == "zh":
                use_font = resolve_font("zh", explicit=font)
                reg = solve_cjk_blur_line(
                    crop_arr,
                    font_path=use_font,
                    size=size,
                    sigma=spec.sigma_x or sigma,
                    count=count,
                    x=x,
                    baseline=baseline,
                    advance=advance,
                    alphabet_name=alphabet,
                    extra_chars=extra_chars,
                    lm_weight=use_lm_weight,
                    prefix=prefix,
                    suffix=suffix,
                    margin=margin,
                    min_gap=min_gap,
                    backend=backend,
                )
                reg.region_id = rid
                reg.box = box
                results_by_orig[orig_idx] = reg
                continue

            up = run_unpixel(primary, redaction="blur", font=font, font_size=size, charset=charset, prefix=prefix or None, frames=extra_frames or None)
            en_reg = _region_from_unpixel(box, spec, up, engine_label="unpixel.blur")
            en_reg.region_id = rid
            if lang == "auto":
                try:
                    zh_font = resolve_font("zh", explicit=font)
                    zh_reg = solve_cjk_blur_line(
                        crop_arr,
                        font_path=zh_font,
                        size=size,
                        sigma=spec.sigma_x or sigma,
                        count=count,
                        x=x,
                        baseline=baseline,
                        advance=advance,
                        alphabet_name="common",
                        lm_weight=use_lm_weight,
                        prefix=prefix,
                        suffix=suffix,
                        margin=margin,
                        min_gap=min_gap,
                        backend=backend,
                    )
                    bpc = max(1.0, crop_arr.shape[1] / max(1.0, len(zh_reg.best_text) * max(1.0, spec.sigma_x or 2.0)))
                    en_pen = cross_script_score(en_reg.metrics.rmse, 27, bpc)
                    zh_pen = cross_script_score(zh_reg.metrics.rmse, 3755, bpc)
                    if zh_pen < en_pen:
                        zh_reg.region_id = rid
                        zh_reg.box = box
                        zh_reg.alt_script_hypothesis = CandidateResult(text=en_reg.best_text, score=round(en_reg.metrics.rmse, 4), engine="unpixel.blur")
                        results_by_orig[orig_idx] = zh_reg
                        continue
                    en_reg.alt_script_hypothesis = CandidateResult(text=zh_reg.best_text, score=round(zh_reg.metrics.rmse, 4), engine="unmosaic.cjk_blur")
                except Exception as exc:
                    report.notes.append(f"cjk_blur_alt_skipped: {exc}")
            results_by_orig[orig_idx] = en_reg
            continue

        # Non-bubble deterministic mosaic under explicit zh -> auto-escalate to stochastic solver
        if lang == "zh" and not has_matched_wm:
            s_spec = estimate_stochastic_spec(
                crop_arr,
                DegradationSpec(
                    kind="stochastic_point",
                    block_x=spec.block_x,
                    block_y=spec.block_y,
                    offset_x=spec.offset_x,
                    offset_y=spec.offset_y,
                    fg=spec.fg,
                    bg=spec.bg,
                ),
            )
            use_font = resolve_font("zh", explicit=font)
            est_size = int(size) if size is not None else max(16, int(round(crop_arr.shape[0] * 0.65)))
            est_adv = float(advance) if advance is not None else float(est_size)
            est_x = float(x) if x is not None else 4.0
            est_base = float(baseline) if baseline is not None else float(int(round(crop_arr.shape[0] * 0.78)))
            est_count = int(count) if count is not None else max(1, int(round((crop_arr.shape[1] - est_x * 2) / max(1.0, est_adv))))
            s_reg = solve_stochastic_line(
                crop_frames,
                s_spec,
                font_path=use_font,
                size=est_size,
                x=est_x,
                baseline=est_base,
                advance=est_adv,
                count=est_count,
                alphabet_name=alphabet,
                extra_chars=extra_chars,
                lang="zh",
                lm_weight=use_lm_weight,
                prefix=prefix,
                suffix=suffix,
                margin=margin,
                min_gap=min_gap,
                backend=backend,
            )
            s_reg.region_id = rid
            s_reg.box = box
            s_reg.escalated_to_stochastic = True
            results_by_orig[orig_idx] = s_reg
            continue

        # Non-bubble deterministic mosaic -> unpixel (normalize only tinted bubbles, never stretch white-bg mean mosaics!)
        use_bs = int(round(block)) if (block is not None and block > 0) else (int(round(spec.block_x)) if spec.block_x >= 2 else None)
        if spec.bg < 235:
            import tempfile

            denom = max(1.0, float(spec.bg - spec.fg))
            norm_crop = np.clip((crop_arr - float(spec.fg)) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                Image.fromarray(norm_crop).save(tmp_path)
                up = run_unpixel(
                    tmp_path,
                    redaction="mosaic",
                    font=font,
                    font_size=size,
                    block_size=use_bs,
                    charset=charset,
                    prefix=prefix or None,
                    auto=(block is None and spec.block_x < 2),
                )
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            up = run_unpixel(
                primary,
                redaction="mosaic",
                font=font,
                font_size=size,
                block_size=use_bs,
                charset=charset,
                prefix=prefix or None,
                frames=extra_frames or None,
                auto=(block is None and spec.block_x < 2),
            )
        en_reg = _region_from_unpixel(box, spec, up, engine_label="unpixel.mosaic")
        en_reg.region_id = rid
        results_by_orig[orig_idx] = en_reg

    # Re-align shorter sibling line to joint winner and enforce cross-line --subseq / --not-substr
    prop_ordered = sorted(prop_indices, key=lambda i: prepared[i][0])
    if len(prop_ordered) == 2:
        i1, i2 = prop_ordered[0], prop_ordered[1]
        o1, b1, s1, _ = prepared[i1]
        o2, b2, s2, _ = prepared[i2]
        if s1.kind == "point_sample" and s2.kind == "point_sample" and o1 in prop_cals and o2 in prop_cals:
            # Anchor font/size/no_hint/sx0 from the longer line (more statistical power)
            long_o, short_o = (o1, o2) if b1.w >= b2.w else (o2, o1)
            lc, sc = prop_cals[long_o], prop_cals[short_o]
            if (
                Path(lc["font_path"]) != Path(sc["font_path"])
                or float(lc["size"]) != float(sc["size"])
                or float(lc.get("b_orig", s1.block_x)) != float(sc.get("b_orig", s2.block_x))
                or bool(lc.get("no_hint", False)) != bool(sc.get("no_hint", False))
            ):
                s_idx = i2 if short_o == o2 else i1
                _, sb, ss_spec, _ = prepared[s_idx]
                s_frames = [rgb[sb.y : sb.y + sb.h, sb.x : sb.x + sb.w] for rgb in all_rgb]
                s_cs, s_fonts, s_lang = prop_meta[short_o]
                locked = {
                    "font_path": lc["font_path"],
                    "size": lc["size"],
                    "b_orig": lc.get("b_orig", ss_spec.block_x),
                    "no_hint": lc.get("no_hint", False),
                    "sx0": lc["sx0"],
                    "free_baseline": True,
                }
                res_s, cal_s = solve_proportional_line(
                    s_frames, ss_spec, charset=s_cs, font_paths=s_fonts, size=lc["size"],
                    calibration=locked, lang=s_lang, lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                    subseq=subseq if (subseq or not_substr) else "", not_substr=not_substr,
                    accept_partial_subseq=bool(subseq or not_substr),
                )
                res_s.region_id = short_o + 1
                res_s.box = sb
                results_by_orig[short_o] = res_s
                prop_cals[short_o] = cal_s

            if subseq or not_substr:
                c1, c2 = prop_cals[o1], prop_cals[o2]
                l1_cs = prop_meta[o1][0]
                l2_cs = prop_meta[o2][0]
                bo1 = float(c1.get("b_orig", s1.block_x))
                bo2 = float(c2.get("b_orig", s2.block_x))
                crop1 = all_rgb[0][b1.y : b1.y + b1.h, b1.x : b1.x + b1.w]
                crop2 = all_rgb[0][b2.y : b2.y + b2.h, b2.x : b2.x + b2.w]
                oa1_l, xr1, yr1 = _extract_active_alpha_grids_with_coords([crop1], s1)
                oa2_l, xr2, yr2 = _extract_active_alpha_grids_with_coords([crop2], s2)
                oa1 = oa1_l[0]
                oa2 = oa2_l[0]
                same1 = abs(bo1 - s1.block_x) <= 1e-4
                same2 = abs(bo2 - s2.block_x) <= 1e-4
                n1, n2 = float(oa1.size), float(oa2.size)
                # Ensure line 1 has exact per-subseq-state pools
                sp1, adv1, hg1, wg1, by1, xp1 = _render_proportional_sprites(
                    Path(c1["font_path"]), float(c1["size"]), l1_cs, no_hint=bool(c1.get("no_hint", False))
                )
                sp2, adv2, hg2, wg2, by2, xp2 = _render_proportional_sprites(
                    Path(c2["font_path"]), float(c2["size"]), l2_cs, no_hint=bool(c2.get("no_hint", False))
                )
                pools1 = c1.get("state_pools")
                if not pools1:
                    _, pools1 = _dp_point_sample_dfa(
                        oa1, float(s1.block_x), float(s1.block_y), sp1, adv1, hg1, wg1, by1, xp1,
                        l1_cs, float(c1["sx0"]), float(c1["base_rel"]),
                        subseq=subseq, not_substr=not_substr, top_k=32, accept_any_subseq_state=True,
                        step_x=bo1, step_y=(s1.block_y if same1 else bo1), q=4,
                        xs_rel=(xr1 if same1 else None), ys_rel=(yr1 if same1 else None),
                    )
                pairs: list[tuple[float, float, float, str, str]] = []
                for ss, items1 in (pools1 or {}).items():
                    if not items1:
                        continue
                    rem_sub = subseq[ss:] if ss <= len(subseq) else ""
                    pool2, _ = _dp_point_sample_dfa(
                        oa2, float(s2.block_x), float(s2.block_y), sp2, adv2, hg2, wg2, by2, xp2,
                        l2_cs, float(c2["sx0"]), float(c2["base_rel"]),
                        subseq=rem_sub, not_substr=not_substr, top_k=16, accept_any_subseq_state=False,
                        step_x=bo2, step_y=(s2.block_y if same2 else bo2), q=4,
                        xs_rel=(xr2 if same2 else None), ys_rel=(yr2 if same2 else None),
                    )
                    for r1, t1 in items1[:16]:
                        for r2, t2, _ in pool2[:16]:
                            joined = t1 + t2
                            if subseq and not _is_subseq(subseq, joined):
                                continue
                            if not_substr and not_substr in joined:
                                continue
                            j_rms = math.sqrt((r1 * r1 * n1 + r2 * r2 * n2) / max(1.0, n1 + n2))
                            pairs.append((j_rms, r1, r2, t1, t2))
                if pairs:
                    pairs.sort(key=lambda t: t[0])
                    best_j, br1, br2, bt1, bt2 = pairs[0]
                    eff_m = max(float(margin), 0.05 * best_j, 0.02)
                    tied = [p for p in pairs if p[0] <= best_j + eff_m]
                    for reg_o, b_txt, b_r, p_idx in ((o1, bt1, br1, 3), (o2, bt2, br2, 4)):
                        reg = results_by_orig[reg_o]
                        reg.best_text = b_txt
                        reg.phys_only_text = b_txt
                        pos_list: list[PositionInfo] = []
                        h_chars: list[str] = []
                        for ci, ch in enumerate(b_txt):
                            alts = list(dict.fromkeys(p[p_idx][ci] for p in tied if ci < len(p[p_idx])))
                            is_u = len(alts) > 1
                            disp = "□" if is_u else ch
                            h_chars.append(disp)
                            pos_list.append(PositionInfo(
                                index=ci, best_char=ch, phys_char=ch, display_char=disp,
                                tied_best=max(1, len(alts)), local_gap=0.0 if is_u else 1.0,
                                is_uncertain=is_u, credible_set_95=alts[:16],
                            ))
                        reg.positions = pos_list
                        reg.honest_text = "".join(h_chars)
                        b_r255 = b_r * 255.0
                        reg.metrics = ResidualMetrics(rmse=round(b_r255, 4), mae=round(b_r255 * 0.7, 4), max_err=round(b_r255, 4))
                        uniq_l = list(dict.fromkeys(p[p_idx] for p in pairs))[:8]
                        reg.candidates = [CandidateResult(text=t, score=round(b_r255, 4), engine=reg.engine) for t in uniq_l]
                        if not any(n.startswith("alpha_rmse=") for n in reg.notes):
                            reg.notes.append(f"alpha_rmse={b_r:.4f}")
                        reg.notes.append(f"joined_rmse={best_j:.4f}")
                    report.notes.append(f"joined_constraint=ok (tied_pairs={len(tied)})")
                else:
                    report.notes.append("joined_constraint=unsatisfied")

    report.regions = [results_by_orig[i] for i in sorted(results_by_orig)]

    if diff_out is not None and compare and report.regions:
        vrep = verify(primary, compare, mode=mode, font=font, size=size, block=block, sigma=sigma, jitter=jitter, scatter=scatter, noise_std=noise_std, rect=rect, x=x, baseline=baseline, advance=advance, backend=backend, margin=margin, diff_out=diff_out)
        report.diff_image = vrep.diff_image

    return report


def verify(
    image_path: Path,
    candidates: list[str],
    *,
    mode: str = "auto",
    font: Path | None = None,
    size: int | None = None,
    block: float | None = None,
    sigma: float | None = None,
    jitter: float | None = None,
    scatter: int | None = None,
    noise_std: float | None = None,
    rect: tuple[int, int, int, int] | None = None,
    x: float | None = None,
    baseline: float | None = None,
    advance: float | None = None,
    sampling_dx: float = 0.0,
    sampling_dy: float = 0.0,
    backend: str = "freetype",
    margin: float = 0.0,
    diff_out: Path | None = None,
) -> UnmosaicReport:
    """Physically re-render & re-degrade candidate strings under unified kernel F_theta / P_theta."""
    if not candidates:
        raise ValueError("verify requires at least one candidate string")
    full_img = _load_luma(Path(image_path))
    h, w = full_img.shape
    if rect is not None:
        rx, ry, rw, rh = rect
        crop = full_img[ry : ry + rh, rx : rx + rw]
        box = RegionBox(int(rx), int(ry), int(rw), int(rh))
    else:
        crop = full_img
        box = RegionBox(0, 0, w, h)

    spec = probe_region_degradation(crop)
    if mode not in ("auto", "mosaic"):
        spec.kind = "gaussian_blur" if mode == "blur" else mode
    if block is not None and block > 0:
        spec.block_x = float(block)
        spec.block_y = float(block)
    if sigma is not None and sigma > 0:
        spec.sigma_x = float(sigma)
        spec.sigma_y = float(sigma)
    if jitter is not None and jitter >= 0:
        spec.jitter_radius = float(jitter)
    if scatter is not None and scatter >= 0:
        spec.scatter_radius = int(scatter)
    if noise_std is not None and noise_std >= 0:
        spec.noise_std = float(noise_std)
    spec.sample_dx = sampling_dx
    spec.sample_dy = sampling_dy

    is_cjk = any(ord(ch) > 127 for s in candidates for ch in s)
    use_font = resolve_font("zh" if is_cjk else "en", explicit=font)
    use_size = int(size) if size is not None else max(16, int(round(crop.shape[0] * 0.65)))
    use_adv = float(advance) if advance is not None else float(use_size if is_cjk else round(use_size * 0.62))
    use_x = float(x) if x is not None else 4.0
    use_base = float(baseline) if baseline is not None else float(int(round(crop.shape[0] * 0.78)))

    clean_preds = [
        render_line(
            s,
            use_font,
            size=use_size,
            width=crop.shape[1],
            height=crop.shape[0],
            x=use_x,
            baseline=use_base,
            advance=use_adv,
            fg=spec.fg,
            bg=spec.bg,
            backend=backend,
        )
        for s in candidates
    ]

    diff_items: list[tuple[str, np.ndarray, float]] = []
    cand_results: list[CandidateResult] = []

    if spec.is_stochastic:
        batch = np.stack(clean_preds, axis=0)
        hists, mins, maxs = build_block_distributions(batch, spec, n_bins=16)
        obs_vals = extract_block_values(crop, spec)
        obs_sigma = max(10.0, spec.noise_std * 1.5 + 4.0)
        scores = score_marginal_log_likelihood(obs_vals, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=spec.dither_bound)
        best_text, tied_best, _gap, is_unc, _cred, _top = calibrate_ties(scores, candidates, margin=margin, is_log_lik=True)
        for i, s in enumerate(candidates):
            det_p = apply_forward(clean_preds[i], DegradationSpec(kind="mean_srgb", block_x=spec.block_x, block_y=spec.block_y, fg=spec.fg, bg=spec.bg))
            m = score_residual(det_p, crop, spec=spec)
            m.log_likelihood = round(float(scores[i]), 4)
            cand_results.append(CandidateResult(text=s, score=round(float(scores[i]), 4), engine="unmosaic.verify", metrics=m, is_log_lik=True))
            diff_items.append((s, det_p, float(scores[i])))
        cand_results.sort(key=lambda c: c.score, reverse=True)
    else:
        scores_arr = np.empty(len(candidates), dtype=np.float32)
        for i, s in enumerate(candidates):
            pred = apply_forward(clean_preds[i], spec)
            m = score_residual(pred, crop, spec=spec)
            scores_arr[i] = m.rmse
            cand_results.append(CandidateResult(text=s, score=round(m.rmse, 4), engine="unmosaic.verify", metrics=m, is_log_lik=False))
            diff_items.append((s, pred, m.rmse))
        best_text, tied_best, _gap, is_unc, _cred, _top = calibrate_ties(scores_arr, candidates, margin=margin, is_log_lik=False)
        cand_results.sort(key=lambda c: c.score)

    best_cand = cand_results[0]
    honest = f"□ ({tied_best} tied)" if tied_best > 1 else best_text
    saved_diff = None
    if diff_out is not None:
        saved_diff = str(render_diff_image(crop, diff_items, Path(diff_out)))

    region = RegionResult(
        region_id=1,
        box=box,
        spec=spec,
        engine="unmosaic.verify",
        best_text=best_text,
        phys_only_text=best_text,
        honest_text=honest,
        metrics=best_cand.metrics or ResidualMetrics(rmse=0.0, mae=0.0, max_err=0.0),
        candidates=cand_results,
        variants=get_variants(best_text) if is_cjk else [],
        notes=[f"tied={tied_best}", f"uncertain={is_unc}"],
    )
    return UnmosaicReport(images=[str(image_path)], regions=[region], mode="verify", diff_image=saved_diff)
