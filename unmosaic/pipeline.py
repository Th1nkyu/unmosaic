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
from unmosaic.paths import _font_covers_charset, list_proportional_fonts, resolve_font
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
    _box_mean_sprites,
    _dp_gmm_perturbed_dfa,
    _dp_point_sample_dfa,
    _extract_active_alpha_grids_with_coords,
    _is_subseq,
    _render_proportional_sprites,
    estimate_stochastic_spec,
    solve_cjk_point_line,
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
        if advance is not None or count is not None:
            return False
        has_wm = bool(wm_row and wm_row.get("text") and wm_row.get("status") not in ("unmatched", "error"))
        if has_wm:
            return False
        if s.kind in ("point_sample", "stochastic_point"):
            return bool(charset) or lang in ("en", "mixed", "auto")
        if s.kind in ("jittered_mean", "pixel_scatter"):
            return bool(charset)
        return False

    # Multi-line long-to-short calibration: solve the widest line first to anchor font/size/b_orig/sx0
    prop_indices = [i for i, (_, _b, s, w) in enumerate(prepared) if _is_proportional_target(s, w)]
    solve_order = sorted(prop_indices, key=lambda i: -prepared[i][1].w) + [i for i in range(len(prepared)) if i not in prop_indices]
    shared_cal: dict[str, Any] | None = None
    shared_anchor_meta: dict[str, Any] = {}
    prop_cals: dict[int, dict[str, Any]] = {}
    prop_meta: dict[int, tuple[str, list[Path] | None, str]] = {}
    results_by_orig: dict[int, RegionResult] = {}
    blind_resolved: set[int] = set()

    def _same_bubble_pair(b1: RegionBox, m1: dict[str, Any], b2: RegionBox, m2: dict[str, Any], bx_ref: float) -> bool:
        if "bubble_id" in m1 and "bubble_id" in m2 and m1["bubble_id"] != m2["bubble_id"]:
            return False
        return abs(b1.x - b2.x) <= max(32.0, 2.5 * bx_ref)

    def _with_sx_shift(cal: dict[str, Any] | None, box_x: int) -> dict[str, Any] | None:
        if cal is None or "anchor_x" not in cal:
            return cal
        bx_ref = max(1.0, float(cal.get("anchor_bx", 1.0)))
        bo_ref = int(round(float(cal.get("b_orig", bx_ref))))
        shift = int(round((box_x - int(cal["anchor_x"])) / bx_ref)) * bo_ref
        return {**cal, "sx_shift": shift}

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

        # Proportional point-sample / stochastic_point route (supports blind CJK/Latin competition, --charset, --subseq, --not-substr)
        if _is_proportional_target(spec, wm_row):
            rgb_crop_frames = [rgb[box.y : box.y + box.h, box.x : box.x + box.w] for rgb in all_rgb]
            if charset is None and advance is None and count is None and spec.kind in ("point_sample", "stochastic_point"):
                use_zh_fonts = None
                if font is not None:
                    zh_cand = resolve_font("zh", explicit=font)
                    if _font_covers_charset(zh_cand, "中"):
                        use_zh_fonts = [zh_cand]
                zh_lm_w = 0.25 if lm_weight is None else float(lm_weight)
                if lang == "zh":
                    zh_reg, _ = solve_cjk_point_line(
                        rgb_crop_frames, spec, font_paths=use_zh_fonts, size=size,
                        lm_weight=zh_lm_w, margin=margin,
                    )
                    if mode == "auto" and spec.kind == "point_sample" and (zh_reg.metrics.rmse / 255.0) > 0.025:
                        zh_esc, _ = solve_cjk_point_line(
                            rgb_crop_frames, spec, font_paths=use_zh_fonts, size=size,
                            pert_r=1, lm_weight=zh_lm_w, margin=margin,
                        )
                        zh_esc.escalated_to_stochastic = True
                        zh_esc.notes.append("auto_escalated=cjk_jitter_r1")
                        zh_reg = zh_esc
                    zh_reg.region_id = rid
                    zh_reg.box = box
                    results_by_orig[orig_idx] = zh_reg
                    blind_resolved.add(orig_idx)
                    continue

                if lang == "auto":
                    en_cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
                    if font is not None:
                        en_fonts = [resolve_font("en", explicit=font)]
                    else:
                        en_pref = ("pingfang", "msyh", "wechatsans", "misans", "segoe ui", "arial")
                        en_seen: set[Path] = set()
                        en_fonts = []
                        for hint in en_pref:
                            try:
                                fp_h = resolve_font("en", family_hint=hint)
                            except FileNotFoundError:
                                continue
                            if fp_h.resolve() not in en_seen and _font_covers_charset(fp_h, en_cs):
                                en_seen.add(fp_h.resolve())
                                en_fonts.append(fp_h.resolve())
                        if not en_fonts:
                            en_fonts = list_proportional_fonts(en_cs)[:6]
                    en_reg, en_cal = solve_proportional_line(
                        rgb_crop_frames, spec, charset=en_cs, font_paths=en_fonts, size=size,
                        lang="en", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                    )
                    if mode == "auto" and spec.kind == "point_sample" and (en_reg.metrics.rmse / 255.0) > 0.015:
                        e_top: list[Path] = []
                        e_seen: set[Path] = set()
                        for fp_s in [en_cal.get("font_path"), *[tc.get("font_path") for tc in (en_cal.get("top_cals") or [])]]:
                            if fp_s and Path(fp_s).is_file() and Path(fp_s).resolve() not in e_seen:
                                e_seen.add(Path(fp_s).resolve())
                                e_top.append(Path(fp_s).resolve())
                            if len(e_top) >= 3:
                                break
                        if e_top:
                            e_spec = DegradationSpec(
                                kind="stochastic_point", block_x=spec.block_x, block_y=spec.block_y,
                                offset_x=spec.offset_x, offset_y=spec.offset_y,
                                sample_dx=spec.sample_dx, sample_dy=spec.sample_dy,
                                jitter_radius=1.0, noise_std=spec.noise_std,
                                dither_bound=spec.dither_bound, fg=spec.fg, bg=spec.bg,
                            )
                            en_esc, _ = solve_proportional_line(
                                rgb_crop_frames, e_spec, charset=en_cs, font_paths=e_top, size=size,
                                lang="en", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                            )
                            en_esc.escalated_to_stochastic = True
                            en_esc.notes.append("auto_escalated=jitter_r1")
                            en_reg = en_esc

                    en_det_lock = (not en_reg.escalated_to_stochastic) and (en_reg.metrics.rmse / 255.0) <= 0.015
                    zh_reg, _ = solve_cjk_point_line(
                        rgb_crop_frames, spec, font_paths=use_zh_fonts, size=size,
                        lm_weight=zh_lm_w, margin=margin,
                    )
                    if not en_det_lock and mode == "auto" and spec.kind == "point_sample" and (zh_reg.metrics.rmse / 255.0) > 0.015:
                        zh_esc, _ = solve_cjk_point_line(
                            rgb_crop_frames, spec, font_paths=use_zh_fonts, size=size,
                            pert_r=1, lm_weight=zh_lm_w, margin=margin,
                        )
                        zh_esc.escalated_to_stochastic = True
                        zh_esc.notes.append("auto_escalated=cjk_jitter_r1")
                        zh_reg = zh_esc

                    zh_det_lock = (not zh_reg.escalated_to_stochastic) and (zh_reg.metrics.rmse / 255.0) <= 0.015
                    if en_det_lock and zh_reg.escalated_to_stochastic:
                        zh_wins = False
                    elif zh_det_lock and en_reg.escalated_to_stochastic:
                        zh_wins = True
                    else:
                        en_has_ll = en_reg.metrics.log_likelihood is not None
                        zh_has_ll = zh_reg.metrics.log_likelihood is not None
                        if en_has_ll and zh_has_ll:
                            en_bic = -float(en_reg.metrics.log_likelihood) + 0.5 * max(1, len(en_reg.best_text)) * math.log(len(en_cs))
                            zh_bic = -float(zh_reg.metrics.log_likelihood) + 0.5 * max(1, len(zh_reg.best_text)) * math.log(2000)
                            zh_wins = zh_bic < en_bic
                        else:
                            en_bpc = max(1.0, (box.w / max(1.0, float(spec.block_x))) / max(1, len(en_reg.best_text)))
                            zh_bpc = max(1.0, (box.w / max(1.0, float(spec.block_x))) / max(1, len(zh_reg.best_text)))
                            en_cs_sc = cross_script_score(en_reg.metrics.rmse, len(en_cs), en_bpc)
                            zh_cs_sc = cross_script_score(zh_reg.metrics.rmse, 2000, zh_bpc)
                            zh_wins = zh_cs_sc < en_cs_sc

                    winner, loser = (zh_reg, en_reg) if zh_wins else (en_reg, zh_reg)
                    loser_ll = loser.metrics.log_likelihood is not None
                    loser_score = float(loser.metrics.log_likelihood) if loser_ll else float(loser.metrics.rmse)
                    winner.alt_script_hypothesis = CandidateResult(
                        text=loser.best_text,
                        score=round(loser_score, 4),
                        engine=loser.engine,
                        is_log_lik=loser_ll,
                    )
                    winner.region_id = rid
                    winner.box = box
                    results_by_orig[orig_idx] = winner
                    blind_resolved.add(orig_idx)
                    continue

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
            is_ml_constrained = len(prop_indices) == 2 and bool(subseq or not_substr)
            is_single_prop = len(prop_indices) == 1
            use_subseq = subseq if (is_single_prop or is_ml_constrained) else ""
            use_not_substr = not_substr if (is_single_prop or is_ml_constrained) else ""
            use_cal = None
            if shared_cal is not None and (is_ml_constrained or _same_bubble_pair(shared_anchor_meta["box"], shared_anchor_meta["wm"], box, wm_row, float(spec.block_x))):
                use_cal = _with_sx_shift(shared_cal, box.x)
            p_reg, cal = solve_proportional_line(
                rgb_crop_frames,
                spec,
                charset=use_charset,
                font_paths=use_fonts,
                size=size,
                calibration=use_cal,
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
                shared_anchor_meta = {"box": box, "wm": wm_row}
                if int(cal.get("n_cols", 0)) > 12:
                    shared_cal = {
                        "font_path": cal["font_path"],
                        "size": cal["size"],
                        "b_orig": cal.get("b_orig", spec.block_x),
                        "no_hint": cal.get("no_hint", False),
                        "sx0": cal["sx0"],
                        "free_baseline": True,
                        "anchor_x": box.x,
                        "anchor_bx": 4.0 if spec.kind == "pixel_scatter" else float(spec.block_x),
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

        # Non-bubble deterministic mosaic -> unpixel (always crop sub-regions; normalize only tinted bubbles)
        use_bs = int(round(block)) if (block is not None and block > 0) else (int(round(spec.block_x)) if spec.block_x >= 2 else None)
        needs_crop = (spec.bg < 235) or (box.w < primary_arr.shape[1] - 4) or (box.h < primary_arr.shape[0] - 4)
        if needs_crop:
            import tempfile

            if spec.bg < 235:
                denom = max(1.0, float(spec.bg - spec.fg))
                norm_crop = np.clip((crop_arr - float(spec.fg)) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                norm_crop = np.clip(crop_arr, 0.0, 255.0).astype(np.uint8)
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

    def _is_gmm_spec(s: DegradationSpec) -> bool:
        bx_s = 4.0 if s.kind == "pixel_scatter" else float(s.block_x)
        by_s = 4.0 if s.kind == "pixel_scatter" else float(s.block_y)
        return (s.kind == "stochastic_point" and 0.0 < float(s.jitter_radius) < min(bx_s, by_s) * 0.5) or s.kind in ("jittered_mean", "pixel_scatter")

    def _rerank_and_join_two_prop(
        i1: int,
        i2: int,
        specs_override: dict[int, DegradationSpec] | None = None,
        *,
        allow_rerank: bool = True,
    ) -> float | None:
        """Jointly re-rank top-K fonts on (long, short) lines and enforce cross-line DFA constraints."""
        o1, b1, s1_0, _ = prepared[i1]
        o2, b2, s2_0, _ = prepared[i2]
        s1 = specs_override[o1] if (specs_override and o1 in specs_override) else s1_0
        s2 = specs_override[o2] if (specs_override and o2 in specs_override) else s2_0
        is_gmm1, is_gmm2 = _is_gmm_spec(s1), _is_gmm_spec(s2)
        if not ((s1.kind == "point_sample" and s2.kind == "point_sample") or (is_gmm1 and is_gmm2)):
            return None
        if o1 not in prop_cals or o2 not in prop_cals:
            return None
        is_gmm = is_gmm1 and is_gmm2
        long_o, short_o = (o1, o2) if b1.w >= b2.w else (o2, o1)
        long_b, short_b = (b1, b2) if b1.w >= b2.w else (b2, b1)
        long_s, short_s = (s1, s2) if b1.w >= b2.w else (s2, s1)
        lc, sc = prop_cals[long_o], prop_cals[short_o]

        def _lock_cal(c_ref: dict[str, Any], s_ref: DegradationSpec, sx_shift: int = 0) -> dict[str, Any]:
            return {
                "font_path": c_ref["font_path"],
                "size": c_ref["size"],
                "b_orig": c_ref.get("b_orig", s_ref.block_x),
                "no_hint": c_ref.get("no_hint", False),
                "sx0": c_ref["sx0"],
                "free_baseline": True,
                "sx_shift": sx_shift,
            }

        def _eval_short(c_ref: dict[str, Any]) -> tuple[RegionResult, dict[str, Any]]:
            s_frames = [rgb[short_b.y : short_b.y + short_b.h, short_b.x : short_b.x + short_b.w] for rgb in all_rgb]
            s_cs, s_fonts, s_lang = prop_meta[short_o]
            s_bx_ref = 4.0 if long_s.kind == "pixel_scatter" else float(long_s.block_x)
            s_shift = int(round((short_b.x - long_b.x) / max(1.0, s_bx_ref))) * int(round(float(c_ref.get("b_orig", s_bx_ref))))
            return solve_proportional_line(
                s_frames, short_s, charset=s_cs, font_paths=s_fonts, size=c_ref["size"],
                calibration=_lock_cal(c_ref, short_s, sx_shift=s_shift), lang=s_lang, lm_weight=use_lm_weight,
                margin=margin, min_gap=min_gap,
                subseq=subseq if (subseq or not_substr) else "", not_substr=not_substr,
                accept_partial_subseq=bool(subseq or not_substr),
            )

        def _same_font_cfg(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
            return (
                Path(ca["font_path"]).resolve() == Path(cb["font_path"]).resolve()
                and float(ca["size"]) == float(cb["size"])
                and float(ca.get("b_orig", long_s.block_x)) == float(cb.get("b_orig", short_s.block_x))
                and bool(ca.get("no_hint", False)) == bool(cb.get("no_hint", False))
            )

        # Ensure short line matches current long winner first
        if not _same_font_cfg(lc, sc):
            was_esc_s = results_by_orig[short_o].escalated_to_stochastic
            res_s, cal_s = _eval_short(lc)
            res_s.region_id = short_o + 1
            res_s.box = short_b
            res_s.escalated_to_stochastic = was_esc_s
            results_by_orig[short_o] = res_s
            prop_cals[short_o] = cal_s
            sc = cal_s

        # Joint top-4 font re-ranking to prevent single-line overfitting (e.g. L1 low / L2 blowup)
        if allow_rerank and font is None:
            top_cands = lc.get("top_cals") or []
            if len(top_cands) > 1:
                def _line_score(c_d: dict[str, Any], reg_d: RegionResult) -> float:
                    if is_gmm:
                        return float(c_d.get("nll", -(reg_d.metrics.log_likelihood or -9999.0)))
                    return float(reg_d.metrics.rmse) / 255.0

                n_long_est = max(1.0, float(lc.get("n_cols", 1) * 4))
                n_short_est = max(1.0, float(sc.get("n_cols", 1) * 5))
                cur_ls = _line_score(lc, results_by_orig[long_o])
                cur_ss = _line_score(sc, results_by_orig[short_o])
                cur_joint = (cur_ls + cur_ss) if is_gmm else math.sqrt((cur_ls * cur_ls * n_long_est + cur_ss * cur_ss * n_short_est) / (n_long_est + n_short_est))
                best_tc = None
                best_tc_s = None
                best_joint_val = cur_joint
                if is_gmm or cur_joint >= 0.008:
                    for tc in top_cands[:4]:
                        if _same_font_cfg(tc, lc) or "score" not in tc:
                            continue
                        tc_ls = float(tc["score"])
                        res_t, cal_t = _eval_short(tc)
                        tc_ss = _line_score(cal_t, res_t)
                        j_val = (tc_ls + tc_ss) if is_gmm else math.sqrt((tc_ls * tc_ls * n_long_est + tc_ss * tc_ss * n_short_est) / (n_long_est + n_short_est))
                        if j_val + (0.5 if is_gmm else 0.0005) < best_joint_val:
                            best_joint_val = j_val
                            best_tc = tc
                            best_tc_s = (res_t, cal_t)
                if best_tc is not None and best_tc_s is not None:
                    was_esc_l = results_by_orig[long_o].escalated_to_stochastic
                    was_esc_s = results_by_orig[short_o].escalated_to_stochastic
                    l_frames = [rgb[long_b.y : long_b.y + long_b.h, long_b.x : long_b.x + long_b.w] for rgb in all_rgb]
                    l_cs, l_fonts, l_lang = prop_meta[long_o]
                    res_l, cal_l = solve_proportional_line(
                        l_frames, long_s, charset=l_cs, font_paths=l_fonts, size=best_tc["size"],
                        calibration=_lock_cal(best_tc, long_s), lang=l_lang, lm_weight=use_lm_weight,
                        margin=margin, min_gap=min_gap,
                        subseq=subseq if (subseq or not_substr) else "", not_substr=not_substr,
                        accept_partial_subseq=bool(subseq or not_substr),
                    )
                    res_l.region_id = long_o + 1
                    res_l.box = long_b
                    res_l.escalated_to_stochastic = was_esc_l
                    results_by_orig[long_o] = res_l
                    prop_cals[long_o] = cal_l
                    res_t, cal_t = best_tc_s
                    res_t.region_id = short_o + 1
                    res_t.box = short_b
                    res_t.escalated_to_stochastic = was_esc_s
                    results_by_orig[short_o] = res_t
                    prop_cals[short_o] = cal_t

        best_fit_alpha: float | None = None
        if not is_gmm:
            n_l = max(1.0, float(prop_cals[o1].get("n_cols", 1) * 4))
            n_r = max(1.0, float(prop_cals[o2].get("n_cols", 1) * 5))
            r1_a = float(results_by_orig[o1].metrics.rmse) / 255.0
            r2_a = float(results_by_orig[o2].metrics.rmse) / 255.0
            best_fit_alpha = math.sqrt((r1_a * r1_a * n_l + r2_a * r2_a * n_r) / (n_l + n_r))

        if subseq or not_substr:
            c1, c2 = prop_cals[o1], prop_cals[o2]
            l1_cs = prop_meta[o1][0]
            l2_cs = prop_meta[o2][0]
            bo1 = float(c1.get("b_orig", s1.block_x))
            bo2 = float(c2.get("b_orig", s2.block_x))
            crops1 = [rgb[b1.y : b1.y + b1.h, b1.x : b1.x + b1.w] for rgb in all_rgb]
            crops2 = [rgb[b2.y : b2.y + b2.h, b2.x : b2.x + b2.w] for rgb in all_rgb]
            oa1_l, xr1, yr1 = _extract_active_alpha_grids_with_coords(crops1, s1)
            oa2_l, xr2, yr2 = _extract_active_alpha_grids_with_coords(crops2, s2)
            oa1_st = np.stack(oa1_l, axis=0).astype(np.float32)
            oa2_st = np.stack(oa2_l, axis=0).astype(np.float32)
            oa1, oa2 = oa1_l[0], oa2_l[0]
            bx1 = 4.0 if s1.kind == "pixel_scatter" else float(s1.block_x)
            bx2 = 4.0 if s2.kind == "pixel_scatter" else float(s2.block_x)
            by1_s = 4.0 if s1.kind == "pixel_scatter" else float(s1.block_y)
            by2_s = 4.0 if s2.kind == "pixel_scatter" else float(s2.block_y)
            same1 = abs(bo1 - bx1) <= 1e-4
            same2 = abs(bo2 - bx2) <= 1e-4
            n1, n2 = float(oa1.size), float(oa2.size)
            sp1, adv1, hg1, wg1, by1, xp1 = _render_proportional_sprites(
                Path(c1["font_path"]), float(c1["size"]), l1_cs, no_hint=bool(c1.get("no_hint", False))
            )
            sp2, adv2, hg2, wg2, by2, xp2 = _render_proportional_sprites(
                Path(c2["font_path"]), float(c2["size"]), l2_cs, no_hint=bool(c2.get("no_hint", False))
            )
            if is_gmm:
                pr1 = int(c1.get("pert_r", 1))
                pr2 = int(c2.get("pert_r", 1))
                sa1 = float(c1.get("sigma_alpha", 0.04))
                sa2 = float(c2.get("sigma_alpha", 0.04))
                im1 = bool(c1.get("is_mean", False))
                im2 = bool(c2.get("is_mean", False))
                if im1:
                    sp1 = _box_mean_sprites(sp1, max(1, int(round(by1_s if same1 else bo1))), max(1, int(round(bo1))))
                if im2:
                    sp2 = _box_mean_sprites(sp2, max(1, int(round(by2_s if same2 else bo2))), max(1, int(round(bo2))))
                pools1 = c1.get("state_pools")
                if not pools1:
                    _, pools1 = _dp_gmm_perturbed_dfa(
                        oa1_st, bx1, by1_s, sp1, adv1, hg1, wg1, by1, xp1,
                        l1_cs, float(c1["sx0"]), float(c1["base_rel"]),
                        pert_r=pr1, sigma_alpha=sa1, subseq=subseq, not_substr=not_substr,
                        top_k=32, accept_any_subseq_state=True,
                        step_x=bo1, step_y=(by1_s if same1 else bo1), q=4,
                        xs_rel=(xr1 if same1 else None), ys_rel=(yr1 if same1 else None), is_mean=im1,
                    )
                g_pairs: list[tuple[float, float, float, str, str]] = []
                for ss, items1 in (pools1 or {}).items():
                    if not items1:
                        continue
                    rem_sub = subseq[ss:] if ss <= len(subseq) else ""
                    pool2_g, _ = _dp_gmm_perturbed_dfa(
                        oa2_st, bx2, by2_s, sp2, adv2, hg2, wg2, by2, xp2,
                        l2_cs, float(c2["sx0"]), float(c2["base_rel"]),
                        pert_r=pr2, sigma_alpha=sa2, subseq=rem_sub, not_substr=not_substr,
                        top_k=16, accept_any_subseq_state=False,
                        step_x=bo2, step_y=(by2_s if same2 else bo2), q=4,
                        xs_rel=(xr2 if same2 else None), ys_rel=(yr2 if same2 else None), is_mean=im2,
                    )
                    for nll1, t1 in items1[:16]:
                        for nll2, t2 in pool2_g[:16]:
                            joined = t1 + t2
                            if subseq and not _is_subseq(subseq, joined):
                                continue
                            if not_substr and not_substr in joined:
                                continue
                            g_pairs.append((nll1 + nll2, nll1, nll2, t1, t2))
                if g_pairs:
                    g_pairs.sort(key=lambda t: t[0])
                    best_jn, bn1, bn2, bt1, bt2 = g_pairs[0]
                    nlls_arr = np.array([p[0] for p in g_pairs[:32]], dtype=np.float64)
                    probs = np.exp(-np.clip(nlls_arr - nlls_arr[0], 0.0, 80.0))
                    probs /= np.sum(probs)
                    cum = np.cumsum(probs)
                    k_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
                    cred_pairs = g_pairs[: min(k_cred, len(nlls_arr))]
                    for reg_o, b_txt, b_n, p_idx in ((o1, bt1, bn1, 3), (o2, bt2, bn2, 4)):
                        reg = results_by_orig[reg_o]
                        reg.best_text = b_txt
                        reg.phys_only_text = b_txt
                        pos_list_g: list[PositionInfo] = []
                        h_chars_g: list[str] = []
                        for ci, ch in enumerate(b_txt):
                            alts = list(dict.fromkeys(p[p_idx][ci] for p in cred_pairs if ci < len(p[p_idx])))
                            pos_prob = float(sum(probs[k] for k in range(len(probs)) if ci < len(g_pairs[k][p_idx]) and g_pairs[k][p_idx][ci] == ch))
                            is_u = len(alts) > 1 or pos_prob < 0.80
                            disp = "□" if is_u else ch
                            h_chars_g.append(disp)
                            pos_list_g.append(PositionInfo(
                                index=ci, best_char=ch, phys_char=ch, display_char=disp,
                                tied_best=max(1, len(alts)),
                                local_gap=round(float(nlls_arr[1] - nlls_arr[0]) if len(nlls_arr) > 1 else 10.0, 4),
                                is_uncertain=is_u, credible_set_95=alts[:16],
                            ))
                        reg.positions = pos_list_g
                        reg.honest_text = "".join(h_chars_g)
                        reg.metrics.log_likelihood = round(-float(b_n), 4)
                        uniq_l = list(dict.fromkeys(p[p_idx] for p in g_pairs))[:8]
                        reg.candidates = [CandidateResult(text=t, score=round(-b_n, 4), engine=reg.engine, is_log_lik=True) for t in uniq_l]
                        reg.notes.append(f"joined_nll={best_jn:.2f}")
                    report.notes.append(f"joined_constraint=ok (cred_pairs={len(cred_pairs)})")
                else:
                    report.notes.append("joined_constraint=unsatisfied")
            else:
                pools1 = c1.get("state_pools")
                if not pools1:
                    _, pools1 = _dp_point_sample_dfa(
                        oa1, bx1, by1_s, sp1, adv1, hg1, wg1, by1, xp1,
                        l1_cs, float(c1["sx0"]), float(c1["base_rel"]),
                        subseq=subseq, not_substr=not_substr, top_k=32, accept_any_subseq_state=True,
                        step_x=bo1, step_y=(by1_s if same1 else bo1), q=4,
                        xs_rel=(xr1 if same1 else None), ys_rel=(yr1 if same1 else None),
                    )
                pairs: list[tuple[float, float, float, str, str]] = []
                for ss, items1 in (pools1 or {}).items():
                    if not items1:
                        continue
                    rem_sub = subseq[ss:] if ss <= len(subseq) else ""
                    pool2, _ = _dp_point_sample_dfa(
                        oa2, bx2, by2_s, sp2, adv2, hg2, wg2, by2, xp2,
                        l2_cs, float(c2["sx0"]), float(c2["base_rel"]),
                        subseq=rem_sub, not_substr=not_substr, top_k=16, accept_any_subseq_state=False,
                        step_x=bo2, step_y=(by2_s if same2 else bo2), q=4,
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
                    best_fit_alpha = best_j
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
        return best_fit_alpha

    # Joint multi-line re-ranking, cross-line DFA join, and true mode="auto" escalation
    prop_ordered = [i for i in sorted(prop_indices, key=lambda i: prepared[i][0]) if prepared[i][0] not in blind_resolved]
    fit_alpha_det: float | None = None
    if len(prop_ordered) == 2:
        _o1, _b1, _s1, _m1 = prepared[prop_ordered[0]]
        _o2, _b2, _s2, _m2 = prepared[prop_ordered[1]]
        if bool(subseq or not_substr) or _same_bubble_pair(_b1, _m1, _b2, _m2, float(_s1.block_x)):
            fit_alpha_det = _rerank_and_join_two_prop(prop_ordered[0], prop_ordered[1])
    elif len(prop_ordered) == 1:
        o_only = prepared[prop_ordered[0]][0]
        s_only = prepared[prop_ordered[0]][2]
        if s_only.kind == "point_sample" and o_only in results_by_orig:
            fit_alpha_det = float(results_by_orig[o_only].metrics.rmse) / 255.0

    # Auto-escalate deterministic point_sample -> jittered GMM perturbation DP when residual proves mismatch.
    long_i_det = max(prop_ordered, key=lambda i: prepared[i][1].w) if prop_ordered else -1
    long_o_det_chk = prepared[long_i_det][0] if long_i_det >= 0 else -1
    long_alpha_det = (
        float(results_by_orig[long_o_det_chk].metrics.rmse) / 255.0
        if long_o_det_chk in results_by_orig
        else (fit_alpha_det or 0.0)
    )
    if (
        mode == "auto"
        and jitter is None
        and fit_alpha_det is not None
        and fit_alpha_det > 0.020
        and long_alpha_det > 0.015
        and len(prop_ordered) in (1, 2)
        and all(prepared[i][2].kind == "point_sample" for i in prop_ordered)
    ):
        long_i = long_i_det
        long_o_det = long_o_det_chk
        lc_det = prop_cals.get(long_o_det, {})
        if font is not None:
            esc_fonts: list[Path] = [resolve_font("en" if lang == "en" else "zh", explicit=font)]
        else:
            esc_seen: set[Path] = set()
            esc_fonts = []
            for fp_s in [lc_det.get("font_path"), *[tc.get("font_path") for tc in (lc_det.get("top_cals") or [])]]:
                if not fp_s:
                    continue
                fp_p = Path(fp_s)
                if fp_p.is_file() and fp_p.resolve() not in esc_seen:
                    esc_seen.add(fp_p.resolve())
                    esc_fonts.append(fp_p)
                if len(esc_fonts) >= 3:
                    break
        esc_sizes: list[int] | None = None
        if size is None and lc_det.get("size") is not None:
            l_bx_det = max(1.0, float(prepared[long_i][2].block_x))
            l_bo_det = max(1.0, float(lc_det.get("b_orig", l_bx_det)))
            est_sz = int(round(float(lc_det["size"]) * l_bx_det / l_bo_det))
            esc_sizes = sorted({max(16, est_sz + d) for d in (-2, 0, 2)})
        if esc_fonts:
            esc_specs: dict[int, DegradationSpec] = {}
            esc_order = sorted(prop_ordered, key=lambda i: -prepared[i][1].w)
            esc_shared: dict[str, Any] | None = None
            is_ml_esc = len(esc_order) == 2 and bool(subseq or not_substr)
            for idx_e in esc_order:
                eo, eb, es_0, _ = prepared[idx_e]
                e_spec = DegradationSpec(
                    kind="stochastic_point",
                    block_x=es_0.block_x,
                    block_y=es_0.block_y,
                    offset_x=es_0.offset_x,
                    offset_y=es_0.offset_y,
                    sample_dx=es_0.sample_dx,
                    sample_dy=es_0.sample_dy,
                    jitter_radius=1.0,
                    noise_std=es_0.noise_std,
                    dither_bound=es_0.dither_bound,
                    fg=es_0.fg,
                    bg=es_0.bg,
                )
                esc_specs[eo] = e_spec
                e_cs, _e_f, e_lang = prop_meta[eo]
                e_frames = [rgb[eb.y : eb.y + eb.h, eb.x : eb.x + eb.w] for rgb in all_rgb]
                e_reg, e_cal = solve_proportional_line(
                    e_frames, e_spec, charset=e_cs, font_paths=esc_fonts, size=size, sizes=esc_sizes,
                    calibration=_with_sx_shift(esc_shared, eb.x), lang=e_lang, lm_weight=use_lm_weight,
                    margin=margin, min_gap=min_gap,
                    subseq=subseq if (len(esc_order) == 1 or is_ml_esc) else "",
                    not_substr=not_substr if (len(esc_order) == 1 or is_ml_esc) else "",
                    accept_partial_subseq=is_ml_esc,
                )
                e_reg.region_id = eo + 1
                e_reg.box = eb
                e_reg.escalated_to_stochastic = True
                e_reg.notes.append(f"det_alpha_rmse={fit_alpha_det:.4f}")
                e_reg.notes.append("auto_escalated=jitter_r1")
                results_by_orig[eo] = e_reg
                prop_cals[eo] = e_cal
                if esc_shared is None and len(esc_order) > 1:
                    esc_shared = {
                        "font_path": e_cal["font_path"],
                        "size": e_cal["size"],
                        "b_orig": e_cal.get("b_orig", e_spec.block_x),
                        "no_hint": e_cal.get("no_hint", False),
                        "sx0": e_cal["sx0"],
                        "free_baseline": True,
                        "anchor_x": eb.x,
                        "anchor_bx": float(e_spec.block_x),
                    }
            # Clear prior deterministic joined_constraint note before recording escalated result
            report.notes = [n for n in report.notes if not n.startswith("joined_constraint=")]
            if len(prop_ordered) == 2:
                _rerank_and_join_two_prop(prop_ordered[0], prop_ordered[1], specs_override=esc_specs)
            report.notes.append("auto_escalated=jitter_r1")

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
