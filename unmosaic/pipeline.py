"""Unified 5-layer operator pipeline: Detect -> NativeGrid/Raster -> Rust Lattice -> Gated Rescorer -> Verify."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unmosaic.adapters import run_mosaic_lens, run_unpixel
from unmosaic.cjk_blur import solve_cjk_blur_line
from unmosaic.detect import detect_regions, probe_region_degradation
from unmosaic.grid import group_bubbles_for_calibration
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
from unmosaic.lattice import rerank_and_join_lines, solve_cjk_or_mixed_lattice, solve_proportional_lattice
from unmosaic.lm import en_word_nll
from unmosaic.native import MODEL_CONTINUOUS_PSF, MODEL_EXACT, MODEL_GMM_EXACT, reset_native_loader
from unmosaic.paths import _font_covers_charset, list_proportional_fonts, resolve_font
from unmosaic.raster import get_variants, render_line
from unmosaic.rescorer import build_rescorer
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
from unmosaic.stochastic import estimate_stochastic_spec, solve_stochastic_line


def cross_script_score(local_rmse: float, alphabet_size: int, blocks_per_char: float) -> float:
    """BIC-like complexity-penalized score preventing large CJK sets or packed gibberish from winning."""
    return float(local_rmse) + 1.8 * math.log2(max(2, alphabet_size)) / max(0.25, float(blocks_per_char))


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
    rmse_est = best_score_norm * 255.0
    top_items = up_res.get("top") or []
    tied_count = sum(1 for item in top_items if float(item.get("score", 1.0)) <= best_score_norm + 1e-6)
    is_tied = tied_count > 1 or not bool(up_res.get("trustworthy", False))
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for idx, ch in enumerate(best):
        alt_chars = list(dict.fromkeys(
            item["guess"][idx]
            for item in top_items
            if len(item.get("guess", "")) > idx and float(item.get("score", 1.0)) <= best_score_norm + 1e-6
        ))
        slot_tied = len(alt_chars) > 1
        disp = "□" if slot_tied else ch
        honest_chars.append(disp)
        positions.append(PositionInfo(
            index=idx, best_char=ch, phys_char=ch, display_char=disp,
            tied_best=max(1, len(alt_chars)), local_gap=0.0 if slot_tied else 1.0,
            is_uncertain=slot_tied, credible_set_95=alt_chars or [ch],
            top=[SlotCandidate(char=c, score=rmse_est) for c in (alt_chars or [ch])[:6]],
        ))
    cands = [CandidateResult(text=str(item.get("guess", "")), score=round(float(item.get("score", 1.0)) * 255.0, 4), engine=engine_label) for item in top_items[:8]]
    return RegionResult(
        region_id=1, box=box, spec=spec, engine=engine_label,
        best_text=best, phys_only_text=best, honest_text="".join(honest_chars) if best else "",
        metrics=ResidualMetrics(rmse=rmse_est, mae=rmse_est * 0.8, max_err=rmse_est),
        positions=positions, candidates=cands,
        notes=[f"font={up_res.get('font', '')}", f"tied_full={tied_count}"] if is_tied else [f"font={up_res.get('font', '')}"],
        raw_engine_meta={"unpixel_trustworthy": bool(up_res.get("trustworthy", False)), "unpixel_confidence": float(up_res.get("confidence", 0.0))},
    )


def _region_from_wechat_row(box: RegionBox, spec: DegradationSpec, row: dict[str, Any], *, region_id: int = 1) -> RegionResult:
    text = str(row.get("text") or "")
    char_opts = row.get("charOptions") or []
    err = float(row.get("error", 0.0))
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for i, ch in enumerate(text):
        opts = char_opts[i] if i < len(char_opts) else ch
        opt_list = list(opts) if opts else [ch]
        is_unc = row.get("status") == "review" and len(opt_list) > 1
        disp = "□" if is_unc else ch
        honest_chars.append(disp)
        positions.append(PositionInfo(
            index=i, best_char=ch, phys_char=opt_list[0], display_char=disp,
            tied_best=1, local_gap=0.5, is_uncertain=is_unc, credible_set_95=opt_list[:8],
            top=[SlotCandidate(char=c, score=err) for c in opt_list[:6]],
        ))
    return RegionResult(
        region_id=region_id, box=box, spec=spec, engine="wechat-mosaic",
        best_text=text, phys_only_text=text, honest_text="".join(honest_chars),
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
    row = wechat_region.raw_engine_meta
    text = wechat_region.best_text
    grid = row.get("grid") or {}
    block = float(grid.get("block", wechat_region.spec.block_x))
    rows = max(1, int(grid.get("rows", 2)))
    if not text or font_path is None or size is None or x is None or baseline is None or advance is None:
        return wechat_region
    ml = run_mosaic_lens(
        crop_path, font=font_path, size=size, x=x, baseline=baseline, advance=advance,
        count=len(text), block=block, row=0, rows=rows, offset=(0.5, 0.5),
        alphabet_name="han", compare=[text], margin=margin,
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


def _en_ui_fonts(en_cs: str, explicit_font: Path | None) -> list[Path]:
    if explicit_font is not None:
        return [resolve_font("en", explicit=explicit_font)]
    en_pref = ("pingfang", "msyh", "wechatsans", "misans", "segoe ui", "segoe ui variable", "arial")
    en_seen: set[Path] = set()
    fonts: list[Path] = []
    for hint in en_pref:
        try:
            fp_h = resolve_font("en", family_hint=hint)
        except FileNotFoundError:
            continue
        if fp_h.resolve() not in en_seen and _font_covers_charset(fp_h, en_cs):
            en_seen.add(fp_h.resolve())
            fonts.append(fp_h.resolve())
    return fonts or list_proportional_fonts(en_cs)[:6]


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
    lm_url: str | None = None,
    lm_model: str | None = None,
    phys_gate: float | None = None,
    no_native: bool = False,
    backend: str = "freetype",
) -> UnmosaicReport:
    """Run the unified 5-layer de-redaction pipeline on one image (or multiple frames)."""
    if not image_paths:
        raise ValueError("image_paths cannot be empty")
    prev_no_native = os.environ.get("UNMOSAIC_NO_NATIVE")
    if no_native:
        os.environ["UNMOSAIC_NO_NATIVE"] = "1"
        reset_native_loader()
    try:
        return _solve_impl(
            image_paths, lang=lang, mode=mode, font=font, size=size, block=block, sigma=sigma,
            jitter=jitter, scatter=scatter, noise_std=noise_std, rect=rect, count=count,
            x=x, baseline=baseline, advance=advance, alphabet=alphabet, extra_chars=extra_chars,
            prefix=prefix, suffix=suffix, charset=charset, subseq=subseq, not_substr=not_substr,
            rectify=rectify, compare=compare, margin=margin, min_gap=min_gap, diff_out=diff_out,
            scan_all=scan_all, lm_weight=lm_weight, lm_url=lm_url, lm_model=lm_model,
            phys_gate=phys_gate, backend=backend,
        )
    finally:
        if no_native:
            if prev_no_native is None:
                os.environ.pop("UNMOSAIC_NO_NATIVE", None)
            else:
                os.environ["UNMOSAIC_NO_NATIVE"] = prev_no_native
            reset_native_loader()


def _solve_impl(
    image_paths: list[Path],
    *,
    lang: str,
    mode: str,
    font: Path | None,
    size: int | None,
    block: float | None,
    sigma: float | None,
    jitter: float | None,
    scatter: int | None,
    noise_std: float | None,
    rect: tuple[int, int, int, int] | None,
    count: int | None,
    x: float | None,
    baseline: float | None,
    advance: float | None,
    alphabet: str,
    extra_chars: str,
    prefix: str,
    suffix: str,
    charset: str | None,
    subseq: str,
    not_substr: str,
    rectify: str | None,
    compare: list[str] | None,
    margin: float,
    min_gap: float,
    diff_out: Path | None,
    scan_all: bool,
    lm_weight: float | None,
    lm_url: str | None,
    lm_model: str | None,
    phys_gate: float | None,
    backend: str,
) -> UnmosaicReport:
    primary = Path(image_paths[0])
    extra_frames = [Path(p) for p in image_paths[1:]]
    report = UnmosaicReport(images=[str(p) for p in image_paths], mode="solve")

    if lm_weight is None:
        is_hex_or_digit = bool(charset) and set(charset).issubset(set("0123456789abcdefABCDEF -_:"))
        use_lm_weight = 0.0 if is_hex_or_digit else 0.2
    else:
        use_lm_weight = float(lm_weight)
    rescorer = build_rescorer(lm_url=lm_url, lm_model=lm_model, lm_weight=use_lm_weight, charset=charset)

    if rectify:
        up = run_unpixel(primary, rectify=rectify, font=font, font_size=size, block_size=int(block) if block else None, charset=charset, prefix=prefix or None)
        img_arr = _load_luma(primary)
        report.regions.append(_region_from_unpixel(RegionBox(0, 0, img_arr.shape[1], img_arr.shape[0]), DegradationSpec(kind="mean_srgb", block_x=float(block or 8.0), block_y=float(block or 8.0)), up, engine_label="unpixel.rectify"))
        return report

    detected = detect_regions(primary, rect=rect, scan_all=scan_all, mode_override=mode, skip_wechat=bool(charset) or (lang == "en"))
    all_rgb = [np.asarray(Image.open(p).convert("RGB")) for p in image_paths]
    all_arrs = [to_luma(rgb) for rgb in all_rgb]
    primary_arr = all_arrs[0]

    prepared: list[tuple[int, RegionBox, DegradationSpec, dict[str, Any]]] = []
    for orig_idx, (box, spec, wm_row) in enumerate(detected):
        if block is not None and block > 0:
            spec.block_x = spec.block_y = float(block)
        if sigma is not None and sigma > 0:
            spec.sigma_x = spec.sigma_y = float(sigma)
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
        if wm_row and wm_row.get("text") and wm_row.get("status") not in ("unmatched", "error"):
            return False
        if s.kind in ("point_sample", "stochastic_point"):
            return bool(charset) or lang in ("en", "mixed", "auto", "zh")
        if s.kind in ("mean_srgb", "mean_linear"):
            return bool(wm_row.get("bubble_cropped")) or lang in ("zh", "mixed") or bool(subseq or not_substr)
        return bool(charset) and s.kind in ("jittered_mean", "pixel_scatter")

    prop_indices = [i for i, (_, _b, s, w) in enumerate(prepared) if _is_proportional_target(s, w)]
    # Cross-bubble calibration grouping for blind multi-bubble CJK/mixed/auto screenshots
    bubble_groups = group_bubbles_for_calibration([(b, s, w) for _, b, s, w in prepared], all_rgb[0])
    group_of: dict[int, int] = {i: gi for gi, grp in enumerate(bubble_groups) for i in grp}
    solve_order = sorted(prop_indices, key=lambda i: -prepared[i][1].w) + [i for i in range(len(prepared)) if i not in prop_indices]

    shared_cal: dict[str, Any] | None = None
    shared_anchor_meta: dict[str, Any] = {}
    group_cjk_cal: dict[int, tuple[dict[str, Any], float]] = {}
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
        return {**cal, "sx_shift": int(round((box_x - int(cal["anchor_x"])) / bx_ref)) * bo_ref}

    def _solve_zh_with_ladder(
        rgb_crops: list[np.ndarray],
        spec_z: DegradationSpec,
        use_zh_fonts: list[Path] | None,
        zh_lm_w: float,
        *,
        cal_z: dict[str, Any] | None = None,
        allow_mixed: bool = False,
        en_det_lock: bool = False,
    ) -> tuple[RegionResult, dict[str, Any]]:
        init_m = MODEL_GMM_EXACT if (spec_z.kind == "stochastic_point" and float(spec_z.jitter_radius) >= 1.0) else MODEL_EXACT
        zh_reg, zh_meta = solve_cjk_or_mixed_lattice(
            rgb_crops, spec_z, font_paths=use_zh_fonts, size=size, lm_weight=zh_lm_w,
            margin=margin, calibration=cal_z, allow_mixed=allow_mixed,
            likelihood_model=init_m, rescorer=rescorer, phys_gate=phys_gate,
        )
        if not en_det_lock and mode == "auto" and spec_z.kind in ("point_sample", "mean_srgb", "mean_linear") and init_m == MODEL_EXACT and (zh_reg.metrics.rmse / 255.0) > 0.015:
            # Rung 3: continuous_psf
            zh_psf, psf_meta = solve_cjk_or_mixed_lattice(
                rgb_crops, spec_z, font_paths=[Path(zh_meta["font_path"])], size=size, lm_weight=zh_lm_w,
                margin=margin, allow_mixed=allow_mixed,
                likelihood_model=MODEL_CONTINUOUS_PSF, rescorer=rescorer, phys_gate=phys_gate,
                native_grid=zh_meta.get("native_grid"),
            )
            ex = psf_meta.get("excess_nll_per_active")
            if ex is not None and ex > 2.2:
                # Rung 4: gmm_exact (r=1) when >1px non-Gaussian jump persists
                zh_gmm, gmm_meta = solve_cjk_or_mixed_lattice(
                    rgb_crops, spec_z, font_paths=[Path(zh_meta["font_path"])], size=size, pert_r=1,
                    lm_weight=zh_lm_w, margin=margin, allow_mixed=allow_mixed,
                    likelihood_model=MODEL_GMM_EXACT, rescorer=rescorer, phys_gate=phys_gate,
                    native_grid=zh_meta.get("native_grid"),
                )
                zh_gmm.escalated_to_stochastic = True
                zh_gmm.notes.append("auto_escalated=cjk_jitter_r1")
                return zh_gmm, gmm_meta
            zh_psf.escalated_to_stochastic = True
            zh_psf.notes.append("auto_escalated=cjk_continuous_psf")
            return zh_psf, psf_meta
        return zh_reg, zh_meta

    for idx_in_prep in solve_order:
        orig_idx, box, spec, wm_row = prepared[idx_in_prep]
        rid = orig_idx + 1
        crop_arr = primary_arr[box.y : box.y + box.h, box.x : box.x + box.w]
        crop_frames = [a[box.y : box.y + box.h, box.x : box.x + box.w] for a in all_arrs]

        if mode == "red" and wm_row:
            results_by_orig[orig_idx] = _region_from_wechat_row(box, spec, wm_row, region_id=rid)
            continue

        has_matched_wm = bool(wm_row and wm_row.get("text") and wm_row.get("status") not in ("unmatched", "error"))
        if has_matched_wm and lang in ("auto", "zh", "mixed") and mode in ("auto", "mosaic"):
            reg = _region_from_wechat_row(box, spec, wm_row, region_id=rid)
            reg = _try_mosaic_lens_handoff(primary, reg, font_path=font, size=size, x=x, baseline=baseline, advance=advance, margin=margin)
            if mode == "auto" and reg.metrics.rmse > 18.0 and reg.best_text:
                s_spec = estimate_stochastic_spec(crop_arr, DegradationSpec(kind="stochastic_point", block_x=spec.block_x, block_y=spec.block_y, offset_x=spec.offset_x, offset_y=spec.offset_y, fg=spec.fg, bg=spec.bg))
                est_size = int(size) if size is not None else max(16, int(round(crop_arr.shape[0] * 0.65)))
                s_reg = solve_stochastic_line(
                    crop_frames, s_spec, font_path=resolve_font("zh", explicit=font), size=est_size,
                    x=float(x or 4.0), baseline=float(baseline or crop_arr.shape[0] * 0.78),
                    advance=float(advance or est_size), count=int(count or len(reg.best_text)),
                    alphabet_name=alphabet, extra_chars=extra_chars, lang="zh",
                    lm_weight=use_lm_weight, margin=margin, min_gap=min_gap, backend=backend,
                )
                s_reg.region_id, s_reg.box, s_reg.escalated_to_stochastic = rid, box, True
                results_by_orig[orig_idx] = s_reg
                continue
            results_by_orig[orig_idx] = reg
            continue

        if _is_proportional_target(spec, wm_row):
            rgb_crop_frames = [rgb[box.y : box.y + box.h, box.x : box.x + box.w] for rgb in all_rgb]
            if charset is None and advance is None and count is None and spec.kind in ("point_sample", "stochastic_point", "mean_srgb", "mean_linear"):
                use_zh_fonts = None
                if font is not None:
                    zc = resolve_font("zh", explicit=font)
                    if _font_covers_charset(zc, "中"):
                        use_zh_fonts = [zc]
                zh_lm_w = 0.25 if lm_weight is None else float(lm_weight)
                gi = group_of.get(idx_in_prep, -1)
                shared_zh_pair = group_cjk_cal.get(gi)
                cal_zh_in = (
                    {k: v for k, v in shared_zh_pair[0].items() if k != "native_grid"}
                    if shared_zh_pair is not None
                    else None
                )

                if lang in ("zh", "mixed"):
                    zh_reg, zh_meta = _solve_zh_with_ladder(
                        rgb_crop_frames, spec, use_zh_fonts, zh_lm_w, cal_z=cal_zh_in, allow_mixed=(lang == "mixed"),
                    )
                    # Split out sibling bubble if residual > 2.5x group anchor
                    if shared_zh_pair is not None:
                        anchor_r = shared_zh_pair[1]
                        sib_r = float(zh_meta.get("alpha_rmse", 0.0))
                        if sib_r > max(0.025, 2.5 * anchor_r):
                            zh_reg, zh_meta = _solve_zh_with_ladder(
                                rgb_crop_frames, spec, use_zh_fonts, zh_lm_w, cal_z=None, allow_mixed=(lang == "mixed"),
                            )
                            zh_reg.notes.append("group_cal_split=true")
                    elif gi >= 0 and len(bubble_groups[gi]) > 1:
                        group_cjk_cal[gi] = (zh_meta, float(zh_meta.get("alpha_rmse", 0.02)))
                    zh_reg.region_id, zh_reg.box = rid, box
                    results_by_orig[orig_idx] = zh_reg
                    blind_resolved.add(orig_idx)
                    continue

                if lang == "auto":
                    en_cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
                    en_fonts = _en_ui_fonts(en_cs, font)
                    en_reg, en_cal = solve_proportional_lattice(
                        rgb_crop_frames, spec, charset=en_cs, font_paths=en_fonts, size=size,
                        lang="en", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                        rescorer=rescorer, phys_gate=phys_gate,
                    )
                    if mode == "auto" and spec.kind in ("point_sample", "mean_srgb", "mean_linear") and (en_reg.metrics.rmse / 255.0) > 0.015:
                        e_top = list(dict.fromkeys(
                            Path(fp_s).resolve()
                            for fp_s in [en_cal.get("font_path"), *[tc.get("font_path") for tc in (en_cal.get("top_cals") or [])]]
                            if fp_s and Path(fp_s).is_file()
                        ))[:3]
                        if e_top:
                            esc_sizes_en = (
                                sorted({max(10, int(round(float(en_cal["size"]))) + d) for d in (-2, 0, 2)})
                                if (size is None and en_cal.get("size") is not None)
                                else None
                            )
                            esc_ng_en = en_cal.get("native_grid")
                            en_esc, en_esc_cal = solve_proportional_lattice(
                                rgb_crop_frames, spec, charset=en_cs, font_paths=e_top, size=size, sizes=esc_sizes_en,
                                lang="en", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                                rescorer=rescorer, phys_gate=phys_gate,
                                likelihood_model=MODEL_CONTINUOUS_PSF, native_grid=esc_ng_en,
                            )
                            ex_en = en_esc_cal.get("excess_nll_per_active")
                            if ex_en is not None and ex_en > 2.2:
                                en_esc, en_esc_cal = solve_proportional_lattice(
                                    rgb_crop_frames, spec, charset=en_cs, font_paths=e_top, size=size, sizes=esc_sizes_en,
                                    lang="en", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                                    rescorer=rescorer, phys_gate=phys_gate,
                                    likelihood_model=MODEL_GMM_EXACT, native_grid=esc_ng_en,
                                )
                                en_esc.notes.append("auto_escalated=jitter_r1")
                            else:
                                en_esc.notes.append("auto_escalated=continuous_psf")
                            en_esc.escalated_to_stochastic = True
                            en_reg, en_cal = en_esc, en_esc_cal

                    en_det_lock = (not en_reg.escalated_to_stochastic) and (en_reg.metrics.rmse / 255.0) <= 0.015
                    zh_reg, zh_meta = _solve_zh_with_ladder(
                        rgb_crop_frames, spec, use_zh_fonts, zh_lm_w, cal_z=cal_zh_in, allow_mixed=False, en_det_lock=en_det_lock,
                    )
                    if shared_zh_pair is not None:
                        anchor_r = shared_zh_pair[1]
                        sib_r = float(zh_meta.get("alpha_rmse", 0.0))
                        if sib_r > max(0.025, 2.5 * anchor_r):
                            zh_reg, zh_meta = _solve_zh_with_ladder(
                                rgb_crop_frames, spec, use_zh_fonts, zh_lm_w, cal_z=None, allow_mixed=False, en_det_lock=en_det_lock,
                            )
                            zh_reg.notes.append("group_cal_split=true")
                        else:
                            zh_reg.notes.append("group_cal_shared=true")
                    elif gi >= 0 and len(bubble_groups[gi]) > 1 and not en_det_lock:
                        group_cjk_cal[gi] = (zh_meta, float(zh_meta.get("alpha_rmse", 0.02)))

                    zh_det_lock = (not zh_reg.escalated_to_stochastic) and (zh_reg.metrics.rmse / 255.0) <= 0.015
                    if en_det_lock and zh_reg.escalated_to_stochastic:
                        zh_wins = False
                    elif zh_det_lock and en_reg.escalated_to_stochastic:
                        zh_wins = True
                    elif en_reg.metrics.log_likelihood is not None and zh_reg.metrics.log_likelihood is not None:
                        en_ex = en_cal.get("excess_nll_per_active")
                        zh_ex = zh_meta.get("excess_nll_per_active")
                        en_is_trie = any(n.startswith("en_word_trie=") for n in en_reg.notes)
                        en_prior = en_word_nll(en_reg.best_text) if en_is_trie else max(1, len(en_reg.best_text)) * math.log(len(en_cs))
                        zh_prior = max(1, len(zh_reg.best_text)) * math.log(2000)
                        if en_ex is not None and zh_ex is not None:
                            en_bic = float(en_ex) + 0.5 * en_prior / max(1.0, float(en_cal.get("n_active", 1)))
                            zh_bic = float(zh_ex) + 0.5 * zh_prior / max(1.0, float(zh_meta.get("n_active", 1)))
                        else:
                            en_bic = -float(en_reg.metrics.log_likelihood) + 0.5 * en_prior
                            zh_bic = -float(zh_reg.metrics.log_likelihood) + 0.5 * zh_prior
                        zh_wins = zh_bic < en_bic
                    else:
                        n_blks = box.w / max(1.0, float(spec.block_x))
                        en_is_trie = any(n.startswith("en_word_trie=") for n in en_reg.notes)
                        if en_is_trie:
                            en_sc = cross_script_score(en_reg.metrics.rmse, 5000, max(0.25, n_blks / max(1, len(en_reg.best_text.split()))))
                        else:
                            en_sc = cross_script_score(en_reg.metrics.rmse, len(en_cs), max(0.25, n_blks / max(1, len(en_reg.best_text))))
                        zh_bpc = max(0.25, n_blks / max(1, len(zh_reg.best_text)))
                        zh_wins = cross_script_score(zh_reg.metrics.rmse, 2000, zh_bpc) < en_sc

                    winner, loser = (zh_reg, en_reg) if zh_wins else (en_reg, zh_reg)
                    loser_ll = loser.metrics.log_likelihood is not None
                    loser_score = float(loser.metrics.log_likelihood) if loser_ll else float(loser.metrics.rmse)
                    winner.alt_script_hypothesis = CandidateResult(text=loser.best_text, score=round(loser_score, 4), engine=loser.engine, is_log_lik=loser_ll)
                    winner.region_id, winner.box = rid, box
                    results_by_orig[orig_idx] = winner
                    blind_resolved.add(orig_idx)
                    continue

            use_charset = charset or (
                "0123456789.-+:" if alphabet == "numeric" else (
                    "abcdefghijklmnopqrstuvwxyz " if alphabet == "lower" else (
                        "0123456789abcdef" if lang == "mixed" else "abcdefghijklmnopqrstuvwxyz0123456789 "
                    )
                )
            )
            use_fonts = [resolve_font("en" if lang == "en" else "zh", explicit=font)] if font is not None else None
            use_lang = "en" if lang in ("en", "auto", "mixed") else "zh"
            is_ml_constrained = len(prop_indices) == 2 and bool(subseq or not_substr)
            is_single_prop = len(prop_indices) == 1
            use_cal = (
                _with_sx_shift(shared_cal, box.x)
                if (shared_cal is not None and (is_ml_constrained or _same_bubble_pair(shared_anchor_meta["box"], shared_anchor_meta["wm"], box, wm_row, float(spec.block_x))))
                else None
            )
            p_reg, cal = solve_proportional_lattice(
                rgb_crop_frames, spec, charset=use_charset, font_paths=use_fonts, size=size,
                calibration=use_cal, lang=use_lang, lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                subseq=subseq if (is_single_prop or is_ml_constrained) else "",
                not_substr=not_substr if (is_single_prop or is_ml_constrained) else "",
                prefix=prefix if is_single_prop else "",
                suffix=suffix if is_single_prop else "",
                accept_partial_subseq=is_ml_constrained,
                rescorer=rescorer, phys_gate=phys_gate,
            )
            prop_cals[orig_idx] = cal
            prop_meta[orig_idx] = (use_charset, use_fonts, use_lang)
            if shared_cal is None and len(prop_indices) > 1:
                shared_anchor_meta = {"box": box, "wm": wm_row}
                if int(cal.get("n_cols", 0)) > 12:
                    shared_cal = {
                        "font_path": cal["font_path"], "size": cal["size"], "b_orig": cal.get("b_orig", spec.block_x),
                        "no_hint": cal.get("no_hint", False), "sx0": cal["sx0"], "free_baseline": True,
                        "anchor_x": box.x, "anchor_bx": 4.0 if spec.kind == "pixel_scatter" else float(spec.block_x),
                        "render_params": cal.get("render_params"), "backend": cal.get("backend", "freetype"),
                    }
                else:
                    shared_cal = cal
            p_reg.region_id, p_reg.box = rid, box
            results_by_orig[orig_idx] = p_reg
            continue

        if spec.is_stochastic:
            s_spec = estimate_stochastic_spec(crop_arr, spec)
            use_lang = "en" if lang == "en" else "zh"
            est_size = int(size) if size is not None else max(16, int(round(crop_arr.shape[0] * 0.65)))
            est_adv = float(advance) if advance is not None else float(est_size if use_lang == "zh" else round(est_size * 0.62))
            est_x = float(x) if x is not None else 4.0
            reg = solve_stochastic_line(
                crop_frames, s_spec, font_path=resolve_font(use_lang, explicit=font), size=est_size,
                x=est_x, baseline=float(baseline or int(round(crop_arr.shape[0] * 0.78))), advance=est_adv,
                count=int(count) if count is not None else max(1, int(round((crop_arr.shape[1] - est_x * 2) / max(1.0, est_adv)))),
                alphabet_name="custom" if charset else (alphabet if alphabet != "common" or use_lang == "zh" else "lower"),
                extra_chars=charset if charset else extra_chars, lang=use_lang, lm_weight=use_lm_weight,
                prefix=prefix, suffix=suffix, margin=margin, min_gap=min_gap, backend=backend,
            )
            reg.region_id, reg.box = rid, box
            results_by_orig[orig_idx] = reg
            continue

        if spec.kind == "gaussian_blur":
            if lang == "zh":
                reg = solve_cjk_blur_line(
                    crop_arr, font_path=resolve_font("zh", explicit=font), size=size, sigma=spec.sigma_x or sigma,
                    count=count, x=x, baseline=baseline, advance=advance, alphabet_name=alphabet,
                    extra_chars=extra_chars, lm_weight=use_lm_weight, prefix=prefix, suffix=suffix,
                    margin=margin, min_gap=min_gap, backend=backend,
                )
                reg.region_id, reg.box = rid, box
                results_by_orig[orig_idx] = reg
                continue
            if charset is not None or (lang == "en" and font is not None):
                use_cs = charset or "abcdefghijklmnopqrstuvwxyz0123456789 "
                use_fonts = [resolve_font("en", explicit=font)] if font is not None else _en_ui_fonts(use_cs, None)
                blur_spec = DegradationSpec(
                    kind="gaussian_blur",
                    sigma_x=float(spec.sigma_x or sigma or 2.0),
                    sigma_y=float(spec.sigma_y or spec.sigma_x or sigma or 2.0),
                    fg=spec.fg, bg=spec.bg,
                )
                b_reg, _ = solve_proportional_lattice(
                    crop_frames, blur_spec, charset=use_cs, font_paths=use_fonts, size=size,
                    lang="en", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                    prefix=prefix, suffix=suffix, rescorer=rescorer, phys_gate=phys_gate,
                )
                if b_reg.best_text.strip() and b_reg.metrics.rmse <= 15.0:
                    b_reg.region_id, b_reg.box = rid, box
                    results_by_orig[orig_idx] = b_reg
                    continue
            up = run_unpixel(primary, redaction="blur", font=font, font_size=size, charset=charset, prefix=prefix or None, frames=extra_frames or None)
            en_reg = _region_from_unpixel(box, spec, up, engine_label="unpixel.blur")
            en_reg.region_id = rid
            if lang == "auto":
                try:
                    zh_reg = solve_cjk_blur_line(
                        crop_arr, font_path=resolve_font("zh", explicit=font), size=size, sigma=spec.sigma_x or sigma,
                        count=count, x=x, baseline=baseline, advance=advance, alphabet_name="common",
                        lm_weight=use_lm_weight, prefix=prefix, suffix=suffix, margin=margin, min_gap=min_gap, backend=backend,
                    )
                    bpc = max(1.0, crop_arr.shape[1] / max(1.0, len(zh_reg.best_text) * max(1.0, spec.sigma_x or 2.0)))
                    if cross_script_score(zh_reg.metrics.rmse, 3755, bpc) < cross_script_score(en_reg.metrics.rmse, 27, bpc):
                        zh_reg.region_id, zh_reg.box = rid, box
                        zh_reg.alt_script_hypothesis = CandidateResult(text=en_reg.best_text, score=round(en_reg.metrics.rmse, 4), engine="unpixel.blur")
                        results_by_orig[orig_idx] = zh_reg
                        continue
                    en_reg.alt_script_hypothesis = CandidateResult(text=zh_reg.best_text, score=round(zh_reg.metrics.rmse, 4), engine="unmosaic.cjk_blur")
                except Exception as exc:
                    report.notes.append(f"cjk_blur_alt_skipped: {exc}")
            results_by_orig[orig_idx] = en_reg
            continue

        if lang == "zh" and not has_matched_wm:
            s_spec = estimate_stochastic_spec(crop_arr, DegradationSpec(kind="stochastic_point", block_x=spec.block_x, block_y=spec.block_y, offset_x=spec.offset_x, offset_y=spec.offset_y, fg=spec.fg, bg=spec.bg))
            est_size = int(size) if size is not None else max(16, int(round(crop_arr.shape[0] * 0.65)))
            est_adv = float(advance) if advance is not None else float(est_size)
            est_x = float(x) if x is not None else 4.0
            s_reg = solve_stochastic_line(
                crop_frames, s_spec, font_path=resolve_font("zh", explicit=font), size=est_size,
                x=est_x, baseline=float(baseline or int(round(crop_arr.shape[0] * 0.78))), advance=est_adv,
                count=int(count) if count is not None else max(1, int(round((crop_arr.shape[1] - est_x * 2) / max(1.0, est_adv)))),
                alphabet_name=alphabet, extra_chars=extra_chars, lang="zh", lm_weight=use_lm_weight,
                prefix=prefix, suffix=suffix, margin=margin, min_gap=min_gap, backend=backend,
            )
            s_reg.region_id, s_reg.box, s_reg.escalated_to_stochastic = rid, box, True
            results_by_orig[orig_idx] = s_reg
            continue

        skip_unpixel = spec.kind in ("mean_srgb", "mean_linear") and (box.w / max(1.0, float(spec.block_x))) > 20.0
        use_bs = int(round(block)) if (block is not None and block > 0) else (int(round(spec.block_x)) if spec.block_x >= 2 else None)
        needs_crop = (spec.bg < 235) or (box.w < primary_arr.shape[1] - 4) or (box.h < primary_arr.shape[0] - 4)
        if skip_unpixel:
            up: dict[str, Any] = {"ok": False, "best_guess": ""}
        elif needs_crop:
            norm_crop = np.clip((crop_arr - float(spec.fg)) / max(1.0, float(spec.bg - spec.fg)) * 255.0, 0.0, 255.0).astype(np.uint8) if spec.bg < 235 else np.clip(crop_arr, 0.0, 255.0).astype(np.uint8)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                Image.fromarray(norm_crop).save(tmp_path)
                up = run_unpixel(tmp_path, redaction="mosaic", font=font, font_size=size, block_size=use_bs, charset=charset, prefix=prefix or None, auto=(block is None and spec.block_x < 2), timeout=25.0)
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            up = run_unpixel(primary, redaction="mosaic", font=font, font_size=size, block_size=use_bs, charset=charset, prefix=prefix or None, frames=extra_frames or None, auto=(block is None and spec.block_x < 2), timeout=25.0)
        up_text = str(up.get("best_guess", "")).strip()
        up_untrusted_bad = (not bool(up.get("trustworthy", False))) and float(up.get("best_score", 1.0)) > 0.04
        if (not up.get("ok")) or (not up_text) or up_untrusted_bad:
            rgb_crop_frames = [rgb[box.y : box.y + box.h, box.x : box.x + box.w] for rgb in all_rgb]
            if charset or lang == "en":
                use_cs = charset or "abcdefghijklmnopqrstuvwxyz0123456789 "
                use_fonts = [resolve_font("en", explicit=font)] if font is not None else _en_ui_fonts(use_cs, None)
                fb_reg, _ = solve_proportional_lattice(
                    rgb_crop_frames, spec, charset=use_cs, font_paths=use_fonts, size=size,
                    lang="en", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                    subseq=subseq, not_substr=not_substr, prefix=prefix, suffix=suffix,
                    rescorer=rescorer, phys_gate=phys_gate,
                )
            else:
                en_cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
                en_reg_fb, _ = solve_proportional_lattice(
                    rgb_crop_frames, spec, charset=en_cs, font_paths=_en_ui_fonts(en_cs, font), size=size,
                    lang="en", lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                    rescorer=rescorer, phys_gate=phys_gate,
                )
                en_is_clean_trie = any(n.startswith("en_word_trie=") for n in en_reg_fb.notes) and (en_reg_fb.metrics.rmse / 255.0) <= 0.010
                if en_is_clean_trie:
                    fb_reg = en_reg_fb
                else:
                    use_zh_fonts = [resolve_font("zh", explicit=font)] if (font is not None and _font_covers_charset(resolve_font("zh", explicit=font), "中")) else None
                    zh_reg_fb, _ = _solve_zh_with_ladder(
                        rgb_crop_frames, spec, use_zh_fonts, 0.25 if lm_weight is None else float(lm_weight),
                        allow_mixed=(lang == "mixed"),
                        en_det_lock=((not en_reg_fb.escalated_to_stochastic) and (en_reg_fb.metrics.rmse / 255.0) <= 0.015),
                    )
                    n_blks = box.w / max(1.0, float(spec.block_x))
                    en_is_trie = any(n.startswith("en_word_trie=") for n in en_reg_fb.notes)
                    en_sc = (
                        cross_script_score(en_reg_fb.metrics.rmse, 5000, max(0.25, n_blks / max(1, len(en_reg_fb.best_text.split()))))
                        if en_is_trie
                        else cross_script_score(en_reg_fb.metrics.rmse, len(en_cs), max(0.25, n_blks / max(1, len(en_reg_fb.best_text))))
                    )
                    zh_bpc = max(0.25, n_blks / max(1, len(zh_reg_fb.best_text)))
                    fb_reg = zh_reg_fb if cross_script_score(zh_reg_fb.metrics.rmse, 2000, zh_bpc) < en_sc else en_reg_fb
            keep_fb = (not up.get("ok")) or (not up_text) or (
                bool(fb_reg.best_text.strip()) and fb_reg.metrics.rmse <= float(up.get("best_score", 1.0)) * 255.0 + 1.0
            )
            if keep_fb:
                fb_reg.region_id, fb_reg.box = rid, box
                fb_reg.notes.append("unpixel_fallback=box_mean_lattice")
                results_by_orig[orig_idx] = fb_reg
                continue
        en_reg = _region_from_unpixel(box, spec, up, engine_label="unpixel.mosaic")
        en_reg.region_id = rid
        results_by_orig[orig_idx] = en_reg

    # Joint multi-line re-ranking, cross-line DFA join, and mode="auto" escalation ladder
    prop_ordered = [i for i in sorted(prop_indices, key=lambda i: prepared[i][0]) if prepared[i][0] not in blind_resolved]
    fit_alpha_det: float | None = None
    if len(prop_ordered) == 2:
        _o1, _b1, _s1, _m1 = prepared[prop_ordered[0]]
        _o2, _b2, _s2, _m2 = prepared[prop_ordered[1]]
        if bool(subseq or not_substr) or _same_bubble_pair(_b1, _m1, _b2, _m2, float(_s1.block_x)):
            fit_alpha_det = rerank_and_join_lines(
                prepared, prop_ordered[0], prop_ordered[1], all_rgb, results_by_orig, prop_cals, prop_meta,
                subseq=subseq, not_substr=not_substr, lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                font_locked=(font is not None), rescorer=rescorer, phys_gate=phys_gate, notes_out=report.notes,
            )
    elif len(prop_ordered) == 1:
        o_only, _, s_only, _ = prepared[prop_ordered[0]]
        if s_only.kind == "point_sample" and o_only in results_by_orig:
            fit_alpha_det = float(results_by_orig[o_only].metrics.rmse) / 255.0

    long_i_det = max(prop_ordered, key=lambda i: prepared[i][1].w) if prop_ordered else -1
    long_o_det = prepared[long_i_det][0] if long_i_det >= 0 else -1
    long_alpha_det = float(results_by_orig[long_o_det].metrics.rmse) / 255.0 if long_o_det in results_by_orig else (fit_alpha_det or 0.0)
    if (
        mode == "auto" and jitter is None and fit_alpha_det is not None
        and fit_alpha_det > 0.020 and long_alpha_det > 0.015
        and len(prop_ordered) in (1, 2)
        and all(prepared[i][2].kind in ("point_sample", "mean_srgb", "mean_linear") for i in prop_ordered)
    ):
        lc_det = prop_cals.get(long_o_det, {})
        esc_fonts = [resolve_font("en" if lang == "en" else "zh", explicit=font)] if font is not None else list(dict.fromkeys(
            Path(fp_s).resolve()
            for fp_s in [lc_det.get("font_path"), *[tc.get("font_path") for tc in (lc_det.get("top_cals") or [])]]
            if fp_s and Path(fp_s).is_file()
        ))[:3]
        esc_sizes = None
        if size is None and lc_det.get("size") is not None:
            l_bx_det = max(1.0, float(prepared[long_i_det][2].block_x))
            l_bo_det = max(1.0, float(lc_det.get("b_orig", l_bx_det)))
            est_sz = int(round(float(lc_det["size"]) * l_bx_det / l_bo_det))
            esc_sizes = sorted({max(10, est_sz + d) for d in (-2, 0, 2)})
        if esc_fonts:
            esc_specs: dict[int, DegradationSpec] = {}
            esc_order = sorted(prop_ordered, key=lambda i: -prepared[i][1].w)
            esc_shared: dict[str, Any] | None = None
            is_ml_esc = len(esc_order) == 2 and bool(subseq or not_substr)
            for idx_e in esc_order:
                eo, eb, es_0, _ = prepared[idx_e]
                e_spec = DegradationSpec(
                    kind="stochastic_point", block_x=es_0.block_x, block_y=es_0.block_y,
                    offset_x=es_0.offset_x, offset_y=es_0.offset_y, sample_dx=es_0.sample_dx, sample_dy=es_0.sample_dy,
                    jitter_radius=1.0, noise_std=es_0.noise_std, dither_bound=es_0.dither_bound, fg=es_0.fg, bg=es_0.bg,
                )
                esc_specs[eo] = e_spec
                e_cs, _e_f, e_lang = prop_meta[eo]
                e_frames = [rgb[eb.y : eb.y + eb.h, eb.x : eb.x + eb.w] for rgb in all_rgb]
                e_reg, e_cal = solve_proportional_lattice(
                    e_frames, e_spec, charset=e_cs, font_paths=esc_fonts, size=size, sizes=esc_sizes,
                    calibration=_with_sx_shift(esc_shared, eb.x), lang=e_lang, lm_weight=use_lm_weight,
                    margin=margin, min_gap=min_gap,
                    subseq=subseq if (len(esc_order) == 1 or is_ml_esc) else "",
                    not_substr=not_substr if (len(esc_order) == 1 or is_ml_esc) else "",
                    accept_partial_subseq=is_ml_esc,
                    rescorer=rescorer, phys_gate=phys_gate, likelihood_model=MODEL_GMM_EXACT,
                )
                e_reg.region_id, e_reg.box, e_reg.escalated_to_stochastic = eo + 1, eb, True
                e_reg.notes.extend([f"det_alpha_rmse={fit_alpha_det:.4f}", "auto_escalated=jitter_r1"])
                results_by_orig[eo], prop_cals[eo] = e_reg, e_cal
                if esc_shared is None and len(esc_order) > 1:
                    esc_shared = {
                        "font_path": e_cal["font_path"], "size": e_cal["size"], "b_orig": e_cal.get("b_orig", e_spec.block_x),
                        "no_hint": e_cal.get("no_hint", False), "sx0": e_cal["sx0"], "free_baseline": True,
                        "anchor_x": eb.x, "anchor_bx": float(e_spec.block_x),
                    }
            report.notes = [n for n in report.notes if not n.startswith("joined_constraint=")]
            if len(prop_ordered) == 2:
                rerank_and_join_lines(
                    prepared, prop_ordered[0], prop_ordered[1], all_rgb, results_by_orig, prop_cals, prop_meta,
                    subseq=subseq, not_substr=not_substr, lm_weight=use_lm_weight, margin=margin, min_gap=min_gap,
                    font_locked=(font is not None), rescorer=rescorer, phys_gate=phys_gate,
                    specs_override=esc_specs, notes_out=report.notes,
                )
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
        crop, box = full_img[ry : ry + rh, rx : rx + rw], RegionBox(int(rx), int(ry), int(rw), int(rh))
    else:
        crop, box = full_img, RegionBox(0, 0, w, h)

    spec = probe_region_degradation(crop)
    if mode not in ("auto", "mosaic"):
        spec.kind = "gaussian_blur" if mode == "blur" else mode
    if block is not None and block > 0:
        spec.block_x = spec.block_y = float(block)
    if sigma is not None and sigma > 0:
        spec.sigma_x = spec.sigma_y = float(sigma)
    if jitter is not None and jitter >= 0:
        spec.jitter_radius = float(jitter)
    if scatter is not None and scatter >= 0:
        spec.scatter_radius = int(scatter)
    if noise_std is not None and noise_std >= 0:
        spec.noise_std = float(noise_std)
    spec.sample_dx, spec.sample_dy = sampling_dx, sampling_dy

    is_cjk = any(ord(ch) > 127 for s in candidates for ch in s)
    use_font = resolve_font("zh" if is_cjk else "en", explicit=font)
    use_size = int(size) if size is not None else max(16, int(round(crop.shape[0] * 0.65)))
    use_adv = float(advance) if advance is not None else float(use_size if is_cjk else round(use_size * 0.62))
    use_x = float(x) if x is not None else 4.0
    use_base = float(baseline) if baseline is not None else float(int(round(crop.shape[0] * 0.78)))

    clean_preds = [
        render_line(s, use_font, size=use_size, width=crop.shape[1], height=crop.shape[0], x=use_x, baseline=use_base, advance=use_adv, fg=spec.fg, bg=spec.bg, backend=backend)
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
    saved_diff = str(render_diff_image(crop, diff_items, Path(diff_out))) if diff_out is not None else None
    region = RegionResult(
        region_id=1, box=box, spec=spec, engine="unmosaic.verify",
        best_text=best_text, phys_only_text=best_text, honest_text=honest,
        metrics=best_cand.metrics or ResidualMetrics(rmse=0.0, mae=0.0, max_err=0.0),
        candidates=cand_results, variants=get_variants(best_text) if is_cjk else [],
        notes=[f"tied={tied_best}", f"uncertain={is_unc}"],
    )
    return UnmosaicReport(images=[str(image_path)], regions=[region], mode="verify", diff_image=saved_diff)
