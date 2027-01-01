"""Unified operator pipeline: Detect -> NativeGrid/Raster -> Rust Lattice -> Gated Rescorer -> Verify."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unmosaic.adapters import run_unpixel
from unmosaic.cjk_blur import solve_cjk_blur_line
from unmosaic.color import estimate_contrast, ink_axis
from unmosaic.detect import detect_regions, probe_region_degradation
from unmosaic.grid import group_bubbles_for_calibration
from unmosaic.kernel import (
    apply_forward, score_frosted_glass,
    build_block_distributions,
    calibrate_ties,
    extract_block_values,
    render_diff_image,
    score_marginal_log_likelihood,
    score_residual,
    to_luma,
)
from unmosaic.lattice import _cjk_point_fonts, rerank_and_join_lines, solve_cjk_or_mixed_lattice, solve_proportional_lattice
from unmosaic.lm import en_word_nll, solve_wechat_green_inproc
from unmosaic.native import MODEL_CONTINUOUS_PSF, MODEL_EXACT, MODEL_GMM_EXACT
from unmosaic.paths import LOCAL_FONTS_DIR, _font_covers_charset, _resolve_path, list_proportional_fonts, resolve_font
from unmosaic.raster import get_variants, render_line
from unmosaic.rescorer import build_rescorer
from unmosaic.schema import (
    BLUR_KINDS, CandidateResult,
    DegradationSpec,
    PositionInfo,
    RegionBox,
    RegionResult,
    ResidualMetrics,
    SlotCandidate,
    UnmosaicReport,
)
from unmosaic.stochastic import solve_stochastic_line


def cross_script_score(local_rmse: float, alphabet_size: int, blocks_per_char: float) -> float:
    """BIC-like complexity-penalized score preventing large CJK sets or packed gibberish from winning."""
    return float(local_rmse) + 1.8 * math.log2(max(2, alphabet_size)) / max(0.25, float(blocks_per_char))


def _load_luma(path: Path) -> np.ndarray:
    return to_luma(np.asarray(Image.open(path).convert("RGB")))


def _region_from_unpixel(box: RegionBox, spec: DegradationSpec, up_res: dict[str, Any], *, engine_label: str = "unpixel") -> RegionResult:
    best = str(up_res.get("best_guess", ""))
    rmse_est = float(up_res.get("best_score", 1.0)) * 255.0
    top_items = up_res.get("top") or []
    best_norm = float(up_res.get("best_score", 1.0))
    positions = [
        PositionInfo(
            index=i, best_char=ch, phys_char=ch, display_char=ch,
            tied_best=1, local_gap=1.0, is_uncertain=False, credible_set_95=[ch],
            top=[SlotCandidate(char=ch, score=rmse_est)],
        )
        for i, ch in enumerate(best)
    ]
    cands = [CandidateResult(text=str(it.get("guess", "")), score=round(float(it.get("score", 1.0)) * 255.0, 4), engine=engine_label) for it in top_items[:8]]
    return RegionResult(
        region_id=1, box=box, spec=spec, engine=engine_label,
        best_text=best, phys_only_text=best, honest_text=best,
        metrics=ResidualMetrics(rmse=rmse_est, mae=rmse_est * 0.8, max_err=rmse_est),
        positions=positions, candidates=cands,
        notes=[f"font={up_res.get('font', '')}", f"tied_full={sum(1 for it in top_items if float(it.get('score', 1.0)) <= best_norm + 1e-6)}"],
    )


def _en_ui_fonts(en_cs: str, explicit_font: Path | None) -> list[Path]:
    if explicit_font is not None:
        return [resolve_font("en", explicit=explicit_font)]
    en_pref = ("segoe ui variable", "segoe ui", "liberation", "arial", "wechatsans", "pingfang", "msyh", "misans")
    seen: set[Path] = set()
    fonts: list[Path] = []
    for hint in en_pref:
        try:
            fp_h = _resolve_path(str(resolve_font("en", family_hint=hint)))
        except FileNotFoundError:
            continue
        if fp_h not in seen and _font_covers_charset(fp_h, en_cs):
            seen.add(fp_h)
            fonts.append(fp_h)
    for filename in ("DejaVuSans.ttf", "Roboto-Regular.ttf"):
        fp = LOCAL_FONTS_DIR / filename
        if fp.is_file() and fp not in seen and _font_covers_charset(fp, en_cs):
            fonts.append(fp)
    return fonts or list_proportional_fonts(en_cs)[:8]


def _pick_en_vs_zh(en_reg: RegionResult, en_cal: dict[str, Any], zh_reg: RegionResult, zh_meta: dict[str, Any], en_cs: str, box: RegionBox, spec: DegradationSpec) -> tuple[RegionResult, RegionResult]:
    en_det_lock = (not en_reg.escalated_to_stochastic) and (en_reg.metrics.rmse / 255.0) <= 0.015
    zh_det_lock = (not zh_reg.escalated_to_stochastic) and (zh_reg.metrics.rmse / 255.0) <= 0.015
    if en_det_lock and zh_reg.escalated_to_stochastic:
        return en_reg, zh_reg
    if zh_det_lock and en_reg.escalated_to_stochastic:
        return zh_reg, en_reg
    if en_reg.metrics.log_likelihood is not None and zh_reg.metrics.log_likelihood is not None:
        en_is_trie = any(n.startswith("en_word_trie=") for n in en_reg.notes)
        en_prior = en_word_nll(en_reg.best_text) if en_is_trie else max(1, len(en_reg.best_text)) * math.log(len(en_cs))
        zh_prior = max(1, len(zh_reg.best_text)) * math.log(2000)
        en_ex, zh_ex = en_cal.get("excess_nll_per_active"), zh_meta.get("excess_nll_per_active")
        if en_ex is not None and zh_ex is not None:
            en_bic = float(en_ex) + 0.5 * en_prior / max(1.0, float(en_cal.get("n_active", 1)))
            zh_bic = float(zh_ex) + 0.5 * zh_prior / max(1.0, float(zh_meta.get("n_active", 1)))
        else:
            en_bic = -float(en_reg.metrics.log_likelihood) + 0.5 * en_prior
            zh_bic = -float(zh_reg.metrics.log_likelihood) + 0.5 * zh_prior
        return (zh_reg, en_reg) if zh_bic < en_bic else (en_reg, zh_reg)
    n_blks = box.w / max(1.0, float(spec.block_x))
    en_is_trie = any(n.startswith("en_word_trie=") for n in en_reg.notes)
    en_sc = (
        cross_script_score(en_reg.metrics.rmse, 5000, max(0.25, n_blks / max(1, len(en_reg.best_text.split()))))
        if en_is_trie
        else cross_script_score(en_reg.metrics.rmse, len(en_cs), max(0.25, n_blks / max(1, len(en_reg.best_text))))
    )
    zh_sc = cross_script_score(zh_reg.metrics.rmse, 2000, max(0.25, n_blks / max(1, len(zh_reg.best_text))))
    return (zh_reg, en_reg) if zh_sc < en_sc else (en_reg, zh_reg)


def _apply_spec_overrides(spec: DegradationSpec, *, mode: str, block: float | None, sigma: float | None, jitter: float | None, scatter: int | None, noise_std: float | None, box_radius: int | None = None, box_passes: int | None = None) -> DegradationSpec:
    if block is not None and block > 0:
        spec.block_x = spec.block_y = float(block)
    if jitter is not None and jitter >= 0:
        spec.jitter_radius = float(jitter)
    if scatter is not None:
        spec.scatter_radius = int(scatter)
    if noise_std is not None and noise_std >= 0:
        spec.noise_std = float(noise_std)
    if mode not in ("auto", "mosaic", "red"):
        spec.kind = "gaussian_blur" if mode == "blur" else mode
    if sigma is not None:
        spec.sigma_x = spec.sigma_y = float(sigma)
    if spec.kind == "frosted_glass" and scatter is None and not spec.scatter_radius:
        spec.scatter_radius = 1
    if spec.kind in BLUR_KINDS and spec.sigma_x <= 0 and sigma is None and spec.kind != "box_blur":
        spec.sigma_x = spec.sigma_y = 2.0
    return replace(spec, box_radius=spec.box_radius if box_radius is None else box_radius,
                   box_passes=spec.box_passes if box_passes is None else box_passes)


def solve(
    image_paths: list[Path],
    *,
    lang: str = "auto",
    mode: str = "auto",
    font: Path | None = None,
    size: int | None = None,
    block: float | None = None,
    sigma: float | None = None,
    box_radius: int | None = None,
    box_passes: int | None = None,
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
    backend: str = "freetype",
    cjk_onnx: Path | None = None,
) -> UnmosaicReport:
    """Run the unified in-process Rust-backed de-redaction pipeline (zero upstream subprocesses)."""
    if not image_paths:
        raise ValueError("image_paths cannot be empty")
    primary = Path(image_paths[0])
    report = UnmosaicReport(images=[str(p) for p in image_paths], mode="solve")
    if lm_weight is None:
        is_hex = bool(charset) and set(charset).issubset(set("0123456789abcdefABCDEF -_:"))
        use_lm_w = 0.0 if is_hex else 0.2
    else:
        use_lm_w = float(lm_weight)
    rescorer = build_rescorer(lm_url=lm_url, lm_model=lm_model, lm_weight=use_lm_w, charset=charset)

    if rectify:
        up = run_unpixel(primary, rectify=rectify, font=font, font_size=size, block_size=int(block) if block else None, charset=charset, prefix=prefix or None)
        arr = _load_luma(primary)
        report.regions.append(_region_from_unpixel(RegionBox(0, 0, arr.shape[1], arr.shape[0]), DegradationSpec(kind="mean_srgb", block_x=float(block or 8.0), block_y=float(block or 8.0)), up, engine_label="unpixel.rectify"))
        return report

    detected = detect_regions(primary, rect=rect, scan_all=scan_all, mode_override=mode)
    all_rgb = [np.asarray(Image.open(p).convert("RGB")) for p in image_paths]
    all_arrs = [to_luma(rgb) for rgb in all_rgb]
    prepared = [
        (oi, box, _apply_spec_overrides(spec, mode=mode, block=block, sigma=sigma, box_radius=box_radius, box_passes=box_passes, jitter=jitter, scatter=scatter, noise_std=noise_std), wm_row)
        for oi, (box, spec, wm_row) in enumerate(detected)
    ]

    def _is_prop(s: DegradationSpec) -> bool:
        return advance is None and count is None and s.kind in ("point_sample", "stochastic_point", "mean_srgb", "mean_linear", "jittered_mean", "pixel_scatter", *BLUR_KINDS)

    prop_indices = [i for i, (_, _b, s, _w) in enumerate(prepared) if _is_prop(s)]
    bubble_groups = group_bubbles_for_calibration([(b, s, w) for _, b, s, w in prepared], all_rgb[0])
    group_of = {i: gi for gi, grp in enumerate(bubble_groups) for i in grp}
    solve_order = sorted(prop_indices, key=lambda i: -prepared[i][1].w) + [i for i in range(len(prepared)) if i not in prop_indices]

    shared_cal: dict[str, Any] | None = None
    shared_anchor: dict[str, Any] = {}
    group_cjk_cal: dict[int, tuple[dict[str, Any], float]] = {}
    prop_cals: dict[int, dict[str, Any]] = {}
    prop_meta: dict[int, tuple[str, list[Path] | None, str]] = {}
    results_by_orig: dict[int, RegionResult] = {}
    blind_resolved: set[int] = set()

    def _same_bubble(b1: RegionBox, m1: dict[str, Any], b2: RegionBox, m2: dict[str, Any], bx_ref: float) -> bool:
        return not ("bubble_id" in m1 and "bubble_id" in m2 and m1["bubble_id"] != m2["bubble_id"]) and abs(b1.x - b2.x) <= max(32.0, 2.5 * bx_ref)

    def _with_shift(cal: dict[str, Any] | None, box_x: int) -> dict[str, Any] | None:
        if cal is None or "anchor_x" not in cal:
            return cal
        bx_r = max(1.0, float(cal.get("anchor_bx", 1.0)))
        bo_r = int(round(float(cal.get("b_orig", bx_r))))
        return {**cal, "sx_shift": int(round((box_x - int(cal["anchor_x"])) / bx_r)) * bo_r}

    def _solve_proportional(crops: list[np.ndarray], degradation: DegradationSpec, **options):
        region, layout = solve_proportional_lattice(crops, degradation, **options)
        # Once high frequencies are lost, small errors in the spectral
        # width can invert word scores. Revisit only the winning font and
        # size, on precisely the same observations, at most twice.
        if (mode == "auto" and sigma is None and degradation.kind == "gaussian_blur"
                and degradation.sigma_x >= 3.8 and region.metrics.rmse > 1.5
                and layout.get("native_grid") is not None and not options.get("calibration")):
            local = dict(options, font_paths=[Path(layout["font_path"])], size=layout["size"],
                         native_grid=layout["native_grid"])
            for factor in (0.90, 1.10):
                width = round(degradation.sigma_x * factor, 2)
                trial = replace(degradation, sigma_x=width, sigma_y=width)
                candidate, config = solve_proportional_lattice(crops, trial, **local)
                if candidate.best_text and candidate.metrics.rmse < region.metrics.rmse * 0.9:
                    region, layout = candidate, config
                    region.notes.append(f"refined_blur_sigma={width:g}")
                    if region.metrics.rmse <= 1.5:
                        break
        return region, layout

    def _solve_zh(rgb_crops: list[np.ndarray], sp_z: DegradationSpec, z_fonts: list[Path] | None, z_lm: float, *, cal_z: dict[str, Any] | None = None, allow_mixed: bool = False, en_lock: bool = False) -> tuple[RegionResult, dict[str, Any]]:
        init_m = MODEL_GMM_EXACT if (sp_z.kind == "stochastic_point" and float(sp_z.jitter_radius) >= 1.0) else MODEL_EXACT
        z_reg, z_meta = solve_cjk_or_mixed_lattice(
            rgb_crops, sp_z, font_paths=z_fonts, size=size, lm_weight=z_lm,
            margin=margin, calibration=cal_z, allow_mixed=allow_mixed,
            likelihood_model=init_m, rescorer=rescorer, phys_gate=phys_gate,
            cjk_onnx=cjk_onnx,
        )
        if not en_lock and mode == "auto" and sp_z.kind in ("point_sample", "mean_srgb", "mean_linear") and init_m == MODEL_EXACT and (z_reg.metrics.rmse / 255.0) > 0.015:
            z_psf, psf_m = solve_cjk_or_mixed_lattice(
                rgb_crops, sp_z, font_paths=[Path(z_meta["font_path"])], size=size, lm_weight=z_lm,
                margin=margin, allow_mixed=allow_mixed, likelihood_model=MODEL_CONTINUOUS_PSF,
                rescorer=rescorer, phys_gate=phys_gate, native_grid=z_meta.get("native_grid"),
                cjk_onnx=cjk_onnx,
            )
            ex = psf_m.get("excess_nll_per_active")
            if ex is not None and ex > 2.2:
                z_gmm, gmm_m = solve_cjk_or_mixed_lattice(
                    rgb_crops, sp_z, font_paths=[Path(z_meta["font_path"])], size=size, pert_r=1,
                    lm_weight=z_lm, margin=margin, allow_mixed=allow_mixed,
                    likelihood_model=MODEL_GMM_EXACT, rescorer=rescorer, phys_gate=phys_gate,
                    native_grid=z_meta.get("native_grid"), cjk_onnx=cjk_onnx,
                )
                z_gmm.escalated_to_stochastic = True
                z_gmm.notes.append("auto_escalated=cjk_jitter_r1")
                return z_gmm, gmm_m
            z_psf.escalated_to_stochastic = True
            z_psf.notes.append("auto_escalated=cjk_continuous_psf")
            return z_psf, psf_m
        return z_reg, z_meta

    color_fits = {}
    for idx in solve_order:
        oi, box, spec, wm_row = prepared[idx]
        rid = oi + 1
        rgb_crops = [rgb[box.y : box.y + box.h, box.x : box.x + box.w] for rgb in all_rgb]
        luma_crops = [a[box.y : box.y + box.h, box.x : box.x + box.w] for a in all_arrs]

        # Fast in-process WeChat green-bubble template decoder (~25ms warm, zero Node.js)
        if wm_row.get("wechat_green") and lang in ("zh", "auto") and charset is None and mode in ("auto", "mosaic", "mean_srgb") and advance is None and count is None and len(all_rgb) == 1:
            g_res = solve_wechat_green_inproc(all_rgb[0], box, spec)
            if g_res is not None:
                g_res.region_id = rid
                results_by_orig[oi] = g_res
                blind_resolved.add(oi)
                continue

        color_alt = None
        axis = ink_axis(rgb_crops[0])
        if axis is not None and spec.kind in (*BLUR_KINDS, "mean_srgb", "point_sample", "jittered_mean"):
            chinese = lang in ("zh", "mixed") or (lang == "auto" and not (charset and charset.isascii()))
            face = resolve_font("zh" if chinese else "en", explicit=font)
            contrast = estimate_contrast(axis, rgb_crops[0], spec, face, size, chinese)
            if font is None and lang == "zh" and count is None and spec.kind in ("gaussian_blur", "mean_srgb"):
                # Thin strokes and weak contrast are indistinguishable from
                # the peak alone. Keep one distinctly thinner face for a
                # bounded second fit, scored in the original color scale.
                tests = [(estimate_contrast(axis, rgb_crops[0], spec, fp, size, True), fp)
                         for fp in _cjk_point_fonts(None)]
                high, thin = max(tests, key=lambda item: item[0])
                if high > 1.18 * contrast:
                    color_alt = (thin, high, [axis.project(frame, high) for frame in rgb_crops])
            luma_crops = [axis.project(frame, contrast) for frame in rgb_crops]
            rgb_crops = luma_crops
            spec = replace(spec, fg=0, bg=255)
            prepared[idx] = (oi, box, spec, wm_row)
            color_fits[oi] = dict(background_rgb=axis.background.round().astype(int).tolist(),
                                  estimated_ink_rgb=axis.ink_rgb(contrast))

        # A raw uniform displacement field is the zero pre-blur limit of
        # frosted glass. Retain the legacy fixed-cell likelihood for explicit
        # scatter grids and constrained character sets.
        original_spec = spec
        if (spec.kind == "pixel_scatter" and _is_prop(spec) and charset is None
                and lang in ("auto", "zh", "mixed") and not (subseq or not_substr)):
            spec = replace(spec, kind="frosted_glass", sigma_x=0., sigma_y=0.,
                           scatter_radius=max(1, spec.scatter_radius))
        # Continuous blur has no mosaic grid. Route Chinese before the
        # proportional Latin fallback, even when count and advance are unknown.
        fixed_latin = not _is_prop(spec) and (
            lang == "en" or alphabet in ("lower", "numeric") or (charset and charset.isascii()))
        cjk_blur = (lang in ("zh", "auto", "mixed") and alphabet not in ("lower", "numeric")
                    and (charset is None or not charset.isascii()))
        if spec.kind in BLUR_KINDS and (fixed_latin or cjk_blur) and not (subseq or not_substr):
            en_alt = None
            if lang == "auto" and _is_prop(spec) and charset is None:
                cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
                en_alt, _ = _solve_proportional(
                    luma_crops, spec, charset=cs, font_paths=_en_ui_fonts(cs, font), size=size,
                    lang="en", lm_weight=use_lm_w, margin=margin, min_gap=min_gap, prefix=prefix,
                    suffix=suffix, rescorer=rescorer, phys_gate=phys_gate,
                )
            if en_alt and (en_alt.metrics.rmse < 3 or (font and not _font_covers_charset(resolve_font("en", explicit=font), "中"))):
                reg = en_alt
            else:
                chars = charset
                if fixed_latin and not chars and alphabet in ("common", "numeric"):
                    chars = ("0123456789.-+:" if alphabet == "numeric" else "abcdefghijklmnopqrstuvwxyz0123456789 ") + extra_chars
                reg = solve_cjk_blur_line(
                    luma_crops[0], font_path=resolve_font("en" if fixed_latin else "zh", explicit=font),
                    size=size, spec=spec, count=count, x=x, baseline=baseline, advance=advance, bg=spec.bg,
                    alphabet_name="custom" if chars else alphabet, extra_chars=chars or extra_chars,
                    lm_weight=use_lm_w, prefix=prefix, suffix=suffix, margin=margin, min_gap=min_gap,
                    backend=backend, frames=luma_crops, search_fonts=font is None and not fixed_latin,
                    phys_gate=phys_gate, rescorer=rescorer,
                )
                if color_alt and reg.metrics.rmse > 2.:
                    thin, high, frames = color_alt
                    alt = solve_cjk_blur_line(frames[0], font_path=thin, size=size, spec=spec,
                        count=count, x=x, baseline=baseline, advance=advance, bg=spec.bg,
                        alphabet_name="custom" if chars else alphabet, extra_chars=chars or extra_chars,
                        lm_weight=use_lm_w, prefix=prefix, suffix=suffix, margin=margin, min_gap=min_gap,
                        backend=backend, frames=frames, phys_gate=phys_gate, rescorer=rescorer)
                    if alt.metrics.rmse * high < reg.metrics.rmse * contrast:
                        reg = alt
                        color_fits[oi]["estimated_ink_rgb"] = axis.ink_rgb(high)
                if en_alt and en_alt.metrics.rmse <= reg.raw_engine_meta["search_rmse"] + 0.5:
                    reg = en_alt
            reg.region_id, reg.box = rid, box
            if original_spec.kind == "pixel_scatter":
                reg.spec = original_spec
            results_by_orig[oi] = reg
            blind_resolved.add(oi)
            continue

        # One explicit random-block frame with a coarse model shares the point
        # sampling layout, so both decode through the same lattice route. A
        # multiframe or unconstrained call keeps its previous decoder.
        zh_lattice = (("point_sample", "mean_srgb", "stochastic_point")
                      if (cjk_onnx is not None and len(all_rgb) == 1) else ("point_sample", "mean_srgb"))
        if (lang == "zh" and spec.kind in zh_lattice and count is not None
                and advance is None and x is None and baseline is None and charset is None
                and alphabet == "common" and not (prefix or suffix or extra_chars or subseq or not_substr)):
            fonts = [resolve_font("zh", explicit=font)] if font else None
            reg, _ = solve_cjk_or_mixed_lattice(rgb_crops, spec, font_paths=fonts, size=size, count=count,
                                                lm_weight=use_lm_w, margin=margin, rescorer=rescorer,
                                                phys_gate=phys_gate, cjk_onnx=cjk_onnx)
            reg.region_id, reg.box = rid, box
            results_by_orig[oi] = reg
            continue

        # Explicit fixed-grid stochastic callers
        if not _is_prop(spec):
            use_sz = int(size) if size is not None else max(16, int(round(luma_crops[0].shape[0] * 0.65)))
            reg = solve_stochastic_line(
                luma_crops, spec, font_path=resolve_font("en" if lang == "en" else "zh", explicit=font), size=use_sz,
                x=float(x if x is not None else 4.0), baseline=float(baseline if baseline is not None else luma_crops[0].shape[0] * 0.78),
                advance=float(advance if advance is not None else (use_sz if lang != "en" else round(use_sz * 0.62))),
                count=int(count if count is not None else max(1, int(round(luma_crops[0].shape[1] / max(1.0, float(use_sz)))))),
                alphabet_name=alphabet, extra_chars=extra_chars, lang="en" if lang == "en" else "zh",
                lm_weight=use_lm_w, margin=margin, min_gap=min_gap, prefix=prefix, suffix=suffix, backend=backend,
            )
            reg.region_id, reg.box = rid, box
            if mode == "auto" and reg.engine == "unmosaic.stochastic":
                reg.escalated_to_stochastic = True
            results_by_orig[oi] = reg
            continue

        # Blind CJK / auto proportional lattice decoding
        if charset is None and advance is None and count is None and spec.kind in ("point_sample", "stochastic_point", "mean_srgb", "mean_linear"):
            z_fonts = [resolve_font("zh", explicit=font)] if (font is not None and _font_covers_charset(resolve_font("zh", explicit=font), "中")) else None
            z_lm = 0.25 if lm_weight is None else float(lm_weight)
            gi = group_of.get(idx, -1)
            shared_zp = group_cjk_cal.get(gi)
            cal_zin = {k: v for k, v in shared_zp[0].items() if k != "native_grid"} if shared_zp is not None else None

            if lang in ("zh", "mixed"):
                z_reg, z_meta = _solve_zh(rgb_crops, spec, z_fonts, z_lm, cal_z=cal_zin, allow_mixed=(lang == "mixed"))
                if shared_zp is not None and float(z_meta.get("alpha_rmse", 0.0)) > max(0.025, 2.5 * shared_zp[1]):
                    z_reg, z_meta = _solve_zh(rgb_crops, spec, z_fonts, z_lm, cal_z=None, allow_mixed=(lang == "mixed"))
                    z_reg.notes.append("group_cal_split=true")
                elif shared_zp is not None:
                    z_reg.notes.append("group_cal_shared=true")
                elif gi >= 0 and len(bubble_groups[gi]) > 1:
                    group_cjk_cal[gi] = (z_meta, float(z_meta.get("alpha_rmse", 0.02)))
                if color_alt and z_reg.metrics.rmse > 2. and cal_zin is None:
                    thin, high, frames = color_alt
                    alt, alt_meta = _solve_zh(frames, spec, [thin], z_lm)
                    if alt.metrics.rmse * high < z_reg.metrics.rmse * contrast:
                        z_reg, z_meta = alt, alt_meta
                        color_fits[oi]["estimated_ink_rgb"] = axis.ink_rgb(high)
                        if gi in group_cjk_cal:
                            group_cjk_cal[gi] = (z_meta, float(z_meta.get("alpha_rmse", .02)))
                z_reg.region_id, z_reg.box = rid, box
                results_by_orig[oi] = z_reg
                blind_resolved.add(oi)
                continue

            if lang == "auto":
                en_cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
                en_reg, en_cal = solve_proportional_lattice(
                    rgb_crops, spec, charset=en_cs, font_paths=_en_ui_fonts(en_cs, font), size=size,
                    lang="en", lm_weight=use_lm_w, margin=margin, min_gap=min_gap, rescorer=rescorer, phys_gate=phys_gate,
                )
                if mode == "auto" and spec.kind in ("point_sample", "mean_srgb", "mean_linear") and (en_reg.metrics.rmse / 255.0) > 0.015:
                    e_top = list(dict.fromkeys(
                        _resolve_path(fp_s) for fp_s in [en_cal.get("font_path"), *[tc.get("font_path") for tc in (en_cal.get("top_cals") or [])]]
                        if fp_s and Path(fp_s).is_file()
                    ))[:3]
                    if e_top:
                        esc_sz = sorted({max(10, int(round(float(en_cal["size"]))) + d) for d in (-2, 0, 2)}) if (size is None and en_cal.get("size") is not None) else None
                        en_esc, en_esc_cal = solve_proportional_lattice(
                            rgb_crops, spec, charset=en_cs, font_paths=e_top, size=size, sizes=esc_sz,
                            lang="en", lm_weight=use_lm_w, margin=margin, min_gap=min_gap, rescorer=rescorer,
                            phys_gate=phys_gate, likelihood_model=MODEL_CONTINUOUS_PSF, native_grid=en_cal.get("native_grid"),
                        )
                        if (en_esc_cal.get("excess_nll_per_active") or 0.0) > 2.2:
                            en_esc, en_esc_cal = solve_proportional_lattice(
                                rgb_crops, spec, charset=en_cs, font_paths=e_top, size=size, sizes=esc_sz,
                                lang="en", lm_weight=use_lm_w, margin=margin, min_gap=min_gap, rescorer=rescorer,
                                phys_gate=phys_gate, likelihood_model=MODEL_GMM_EXACT, native_grid=en_cal.get("native_grid"),
                            )
                            en_esc.notes.append("auto_escalated=jitter_r1")
                        else:
                            en_esc.notes.append("auto_escalated=continuous_psf")
                        en_esc.escalated_to_stochastic = True
                        en_reg, en_cal = en_esc, en_esc_cal

                en_lock = (not en_reg.escalated_to_stochastic) and (en_reg.metrics.rmse / 255.0) <= 0.012
                if en_lock and (any(n.startswith("en_word_trie=") for n in en_reg.notes) or en_reg.best_text.replace(" ", "").isalpha()):
                    en_reg.region_id, en_reg.box = rid, box
                    results_by_orig[oi] = en_reg
                    blind_resolved.add(oi)
                    continue
                z_reg, z_meta = _solve_zh(rgb_crops, spec, z_fonts, z_lm, cal_z=cal_zin, en_lock=en_lock)
                if shared_zp is not None and float(z_meta.get("alpha_rmse", 0.0)) > max(0.025, 2.5 * shared_zp[1]):
                    z_reg, z_meta = _solve_zh(rgb_crops, spec, z_fonts, z_lm, cal_z=None, en_lock=en_lock)
                    z_reg.notes.append("group_cal_split=true")
                elif shared_zp is not None and not en_lock:
                    z_reg.notes.append("group_cal_shared=true")
                elif gi >= 0 and len(bubble_groups[gi]) > 1 and not en_lock:
                    group_cjk_cal[gi] = (z_meta, float(z_meta.get("alpha_rmse", 0.02)))
                winner, loser = _pick_en_vs_zh(en_reg, en_cal, z_reg, z_meta, en_cs, box, spec)
                loser_ll = loser.metrics.log_likelihood is not None
                winner.alt_script_hypothesis = CandidateResult(text=loser.best_text, score=round(float(loser.metrics.log_likelihood if loser_ll else loser.metrics.rmse), 4), engine=loser.engine, is_log_lik=loser_ll)
                winner.region_id, winner.box = rid, box
                results_by_orig[oi] = winner
                blind_resolved.add(oi)
                continue

        # Explicit charset / lang="en" / blur / constrained proportional lattice
        use_cs = charset or ("0123456789.-+:" if alphabet == "numeric" else ("abcdefghijklmnopqrstuvwxyz " if alphabet == "lower" else ("0123456789abcdef" if lang == "mixed" else "abcdefghijklmnopqrstuvwxyz0123456789 ")))
        use_fonts = [resolve_font("en" if lang == "en" else "zh", explicit=font)] if font is not None else (_en_ui_fonts(use_cs, None) if (lang in ("en", "auto") and (charset is None or spec.kind in BLUR_KINDS or oi in color_fits)) else None)
        use_lang = "en" if lang in ("en", "auto", "mixed") else "zh"
        is_ml = len(prop_indices) == 2 and bool(subseq or not_substr)
        is_single = len(prop_indices) == 1
        use_cal = _with_shift(shared_cal, box.x) if (shared_cal is not None and (is_ml or _same_bubble(shared_anchor["box"], shared_anchor["wm"], box, wm_row, float(spec.block_x)))) else None
        p_reg, cal = _solve_proportional(
            rgb_crops, spec, charset=use_cs, font_paths=use_fonts, size=size,
            calibration=use_cal, lang=use_lang, lm_weight=use_lm_w, margin=margin, min_gap=min_gap,
            subseq=subseq if (is_single or is_ml) else "", not_substr=not_substr if (is_single or is_ml) else "",
            prefix=prefix if is_single else "", suffix=suffix if is_single else "",
            accept_partial_subseq=is_ml, rescorer=rescorer, phys_gate=phys_gate,
        )
        prop_cals[oi], prop_meta[oi] = cal, (use_cs, use_fonts, use_lang)
        p_reg.region_id, p_reg.box = rid, box
        results_by_orig[oi] = p_reg
        if shared_cal is None and len(prop_indices) > 1 and cal.get("font_path") and cal.get("size") is not None:
            shared_cal = {"font_path": cal["font_path"], "size": cal["size"], "b_orig": cal.get("b_orig", spec.block_x), "no_hint": cal.get("no_hint", False), "sx0": cal["sx0"], "free_baseline": True, "anchor_x": box.x, "anchor_bx": float(spec.block_x)}
            shared_anchor = {"box": box, "wm": wm_row}

    # Joint multi-line reranking & deterministic -> jitter escalation for non-blind proportional sets
    prop_ordered = [i for i in prop_indices if prepared[i][0] not in blind_resolved]
    fit_alpha: float | None = None
    if len(prop_ordered) == 2:
        _o1, _b1, _s1, _m1 = prepared[prop_ordered[0]]
        _o2, _b2, _s2, _m2 = prepared[prop_ordered[1]]
        if bool(subseq or not_substr) or _same_bubble(_b1, _m1, _b2, _m2, float(_s1.block_x)):
            fit_alpha = rerank_and_join_lines(
                prepared, prop_ordered[0], prop_ordered[1], all_rgb, results_by_orig, prop_cals, prop_meta,
                subseq=subseq, not_substr=not_substr, lm_weight=use_lm_w, margin=margin, min_gap=min_gap,
                font_locked=(font is not None), rescorer=rescorer, phys_gate=phys_gate, notes_out=report.notes,
            )
    elif len(prop_ordered) == 1:
        o0, _, s0, _ = prepared[prop_ordered[0]]
        if s0.kind == "point_sample" and o0 in results_by_orig:
            fit_alpha = float(results_by_orig[o0].metrics.rmse) / 255.0

    long_i = max(prop_ordered, key=lambda i: prepared[i][1].w) if prop_ordered else -1
    long_o = prepared[long_i][0] if long_i >= 0 else -1
    long_alpha = float(results_by_orig[long_o].metrics.rmse) / 255.0 if long_o in results_by_orig else (fit_alpha or 0.0)
    if mode == "auto" and jitter is None and fit_alpha is not None and fit_alpha > 0.020 and long_alpha > 0.015 and len(prop_ordered) in (1, 2) and all(prepared[i][2].kind in ("point_sample", "mean_srgb", "mean_linear") for i in prop_ordered):
        lc = prop_cals.get(long_o, {})
        esc_fonts = [resolve_font("en" if lang == "en" else "zh", explicit=font)] if font is not None else list(dict.fromkeys(
            _resolve_path(fp_s) for fp_s in [lc.get("font_path"), *[tc.get("font_path") for tc in (lc.get("top_cals") or [])]] if fp_s and Path(fp_s).is_file()
        ))[:3]
        esc_sizes = None
        if size is None and lc.get("size") is not None:
            l_bx = max(1.0, float(prepared[long_i][2].block_x))
            l_bo = max(1.0, float(lc.get("b_orig", l_bx)))
            est_sz = int(round(float(lc["size"]) * l_bx / l_bo))
            esc_sizes = sorted({max(10, est_sz + d) for d in (-2, 0, 2)})
        if esc_fonts:
            esc_specs: dict[int, DegradationSpec] = {}
            esc_order = sorted(prop_ordered, key=lambda i: -prepared[i][1].w)
            esc_shared: dict[str, Any] | None = None
            is_ml_e = len(esc_order) == 2 and bool(subseq or not_substr)
            for idx_e in esc_order:
                eo, eb, es0, _ = prepared[idx_e]
                e_spec = DegradationSpec(kind="stochastic_point", block_x=es0.block_x, block_y=es0.block_y, offset_x=es0.offset_x, offset_y=es0.offset_y, sample_dx=es0.sample_dx, sample_dy=es0.sample_dy, jitter_radius=1.0, noise_std=es0.noise_std, dither_bound=es0.dither_bound, fg=es0.fg, bg=es0.bg)
                esc_specs[eo] = e_spec
                e_cs, _, e_lang = prop_meta[eo]
                e_frames = [rgb[eb.y : eb.y + eb.h, eb.x : eb.x + eb.w] for rgb in all_rgb]
                e_reg, e_cal = solve_proportional_lattice(
                    e_frames, e_spec, charset=e_cs, font_paths=esc_fonts, size=size, sizes=esc_sizes,
                    calibration=_with_shift(esc_shared, eb.x), lang=e_lang, lm_weight=use_lm_w, margin=margin, min_gap=min_gap,
                    subseq=subseq if (len(esc_order) == 1 or is_ml_e) else "", not_substr=not_substr if (len(esc_order) == 1 or is_ml_e) else "",
                    accept_partial_subseq=is_ml_e, rescorer=rescorer, phys_gate=phys_gate, likelihood_model=MODEL_GMM_EXACT,
                )
                e_reg.region_id, e_reg.box, e_reg.escalated_to_stochastic = eo + 1, eb, True
                e_reg.notes.extend([f"det_alpha_rmse={fit_alpha:.4f}", "auto_escalated=jitter_r1"])
                results_by_orig[eo], prop_cals[eo] = e_reg, e_cal
                if esc_shared is None and len(esc_order) > 1:
                    esc_shared = {"font_path": e_cal["font_path"], "size": e_cal["size"], "b_orig": e_cal.get("b_orig", e_spec.block_x), "no_hint": e_cal.get("no_hint", False), "sx0": e_cal["sx0"], "free_baseline": True, "anchor_x": eb.x, "anchor_bx": float(e_spec.block_x)}
            report.notes = [n for n in report.notes if not n.startswith("joined_constraint=")]
            if len(prop_ordered) == 2:
                rerank_and_join_lines(prepared, prop_ordered[0], prop_ordered[1], all_rgb, results_by_orig, prop_cals, prop_meta, subseq=subseq, not_substr=not_substr, lm_weight=use_lm_w, margin=margin, min_gap=min_gap, font_locked=(font is not None), rescorer=rescorer, phys_gate=phys_gate, specs_override=esc_specs, notes_out=report.notes)
            report.notes.append("auto_escalated=jitter_r1")

    for oi, colors in color_fits.items():
        results_by_orig[oi].raw_engine_meta["color_fit"] = colors
    report.regions = [results_by_orig[i] for i in sorted(results_by_orig)]
    if diff_out is not None and compare and report.regions:
        vrep = verify(primary, compare, mode=mode, font=font, size=size, block=block, sigma=sigma, box_radius=box_radius, box_passes=box_passes, jitter=jitter, scatter=scatter, noise_std=noise_std, rect=rect, x=x, baseline=baseline, advance=advance, backend=backend, margin=margin, diff_out=diff_out)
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
    box_radius: int | None = None,
    box_passes: int | None = None,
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
    full_rgb = np.asarray(Image.open(image_path).convert("RGB"))
    full_img = to_luma(full_rgb)
    crop, box = (full_img[rect[1] : rect[1] + rect[3], rect[0] : rect[0] + rect[2]], RegionBox(*map(int, rect))) if rect is not None else (full_img, RegionBox(0, 0, full_img.shape[1], full_img.shape[0]))
    rgb = full_rgb[box.y:box.y + box.h, box.x:box.x + box.w]
    axis = ink_axis(rgb)
    spec = _apply_spec_overrides(probe_region_degradation(rgb if axis else crop), mode=mode, block=block, sigma=sigma, box_radius=box_radius, box_passes=box_passes, jitter=jitter, scatter=scatter, noise_std=noise_std)
    spec.sample_dx, spec.sample_dy = sampling_dx, sampling_dy
    is_cjk = any(ord(ch) > 127 for s in candidates for ch in s)
    use_font = resolve_font("zh" if is_cjk else "en", explicit=font)
    use_size = int(size) if size is not None else max(16, int(round(crop.shape[0] * 0.65)))
    if axis is not None and spec.kind in (*BLUR_KINDS, "mean_srgb", "point_sample", "jittered_mean"):
        crop = axis.project(rgb, estimate_contrast(axis, rgb, spec, use_font, use_size, is_cjk))
        spec = replace(spec, fg=0, bg=255)
    use_adv = float(advance) if advance is not None else float(use_size if is_cjk else round(use_size * 0.62))
    if spec.kind in BLUR_KINDS and advance is None and not is_cjk:
        use_adv = None
    clean_preds = [render_line(s, use_font, size=use_size, width=crop.shape[1], height=crop.shape[0], x=float(x if x is not None else 4.0), baseline=float(baseline if baseline is not None else round(crop.shape[0] * 0.78)), advance=use_adv, fg=spec.fg, bg=spec.bg, backend=backend) for s in candidates]
    diff_items: list[tuple[str, np.ndarray, float]] = []
    cand_results: list[CandidateResult] = []
    if spec.is_stochastic:
        if spec.kind == "frosted_glass":
            scores, expected = score_frosted_glass(np.stack(clean_preds), crop, spec)
        else:
            hists, mins, maxs = build_block_distributions(np.stack(clean_preds, axis=0), spec, n_bins=16)
            scores = score_marginal_log_likelihood(extract_block_values(crop, spec), hists, mins, maxs, obs_sigma=max(10.0, spec.noise_std * 1.5 + 4.0), dither_bound=spec.dither_bound)
        best_text, tied_best, _gap, is_unc, _cred, _top = calibrate_ties(scores, candidates, margin=margin, is_log_lik=True)
        for i, s in enumerate(candidates):
            det_p = (expected[i] if spec.kind == "frosted_glass" else
                     apply_forward(clean_preds[i], DegradationSpec(kind="mean_srgb", block_x=spec.block_x, block_y=spec.block_y, fg=spec.fg, bg=spec.bg)))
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
    saved_diff = str(render_diff_image(crop, diff_items, Path(diff_out))) if diff_out is not None else None
    return UnmosaicReport(
        images=[str(image_path)], mode="verify", diff_image=saved_diff,
        regions=[RegionResult(region_id=1, box=box, spec=spec, engine="unmosaic.verify", best_text=best_text, phys_only_text=best_text, honest_text=f"□ ({tied_best} tied)" if tied_best > 1 else best_text, metrics=cand_results[0].metrics or ResidualMetrics(rmse=0.0, mae=0.0, max_err=0.0), candidates=cand_results, variants=get_variants(best_text) if is_cjk else [], notes=[f"tied={tied_best}", f"uncertain={is_unc}"])],
    )
