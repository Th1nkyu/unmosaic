# unmosaic Design Spec (v2): Unified Probabilistic Text De-Redaction Operator

## 1. Intent & Why
Unify three complementary open-source text de-redaction tools in one repository without rewriting their core decoders:
- `oioio-space/unpixel` (Go, GPL-3.0): EN/Latin/code/secrets, block-mean & Gaussian blur, multi-frame, perspective (`--rectify`), 13 decoders + ensemble + MCP server.
- `huhuowo/mosaic-lens` (Python/HTML, MIT): CJK 20,992 Hanzi + Unihan SCTC variants, point-sampling (top-left/center) & mean, strict `tied_best` / `runner_up_gap` / `□` tie honesty.
- `enoughnow/wechat-mosaic` (Python/Node/HTML, unlicensed): Windows DirectWrite rendering, multi-region bubble/card discovery, multiline, rectangular/scaled grids, mixed CJK/Latin.

Additionally, break the shared blind spot of all three upstream tools: **randomized-perturbation mosaics** (stochastic point sampling, jittered block means with additive noise/dithering, pixel scatter / frosted glass, and multi-frame random draws) and **single-line CJK Gaussian blur**.

## 2. Core Mathematical Formulation: $\mathcal{P}_\theta(Y \mid X)$
All three upstreams assume deterministic degradation $Y = \mathcal{F}_\theta(X)$. Whenever a redactor introduces latent random variables $z$ (sample offset, window jitter, scatter displacement, additive noise), deterministic RMSE rejects the ground truth.

The unified operator upgrades the forward model to marginalize over $z$:
$$\mathcal{P}_\theta(Y_k \mid X) = \int P(Y_k \mid X, z)\, P(z)\, dz$$
$$\hat{X} = \arg\max_X \left[ \sum_{m=1}^{M}\sum_{k} \log \mathcal{P}_\theta(Y^{(m)}_k \mid X) + \lambda \log P_{\text{LM}}(X) \right]$$

Deterministic modes (`mean_srgb`, `mean_linear`, `point_sample`, `gaussian_blur`) are recovered as zero-variance special cases of the same `DegradationSpec` + `kernel.py`.

## 3. Architecture & Modules
- `bin/`: compiled `unpixel.exe` and `unpixel-mcp.exe` (pure Go, `CGO_ENABLED=0`).
- `engines/`: unmodified upstream clones (`unpixel`, `mosaic-lens`, `wechat-mosaic`) for local personal use only.
- `unmosaic/paths.py`: workspace paths, Windows font resolution, UTF-8 subprocess environment.
- `unmosaic/schema.py`: `DegradationSpec`, `RegionBox`, `ResidualMetrics`, `SlotCandidate`, `PositionInfo`, `CandidateResult`, `RegionResult`, `UnmosaicReport`.
- `unmosaic/kernel.py`: deterministic + probabilistic forward kernel (`mean_srgb`, `mean_linear`, `point_sample`, `gaussian_blur`, `stochastic_point`, `jittered_mean`, `pixel_scatter`), soft-binned block distributions, integral-image jittered means, separable box-filter scatter distributions, marginalized log-likelihood scorer, noise-adaptive tie calibration, and `--diff` red-box PNG renderer.
- `unmosaic/raster.py`: unified dual rasterizer (`freetype` via `mosaic-lens`, `pillow`, `directwrite` via `wechat-mosaic`), Unihan/alphabet delegation, local glyph bank cache (`.cache/glyphs/` — font bitmaps only, never user images/guesses).
- `unmosaic/lm.py`: thin language prior reusing `wechat-mosaic` jieba char frequencies and `unpixel` English dictionaries.
- `unmosaic/adapters/`: zero-rewrite subprocess wrappers (`unpixel_adapter.py`, `wechat_adapter.py`, `mosaic_lens_adapter.py`).
- `unmosaic/stochastic.py`: vectorized two-pass + full-alphabet fixed-context tie-audit probabilistic decoder (supports single and multi-frame $M \ge 1$).
- `unmosaic/cjk_blur.py`: vectorized two-pass + fixed-context tie-audit single-line CJK Gaussian blur decoder.
- `unmosaic/detect.py`: per-region mosaic/blur/scatter probe + bubble/card discovery.
- `unmosaic/pipeline.py`: 4-stage operator (`Detect → Decode → Verify → Calibrate`), cross-script BIC-like scoring (`--lang auto`), `wechat-mosaic → mosaic-lens` calibration handoff, auto-escalation to probabilistic solver, No-Regression fusion, and unified `verify`.
- `unmosaic/bench.py`: 6-quadrant anti-inverse-crime benchmark comparing standalone `unpixel`, `mosaic-lens`, `wechat-mosaic`, and unified `unmosaic`.
- `unmosaic/cli.py`: CLI entry (`unmosaic solve | verify | detect | bench | check`).

## 4. Anti-Hallucination & No-Regression Invariants
Every `RegionResult` exposes three distinct views:
- `best_text`: strictly lowest residual / highest joint posterior (No-Regression guarantee).
- `phys_only_text`: pure physical observation winner (zero language prior).
- `honest_text`: ambiguous positions masked as `□` with `tied_best`, `local_gap`, and `credible_set_95`.

## 5. Non-Goals & License Boundary
- Zero-mutual-information redactions (solid opaque fill, independent pure noise), thick oil-paint overwrites, faces, and generic video.
- Custom Web GUI or custom unified MCP server in v1 (upstream HTML tools and `bin/unpixel-mcp.exe` remain directly usable).
- Bundling or redistributing upstream code under `engines/` (gitignored; this repository's own code is MITNC-1.0 / MIT + NO CLAUDE).

## 6. Default Parameters & Thresholds
- Workspace: repository root.
- Windows font fallbacks: ZH `msyh.ttc → simhei.ttf → simsun.ttc`; EN `consola.ttf`.
- Tie tolerance: `margin = 0.0`, noise-adaptive `effective_margin = max(margin, 0.05 * best_slot_rmse, 1e-6)`, local slot `min_gap = 0.5` on BT.601 `[0, 255]` grayscale.
- 100% offline local computation; UTF-8 enforced on all Windows subprocesses (`PYTHONUTF8=1`).
