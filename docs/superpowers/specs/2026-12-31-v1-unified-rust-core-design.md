# unmosaic v1.0 — Unified Rust-Accelerated Architecture Design

- **Date:** 2026-12-31
- **Status:** Ready for user approval (Builder Check resolved)
- **Workspace:** `D:\unmosaic` (upstream clones untouched under `engines/`; proprietary fonts gitignored under `fonts/`)

---

## 1. Intent & Why Now

`unmosaic` integrates three upstream reference projects (`engines/unpixel`, `engines/mosaic-lens`, `engines/wechat-mosaic`) and evolved through v0.1–v0.6 (`7,863` lines under `unmosaic/`). Today, two core modules carry severe accidental complexity:

- `unmosaic/stochastic.py` (`3,367` lines) houses four overlapping solvers: monospace 16-bin histogram, proportional deterministic DP, proportional GMM perturbation DP, and monospace CJK point-sample slot search.
- `unmosaic/pipeline.py` (`1,286` lines) duplicates routing, multi-line calibration, and escalation logic across Chinese, English, and constrained hex paths.

As a result, blind 2-bubble solving takes `~156s` in pure Python, CJK and ASCII/digit/punctuation cannot coexist in one variable-width DP, alternating rescaled grids (`11.25 / 12.66 px`, exact `8:9`) force unnecessary degradation from `r=0` to `r=1` `3×3` uniform GMM (losing `~ln(9) ≈ 2.2 nats` per active block), and `directwrite` / continuous `(embolden, gamma, subpixel)` rendering parameters are not yet integrated into the inverse loop.

**v1.0** consolidates the three reference lines and v0.1–v0.6 into **one unified 5-layer de-redaction operator** backed by a zero-dependency Rust `cdylib` core, treating two target workloads as equal first-class citizens under the same forward/inverse kernel:

1. **Real WeChat / chat screenshots (natural language):** Chinese, English, and mixed CJK + ASCII + punctuation across multiple bubbles, secondary scaling, and OS renderers (FreeType / DirectWrite / CoreText-like embolden+gamma).
2. **High-entropy random strings / hex / IDs / passwords + randomized perturbations:** `stochastic_point`, `jittered_mean`, `pixel_scatter`, noise/dither, multi-frame fusion, and structural DFA constraints (`--subseq`, `--not-substr`, `--prefix`, `--suffix`) with **zero LM prior**.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Modular consolidation:** Split `stochastic.py` into focused modules (`grid.py`, `native.py`, `lattice.py`, `rescorer.py`) and slim `pipeline.py` (~550 lines), retaining `stochastic.py` as a backward-compatible facade.
- **Zero-dependency Rust native core (`cdylib`):** Compile `native/unmosaic_core` offline in ~2s via `rustc 1.100.1` (`x86_64-pc-windows-msvc`) into `bin/unmosaic_core.dll` using `std::thread::scope` for 12-core CPU parallelism. Zero external crates. Keep a transparent pure-NumPy fallback with numerical parity tests (`<= 1e-4` abs error).
- **10–50× hot-loop speedup:** Bring blind 2-bubble solve (`media_1798638208517_59d3bd6f.png`) from `156.5s` to **`< 25s`**, and 68-font constrained hex solve (`media_1798559220323_04dffa12.png`) to **`< 20s`**.
- **Sharper forward physics:** Recover alternating non-uniform native grids (`(B_lo, B_hi, scale)`), support `directwrite` + FreeType continuous `(embolden, gamma, subpixel_dx, subpixel_dy)` refinement, share global parameters across bubbles in the same screenshot, and add continuous anisotropic gradient-covariance PSF likelihood.
- **One unified variable-width lattice DP:** Jointly decode CJK full-width + ASCII/digit/punctuation variable-width glyphs (plus arbitrary `--charset` and DFA constraints) via quantized pen-position DP and A\* / backward-Dijkstra K-best DAG extraction.
- **Default offline LM + pluggable sentence LM:** Ship zero-download local n-gram rescoring (49k WeChat bigrams + unigrams + word lists) by default, plus a clean `SentenceRescorer` protocol and built-in stdlib-HTTP `OpenAICompatibleRescorer` for optional local/external sentence-level reranking.
- **Zero regression:** Keep all **53** existing tests green throughout migration, plus preserve CLI flags, `UnmosaicReport` JSON schema, and existing Python entrypoints.

### Non-Goals
- Rewriting CLI argument parsing, PIL image I/O, FreeType/DirectWrite rendering, or upstream adapters (`engines/`) in Rust.
- Bundling PyTorch, `transformers`, ONNX, `kenlm`, or local GGUF model weights.
- Claiming unique text recovery past the Shannon information limit of a single heavily downsampled frame.

### Anti-Goals
- **LM hallucination beyond pixels:** Language models must NEVER invent or promote candidates outside the hard physical residual gate, nor suppress `honest_text` `□` masking when posterior mass remains split.
- **Mutating upstream clones or leaking fonts:** `engines/` stays untouched; `fonts/` stays gitignored.
- **Rust / NumPy drift:** Native and fallback kernels must share a strict parity test suite covering exact SSE, continuous PSF, GMM, variable-width DP, and lattice K-best extraction.

---

## 3. Environment & Constraints

- **Verified host:** Windows x86_64, `12` logical CPU cores, Python 3.10 `.venv` (`numpy`, `PIL`, `freetype`, `fontTools`; no `torch`, `scipy`, `numba`, `kenlm`, or `ollama`).
- **Verified Rust toolchain:** `rustc 1.100.1` / `cargo 1.100.1` (`x86_64-pc-windows-msvc`, LLVM 23.1.5). Confirmed compiling a minimal `cdylib` (`115 KB`) and loading it via Python `ctypes.CDLL` in `2.3s`.
- **Offline reproducible native build:** `native/unmosaic_core/Cargo.toml` has **zero `[dependencies]`** (stdlib only). `scripts/build_native.py` handles Windows DLL lock safety (compile to staging path, replace `bin/unmosaic_core.dll`, clear old `.bak` when unlocked) and `unmosaic check` reports native core load status and ABI version.
- **Backward compatibility:**
  - CLI subcommands unchanged: `solve`, `verify`, `detect`, `bench`, `check` (adding optional `--lm-url`, `--lm-model`, `--phys-gate`, `--no-native` flags on `solve`).
  - `UnmosaicReport` / `RegionResult` JSON schema preserved; new diagnostics (`native_grid`, `render_params`, `likelihood_model`, `rescorer`, `native_core`) recorded cleanly in `notes` / `raw_engine_meta`.
  - Legacy `engine` labels preserved so all 53 existing tests stay green untouched: `unmosaic.proportional_point`, `unmosaic.proportional_stochastic`, `unmosaic.proportional_perturbed`, `unmosaic.cjk_point`, `unmosaic.cjk_perturbed` (using new `unmosaic.mixed_point` / `unmosaic.mixed_perturbed` only when a decoded string actually mixes CJK and ASCII/digit/punct). `lang="auto"` keeps populating `alt_script_hypothesis`.
  - Python functions and return shapes preserved: `pipeline.solve`, `pipeline.verify`, `stochastic.solve_proportional_line` (preserving `calibration` dict keys), `stochastic.solve_cjk_point_line`, `stochastic.solve_stochastic_line`.

---

## 4. Approaches Considered & Selected

| Approach | Description | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. Python + C99 `ctypes` DLL** | Keep Python orchestration; accelerate scoring & DP in ~200 lines of C99 (`gcc -O3`). | Fast offline build and low churn, but weaker memory safety for complex DAG/K-best/DFA logic. | Merged into Hybrid |
| **B. Pure Python + NumPy** | Consolidate architecture without any native binary. | Zero build step, but 2,000+ glyph mixed DP + continuous PSF + multi-bubble calibration remains slow (`20–50s+`). | Rejected (retained only as fallback) |
| **C. Full Rust rewrite** | Replace solver, rasterizer, adapters, and CLI in Rust. | Highest theoretical ceiling, but huge rewrite duplicating FreeType/DirectWrite/upstream glue and breaking existing Python contracts. | Rejected |
| **Selected: Hybrid (A + C) — Python orchestrator + zero-dep Rust `cdylib` core** | Keep Python for CLI, I/O, rasterization, and upstream adapters; implement all numerical hot paths (grid/calibration batch scoring, unified variable-width DFA DP, A\* K-best lattice extraction) in zero-dep Rust compiled to `bin/unmosaic_core.dll` via `ctypes`, with pure-NumPy fallback. | Captures Rust memory safety, fearless 12-core `std::thread::scope` parallelism, and clean FFI without rewriting OS font/adapter glue or regressing 53 tests. | **Selected by user** |

**Rescorer policy (selected by user):** Local lightweight offline n-gram rescorer (`LocalNGramRescorer`) is the default, paired with a pluggable external/local sentence LM interface (`SentenceRescorer` + `OpenAICompatibleRescorer`).

---

## 5. Detailed 5-Layer Architecture

```text
[1. Detect & Native Grid]   Multi-bubble split + alternating (B_lo, B_hi, scale) grid inversion
                            + cross-bubble global parameter sharing
           │
           ▼
[2. Unified Physics/Raster] FreeType (hinted/unhinted) + DirectWrite + Pillow sprite banks
                            + continuous (embolden, gamma, subpixel) refinement (on mismatch)
                            + 4 likelihood models: exact | continuous_psf | gmm_exact | box_hist
           │
           ▼
[3. Rust Native Core]       bin/unmosaic_core.dll (zero-dep cdylib, 12-core std::thread::scope)
    (+ NumPy fallback)      Parallel batch calibration + unified variable-width CJK+ASCII+DFA DP
                            + A* / backward-Dijkstra K-best lattice extraction + marginals
           │
           ▼
[4. Pluggable Rescorer]     Random/hex charset -> 0-LM (pure physics + DFA)
                            Natural language   -> hard physical gate -> LocalNGram (default)
                                                  or SentenceRescorer (OpenAI-compatible HTTP)
           │
           ▼
[5. Verify & Calibrate]     Unified F_θ / P_θ re-render verification + per-position honest_text
                            (engines/ retained as fast-path adapters for clean upstream cases)
```

### Layer 1 — Detection & Alternating Native Grid Inversion (`unmosaic/detect.py`, `unmosaic/grid.py`)

- **Bubble & line discovery:** Reuse `find_bubble_interiors` (single tinted bubble color per frame; multi-color green+white clustering is explicitly deferred out of v1.0) and `split_text_lines` in `detect.py`, tagging each region with `bubble_id`. Keep dominant-channel RGB median extraction and per-bubble `bg`/`fg` calibration.
- **Alternating/non-uniform native grid recovery (`grid.py::fit_native_grid`):** *(Builder-check call)*
  - Extract subpixel edge centroids from horizontal/vertical gradient peak runs.
  - `xs_nat, ys_nat` always represent **pre-resize integer pixel centers of the unscaled font canvas**.
  - Generate and evaluate BOTH candidate inverse rules against measured peak centroids (`max_resid <= 0.65 px`):
    1. **Uniform pre-resize mosaic + rational resize:** `B_orig ∈ {8, 9, 10, 12, 16, 18}` resampled via nearest/bilinear scaling (produces alternating `k`/`k+1` output pixel widths).
    2. **Periodic alternating native widths:** `(B_lo, B_hi) ∈ {(8, 9), (9, 10), (15, 16), (16, 18)}` scaled by fitted rational `s` (e.g., `11.25 / 12.66 px` -> `(8, 9)` @ `1.40625×` and `(16, 18)` @ `0.703125×`).
  - Calibration ranks surviving `NativeGrid` hypotheses by physical residual rather than assuming one model upfront.
- **Cross-bubble global calibration:** *(Builder-check call)* Bubbles in one screenshot join the same calibration group when `max_rgb_diff(fill_1, fill_2) <= 24` AND `abs(block_x_1 - block_x_2) <= 0.6`. Group calibration optimizes shared `(font, size, backend, no_hint, embolden, gamma, native_grid)`, while separate bubbles solve independent `(sx0, base_rel)` and wrapped lines in the same bubble share `sx0` with `±b_orig` shift linking. If any bubble's residual exceeds `2.5×` the group median, that bubble splits out and recalibrates independently.

### Layer 2 — Unified Physics & Raster Engine (`unmosaic/raster.py`, `unmosaic/kernel.py`)

- **Unified sprite renderer (`render_sprite_bank`):** *(Builder-check call)*
  - `freetype` is the primary universal backend (`no_hint=True/False`, arbitrary sizes, local `fonts/`, continuous `FT_Outline_Embolden` + 26.6 fixed-point `FT_Set_Transform` subpixel `(dx, dy)`).
  - `directwrite` delegates strictly to untouched `engines/wechat-mosaic/scripts/dwrite.py::subpixels()` **only** for installed Windows CJK monospace candidates with `10 <= size <= 42` and an **exact** known family mapping (no silent fallback to `"Microsoft YaHei"` for unknown font stems). Proportional DirectWrite COM wrapping is deferred out of v1.0.
  - `pillow` stays supported for parity/testing.
  - Applies `alpha = np.power(np.clip(alpha, 0.0, 1.0), gamma)` after rasterization (and optional 2D box-mean convolution for `jittered_mean`).
  - Precomputes spatial gradient magnitude `grad2 = (∂α/∂x)² + (∂α/∂y)²` on each individual sprite via central differences (composited max-union re-checked during exact full-canvas `verify`).
- **Continuous rendering parameter refinement (`RenderParams`):**
  - Fields: `embolden: float = 0.0` (`[0.0, 0.9]`), `gamma: float = 1.0` (`[0.7, 1.4]`), `subpixel_dx: float = 0.0` (`[-0.5, 0.5]`), `subpixel_dy: float = 0.0` (`[-0.5, 0.5]`).
  - Triggered via bounded coordinate descent **only** when raw `r=0` `alpha_rmse > 0.008` (zero overhead on clean exact locks). Runs on the winning `(font, size, backend, native_grid)` before considering escalation to probabilistic kernels.
- **Four unified likelihood models across `M >= 1` frames:** *(Builder-check call)*
  1. `exact` (`r=0`): squared alpha SSE `sum_m,r,c (pred - obs_m)²`.
  2. `continuous_psf`: anisotropic local gradient-covariance Gaussian NLL:
     `σ_eff² = σ_obs² + σ_pos_x² * (∂α/∂x)² + σ_pos_y² * (∂α/∂y)²`
     `nll = 0.5 * sum_m,r,c [ (pred - obs_m)² / σ_eff² + ln(2π σ_eff²) ]`.
     Defaults: `σ_obs = max(0.035, (noise_std + 0.6 * dither_bound) / 255.0)`, `σ_pos_x = σ_pos_y = max(0.35, 0.5 * jitter_radius)` (`0.45 px` when auto-escalated from `r=0` mismatch).
  3. `gmm_exact`: exact discrete `(2r+1)²` uniform-mixture log-sum-exp NLL (for integer block jitter `r >= 1`, `jittered_mean` over box-mean sprites, and `pixel_scatter` stride-4 dense single-pixel grids).
  4. `box_hist`: 16-bin marginal histogram log-likelihood, kept in compact pure-NumPy (`stochastic.py::solve_stochastic_line` / `_dp_proportional_stochastic`) for full-block uniform random `stochastic_point` when `jitter_radius == 0` (excluded from Rust ABI enum to keep the native core minimal).
- **Escalation ladder in `mode="auto"`:** *(Builder-check call)*
  1. `exact (with NativeGrid)`
  2. If `alpha_rmse > 0.008`: `RenderParams` (+ `directwrite` check for eligible installed CJK `10 <= size <= 42`)
  3. If `alpha_rmse > 0.015`: `continuous_psf`
  4. If explicit `jitter_radius >= 1.0` / `jittered_mean` / `pixel_scatter`, OR mean per-active-block PSF NLL `> 2.2` nats (indicating >1px non-Gaussian jump): `gmm_exact`.

### Layer 3 — Zero-Dependency Rust Native Core (`native/unmosaic_core/` + `unmosaic/native.py`)

#### Crate & Build Layout
- `native/unmosaic_core/Cargo.toml`: `crate-type = ["cdylib"]`, edition `2021`, **zero dependencies**.
- Compiled artifact: `D:\unmosaic\bin\unmosaic_core.dll` via `scripts/build_native.py` (`cargo build --release --manifest-path native/unmosaic_core/Cargo.toml`, staging copy with Windows lock-safe rename fallback).
- Loaded lazily by `unmosaic/native.py` using `ctypes.CDLL`; exposes `has_native_core() -> bool` and `native_core_version() -> int | None`. Passing `--no-native` or `UNMOSAIC_NO_NATIVE=1` forces the pure-NumPy fallback (used for parity testing and diagnostics).

#### Minimal C ABI Surface (all arrays contiguous `f32`/`i32`/`u8`, caller-allocated outputs)
1. `unmosaic_core_version() -> u32`
   Returns ABI version (`1`). Python validates exact match on load and falls back cleanly on mismatch.
2. `unmosaic_score_grid_batch(...) -> i32`
   Parallel calibration scoring over a batch of `(br, sx0)` pairs using `std::thread::scope` (up to `min(num_cpus, 12)` worker threads, zero global mutable state). Supports `model ∈ {EXACT=0, CONTINUOUS_PSF=1, GMM_EXACT=2}` across `M >= 1` frames and returns per-pair best cost + best-cost margin. Also supports optional per-column top-M candidate glyph selection (`prefilter_m`) for large CJK+ASCII sprite banks.
3. `unmosaic_dp_variable_width(...) -> i32`
   ONE unified variable-width quantized-pen DP across all glyph sets (CJK full-width, ASCII/digit/punct proportional, or arbitrary `--charset`):
   - Quantization `q ∈ {2, 4}` (sub-pixel float pen `pen_x` rounded to `1/q` buckets).
   - Exact 3-slice rounding transition `delta ∈ {-1, 0, +1}` matching float pen crossing integer sample columns.
   - **In-DP lightweight unigram prior + separate physical cost tracking:** *(Builder-check call)* Accepts optional `char_unigram` (`f32[N]` or `null` when `lm_weight == 0`) to guide pruning on 10+ char near-tied CJK lines without recalling out of `K <= 64`, while storing **raw physical cost** separately on every DAG edge so the hard physical gate and `honest_text` physics remain uncontaminated. (Full bigram/sentence scoring runs post-hoc over the K-best lattice.)
   - Optional DFA state `subseq` progress × KMP `not_substr` state, plus optional `prefix` / `suffix` enforcement and `open_right` prefix-screening mode.
   - Optional per-column glyph shortlist (`col_cand_ids`, shape `(n_cols, M_cand)` or `null` for full charset) so a 2,100-glyph mixed CJK+ASCII+punct bank runs in milliseconds per alignment.
   - Records forward DP transitions into a compact caller-owned DAG buffer (or returns top-1 fast score when `dag_cap == 0`).
4. `unmosaic_extract_lattice_kbest(...) -> i32`
   Runs backward-Dijkstra / A\* K-best (`K <= 64`) over the recorded DP DAG to extract:
   - Top-K unique feasible candidate glyph-index sequences and their exact physical path costs.
   - Approximate per-position marginal probabilities computed from the Boltzmann-weighted K-best pool (`exp(-(cost - min_cost) / T)`).

#### Safety & Parity Guarantees
- Every FFI entrypoint wraps its body in `std::panic::catch_unwind`, returns non-zero error codes instead of aborting across the C boundary, and validates buffer lengths before forming slices.
- Pure-NumPy fallback in `unmosaic/native.py` implements identical semantics; `tests/test_native_parity.py` asserts `<= 1e-4` numerical agreement on `exact`, `continuous_psf`, `gmm_exact`, variable-width DP (with & without DFA constraints), and K-best lattice extraction.

### Layer 4 — Pluggable Lattice Rescorer (`unmosaic/rescorer.py`, `unmosaic/lm.py`)

- **Hard physical gate (anti-hallucination):** *(Builder-check call)*
  Before any LM scoring runs, filter the K-best lattice candidates using **raw physical cost** (uncontaminated by in-DP unigram bias):
  - `exact` SSE: `alpha_rmse <= best_alpha_rmse + phys_gate` in `[0, 1]` alpha units (default `max(0.02, 0.08 * best_alpha_rmse)`, CLI-overridable via `--phys-gate`).
  - `continuous_psf` / `gmm_exact` / `box_hist`: `nll <= best_nll + clamp(phys_gate_per_block * n_active_blocks, 2.0, 12.0)` (default `0.35` nats per active block, scaling cleanly with line length and frame count `M`).
  Candidates outside the gate are dropped unconditionally.
- **Scaling & Boltzmann temperature:** *(Builder-check call)*
  - `eff_lm_w = lm_weight` for NLL (nats); `eff_lm_w = lm_weight * 0.015` for `exact` alpha SSE (matching v0.6 calibration).
  - Posterior temperature: `T = 1.0` for NLL; `T = 2 * 0.06² = 0.0072` for `exact` SSE.
- **Automatic 0-LM rule:** If `--charset` is hex/digits/token-like (`lm_weight` unset) or `--lm-weight 0`, skip LM rescoring completely (`NullRescorer`).
- **Default `LocalNGramRescorer` (zero download, offline):**
  - Chinese: `chars.json` unigrams + 49,000 real bigrams from `green.bin.gz`. *(Factual correction: `local-terms.txt` in `engines/wechat-mosaic` is an empty ASCII short-term template, not a Chinese word lexicon; it is only appended for ASCII terms if non-empty.)*
  - English: `unpixel/internal/lang/freq_en.txt` unigrams + common bigrams + word bonus.
  - Mixed transitions: neutral transition penalty calibrated so natural mixed phrases (e.g. `"明天3点"`, `"ok好的"`) are not crushed relative to pure single-script strings.
- **Pluggable `SentenceRescorer` protocol:**
  ```python
  class SentenceRescorer(Protocol):
      name: str
      def score_candidates(self, candidates: list[str], *, lang: str) -> list[float]: ...
  ```
- **Built-in `OpenAICompatibleRescorer` (stdlib `urllib.request`, zero new deps):**
  - Configured via CLI `--lm-url` / `--lm-model` or env `UNMOSAIC_LM_URL` / `UNMOSAIC_LM_MODEL` (optional `UNMOSAIC_LM_API_KEY`).
  - Default timeout `8.0s`; on connection error, timeout, or invalid response, gracefully falls back to `LocalNGramRescorer` and logs `rescorer_fallback=local_ngram (<reason>)` in `report.notes`.
- **Honest posterior masking:** Compute final `honest_text` from the posterior over the gated candidates (combining physical likelihood + `lm_weight * lm_score`), marking position `i` as `□` whenever its 95% credible set has `> 1` character or marginal probability `< 0.80`.

### Layer 5 — Consolidated Pipeline & Compatibility Facade (`unmosaic/pipeline.py`, `unmosaic/lattice.py`, `unmosaic/stochastic.py`)

- **`unmosaic/lattice.py`:** High-level Python orchestration over `native.py` and `raster.py`:
  - `build_mixed_charset(lang, custom_charset, extra_chars)` (unified CJK top-2000 + ASCII/digits/common punctuation, pure Latin `a-z0-9 `, or explicit `--charset`).
  - `calibrate_group(...)` (shared `(font, size, backend, no_hint, render_params, native_grid)` across all bubbles in a screenshot group).
  - `decode_line_lattice(...)` (runs `unmosaic_dp_variable_width` + `unmosaic_extract_lattice_kbest`, applies hard physical gate, invokes `Rescorer`, exact full-canvas `verify` rescore of top candidates, per-position `honest_text`).
- **`unmosaic/pipeline.py` (~550 lines):**
  - Fast upstream adapters stay intact: matched `wechat-mosaic` bubbles (`+ mosaic-lens` handoff), cropped `unpixel` clean `mean_srgb` / `blur`, `red` mode.
  - ONE unified blind/constrained solve path for `point_sample`, `stochastic_point`, `jittered_mean`, and `pixel_scatter` (including multi-line cross-wrap `--subseq` / `--not-substr` DFA joining over lattice pools).
  - In `lang="auto"` without `--charset`, compete **Mixed (CJK+ASCII+punct)** vs **Pure Latin** on the same likelihood model using MDL/BIC (deterministic lock strictly preferred over escalated probabilistic fit when `alpha_rmse <= 0.015`).
- **`unmosaic/stochastic.py` (slim compatibility facade):**
  - Re-exports `solve_proportional_line`, `solve_cjk_point_line`, `estimate_stochastic_spec`, and `_is_subseq` delegating to `lattice.py` / `grid.py`.
  - Retains explicit-coordinate monospace `solve_stochastic_line` (compact, ~250 lines) used by `tests/test_pipeline.py` and `tests/test_stochastic_and_blur.py`.

---

## 6. Module Map & Migration Plan

| Path | Action | Responsibility |
| :--- | :--- | :--- |
| `native/unmosaic_core/Cargo.toml` | **New** | Zero-dependency Rust `cdylib` manifest |
| `native/unmosaic_core/src/lib.rs` (+ internal submodules) | **New** | Parallel batch scorer, variable-width DFA DP, A\* K-best lattice extractor |
| `scripts/build_native.py` | **New** | Offline Cargo build + lock-safe atomic deploy to `bin/unmosaic_core.dll` |
| `unmosaic/grid.py` | **New** | Alternating/uniform `NativeGrid` inversion + cross-bubble grouping |
| `unmosaic/native.py` | **New** | `ctypes` loader for `bin/unmosaic_core.dll` + pure-NumPy parity fallback |
| `unmosaic/lattice.py` | **New** | Unified variable-width lattice calibration, decode, cross-line DFA join |
| `unmosaic/rescorer.py` | **New** | `SentenceRescorer` protocol, `NullRescorer`, `LocalNGramRescorer`, `OpenAICompatibleRescorer`, hard physical gate |
| `unmosaic/raster.py` | **Modify** | Add `RenderParams` (`embolden`, `gamma`, subpixel) + `render_sprite_bank` + `grad2` |
| `unmosaic/kernel.py` | **Modify** | Add `continuous_psf` likelihood helper alongside `exact`, `gmm_exact`, `box_hist` |
| `unmosaic/detect.py` | **Modify** | Return subpixel peak centroids / wire `NativeGrid` metadata cleanly |
| `unmosaic/lm.py` | **Modify** | Expose loaded `local-terms.txt` lexicon & mixed transition helpers for `rescorer.py` |
| `unmosaic/pipeline.py` | **Modify** | Slim to ~550L routing everything through unified `lattice.py` + `rescorer.py` |
| `unmosaic/stochastic.py` | **Modify** | Shrink from `3,367`L to slim facade + monospace `solve_stochastic_line` |
| `unmosaic/cli.py` | **Modify** | Add `--lm-url`, `--lm-model`, `--phys-gate`, `--no-native`; report native core in `check` |
| `engines/` & `fonts/` | **Untouched** | Upstream clones read-only; local fonts stay gitignored |

### 4 Incremental Milestones
1. **M1 — Rust Native Core + Parity Harness:** Create `native/unmosaic_core`, `scripts/build_native.py`, `unmosaic/native.py`, update `unmosaic check`, and pass `tests/test_native_parity.py` (Rust vs NumPy `<= 1e-4`).
2. **M2 — Native Grid + Continuous Render/PSF Layer:** Create `unmosaic/grid.py`, add `RenderParams` + `directwrite` sprite bank + `grad2` in `raster.py`, add `continuous_psf` in `kernel.py`, verify unit tests.
3. **M3 — Unified Variable-Width Lattice + Pluggable Rescorer:** Create `unmosaic/rescorer.py` and `unmosaic/lattice.py` (including hard physical gate, K-best A\* extraction, mixed CJK+ASCII+punct DP, and mock-HTTP test for `OpenAICompatibleRescorer`).
4. **M4 — Pipeline Consolidation, Facade Cutover & Live Benchmarks:** Slim `pipeline.py` and `stochastic.py`, wire CLI flags, verify all **53 existing + new v1.0 tests pass**, run live benchmarks on both uploaded screenshots (`media_1798559220323_04dffa12.png` and `media_1798638208517_59d3bd6f.png`), confirm speedup and parity targets, commit v1.0.

### Verification Criteria
- All **53** existing tests pass with zero regression under BOTH native Rust core and `UNMOSAIC_NO_NATIVE=1`.
- New tests pass: `test_native_parity.py`, `test_v1_grid_and_psf.py`, `test_v1_mixed_lattice_and_rescorer.py`.
- Live benchmarks (uploaded test fixtures outside git repo):
  - `C:/Users/Administrator/.gemini/antigravity/brain/f57a28f4-5d44-41e3-b792-839b9232d504/.user_uploaded/media_1798638208517_59d3bd6f.png` (blind, zero flags): `< 25s` (down from `156.5s`), both bubbles detected as `point_sample`, `NativeGrid` edge residual `<= 0.65 px`, cross-bubble parameters shared, `honest_text` reflects physical ties honestly (zero out-of-gate hallucinations).
  - `C:/Users/Administrator/.gemini/antigravity/brain/f57a28f4-5d44-41e3-b792-839b9232d504/.user_uploaded/media_1798559220323_04dffa12.png` (`--charset 0123456789abcdef --subseq 01f4 --not-substr 01f4`): `< 20s` (down from `79–108s`), `joined_constraint=ok`, per-position `honest_text` populated (not all `□`).
  - (Synthetic M4 verification inside pytest covers ground-truth exact recovery: alternating `8:9` / `16:18` `NativeGrid` `r=0` lock with `alpha_rmse < 0.005`, `M=1/M=3` micro-jitter accuracy gain, and mixed CJK+ASCII `"明天3点"` recovery.)

---

## 7. Decisions Left to the Builder

- Internal Rust module breakdown under `native/unmosaic_core/src/` (e.g., `lib.rs`, `score.rs`, `dp.rs`, `lattice.rs`).
- Exact C ABI struct field layouts, pointer alignment, and dynamic/caller-sized DAG buffer reallocation protocol between Python and Rust.
- Exact coordinate-descent step schedule and stopping tolerance for `RenderParams(embolden, gamma, subpixel_dx, subpixel_dy)`.
- Exact HTTP payload format inside `OpenAICompatibleRescorer` (prefer `/v1/completions` with `echo`/`logprobs` when available; fall back to structured `/v1/chat/completions` ranking).
- Exact `unmosaic_core.dll` staging/versioning filename logic in `scripts/build_native.py` to avoid Windows `WinError 5` on loaded DLLs.
