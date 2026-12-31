# unmosaic v1.0 Unified Rust-Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Consolidate `unmosaic` into one unified 5-layer de-redaction operator backed by a zero-dependency Rust `cdylib` (`bin/unmosaic_core.dll`) with exact pure-NumPy parity fallback, serving both real WeChat/chat screenshots (mixed natural language) and high-entropy perturbed strings (0-LM + DFA constraints).

**Architecture:** Python stays the orchestrator for CLI, image I/O, FreeType/DirectWrite rendering, and upstream adapters (`engines/`), while all numerical hot paths (batch calibration scoring, unified variable-width CJK+ASCII+DFA DP, CJK slot batching) live in zero-dep Rust using `std::thread::scope` (up to 12 threads) via `ctypes`. Natural language uses local offline unigram/49k-bigram rescoring by default plus a pluggable `SentenceRescorer` HTTP interface gated by a hard physical residual threshold.

**Tech Stack:** Python 3.10 (`.venv`: `numpy`, `PIL`, `freetype`, `fontTools`, stdlib `urllib`/`ctypes`), Rust `1.100.1` (`x86_64-pc-windows-msvc`, `cdylib`, zero external crates).

**Spec:** `docs/superpowers/specs/2026-12-31-v1-unified-rust-core-design.md`

## Global Constraints

- Zero external crates in `native/unmosaic_core/Cargo.toml` (stdlib only, 100% offline build via `rustc 1.100.1` MSVC `cdylib`).
- Zero new required pip packages beyond `numpy`, `PIL`, `freetype`, `fontTools`.
- `engines/` stays untouched (read-only); `fonts/` stays gitignored; `native/unmosaic_core/target/` and `bin/unmosaic_core.dll*` stay gitignored.
- Rust vs pure-NumPy numerical parity `<= 1e-4` abs error across `EXACT (0)`, `CONTINUOUS_PSF (1)`, `GMM_EXACT (2)`, DFA DP, and CJK slot batching.
- All **53** existing tests pass under both native Rust core and `UNMOSAIC_NO_NATIVE=1`.
- Preserve CLI subcommands (`solve`, `verify`, `detect`, `bench`, `check`), `UnmosaicReport` JSON schema, legacy `engine` strings (`unmosaic.proportional_point`, `unmosaic.proportional_stochastic`, `unmosaic.proportional_perturbed`, `unmosaic.cjk_point`, `unmosaic.cjk_perturbed`), and `solve_proportional_line` `calibration` dict keys.
- Hard physical residual gate mandatory before LM rescoring (`alpha_rmse <= best + max(0.02, 0.08 * best)` for SSE; `nll <= best + clamp(0.35 * n_active, 2.0, 12.0)` for PSF/GMM); `lm_weight = 0.0` automatically on hex/digit/random `--charset`.
- Every Rust `extern "C"` entrypoint wraps execution in `std::panic::catch_unwind` and validates buffer lengths.

## Review Focus

1. Empty or single-column (`n_cols <= 1`) / all-zero alpha grids must return cleanly (no out-of-bounds panic or division by zero in Rust or NumPy).
2. Missing, mismatched-ABI, or `UNMOSAIC_NO_NATIVE=1` DLL must transparently fall back to pure NumPy and report status in `unmosaic check`.
3. In-DP `char_unigram` prior must NEVER contaminate returned `raw_phys_cost` used by the hard physical gate and `honest_text`.
4. Impossible DFA constraints (`subseq` longer than grid width, `not_substr` forbidding all glyphs, conflicting `prefix`/`suffix`) must return 0 candidates cleanly with no crash.
5. Unreachable, slow (`> timeout`), or malformed HTTP responses from `OpenAICompatibleRescorer` must fall back gracefully to `LocalNGramRescorer` and record `rescorer_fallback=` in `report.notes`.

---

### Task 1 (M1): Zero-Dependency Rust Native Core & Build Script

**Files:**
- Create: `native/unmosaic_core/Cargo.toml`
- Create: `native/unmosaic_core/src/lib.rs`
- Create: `scripts/build_native.py`
- Modify: `.gitignore`

**Interfaces:**
- Produces C ABI v1 in `bin/unmosaic_core.dll`:
  - `unmosaic_core_version() -> u32`
  - `unmosaic_dp_batch_score(...) -> i32`
  - `unmosaic_dp_variable_width(...) -> i32`
  - `unmosaic_cjk_slot_batch(...) -> i32`

- [ ] **Step 1:** Create `native/unmosaic_core/Cargo.toml` (`cdylib`, edition 2021, zero deps, `panic = "unwind"`).
- [ ] **Step 2:** Implement `native/unmosaic_core/src/lib.rs` with `MODEL_EXACT=0`, `MODEL_CONTINUOUS_PSF=1`, `MODEL_GMM_EXACT=2`, `std::thread::scope` (up to 12 threads), parent-pointer DAG arena, optional `col_cand_ids`, DFA (`subseq`, KMP `not_substr`, `prefix`, `suffix`, `accept_any_subseq`), and separate `phys_cost` / `tot_cost`.
- [ ] **Step 3:** Create `scripts/build_native.py` (offline `cargo build --release` + Windows lock-safe copy to `bin/unmosaic_core.dll`) and ignore `native/unmosaic_core/target/` and `bin/unmosaic_core.dll*` in `.gitignore`.
- [ ] **Step 4:** Build `bin/unmosaic_core.dll` and confirm exit 0.

### Task 2 (M1): `unmosaic/native.py`, `unmosaic check` Wiring & Parity Suite

**Files:**
- Create: `unmosaic/native.py`
- Modify: `unmosaic/cli.py` (`_cmd_check`)
- Test: `tests/test_native_parity.py`

**Interfaces:**
- Consumes: `bin/unmosaic_core.dll` (Task 1)
- Produces: `has_native_core() -> bool`, `native_core_version() -> int | None`, `dp_batch_score(...) -> np.ndarray`, `dp_variable_width(...) -> list[tuple[float, float, list[int], int]]`, `cjk_slot_batch(...) -> tuple[np.ndarray, np.ndarray | None, float]`

- [ ] **Step 1:** Implement `unmosaic/native.py` with lazy `ctypes.CDLL` load, ABI check, `UNMOSAIC_NO_NATIVE=1` / `force_python=True`, and exact pure-NumPy fallback.
- [ ] **Step 2:** Wire `native:unmosaic_core` into `unmosaic/cli.py::_cmd_check()`.
- [ ] **Step 3:** Write `tests/test_native_parity.py` covering loader/fallback, `dp_batch_score` parity, `dp_variable_width` DFA + unigram separation + `col_cand_ids` parity, `cjk_slot_batch` parity, empty/impossible-DFA edge cases, and `>= 5×` speedup check.
- [ ] **Step 4:** Run `pytest tests/test_native_parity.py -v` and `unmosaic check`.
- [ ] **Step 5:** Commit M1.

### Task 3 (M2): Alternating Native Grid Inversion (`unmosaic/grid.py`)

**Files:**
- Create: `unmosaic/grid.py`
- Modify: `unmosaic/detect.py`
- Test: `tests/test_v1_grid_and_psf.py`

**Interfaces:**
- Produces: `NativeGrid` dataclass, `fit_native_grid(rgb, box, spec) -> list[NativeGrid]`, `group_bubbles_for_calibration(prepared) -> list[list[int]]`

- [ ] **Step 1:** Write tests for uniform rescaled (`16/18`), alternating (`8:9` / `16:18` at `11.25 / 12.66`), and cross-bubble grouping tolerances (`max_rgb_diff <= 24`, `|Δblock_x| <= 0.6`).
- [ ] **Step 2:** Implement `unmosaic/grid.py` returning pre-resize integer `xs_nat, ys_nat` with `max_resid <= 0.65 px`.
- [ ] **Step 3:** Run `pytest tests/test_v1_grid_and_psf.py -v` and commit M2a.

### Task 4 (M2): Unified Rasterizer (`RenderParams`, `directwrite`, `grad2`) & `continuous_psf`

**Files:**
- Modify: `unmosaic/raster.py`
- Modify: `unmosaic/kernel.py`
- Test: `tests/test_v1_grid_and_psf.py`

**Interfaces:**
- Produces: `RenderParams(embolden, gamma, subpixel_dx, subpixel_dy)`, `render_sprite_bank(..., params, compute_grad2=False)`, `score_continuous_psf_nll(...)`

- [ ] **Step 1:** Add `RenderParams` (`FT_Outline_Embolden`, `alpha**gamma`, 26.6 fixed-point subpixel shift), strict `directwrite` family mapping (only installed Windows CJK `10 <= size <= 42`, no silent YaHei fallback), and per-sprite central-difference `grad2`.
- [ ] **Step 2:** Add `continuous_psf` likelihood helper in `unmosaic/kernel.py` (`σ_obs = max(0.035, (noise_std + 0.6*dither_bound)/255)`, `σ_pos = max(0.35, 0.5*jitter_radius)`).
- [ ] **Step 3:** Verify unit tests (`exact` vs `continuous_psf` on micro-jitter without `ln(9)` flatness tax) and commit M2b.

### Task 5 (M3): Hard-Gated Pluggable Rescorer (`unmosaic/rescorer.py`)

**Files:**
- Create: `unmosaic/rescorer.py`
- Modify: `unmosaic/lm.py`
- Test: `tests/test_v1_mixed_lattice_and_rescorer.py`

**Interfaces:**
- Produces: `SentenceRescorer` protocol, `NullRescorer`, `LocalNGramRescorer`, `OpenAICompatibleRescorer`, `rescore_with_physical_gate(...)`

- [ ] **Step 1:** Implement `NullRescorer`, `LocalNGramRescorer` (`chars.json` + 49k `green.bin.gz` bigrams + `freq_en.txt` words + optional ASCII `local-terms.txt`), and stdlib-HTTP `OpenAICompatibleRescorer` with graceful fallback and `rescorer_fallback=` note.
- [ ] **Step 2:** Enforce hard physical gate before LM scoring and compute per-position `honest_text` using `T=1.0` (NLL) / `T=0.0072` (SSE).
- [ ] **Step 3:** Test hard gate rejection, 0-LM auto mode, and unreachable/malformed mock HTTP fallback.

### Task 6 (M3): Unified Variable-Width Mixed Lattice (`unmosaic/lattice.py`)

**Files:**
- Create: `unmosaic/lattice.py`
- Test: `tests/test_v1_mixed_lattice_and_rescorer.py`

**Interfaces:**
- Consumes: `grid.py`, `raster.py`, `native.py`, `rescorer.py`
- Produces: `build_mixed_charset(...)`, `calibrate_group(...)`, `decode_line_lattice(...)`, `rerank_and_join_lines(...)`

- [ ] **Step 1:** Implement per-column top-M shortlist builder, unified variable-width CJK+ASCII+punct decoding through `native.dp_variable_width`, escalation ladder (`exact -> RenderParams -> continuous_psf -> gmm_exact`), legacy engine label mapping, and cross-line DFA joining.
- [ ] **Step 2:** Test mixed `"明天3点"` recovery, constrained hex with `01f4` DFA, and `UNMOSAIC_NO_NATIVE=1` parity.
- [ ] **Step 3:** Commit M3.

### Task 7 (M4): Pipeline & Facade Consolidation + CLI Flags

**Files:**
- Modify: `unmosaic/pipeline.py`
- Modify: `unmosaic/stochastic.py`
- Modify: `unmosaic/cli.py`

- [ ] **Step 1:** Slim `pipeline.py` to ~550L routing blind/constrained workloads through `lattice.py` + `rescorer.py` while keeping upstream adapters (`wechat-mosaic`, cropped `unpixel`, `mosaic-lens`).
- [ ] **Step 2:** Reduce `stochastic.py` to a slim compatibility facade delegating `solve_proportional_line` / `solve_cjk_point_line` to `lattice.py` while keeping monospace `solve_stochastic_line` intact.
- [ ] **Step 3:** Add CLI flags `--lm-url`, `--lm-model`, `--phys-gate`, `--no-native` in `cli.py`.

### Task 8 (M4): Full Regression, Live Benchmarks & Release Commit

- [ ] **Step 1:** Run all **53** existing tests + all new v1.0 tests under BOTH native Rust core and `UNMOSAIC_NO_NATIVE=1`.
- [ ] **Step 2:** Benchmark both uploaded screenshots:
  - `media_1798638208517_59d3bd6f.png` (blind, zero flags): target `< 25s` (down from `156.5s`).
  - `media_1798559220323_04dffa12.png` (`--charset 0123456789abcdef --subseq 01f4 --not-substr 01f4`): target `< 20s` (down from `79–108s`), `joined_constraint=ok`.
- [ ] **Step 3:** Commit v1.0 release and verify clean `git status --short`.
