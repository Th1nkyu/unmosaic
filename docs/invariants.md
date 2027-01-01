# Implicit Invariants (`I1`–`I12`)

This document records every implicit invariant across the `unmosaic` Rust/Python stack, its formal statement, verification status, proof sketch or counterexample & fix, and property test coverage in [`tests/test_invariants_and_properties.py`](../tests/test_invariants_and_properties.py).

| ID | Invariant | Status | Implementation | Test |
|---|---|---|---|---|
| `I1` | Admissible `open_col_lb` with negative left bearings & overlapping `box_mean` sprites | Counterexample found & fixed | [`lib.rs`](../native/unmosaic_core/src/lib.rs) (`k0_init`, `new_ko`, pure `over^2` LB) | `test_i1_open_col_lb_admissible_with_negative_bearings` |
| `I2` | Non-negative shifted branch-and-bound cost for `MODEL_CONTINUOUS_PSF` (`2π·var < 1`) | Counterexample found & fixed | [`lib.rs`](../native/unmosaic_core/src/lib.rs) (`cell_cost`, `cell_shift_total`) | `test_i2_continuous_psf_shifted_nonneg_cost_exact_vs_oracle` |
| `I3` | Virtual zero left/top border col/row when ink touches `x=0`/`y=0` | Guarded & proved | [`grid.py`](../unmosaic/grid.py) (`extract_active_alpha_grids`) | `test_i3_virtual_zero_border_when_ink_touches_origin` |
| `I4` | Trie weight-pushing monotonicity, telescoping exactness, leading-space delta = 0, 1-char spam guard | Proved & fixed | [`lm.py`](../unmosaic/lm.py), [`lib.rs`](../native/unmosaic_core/src/lib.rs) | `test_i4_trie_weight_pushing_monotonic_leading_space_and_spam_guard` |
| `I5` | `_filter_brs(..., diluted=True)` thin-glyph soundness + fallback `or cand_brs` | Counterexample found & fixed | [`lattice.py`](../unmosaic/lattice.py) (`_filter_brs`) | `test_i5_filter_brs_thin_glyph_soundness_and_fallback` |
| `I6` | Closed-form neutral-ink RGB slope recovery `f = (bg_lo - r·bg_hi) / (1 - r)` + gray safety | Proved & guarded | [`grid.py`](../unmosaic/grid.py) (`estimate_neutral_ink_rgb`) | `test_i6_closed_form_neutral_ink_rgb_slope_recovery` |
| `I7` | Uniform integer stride, continuous phase for fractional point grids, and Rust/NumPy box mean and gradient parity | Counterexample found & fixed | [`grid.py`](../unmosaic/grid.py), [`lib.rs`](../native/unmosaic_core/src/lib.rs) | `test_i7_uniform_grid_floor_vs_round_and_rust_prep_sprites_parity`, [sampling regressions](../tests/test_mean_fit.py) |
| `I8` | Raw physical cost purity (uncontaminated by `lm_weight` / `char_unigram`) | Proved | [`lib.rs`](../native/unmosaic_core/src/lib.rs), [`lattice.py`](../unmosaic/lattice.py) | `test_i8_raw_physical_cost_purity_under_lm_weight` |
| `I9` | DFA hard constraints (`prefix`, `suffix`, `subseq`, `not_substr`) + `col_cand_ids` start-column mask soundness | Counterexample found & fixed | [`lib.rs`](../native/unmosaic_core/src/lib.rs) (`fill_point_cost_mat`) | `test_i9_dfa_constraints_and_start_col_mask_vs_oracle` |
| `I10` | Honest mask calibration (zero-info → `'□'`, `phys_gate` blocks out-of-gate high-LM candidates) | Guarded & tested | [`rescorer.py`](../unmosaic/rescorer.py), [`lattice.py`](../unmosaic/lattice.py) | `test_i10_honest_mask_zero_info_calibration_and_physical_gate` |
| `I11` | `MODEL_GMM_EXACT` trailing-column parity + dense `10..20px` small-font & `br_lo` coverage | Proved & fixed | [`lib.rs`](../native/unmosaic_core/src/lib.rs), [`lattice.py`](../unmosaic/lattice.py) | `test_i11_gmm_trailing_parity_and_small_font_br_lo` |
| `I12` | FreeType 1-bit MONO bitmap safety, Trie trailing blanks `1..6`, and `solve_wechat_green_inproc` `b >= 12` guard | Counterexample found & fixed | [`raster.py`](../unmosaic/raster.py), [`lm.py`](../unmosaic/lm.py) | `test_i12_mono_bitmap_trailing_blanks_and_green_min_block` |

## English calibration checks

English and automatic decoding can use a 5,000-word Trie when the language weight is positive. The Trie and local sentence scorer share a vocabulary filter, frequency ranks and word penalties. Each normalizes over its own vocabulary.

- **I2** — The negative log-likelihood (NLL) of a continuous PSF fit can fall below zero. The calibration bound adds slack based on the difference between the current NLL and the noise floor. Multiplying a negative NLL by a factor greater than one would prune some better fits. See `test_en_psf_mean_compares_negative_costs_across_fonts`.
- **I4** — Only unigram costs enter the Trie. The sentence scorer applies bigram bonuses after decoding, preserving nonnegative edge costs during search. See `test_en_word_order_breaks_close_mosaic_ties`.
- **I10** — Point-sample calibration reranks up to eight configurations, with up to two sizes per font and grid. The word pass filters paths against the character fit before comparing priors. A zero physical gate precludes any increase in residual. See `test_en_trie_reranks_point_sample_sizes_and_obeys_physical_gate`.

### Small perturbations in box means

The word decoder refits lines with at least eight active blocks and initial alpha RMSE between 0.0015 and 0.035. It estimates one contrast multiplier in [0.80, 1.12] and a translation within 0.95 pixels of each candidate origin on each axis. The fit uses the same transform for all glyphs and frames. It works on copies of the sprite bank so other calls retain their original rendering.

The robust screening loss caps the contribution of at most one isolated observation. Acceptance requires a reduction of more than 15% in the full sum of squared errors, including the suspected outlier. The solver rechecks candidates using the requested likelihood model. For exact fits, the estimated noise affects posterior probabilities and masking while leaving candidate order and the physical gate unchanged. Regression coverage is in [test_mean_fit.py](../tests/test_mean_fit.py).

### Grid phase and cross-font search

For an integer pitch, the difference at index `i` votes for a boundary at `i + 1` modulo the pitch. At least two separate boundaries must support an inferred offset. Only zero offsets are eligible. A convincing uniform grid skips the more expensive alternating-grid search. Tests cover cropped grids, a single strong border and a fractional pitch in [test_bilingual.py](../tests/test_bilingual.py).

For CJK box means the Rust batch computes the pixelwise maximum of the glyph bank once. Each origin samples this same envelope at its own baseline. A partial lower bound sums the uncovered background cost, fixed length penalty and each processed slot's minimum unary cost. Those columns are disjoint. Omitted pair costs are nonnegative under squared error. Pruning with this bound is restricted to batched exact scoring with an explicit finite cutoff. Partial selection breaks equal scores by the original character index.

English and CJK lines share [MeanSearch](../unmosaic/mean_fit.py). Its duplicate key includes the font, size, hinting, grid identity, origin and glyph sequence. Each proposal has to pass the original all-frame SSE gate before its robust loss and language penalty can participate in the cross-font comparison. The stopping tolerance uses the faint observations at the grid boundary and is capped at 0.85 gray levels. CJK uses this refinement for exact means with at least eight active blocks and initial alpha RMSE between 0.0015 and 0.06. The final CJK slot audit covers the full requested alphabet.

### Local refinement and sparse point sampling

English rechecks both horizontal neighbors of a promising word path using the fitted gain and translation. If the winner changes above the noise floor it receives one final check. Repeated screenings at different phases may reuse the same local seed window. Prefix and suffix constraints still apply to each proposed spelling.

When a CJK advance changes by delta, the mean displacement of the glyph origins is delta times (count − 1) / 2. The second search includes this translated window and the original one. The solver retains up to four font and size configurations and two additional origins on the same observation grid. Two close font candidates can each repeat the fit on the original glyph bank. A stalled fit may try one half-pixel translation on each axis. Acceptance uses the full observation error throughout.

For sparse lines, one more coarse hypothesis can compete if it uses fewer characters and is within two character penalties of the best. During refinement, each character beyond the initial winning length consumes one character penalty from the acceptance budget. The reported physical error still measures only the residual. If the initial fit remains poor, the two leading configurations may try a lower contrast and four diagonal offsets.

For FreeType box means with both pitches at most 12 pixels, the raw prefix cache stores unsigned bytes on a shared canvas. Each request restores its own origin, crop and scale before averaging. Evaluating just the sampled rows uses the same interpolation order and boundary conditions as a full sprite transform.

For exact Chinese point samples with at most 3.5 grid steps per advance, the solver can test nearby integer tracking adjustments of up to three pixels. It keeps a new geometry only when its squared error drops by more than 25%. The grouped Rust search retains origins equal to the running best so input order resolves ties across threads. The final matrix evaluates every character. Multiple characters can yield identical samples even at zero residual. See [calibration regressions](../tests/test_calibration_refinement.py).

### Continuous blur, batched scoring and credible sets

The expected ink kernel for a uniform displacement with radius r is a normalized square of width 2r+1. Each axis adds variance r(r+1)/3. Each sliding mean adds the same variance again. The decoder uses the convolved one-dimensional weights, including any additional smoothing applied to jittered observations. The explicit forward model replicates image edges for the sliding mean. Glyph banks use zero ink outside their canvas. Their linear superposition is most accurate away from clipped borders. The fixed-advance decoder verifies complete candidates against the original frames and reports their mean squared residual on that scale.

A spectral zero identifies a possible box width. When the variance disagrees with two passes, the detector checks the log-power shape against the squared frequency response of the box. A pronounced side lobe alone cannot establish the number of passes. With no convincing match the reported Gaussian width is an approximation. For glass verification, the per-pixel likelihood is averaged over all uniformly displaced source coordinates with clamped edges. A noise floor of one intensity unit allows for 8-bit rounding.

The final text determines the neighboring glyphs in every CJK slot audit. Reuse the projected sprites after contrast fitting and sequence reranking. For jointly aligned glass frames, use the number of original frames in the sentence evidence and reduce the slot noise by the square root of the number averaged. This assumes independent offsets. Duplicate copies of one frame add no information.

Rust mode 0 accumulates glyphs in float32, clips combined ink once, and sums the squared residuals of every frame in float64. Mode 1 accumulates nine shifted predictions in float64. A weighted fit updates a single gain and displacement for the whole sentence. The rank criterion compares eigenvalues of the normal matrix at 1e-10, corresponding to a singular value threshold of 1e-5. The optional ABI v1 extensions keep the NumPy reference available for older DLLs. Shared-column scores can be reused exactly for any histories ending in the same glyph.

The sparse Chinese point decoder uses forward and backward minimum costs for shortlisting. Each transition bonus enters the final Viterbi objective once. The frequency prior still seeds geometry fitting. Candidate comparisons retain the original physical residual. Returned default credible sets include ties at the probability boundary, regardless of the shorter display preview. The confidence mask is a model diagnostic. A large set can have high coverage while conveying little information.

See [operator regressions](../tests/test_blur_and_line_batch.py) for numerical parity, independent sliding windows, two-pass detection, both scripts and explicit blur parameters.

## Details (Proof Sketches & Counterexamples)

- **`I1` (Admissible `open_col_lb`):** *Counterexample:* earlier `k0_init` / `new_ko` added `+ half_r + 1` on already box-meaned sprites, double-counting the kernel radius (`seq=[0]: 2.3198 vs 1.3734`), and the `under` term in `open_col_lb` could exceed true remaining residual with overlapping dense non-negative sprites. *Fix:* `k0_init = searchsorted(xs_int, g_min_l)`, `new_ko = searchsorted(xs_int, np_int + g_min_l)`, and pure `over^2` lower bound (since adding future non-negative ink can only increase `vc`, never reduce `max(0, vc - obs)^2`).
- **`I2` (Shifted non-negative PSF cost):** *Counterexample:* when `2π·var < 1`, `0.5·ln(2π·var) < 0`, violating Dijkstra/branch-and-bound monotonicity. *Fix:* subtract the per-cell constant `0.5·ln(2π·var0)` (guaranteeing `Δ ≥ 0` since `var ≥ var0` for `grad2 ≥ 0`) and restore `cell_shift_total` exactly at termination.
- **`I3` (Virtual border):** *Proof:* prepending a zero column/row whenever active alpha touches index `0` guarantees `xs_rel[0] < 0` and `ys_rel[0] < 0`, preventing clipping of leading/ascender ink without changing observed pixel coordinates.
- **`I4` (Trie weight pushing):** *Proof:* bottom-up `min_cost[u] = min(word_cost[u], min_v min_cost[v])` implies `min_cost[u] ≤ min_cost[v]` along every edge, so edge deltas are non-negative and telescope to exact `word_cost[u]` at every word boundary. Leading-space transitions carry delta `0.0`, and single-letter words receive `+1.8` penalty (plus `+3.0` repeat penalty in `en_word_nll`).
- **`I5` (Diluted `_filter_brs`):** *Counterexample:* using `row_max` rejected valid baselines of thin glyphs under `box_mean` dilution. *Fix:* reject only when `obs_r < 0.03` and the 10th-percentile non-empty glyph row `q10_row[yr] > obs_r + 0.08`, always falling back to `cand_brs` if all candidates are pruned.
- **`I6` (Closed-form neutral-ink slope):** *Proof:* for `(R, G, B) = (1 - α)·bg + α·(f, f, f)` with `r = ΔR / ΔG`, solving `f = (bg_R - r·bg_G) / (1 - r)` eliminates `α` identically without peak-alpha saturation bias.
- **`I7` (Grid rounding and `prep_sprites` parity)** — For an integer point-sampling pitch `b`, use the block origin plus `floor(b × fraction)`. Rounding successive half-integer centers independently alternates the stride between `b−1` and `b+1` for odd block widths. A floating pitch on a resized screenshot retains its phase until nearest-pixel lookup. Mean grids use the floored center. Rust box means and central-difference `grad2` match the NumPy reference within `1e-5`.
- **`I8` (Physical cost purity):** *Proof:* `tot` and `phys` are tracked in separate fields inside every DP state; `lm_scale` / `lm_weight` only adds to `tot`, never `phys`.
- **`I9` (DFA & `col_cand_ids` start-column mask):** *Counterexample:* `fill_point_cost_mat` originally checked `masks[ka][ci]` across every spanned column `ka ∈ [k0, k1)` (forbidding multi-column CJK glyphs like `'明'`), and skipping without writing `INF_COST` left disallowed entries at `0.0` (free!). *Fix:* check `masks[k0][ci]` once before `k1 <= k0` and write `INF_COST` explicitly when disallowed.
- **`I10` (Honest mask & physical gate):** *Proof:* `rescore_with_physical_gate` enforces `alpha_rmse ≤ min_rmse + phys_gate` before LM ranking, preventing arbitrarily large `lm_weight` from overriding physical evidence.
- **`I11` (`MODEL_GMM_EXACT` parity & small-font coverage):** *Proof:* `dp_batch_score` and `dp_variable_width[0]` share the same `build_grid_context` and trailing-column accounting; `br_lo = max(2, round(size * 0.25))` includes `br=4..5` at `15px`.
- **`I12` (MONO bitmap, Trie blanks, `green_inproc` guard):** *Counterexample:* `msgothic.ttc@18px` returns 1-bit `FT_PIXEL_MODE_MONO` bitmaps (fixed via `FT_LOAD_NO_BITMAP` + `np.unpackbits`); `solve_wechat_green_inproc` hijacked a `9×9 mean_srgb` bubble (`block=9, err=3.213`) (fixed with `b < 12` guard).
