//! Marginal negative log-likelihood for single-frame random point and
//! block mean mosaics. Each block mixes the average per-pixel Gaussian
//! response with the Gaussian response of the block mean, then adds a uniform
//! outlier floor. Blocks are independent, so a candidate score is the sum of
//! the per-block -log(likelihood).
//!
//! The per-pixel Gaussian runs off a lazily built table over |d|/sigma with
//! linear interpolation.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::OnceLock;

const LUT_STEPS: usize = 2048;
/// Truncate both Gaussian terms at six sigma, as in the NumPy reference.
const LUT_MAX_U: f64 = 6.0;
const TINY: f64 = 1e-300;
/// Below this many pixel lookups a single thread beats spawning workers.
const PAR_MIN_WORK: usize = 400_000;

struct Block {
    row0: usize,
    row1: usize,
    col0: usize,
    col1: usize,
    obs: f64,
    /// Number of pixels outside the glyph plane (zero ink).
    pad_pixels: f64,
    pad_term: f64,
}

fn gauss_lut() -> &'static [f32; LUT_STEPS + 1] {
    static LUT: OnceLock<[f32; LUT_STEPS + 1]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0_f32; LUT_STEPS + 1];
        for (i, slot) in table.iter_mut().enumerate() {
            let u = LUT_MAX_U * i as f64 / LUT_STEPS as f64;
            *slot = (-0.5 * u * u).exp() as f32;
        }
        table
    })
}

/// exp(-0.5 * u^2) for u = |d| / sigma.
#[inline(always)]
fn gauss_u(u: f64, lut: &[f32], inv_step: f64) -> f64 {
    if u >= LUT_MAX_U {
        return 0.0;
    }
    let x = u * inv_step;
    let i = x as usize;
    let lo = lut[i] as f64;
    lo + (lut[i + 1] as f64 - lo) * (x - i as f64)
}

#[no_mangle]
pub unsafe extern "C" fn unmosaic_block_nll(
    sprites_in: *const f32,
    n_c: i32,
    h_g: i32,
    w_g: i32,
    ids_in: *const i32,
    n_k: i32,
    obs_in: *const f32,
    left_in: *const i32,
    top_in: *const i32,
    n_b: i32,
    block_w: i32,
    block_h: i32,
    sigma: f32,
    mean_weight: f32,
    outlier: f32,
    max_threads: i32,
    out_nll: *mut f32,
) -> i32 {
    if n_k < 0 || n_b < 0 {
        return -1;
    }
    if n_k == 0 || n_b == 0 {
        if n_k > 0 && !out_nll.is_null() {
            unsafe { slice::from_raw_parts_mut(out_nll, n_k as usize) }.fill(0.0);
        }
        return 0;
    }
    if sprites_in.is_null()
        || ids_in.is_null()
        || obs_in.is_null()
        || left_in.is_null()
        || top_in.is_null()
        || out_nll.is_null()
    {
        return -1;
    }
    if n_c <= 0 || h_g <= 0 || w_g <= 0 || block_w <= 0 || block_h <= 0 {
        return -1;
    }
    if !sigma.is_finite()
        || sigma <= 0.0
        || !(0.0..=1.0).contains(&mean_weight)
        || !(0.0..=1.0).contains(&outlier)
    {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let (n_k, n_b) = (n_k as usize, n_b as usize);
        let (n_c, h, w) = (n_c as usize, h_g as usize, w_g as usize);
        let plane = h * w;
        // No pass over sprite values here: the caller owns a validated bank and
        // a per-call scan of 20-50 MB would dwarf the scoring work itself.
        let sprites = slice::from_raw_parts(sprites_in, n_c * plane);
        let ids = slice::from_raw_parts(ids_in, n_k);
        let obs = slice::from_raw_parts(obs_in, n_b);
        let left = slice::from_raw_parts(left_in, n_b);
        let top = slice::from_raw_parts(top_in, n_b);
        let out = slice::from_raw_parts_mut(out_nll, n_k);
        if ids.iter().any(|&id| id < 0 || id as usize >= n_c) {
            return -2;
        }

        let count = block_w as f64 * block_h as f64;
        let inv_sigma = 1.0 / sigma as f64;
        let inv_step = LUT_STEPS as f64 / LUT_MAX_U;
        let lut = gauss_lut();
        let tail_w = mean_weight as f64;
        let pixel_w = 1.0 - tail_w;
        let outlier = outlier as f64;
        let inlier_w = 1.0 - outlier;
        let (bw, bh) = (block_w as i64, block_h as i64);

        let mut blocks = Vec::with_capacity(n_b);
        let mut inside_pixels = 0_usize;
        for bi in 0..n_b {
            let l = left[bi] as i64;
            let t = top[bi] as i64;
            let c0 = l.max(0).min(w as i64) as usize;
            let c1 = (l + bw).max(0).min(w as i64) as usize;
            let r0 = t.max(0).min(h as i64) as usize;
            let r1 = (t + bh).max(0).min(h as i64) as usize;
            let (c0, c1) = if c1 > c0 { (c0, c1) } else { (0, 0) };
            let (r0, r1) = if r1 > r0 { (r0, r1) } else { (0, 0) };
            let inside = (c1 - c0) * (r1 - r0);
            inside_pixels += inside;
            let o = obs[bi] as f64;
            blocks.push(Block {
                row0: r0,
                row1: r1,
                col0: c0,
                col1: c1,
                obs: o,
                pad_pixels: count - inside as f64,
                pad_term: gauss_u((o * inv_sigma).abs(), lut, inv_step),
            });
        }

        let threads = if n_k * inside_pixels < PAR_MIN_WORK {
            1
        } else {
            max_threads
        };
        super::par_for_chunks(out, threads, |start, chunk| {
            for (ci, slot) in chunk.iter_mut().enumerate() {
                let base = ids[start + ci] as usize * plane;
                let glyph = &sprites[base..base + plane];
                let mut total = 0.0_f64;
                for blk in blocks.iter() {
                    let o = blk.obs;
                    let mut pixel_sum = 0.0_f64;
                    let mut pixel_gauss = 0.0_f64;
                    for row_idx in blk.row0..blk.row1 {
                        let row_start = row_idx * w;
                        for &px in &glyph[row_start + blk.col0..row_start + blk.col1] {
                            let p = px as f64;
                            pixel_sum += p;
                            pixel_gauss += gauss_u(((o - p) * inv_sigma).abs(), lut, inv_step);
                        }
                    }
                    if blk.pad_pixels > 0.0 {
                        pixel_gauss += blk.pad_pixels * blk.pad_term;
                    }
                    let avg_pixel = pixel_gauss / count;
                    let avg_block = gauss_u((((o - pixel_sum / count) * inv_sigma)).abs(), lut, inv_step);
                    let like = inlier_w * (pixel_w * avg_pixel + tail_w * avg_block) + outlier;
                    total -= if like > TINY { like } else { TINY }.ln();
                }
                *slot = total as f32;
            }
        });
        0
    }))
    .unwrap_or(-99)
}
