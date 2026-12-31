//! Zero-dependency Rust native acceleration core for unmosaic v1.0.
//!
//! Exports ABI v1 (`unmosaic_core_version() == 1`) with panic-safe `extern "C"` entrypoints:
//! - `unmosaic_dp_batch_score`
//! - `unmosaic_dp_variable_width`
//! - `unmosaic_cjk_slot_batch`

use std::collections::HashMap;
use std::f32::consts::PI;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::thread;

const ABI_VERSION: u32 = 1;
const MODEL_EXACT: i32 = 0;
const MODEL_CONTINUOUS_PSF: i32 = 1;
const MODEL_GMM_EXACT: i32 = 2;
const INF_COST: f32 = 1.0e30;

#[inline]
fn round_even_i32(x: f64) -> i32 {
    x.round_ties_even() as i32
}

#[inline]
fn searchsorted_i32(arr: &[i32], target: i32) -> usize {
    let mut lo = 0usize;
    let mut hi = arr.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if arr[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

struct ObsView<'a> {
    data: &'a [f32],
    m_frames: usize,
    n_rows: usize,
    n_cols: usize,
}

impl<'a> ObsView<'a> {
    #[inline]
    fn get(&self, m: usize, r: usize, c: usize) -> f32 {
        self.data[(m * self.n_rows + r) * self.n_cols + c]
    }
}

struct SpriteView<'a> {
    sprites: &'a [f32],
    grad2: Option<&'a [f32]>,
    n_c: usize,
    h_g: usize,
    w_g: usize,
    base_y: i32,
    x_pad: i32,
}

impl<'a> SpriteView<'a> {
    #[inline]
    fn alpha(&self, ci: usize, y: i32, x: i32) -> f32 {
        if y < 0 || x < 0 {
            return 0.0;
        }
        let yu = y as usize;
        let xu = x as usize;
        if yu >= self.h_g || xu >= self.w_g {
            return 0.0;
        }
        self.sprites[(ci * self.h_g + yu) * self.w_g + xu]
    }

    #[inline]
    fn g2(&self, ci: usize, y: i32, x: i32) -> f32 {
        let Some(g) = self.grad2 else {
            return 0.0;
        };
        if y < 0 || x < 0 {
            return 0.0;
        }
        let yu = y as usize;
        let xu = x as usize;
        if yu >= self.h_g || xu >= self.w_g {
            return 0.0;
        }
        g[(ci * self.h_g + yu) * self.w_g + xu]
    }
}

#[derive(Clone, Copy)]
struct ModelParams {
    model: i32,
    pert_r: i32,
    sigma_obs: f32,
    sigma_pos: f32,
    sig2: f32,
    var0: f32,
    sp2: f32,
    inv_n_off: f32,
    two_pi: f32,
}

impl ModelParams {
    fn new(model: i32, pert_r: i32, sigma_obs: f32, sigma_pos: f32) -> Self {
        let pr = pert_r.max(0);
        let so = sigma_obs.max(1e-3);
        let sp = sigma_pos.max(0.0);
        let var0 = (so * so).max(1e-6);
        let sig2 = (2.0 * so * so).max(1e-6);
        let win = (2 * pr + 1) as f32;
        Self {
            model,
            pert_r: pr,
            sigma_obs: so,
            sigma_pos: sp,
            sig2,
            var0,
            sp2: sp * sp,
            inv_n_off: 1.0 / (win * win),
            two_pi: 2.0 * PI,
        }
    }

    #[inline]
    fn bg_col_cost(&self, obs: &ObsView, k: usize) -> f32 {
        let mut acc = 0.0f32;
        match self.model {
            MODEL_EXACT => {
                for m in 0..obs.m_frames {
                    for r in 0..obs.n_rows {
                        let v = obs.get(m, r, k);
                        acc += v * v;
                    }
                }
            }
            MODEL_CONTINUOUS_PSF => {
                let log_term = (self.two_pi * self.var0).ln();
                for m in 0..obs.m_frames {
                    for r in 0..obs.n_rows {
                        let v = obs.get(m, r, k);
                        acc += 0.5 * ((v * v) / self.var0 + log_term);
                    }
                }
            }
            _ => {
                for m in 0..obs.m_frames {
                    for r in 0..obs.n_rows {
                        let v = obs.get(m, r, k);
                        acc += (v * v) / self.sig2;
                    }
                }
            }
        }
        acc
    }

    #[inline]
    fn cell_cost(
        &self,
        obs: &ObsView,
        sp: &SpriteView,
        ci: usize,
        yi: i32,
        xi: i32,
        ri: usize,
        ka: usize,
        d2_buf: &mut [f32],
    ) -> f32 {
        match self.model {
            MODEL_EXACT => {
                let val = sp.alpha(ci, yi, xi);
                let mut acc = 0.0f32;
                for m in 0..obs.m_frames {
                    let d = val - obs.get(m, ri, ka);
                    acc += d * d;
                }
                acc
            }
            MODEL_CONTINUOUS_PSF => {
                let val = sp.alpha(ci, yi, xi);
                let g2 = sp.g2(ci, yi, xi);
                let var = (self.var0 + self.sp2 * g2).max(1e-6);
                let log_term = (self.two_pi * var).ln();
                let mut acc = 0.0f32;
                for m in 0..obs.m_frames {
                    let d = val - obs.get(m, ri, ka);
                    acc += 0.5 * ((d * d) / var + log_term);
                }
                acc
            }
            _ => {
                let pr = self.pert_r;
                let mut acc = 0.0f32;
                if yi >= 0 && yi < sp.h_g as i32 && xi >= 0 && xi < sp.w_g as i32 {
                    for m in 0..obs.m_frames {
                        let o = obs.get(m, ri, ka);
                        let mut mx = f32::NEG_INFINITY;
                        let mut idx = 0usize;
                        for dy in -pr..=pr {
                            for dx in -pr..=pr {
                                let v = sp.alpha(ci, yi + dy, xi + dx);
                                let d = v - o;
                                let d2 = -(d * d) / self.sig2;
                                if d2 > mx {
                                    mx = d2;
                                }
                                d2_buf[idx] = d2;
                                idx += 1;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for &d2 in &d2_buf[..idx] {
                            sum_e += (d2 - mx).exp();
                        }
                        acc -= mx + (sum_e * self.inv_n_off).ln();
                    }
                } else {
                    for m in 0..obs.m_frames {
                        let o = obs.get(m, ri, ka);
                        acc += (o * o) / self.sig2;
                    }
                }
                acc
            }
        }
    }
}

struct GridContext {
    xs_int: Vec<i32>,
    ys_int: Vec<i32>,
    cum_bg: Vec<f32>,
    k_start: usize,
    init_cost: f32,
    max_x: i32,
    min_end: f64,
    max_adv: i32,
    adv_i: Vec<i32>,
    k_of_x: Vec<usize>,
}

fn build_grid_context(
    obs: &ObsView,
    xs_rel: &[i32],
    ys_rel: &[i32],
    advances: &[f32],
    base_y: i32,
    sx0: i32,
    br: i32,
    mp: ModelParams,
    open_right: bool,
) -> Option<GridContext> {
    if obs.n_cols == 0 || obs.n_rows == 0 || advances.is_empty() {
        return None;
    }
    let xs_int: Vec<i32> = xs_rel.iter().map(|&v| sx0 + v).collect();
    let ys_int: Vec<i32> = ys_rel.iter().map(|&v| base_y - br + v).collect();
    let mut cum_bg = Vec::with_capacity(obs.n_cols + 1);
    cum_bg.push(0.0f32);
    let mut run = 0.0f32;
    for k in 0..obs.n_cols {
        run += mp.bg_col_cost(obs, k);
        cum_bg.push(run);
    }
    let k_start = searchsorted_i32(&xs_int, 0);
    let init_cost = cum_bg[k_start];
    let mut sum_adv = 0.0f64;
    let mut max_adv_f = 1.0f64;
    let mut adv_i = Vec::with_capacity(advances.len());
    for &a in advances {
        let af = (a as f64).max(1.0);
        sum_adv += af;
        if af > max_adv_f {
            max_adv_f = af;
        }
        adv_i.push(round_even_i32(af));
    }
    let mean_adv = sum_adv / (advances.len() as f64);
    let max_adv = max_adv_f.ceil() as i32;
    let last_x = *xs_int.last().unwrap_or(&0);
    let max_x = if open_right { (last_x + 1).max(1) } else { last_x.max(1) };
    let min_end = if open_right {
        (last_x as f64) + 0.5
    } else if obs.n_cols >= 2 {
        (0.5 * mean_adv).max((xs_int[obs.n_cols - 2] - 2) as f64)
    } else {
        1.0
    };
    let k_len = (max_x + max_adv + 16).max(1) as usize;
    let mut k_of_x = Vec::with_capacity(k_len);
    for x in 0..(k_len as i32) {
        k_of_x.push(searchsorted_i32(&xs_int, x));
    }
    Some(GridContext {
        xs_int,
        ys_int,
        cum_bg,
        k_start,
        init_cost,
        max_x,
        min_end,
        max_adv,
        adv_i,
        k_of_x,
    })
}

#[inline]
fn build_allowed_masks(
    col_cand_ids: Option<&[i32]>,
    m_cand: usize,
    n_cols: usize,
    n_c: usize,
) -> Option<Vec<Vec<bool>>> {
    let raw = col_cand_ids?;
    if m_cand == 0 || raw.len() < n_cols * m_cand {
        return None;
    }
    let mut masks = Vec::with_capacity(n_cols);
    for k in 0..n_cols {
        let mut mask = vec![false; n_c];
        let base = k * m_cand;
        for j in 0..m_cand {
            let cid = raw[base + j];
            if cid >= 0 && (cid as usize) < n_c {
                mask[cid as usize] = true;
            }
        }
        masks.push(mask);
    }
    Some(masks)
}

fn solve_dp_single_score(
    obs: &ObsView,
    sp: &SpriteView,
    xs_rel: &[i32],
    ys_rel: &[i32],
    advances: &[f32],
    sx0: i32,
    br: i32,
    mp: ModelParams,
    q: i32,
    open_right: bool,
    char_unigram: Option<&[f32]>,
    lm_weight: f32,
) -> f32 {
    let Some(gc) = build_grid_context(obs, xs_rel, ys_rel, advances, sp.base_y, sx0, br, mp, open_right) else {
        return INF_COST;
    };
    let q = q.max(1);
    let n_c = sp.n_c;
    let max_x_u = gc.max_x as usize;
    let max_b = ((gc.max_x as f64) * (q as f64)).ceil() as usize + ((gc.max_adv * q).max(20) as usize);
    let stride_d = (max_x_u + 1) * n_c;
    let mut cost_mat = vec![0.0f32; 3 * stride_d];
    let off_dim = ((2 * mp.pert_r + 1) * (2 * mp.pert_r + 1)) as usize;
    let mut d2_buf = vec![0.0f32; off_dim.max(1)];

    for delta_idx in 0..3usize {
        let delta = (delta_idx as i32) - 1;
        for p_int in 0..=max_x_u {
            let k0 = gc.k_of_x[p_int];
            for ci in 0..n_c {
                let x_end = (p_int as i32 + gc.adv_i[ci] + delta).max(0) as usize;
                let k1 = gc.k_of_x[x_end.min(gc.k_of_x.len() - 1)];
                if k1 <= k0 {
                    continue;
                }
                let mut acc = 0.0f32;
                for ka in k0..k1 {
                    let xi = gc.xs_int[ka] - (p_int as i32) + sp.x_pad;
                    for ri in 0..obs.n_rows {
                        acc += mp.cell_cost(obs, sp, ci, gc.ys_int[ri], xi, ri, ka, &mut d2_buf);
                    }
                }
                cost_mat[delta_idx * stride_d + p_int * n_c + ci] = acc;
            }
        }
    }

    let _ = gc.k_start;
    let mut buckets: Vec<Option<(f32, f32, f64)>> = vec![None; max_b + 1];
    buckets[0] = Some((gc.init_cost, gc.init_cost, 0.0));
    let mut best_term = INF_COST;

    for b in 0..max_b {
        let Some((tot, phys, pen)) = buckets[b] else {
            continue;
        };
        let p_int = round_even_i32(pen);
        let p_u = p_int.max(0) as usize;
        let ke = gc.k_of_x[p_u.min(gc.k_of_x.len() - 1)];
        if pen >= gc.min_end {
            let tail = gc.cum_bg[obs.n_cols] - gc.cum_bg[ke];
            let cand_tot = tot + tail;
            if cand_tot < best_term {
                best_term = cand_tot;
            }
        }
        if p_int >= gc.max_x || p_u > max_x_u {
            continue;
        }
        for ci in 0..n_c {
            let np_x = pen + (advances[ci] as f64).max(1.0);
            let nb = round_even_i32(np_x * (q as f64));
            if nb < 0 || (nb as usize) > max_b {
                continue;
            }
            let np_int = round_even_i32(np_x);
            let nk = gc.k_of_x[(np_int.max(0) as usize).min(gc.k_of_x.len() - 1)];
            if pen >= gc.min_end && nk <= ke {
                continue;
            }
            let d_idx = (np_int - p_int - gc.adv_i[ci] + 1).clamp(0, 2) as usize;
            let step_phys = cost_mat[d_idx * stride_d + p_u * n_c + ci];
            let u_bonus = match char_unigram {
                Some(u) if lm_weight != 0.0 => -lm_weight * u[ci],
                _ => 0.0,
            };
            let ntot = tot + step_phys + u_bonus;
            let nphys = phys + step_phys;
            let nbu = nb as usize;
            match buckets[nbu] {
                None => buckets[nbu] = Some((ntot, nphys, np_x)),
                Some((prev_tot, _, _)) if ntot < prev_tot => buckets[nbu] = Some((ntot, nphys, np_x)),
                _ => {}
            }
        }
    }
    best_term
}

#[derive(Clone, Copy)]
struct ArenaNode {
    parent: i32,
    ch: i32,
    depth: i32,
}

#[derive(Clone, Copy)]
struct DpEntry {
    tot: f32,
    phys: f32,
    pen: f64,
    node: i32,
}

fn reconstruct_seq(arena: &[ArenaNode], mut node: i32) -> Vec<i32> {
    let mut rev = Vec::new();
    while node >= 0 {
        let an = arena[node as usize];
        rev.push(an.ch);
        node = an.parent;
    }
    rev.reverse();
    rev
}

fn matches_suffix(arena: &[ArenaNode], mut node: i32, suffix: &[i32]) -> bool {
    if suffix.is_empty() {
        return true;
    }
    for &expected in suffix.iter().rev() {
        if node < 0 {
            return false;
        }
        let an = arena[node as usize];
        if an.ch != expected {
            return false;
        }
        node = an.parent;
    }
    true
}

#[no_mangle]
pub extern "C" fn unmosaic_core_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_batch_score(
    obs_stack: *const f32,
    m_frames: i32,
    n_rows: i32,
    n_cols: i32,
    xs_rel: *const i32,
    ys_rel: *const i32,
    sprites: *const f32,
    grad2: *const f32,
    advances: *const f32,
    n_c: i32,
    h_g: i32,
    w_g: i32,
    base_y: i32,
    x_pad: i32,
    sx0_arr: *const i32,
    br_arr: *const i32,
    n_jobs: i32,
    model: i32,
    pert_r: i32,
    sigma_obs: f32,
    sigma_pos: f32,
    q: i32,
    open_right: i32,
    char_unigram: *const f32,
    lm_weight: f32,
    max_threads: i32,
    out_scores: *mut f32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n_jobs <= 0 {
            return 0;
        }
        if obs_stack.is_null()
            || xs_rel.is_null()
            || ys_rel.is_null()
            || sprites.is_null()
            || advances.is_null()
            || sx0_arr.is_null()
            || br_arr.is_null()
            || out_scores.is_null()
        {
            return -1;
        }
        if m_frames <= 0 || n_rows <= 0 || n_cols <= 0 || n_c <= 0 || h_g <= 0 || w_g <= 0 {
            let out_s = unsafe { slice::from_raw_parts_mut(out_scores, n_jobs as usize) };
            out_s.fill(INF_COST);
            return 0;
        }
        if model == MODEL_CONTINUOUS_PSF && grad2.is_null() {
            return -2;
        }
        let m_u = m_frames as usize;
        let r_u = n_rows as usize;
        let c_u = n_cols as usize;
        let nc_u = n_c as usize;
        let hg_u = h_g as usize;
        let wg_u = w_g as usize;
        let nj = n_jobs as usize;

        let obs_s = unsafe { slice::from_raw_parts(obs_stack, m_u * r_u * c_u) };
        let xr = unsafe { slice::from_raw_parts(xs_rel, c_u) };
        let yr = unsafe { slice::from_raw_parts(ys_rel, r_u) };
        let sp_s = unsafe { slice::from_raw_parts(sprites, nc_u * hg_u * wg_u) };
        let g2_s = if grad2.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(grad2, nc_u * hg_u * wg_u) })
        };
        let adv_s = unsafe { slice::from_raw_parts(advances, nc_u) };
        let sx_s = unsafe { slice::from_raw_parts(sx0_arr, nj) };
        let br_s = unsafe { slice::from_raw_parts(br_arr, nj) };
        let uni_s = if char_unigram.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(char_unigram, nc_u) })
        };
        let out_s = unsafe { slice::from_raw_parts_mut(out_scores, nj) };

        let obs_view = ObsView { data: obs_s, m_frames: m_u, n_rows: r_u, n_cols: c_u };
        let sp_view = SpriteView { sprites: sp_s, grad2: g2_s, n_c: nc_u, h_g: hg_u, w_g: wg_u, base_y, x_pad };
        let mp = ModelParams::new(model, pert_r, sigma_obs, sigma_pos);
        let threads = (max_threads.clamp(1, 12) as usize).min(nj);
        let chunk = (nj + threads - 1) / threads;

        thread::scope(|s| {
            for (ti, out_chunk) in out_s.chunks_mut(chunk).enumerate() {
                let start = ti * chunk;
                let obs_ref = &obs_view;
                let sp_ref = &sp_view;
                s.spawn(move || {
                    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                        let ji = start + local_i;
                        *dst = solve_dp_single_score(
                            obs_ref,
                            sp_ref,
                            xr,
                            yr,
                            adv_s,
                            sx_s[ji],
                            br_s[ji],
                            mp,
                            q,
                            open_right != 0,
                            uni_s,
                            lm_weight,
                        );
                    }
                });
            }
        });
        0
    }));
    res.unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_variable_width(
    obs_stack: *const f32,
    m_frames: i32,
    n_rows: i32,
    n_cols: i32,
    xs_rel: *const i32,
    ys_rel: *const i32,
    sprites: *const f32,
    grad2: *const f32,
    advances: *const f32,
    n_c: i32,
    h_g: i32,
    w_g: i32,
    base_y: i32,
    x_pad: i32,
    sx0: i32,
    br: i32,
    model: i32,
    pert_r: i32,
    sigma_obs: f32,
    sigma_pos: f32,
    q: i32,
    open_right: i32,
    k_keep: i32,
    subseq_ids: *const i32,
    n_sub: i32,
    kmp_table: *const i32,
    n_forb: i32,
    prefix_ids: *const i32,
    n_prefix: i32,
    suffix_ids: *const i32,
    n_suffix: i32,
    accept_any_subseq: i32,
    col_cand_ids: *const i32,
    m_cand: i32,
    char_unigram: *const f32,
    lm_weight: f32,
    top_k: i32,
    max_len: i32,
    out_seqs: *mut i32,
    out_lens: *mut i32,
    out_phys_costs: *mut f32,
    out_tot_costs: *mut f32,
    out_subseq_states: *mut i32,
    out_count: *mut i32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_count.is_null() {
            return -1;
        }
        unsafe { *out_count = 0 };
        if top_k <= 0 || max_len <= 0 {
            return 0;
        }
        if obs_stack.is_null()
            || xs_rel.is_null()
            || ys_rel.is_null()
            || sprites.is_null()
            || advances.is_null()
            || out_seqs.is_null()
            || out_lens.is_null()
            || out_phys_costs.is_null()
            || out_tot_costs.is_null()
            || out_subseq_states.is_null()
        {
            return -1;
        }
        if m_frames <= 0 || n_rows <= 0 || n_cols <= 0 || n_c <= 0 || h_g <= 0 || w_g <= 0 {
            return 0;
        }
        if model == MODEL_CONTINUOUS_PSF && grad2.is_null() {
            return -2;
        }
        if n_sub > 0 && subseq_ids.is_null() {
            return -3;
        }
        if n_forb > 0 && kmp_table.is_null() {
            return -4;
        }
        if n_prefix > 0 && prefix_ids.is_null() {
            return -5;
        }
        if n_suffix > 0 && suffix_ids.is_null() {
            return -6;
        }

        let m_u = m_frames as usize;
        let r_u = n_rows as usize;
        let c_u = n_cols as usize;
        let nc_u = n_c as usize;
        let hg_u = h_g as usize;
        let wg_u = w_g as usize;
        let top_ku = top_k as usize;
        let max_lu = max_len as usize;

        let obs_s = unsafe { slice::from_raw_parts(obs_stack, m_u * r_u * c_u) };
        let xr = unsafe { slice::from_raw_parts(xs_rel, c_u) };
        let yr = unsafe { slice::from_raw_parts(ys_rel, r_u) };
        let sp_s = unsafe { slice::from_raw_parts(sprites, nc_u * hg_u * wg_u) };
        let g2_s = if grad2.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(grad2, nc_u * hg_u * wg_u) })
        };
        let adv_s = unsafe { slice::from_raw_parts(advances, nc_u) };
        let sub_s = if n_sub > 0 {
            unsafe { slice::from_raw_parts(subseq_ids, n_sub as usize) }
        } else {
            &[]
        };
        let kmp_s = if n_forb > 0 {
            unsafe { slice::from_raw_parts(kmp_table, (n_forb as usize) * nc_u) }
        } else {
            &[]
        };
        let pref_s = if n_prefix > 0 {
            unsafe { slice::from_raw_parts(prefix_ids, n_prefix as usize) }
        } else {
            &[]
        };
        let suff_s = if n_suffix > 0 {
            unsafe { slice::from_raw_parts(suffix_ids, n_suffix as usize) }
        } else {
            &[]
        };
        let cand_raw = if !col_cand_ids.is_null() && m_cand > 0 {
            Some(unsafe { slice::from_raw_parts(col_cand_ids, c_u * (m_cand as usize)) })
        } else {
            None
        };
        let uni_s = if char_unigram.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(char_unigram, nc_u) })
        };

        let obs_view = ObsView { data: obs_s, m_frames: m_u, n_rows: r_u, n_cols: c_u };
        let sp_view = SpriteView { sprites: sp_s, grad2: g2_s, n_c: nc_u, h_g: hg_u, w_g: wg_u, base_y, x_pad };
        let mp = ModelParams::new(model, pert_r, sigma_obs, sigma_pos);
        let Some(gc) = build_grid_context(&obs_view, xr, yr, adv_s, base_y, sx0, br, mp, open_right != 0) else {
            return 0;
        };

        let col_masks = build_allowed_masks(cand_raw, m_cand.max(0) as usize, c_u, nc_u);
        let q = q.max(1);
        let k_keep_u = k_keep.max(1) as usize;
        let n_sub_u = sub_s.len();
        let n_forb_u = if n_forb > 0 { n_forb as usize } else { 0 };
        let nf = n_forb_u.max(1);
        let max_x_u = gc.max_x as usize;
        let max_b = ((gc.max_x as f64) * (q as f64)).ceil() as usize + ((gc.max_adv * q).max(20) as usize);
        let stride_d = (max_x_u + 1) * nc_u;
        let mut cost_mat = vec![0.0f32; 3 * stride_d];
        let off_dim = ((2 * mp.pert_r + 1) * (2 * mp.pert_r + 1)) as usize;
        let mut d2_buf = vec![0.0f32; off_dim.max(1)];

        for delta_idx in 0..3usize {
            let delta = (delta_idx as i32) - 1;
            for p_int in 0..=max_x_u {
                let k0 = gc.k_of_x[p_int];
                let mask_opt = col_masks.as_ref().and_then(|ms| if k0 < ms.len() { Some(&ms[k0]) } else { None });
                for ci in 0..nc_u {
                    if let Some(mask) = mask_opt {
                        if !mask[ci] {
                            continue;
                        }
                    }
                    let x_end = (p_int as i32 + gc.adv_i[ci] + delta).max(0) as usize;
                    let k1 = gc.k_of_x[x_end.min(gc.k_of_x.len() - 1)];
                    if k1 <= k0 {
                        continue;
                    }
                    let mut acc = 0.0f32;
                    for ka in k0..k1 {
                        let xi = gc.xs_int[ka] - (p_int as i32) + x_pad;
                        for ri in 0..r_u {
                            acc += mp.cell_cost(&obs_view, &sp_view, ci, gc.ys_int[ri], xi, ri, ka, &mut d2_buf);
                        }
                    }
                    cost_mat[delta_idx * stride_d + p_int * nc_u + ci] = acc;
                }
            }
        }

        let prune_gap = if model == MODEL_EXACT { 2.5f32 } else { 18.0f32 };
        let mut arena: Vec<ArenaNode> = Vec::with_capacity(4096);
        let mut buckets: Vec<HashMap<usize, Vec<DpEntry>>> = (0..=max_b).map(|_| HashMap::new()).collect();
        buckets[0].insert(0, vec![DpEntry { tot: gc.init_cost, phys: gc.init_cost, pen: 0.0, node: -1 }]);
        let mut term: Vec<(f32, f32, usize, i32)> = Vec::new();

        for b in 0..max_b {
            let st_map = std::mem::take(&mut buckets[b]);
            if st_map.is_empty() {
                continue;
            }
            let mut min_b_tot = f32::INFINITY;
            let mut total_entries = 0usize;
            for lst in st_map.values() {
                total_entries += lst.len();
                if let Some(first) = lst.first() {
                    if first.tot < min_b_tot {
                        min_b_tot = first.tot;
                    }
                }
            }
            let prune_active = total_entries > 1 && suff_s.is_empty();
            for (st, entries) in st_map {
                let ss = st / nf;
                let ks = st % nf;
                for ent in entries {
                    if prune_active && ent.tot > min_b_tot + prune_gap {
                        continue;
                    }
                    let p_int = round_even_i32(ent.pen);
                    let p_u = p_int.max(0) as usize;
                    let ke = gc.k_of_x[p_u.min(gc.k_of_x.len() - 1)];
                    let cur_depth = if ent.node >= 0 { arena[ent.node as usize].depth } else { 0 };
                    if ent.pen >= gc.min_end
                        && (cur_depth as usize) >= pref_s.len()
                        && matches_suffix(&arena, ent.node, suff_s)
                    {
                        let tail = gc.cum_bg[c_u] - gc.cum_bg[ke];
                        term.push((ent.tot + tail, ent.phys + tail, ss, ent.node));
                    }
                    if p_int >= gc.max_x || p_u > max_x_u || (cur_depth as usize) >= max_lu {
                        continue;
                    }
                    let mask_opt = col_masks.as_ref().and_then(|ms| if ke < ms.len() { Some(&ms[ke]) } else { None });
                    for ci in 0..nc_u {
                        if let Some(mask) = mask_opt {
                            if !mask[ci] {
                                continue;
                            }
                        }
                        if (cur_depth as usize) < pref_s.len() && (ci as i32) != pref_s[cur_depth as usize] {
                            continue;
                        }
                        let nks = if n_forb_u > 0 {
                            let nxt = kmp_s[ks * nc_u + ci];
                            if nxt == n_forb || nxt < 0 {
                                continue;
                            }
                            nxt as usize
                        } else {
                            0
                        };
                        let np_x = ent.pen + (adv_s[ci] as f64).max(1.0);
                        let nb = round_even_i32(np_x * (q as f64));
                        if nb < 0 || (nb as usize) > max_b {
                            continue;
                        }
                        let np_int = round_even_i32(np_x);
                        let nk = gc.k_of_x[(np_int.max(0) as usize).min(gc.k_of_x.len() - 1)];
                        if ent.pen >= gc.min_end && nk <= ke {
                            continue;
                        }
                        let d_idx = (np_int - p_int - gc.adv_i[ci] + 1).clamp(0, 2) as usize;
                        let step_phys = cost_mat[d_idx * stride_d + p_u * nc_u + ci];
                        let u_bonus = match uni_s {
                            Some(u) if lm_weight != 0.0 => -lm_weight * u[ci],
                            _ => 0.0,
                        };
                        let ntot = ent.tot + step_phys + u_bonus;
                        let nphys = ent.phys + step_phys;
                        let nss = if n_sub_u > 0 && ss < n_sub_u && (ci as i32) == sub_s[ss] {
                            ss + 1
                        } else {
                            ss
                        };
                        let nst = nss * nf + nks;
                        let dst_vec = buckets[nb as usize].entry(nst).or_default();
                        if dst_vec.len() >= k_keep_u && ntot >= dst_vec[k_keep_u - 1].tot {
                            continue;
                        }
                        let new_node = arena.len() as i32;
                        arena.push(ArenaNode { parent: ent.node, ch: ci as i32, depth: cur_depth + 1 });
                        let new_ent = DpEntry { tot: ntot, phys: nphys, pen: np_x, node: new_node };
                        let mut pos = dst_vec.len();
                        dst_vec.push(new_ent);
                        while pos > 0 && dst_vec[pos - 1].tot > dst_vec[pos].tot {
                            dst_vec.swap(pos - 1, pos);
                            pos -= 1;
                        }
                        if dst_vec.len() > k_keep_u {
                            dst_vec.pop();
                        }
                    }
                }
            }
        }

        let mut filtered: Vec<(f32, f32, usize, i32)> = if accept_any_subseq != 0 || n_sub_u == 0 {
            term
        } else {
            term.into_iter().filter(|t| t.2 == n_sub_u).collect()
        };
        filtered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let out_seqs_s = unsafe { slice::from_raw_parts_mut(out_seqs, top_ku * max_lu) };
        out_seqs_s.fill(-1);
        let out_lens_s = unsafe { slice::from_raw_parts_mut(out_lens, top_ku) };
        let out_phys_s = unsafe { slice::from_raw_parts_mut(out_phys_costs, top_ku) };
        let out_tot_s = unsafe { slice::from_raw_parts_mut(out_tot_costs, top_ku) };
        let out_ss_s = unsafe { slice::from_raw_parts_mut(out_subseq_states, top_ku) };

        let mut seen: HashMap<Vec<i32>, ()> = HashMap::new();
        let mut written = 0usize;
        for (tot, phys, ss, node) in filtered {
            if written >= top_ku {
                break;
            }
            let seq = reconstruct_seq(&arena, node);
            if seq.is_empty() || seq.len() > max_lu || seen.contains_key(&seq) {
                continue;
            }
            seen.insert(seq.clone(), ());
            let base = written * max_lu;
            for (i, &cid) in seq.iter().enumerate() {
                out_seqs_s[base + i] = cid;
            }
            out_lens_s[written] = seq.len() as i32;
            out_phys_s[written] = phys;
            out_tot_s[written] = tot;
            out_ss_s[written] = ss as i32;
            written += 1;
        }
        unsafe { *out_count = written as i32 };
        0
    }));
    res.unwrap_or(-99)
}

fn score_cjk_slot_job(
    obs: &ObsView,
    sp: &SpriteView,
    xs_rel: &[i32],
    ys_rel: &[i32],
    adv: f32,
    sx0: i32,
    br: i32,
    n_chars: usize,
    mp: ModelParams,
    pen_n: f32,
    mut slot_out: Option<&mut [f32]>,
) -> (f32, f32) {
    let nc = sp.n_c;
    let adv_f = (adv as f64).max(1.0);
    let mut covered = vec![false; obs.n_cols];
    let mut slot_costs = vec![0.0f32; nc];
    let off_dim = ((2 * mp.pert_r + 1) * (2 * mp.pert_r + 1)) as usize;
    let mut d2_buf = vec![0.0f32; off_dim.max(1)];
    let mut sum_min = 0.0f32;

    for pos in 0..n_chars {
        let p0 = (pos as f64) * adv_f;
        let p1 = ((pos + 1) as f64) * adv_f;
        let p0_i = round_even_i32(p0);
        let mut pairs: Vec<(usize, i32)> = Vec::new();
        for (c_idx, &xr) in xs_rel.iter().enumerate() {
            let x = (sx0 + xr) as f64;
            if x >= p0 && x < p1 {
                let ix = (sx0 + xr) - p0_i + sp.x_pad;
                if ix >= 0 && (ix as usize) < sp.w_g {
                    covered[c_idx] = true;
                    pairs.push((c_idx, ix));
                }
            }
        }
        slot_costs.fill(0.0);
        if !pairs.is_empty() {
            for ci in 0..nc {
                let mut acc = 0.0f32;
                for ri in 0..obs.n_rows {
                    let yi = sp.base_y - br + ys_rel[ri];
                    for &(ck, xi) in &pairs {
                        acc += mp.cell_cost(obs, sp, ci, yi, xi, ri, ck, &mut d2_buf);
                    }
                }
                slot_costs[ci] = acc;
            }
        }
        let mut mn = f32::INFINITY;
        for &v in &slot_costs {
            if v < mn {
                mn = v;
            }
        }
        if !mn.is_finite() {
            mn = 0.0;
        }
        sum_min += mn;
        if let Some(ref mut mat) = slot_out {
            let base = pos * nc;
            mat[base..base + nc].copy_from_slice(&slot_costs);
        }
    }

    let mut unc = 0.0f32;
    for (k, &cov) in covered.iter().enumerate() {
        if !cov {
            unc += mp.bg_col_cost(obs, k);
        }
    }
    let total = unc + sum_min + pen_n * (n_chars as f32);
    (total, unc)
}

#[no_mangle]
pub extern "C" fn unmosaic_cjk_slot_batch(
    obs_stack: *const f32,
    m_frames: i32,
    n_rows: i32,
    n_cols: i32,
    xs_rel: *const i32,
    ys_rel: *const i32,
    sprites: *const f32,
    grad2: *const f32,
    n_c: i32,
    h_g: i32,
    w_g: i32,
    base_y: i32,
    x_pad: i32,
    adv: f32,
    sx0_arr: *const i32,
    br_arr: *const i32,
    n_chars_arr: *const i32,
    n_jobs: i32,
    model: i32,
    pert_r: i32,
    sigma_obs: f32,
    sigma_pos: f32,
    pen_n: f32,
    max_threads: i32,
    out_totals: *mut f32,
    out_slot_matrix: *mut f32,
    out_unc: *mut f32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n_jobs <= 0 {
            return 0;
        }
        if obs_stack.is_null()
            || xs_rel.is_null()
            || ys_rel.is_null()
            || sprites.is_null()
            || sx0_arr.is_null()
            || br_arr.is_null()
            || n_chars_arr.is_null()
            || out_totals.is_null()
        {
            return -1;
        }
        if m_frames <= 0 || n_rows <= 0 || n_cols <= 0 || n_c <= 0 || h_g <= 0 || w_g <= 0 {
            let out_t = unsafe { slice::from_raw_parts_mut(out_totals, n_jobs as usize) };
            out_t.fill(INF_COST);
            return 0;
        }
        if model == MODEL_CONTINUOUS_PSF && grad2.is_null() {
            return -2;
        }
        let m_u = m_frames as usize;
        let r_u = n_rows as usize;
        let c_u = n_cols as usize;
        let nc_u = n_c as usize;
        let hg_u = h_g as usize;
        let wg_u = w_g as usize;
        let nj = n_jobs as usize;

        let obs_s = unsafe { slice::from_raw_parts(obs_stack, m_u * r_u * c_u) };
        let xr = unsafe { slice::from_raw_parts(xs_rel, c_u) };
        let yr = unsafe { slice::from_raw_parts(ys_rel, r_u) };
        let sp_s = unsafe { slice::from_raw_parts(sprites, nc_u * hg_u * wg_u) };
        let g2_s = if grad2.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(grad2, nc_u * hg_u * wg_u) })
        };
        let sx_s = unsafe { slice::from_raw_parts(sx0_arr, nj) };
        let br_s = unsafe { slice::from_raw_parts(br_arr, nj) };
        let nc_jobs = unsafe { slice::from_raw_parts(n_chars_arr, nj) };
        let out_t = unsafe { slice::from_raw_parts_mut(out_totals, nj) };

        let obs_view = ObsView { data: obs_s, m_frames: m_u, n_rows: r_u, n_cols: c_u };
        let sp_view = SpriteView { sprites: sp_s, grad2: g2_s, n_c: nc_u, h_g: hg_u, w_g: wg_u, base_y, x_pad };
        let mp = ModelParams::new(model, pert_r, sigma_obs, sigma_pos);

        if nj == 1 && !out_slot_matrix.is_null() {
            let n_ch = nc_jobs[0].max(0) as usize;
            let mat = unsafe { slice::from_raw_parts_mut(out_slot_matrix, n_ch * nc_u) };
            let (tot, unc) = score_cjk_slot_job(&obs_view, &sp_view, xr, yr, adv, sx_s[0], br_s[0], n_ch, mp, pen_n, Some(mat));
            out_t[0] = tot;
            if !out_unc.is_null() {
                unsafe { *out_unc = unc };
            }
            return 0;
        }

        let threads = (max_threads.clamp(1, 12) as usize).min(nj);
        let chunk = (nj + threads - 1) / threads;
        thread::scope(|s| {
            for (ti, out_chunk) in out_t.chunks_mut(chunk).enumerate() {
                let start = ti * chunk;
                let obs_ref = &obs_view;
                let sp_ref = &sp_view;
                s.spawn(move || {
                    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                        let ji = start + local_i;
                        let n_ch = nc_jobs[ji].max(0) as usize;
                        let (tot, _) = score_cjk_slot_job(obs_ref, sp_ref, xr, yr, adv, sx_s[ji], br_s[ji], n_ch, mp, pen_n, None);
                        *dst = tot;
                    }
                });
            }
        });
        0
    }));
    res.unwrap_or(-99)
}
