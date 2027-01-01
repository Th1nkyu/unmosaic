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
#[allow(dead_code)]
const MODEL_GMM_EXACT: i32 = 2;
const INF_COST: f32 = 1.0e30;
const MAX_OPEN: usize = 5;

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
    #[allow(dead_code)]
    sigma_obs: f32,
    #[allow(dead_code)]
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
                    let step = if pr > 2 { (pr / 2).max(1) } else { 1 };
                    for m in 0..obs.m_frames {
                        let o = obs.get(m, ri, ka);
                        let mut mx = f32::NEG_INFINITY;
                        let mut idx = 0usize;
                        let mut dy = -pr;
                        while dy <= pr {
                            let mut dx = -pr;
                            while dx <= pr {
                                let v = sp.alpha(ci, yi + dy, xi + dx);
                                let d = v - o;
                                let d2 = -(d * d) / self.sig2;
                                if d2 > mx {
                                    mx = d2;
                                }
                                d2_buf[idx] = d2;
                                idx += 1;
                                dx += step;
                            }
                            dy += step;
                        }
                        let mut sum_e = 0.0f32;
                        for &d2 in &d2_buf[..idx] {
                            sum_e += (d2 - mx).exp();
                        }
                        let inv_n = if idx > 0 { 1.0 / (idx as f32) } else { self.inv_n_off };
                        acc -= mx + (sum_e * inv_n).ln();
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
        let end_pad = if mp.model == MODEL_GMM_EXACT { mp.pert_r.max(2) } else { 2 };
        (0.5 * mean_adv).max((xs_int[obs.n_cols - 2] - end_pad) as f64)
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
    let mut buckets: Vec<Option<(f32, f32, f64, i32, i32)>> = vec![None; max_b + 1];
    buckets[0] = Some((gc.init_cost, gc.init_cost, 0.0, -1, 0));
    let mut best_term = INF_COST;

    for b in 0..max_b {
        let Some((tot, phys, pen, last_ci, prev_p)) = buckets[b] else {
            continue;
        };
        let p_int = round_even_i32(pen);
        let p_u = p_int.max(0) as usize;
        let ke = gc.k_of_x[p_u.min(gc.k_of_x.len() - 1)];
        if pen >= gc.min_end {
            let tail = if mp.model == MODEL_GMM_EXACT && mp.pert_r > 0 && last_ci >= 0 {
                let ke_bg = searchsorted_i32(&gc.xs_int, p_int + mp.pert_r + 1).max(ke).min(obs.n_cols);
                let mut t_acc = gc.cum_bg[obs.n_cols] - gc.cum_bg[ke_bg];
                for ka in ke..ke_bg {
                    let xi = gc.xs_int[ka] - prev_p + sp.x_pad;
                    for ri in 0..obs.n_rows {
                        t_acc += mp.cell_cost(obs, sp, last_ci as usize, gc.ys_int[ri], xi, ri, ka, &mut d2_buf);
                    }
                }
                t_acc
            } else {
                gc.cum_bg[obs.n_cols] - gc.cum_bg[ke]
            };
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
                None => buckets[nbu] = Some((ntot, nphys, np_x, ci as i32, p_int)),
                Some((prev_tot, _, _, _, _)) if ntot < prev_tot => buckets[nbu] = Some((ntot, nphys, np_x, ci as i32, p_int)),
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
    prev_p: i32,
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
        buckets[0].insert(0, vec![DpEntry { tot: gc.init_cost, phys: gc.init_cost, pen: 0.0, prev_p: 0, node: -1 }]);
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
                        let last_ci = if ent.node >= 0 { arena[ent.node as usize].ch } else { -1 };
                        let tail = if mp.model == MODEL_GMM_EXACT && mp.pert_r > 0 && last_ci >= 0 {
                            let ke_bg = searchsorted_i32(&gc.xs_int, p_int + mp.pert_r + 1).max(ke).min(c_u);
                            let mut t_acc = gc.cum_bg[c_u] - gc.cum_bg[ke_bg];
                            for ka in ke..ke_bg {
                                let xi = gc.xs_int[ka] - ent.prev_p + x_pad;
                                for ri in 0..r_u {
                                    t_acc += mp.cell_cost(&obs_view, &sp_view, last_ci as usize, gc.ys_int[ri], xi, ri, ka, &mut d2_buf);
                                }
                            }
                            t_acc
                        } else {
                            gc.cum_bg[c_u] - gc.cum_bg[ke]
                        };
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
                        let new_ent = DpEntry { tot: ntot, phys: nphys, pen: np_x, prev_p: p_int, node: new_node };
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


fn find_sprite_x_bounds(sp: &SpriteView, bw: i32) -> (i32, i32) {
    let mut min_x = sp.w_g as i32;
    let mut max_x = -1i32;
    for ci in 0..sp.n_c {
        let base_c = ci * sp.h_g * sp.w_g;
        for y in 0..sp.h_g {
            let base_y = base_c + y * sp.w_g;
            for x in 0..sp.w_g {
                if sp.sprites[base_y + x] > 1e-6 {
                    let xi = x as i32;
                    if xi < min_x {
                        min_x = xi;
                    }
                    if xi > max_x {
                        max_x = xi;
                    }
                }
            }
        }
    }
    if max_x >= min_x {
        (min_x - sp.x_pad, max_x - sp.x_pad)
    } else {
        (-(bw / 2), bw / 2)
    }
}

#[inline]
fn score_col_pred(
    obs: &ObsView,
    k: usize,
    pred: &[f32],
    g2_opt: Option<&[f32]>,
    mp: ModelParams,
) -> f32 {
    let mut acc = 0.0f32;
    match mp.model {
        MODEL_EXACT => {
            for r in 0..obs.n_rows {
                let vc = pred[r].clamp(0.0, 1.0);
                for m in 0..obs.m_frames {
                    let d = vc - obs.get(m, r, k);
                    acc += d * d;
                }
            }
        }
        MODEL_CONTINUOUS_PSF => {
            let g2_s = g2_opt;
            for r in 0..obs.n_rows {
                let vc = pred[r].clamp(0.0, 1.0);
                let g2 = g2_s.map_or(0.0, |g| g[r]);
                let var = (mp.var0 + mp.sp2 * g2).max(1e-6);
                let log_term = (mp.two_pi * var).ln();
                for m in 0..obs.m_frames {
                    let d = vc - obs.get(m, r, k);
                    acc += 0.5 * ((d * d) / var + log_term);
                }
            }
        }
        _ => {
            for r in 0..obs.n_rows {
                let vc = pred[r].clamp(0.0, 1.0);
                for m in 0..obs.m_frames {
                    let d = vc - obs.get(m, r, k);
                    acc += (d * d) / mp.sig2;
                }
            }
        }
    }
    acc
}

#[inline]
fn open_col_lb(
    obs: &ObsView,
    k: usize,
    pred: &[f32],
    mp: ModelParams,
    w_rem_for_first: Option<(i32, i32)>,
) -> f32 {
    match mp.model {
        MODEL_EXACT => {
            let max_add = w_rem_for_first.map_or(0.0f32, |(wr, bw)| {
                ((wr.max(0) as f32) + 1.0) / (bw.max(1) as f32)
            });
            let check_under = w_rem_for_first.is_some();
            let mut acc = 0.0f32;
            for r in 0..obs.n_rows {
                let vc = pred[r].clamp(0.0, 1.0);
                for m in 0..obs.m_frames {
                    let o = obs.get(m, r, k);
                    let over = (vc - o).max(0.0);
                    acc += over * over;
                    if check_under {
                        let under = (o - vc - max_add).max(0.0);
                        acc += under * under;
                    }
                }
            }
            acc
        }
        MODEL_CONTINUOUS_PSF => {
            let denom = 2.0 * (mp.var0 + mp.sp2 * 0.25).max(1e-6);
            let mut acc = 0.0f32;
            for r in 0..obs.n_rows {
                let vc = pred[r].clamp(0.0, 1.0);
                for m in 0..obs.m_frames {
                    let over = (vc - obs.get(m, r, k)).max(0.0);
                    acc += (over * over) / denom;
                }
            }
            acc
        }
        _ => 0.0,
    }
}

#[derive(Clone, Copy)]
struct BoxScoreEntry {
    sort_key: f32,
    closed_tot: f32,
    closed_phys: f32,
    pen: f64,
    k_open: usize,
    carry_off: usize,
}

fn build_sp_y(sp: &SpriteView, ys_int: &[i32], use_g2: bool) -> (Vec<f32>, Vec<f32>) {
    let r_u = ys_int.len();
    let wg_u = sp.w_g;
    let total = sp.n_c * wg_u * r_u;
    let mut sp_y = vec![0.0f32; total];
    let mut g2_y = if use_g2 { vec![0.0f32; total] } else { Vec::new() };
    for ci in 0..sp.n_c {
        let base_c = ci * wg_u * r_u;
        for (r, &yi) in ys_int.iter().enumerate() {
            if yi < 0 || yi >= sp.h_g as i32 {
                continue;
            }
            for xi in 0..wg_u {
                let dst_i = base_c + xi * r_u + r;
                sp_y[dst_i] = sp.alpha(ci, yi, xi as i32);
                if use_g2 {
                    g2_y[dst_i] = sp.g2(ci, yi, xi as i32);
                }
            }
        }
    }
    (sp_y, g2_y)
}

#[inline]
fn build_carry_and_lb(
    obs: &ObsView,
    sp_y: &[f32],
    g2_y: &[f32],
    wg_u: usize,
    x_pad: i32,
    xs_int: &[i32],
    ci: usize,
    p_int: i32,
    np_int: i32,
    old_ko: usize,
    new_ko: usize,
    old_carry: &[f32],
    dst_carry: &mut [f32],
    use_g2: bool,
    mp: ModelParams,
    half_r: i32,
    bw: i32,
    open_right: bool,
) -> f32 {
    let r_u = obs.n_rows;
    let c_u = obs.n_cols;
    let base_g = MAX_OPEN * r_u;
    let (all_a, all_g) = if use_g2 {
        dst_carry.split_at_mut(base_g)
    } else {
        let empty: &mut [f32] = &mut [];
        (dst_carry, empty)
    };
    let sp_c_off = ci * wg_u * r_u;
    let mut lb = 0.0f32;
    for s in 0..MAX_OPEN {
        let kk = new_ko + s;
        let dst_a = &mut all_a[s * r_u..(s + 1) * r_u];
        if kk >= c_u {
            dst_a.fill(0.0);
            if use_g2 {
                all_g[s * r_u..(s + 1) * r_u].fill(0.0);
            }
            continue;
        }
        let old_s = kk as isize - old_ko as isize;
        if old_s >= 0 && (old_s as usize) < MAX_OPEN {
            let os = old_s as usize;
            dst_a.copy_from_slice(&old_carry[os * r_u..(os + 1) * r_u]);
            if use_g2 {
                all_g[s * r_u..(s + 1) * r_u].copy_from_slice(&old_carry[base_g + os * r_u..base_g + (os + 1) * r_u]);
            }
        } else {
            dst_a.fill(0.0);
            if use_g2 {
                all_g[s * r_u..(s + 1) * r_u].fill(0.0);
            }
        }
        let xi = xs_int[kk] - p_int + x_pad;
        if xi >= 0 && (xi as usize) < wg_u {
            let src_off = sp_c_off + (xi as usize) * r_u;
            let src_a = &sp_y[src_off..src_off + r_u];
            for r in 0..r_u {
                dst_a[r] += src_a[r];
            }
            if use_g2 {
                let dst_g = &mut all_g[s * r_u..(s + 1) * r_u];
                let src_g = &g2_y[src_off..src_off + r_u];
                for r in 0..r_u {
                    dst_g[r] += src_g[r];
                }
            }
        }
        let w_rem = if !open_right && s == 0 {
            Some((xs_int[kk] + half_r + 1 - np_int, bw))
        } else {
            None
        };
        lb += open_col_lb(obs, kk, dst_a, mp, w_rem);
    }
    lb
}

#[inline]
fn flush_open_cols(
    obs: &ObsView,
    k_open: usize,
    carry: &[f32],
    cum_bg: &[f32],
    use_g2: bool,
    mp: ModelParams,
    open_right: bool,
) -> f32 {
    let r_u = obs.n_rows;
    let c_u = obs.n_cols;
    if open_right {
        if mp.model != MODEL_EXACT {
            return 0.0;
        }
        let mut lb = 0.0f32;
        for s in 0..MAX_OPEN {
            let kk = k_open + s;
            if kk >= c_u {
                break;
            }
            lb += open_col_lb(obs, kk, &carry[s * r_u..(s + 1) * r_u], mp, None);
        }
        return lb;
    }
    let mut acc = 0.0f32;
    for s in 0..MAX_OPEN {
        let kk = k_open + s;
        if kk >= c_u {
            break;
        }
        let g2_sl = if use_g2 {
            Some(&carry[MAX_OPEN * r_u + s * r_u..MAX_OPEN * r_u + (s + 1) * r_u])
        } else {
            None
        };
        acc += score_col_pred(obs, kk, &carry[s * r_u..(s + 1) * r_u], g2_sl, mp);
    }
    if k_open + MAX_OPEN < c_u {
        acc += cum_bg[c_u] - cum_bg[k_open + MAX_OPEN];
    }
    acc
}

fn solve_dp_box_mean_single_score(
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
    box_mean_w: i32,
    beam_k: i32,
    g_min_l: i32,
) -> f32 {
    let r_u = obs.n_rows;
    let c_u = obs.n_cols;
    let n_c = sp.n_c;
    if c_u == 0 || r_u == 0 || advances.is_empty() {
        return INF_COST;
    }
    let bw = box_mean_w.max(1);
    let half_l = bw / 2;
    let half_r = bw - 1 - half_l;
    let xs_int: Vec<i32> = xs_rel.iter().map(|&v| sx0 + v).collect();
    let ys_int: Vec<i32> = ys_rel.iter().map(|&v| sp.base_y - br + v).collect();
    let mut cum_bg = Vec::with_capacity(c_u + 1);
    cum_bg.push(0.0f32);
    let mut run = 0.0f32;
    for k in 0..c_u {
        run += mp.bg_col_cost(obs, k);
        cum_bg.push(run);
    }
    let k0_init = searchsorted_i32(&xs_int, g_min_l);
    let init_cost = cum_bg[k0_init];
    let mut max_adv_f = 1.0f64;
    for &a in advances {
        max_adv_f = max_adv_f.max((a as f64).max(1.0));
    }
    let last_x = *xs_int.last().unwrap_or(&0);
    let max_x = if open_right { (last_x + 1).max(1) } else { (last_x + half_l + 1).max(1) };
    let min_end = if open_right {
        (last_x as f64) + 0.5
    } else if c_u >= 2 {
        1.0f64.max((xs_int[c_u - 2] - half_l - 1) as f64)
    } else {
        1.0
    };
    let q = q.max(1);
    let beam_ku = beam_k.max(4) as usize;
    let use_g2 = mp.model == MODEL_CONTINUOUS_PSF;
    let c_stride = if use_g2 { 2 * MAX_OPEN * r_u } else { MAX_OPEN * r_u };
    let (sp_y, g2_y) = build_sp_y(sp, &ys_int, use_g2);
    let wg_u = sp.w_g;
    let max_b = ((max_x as f64) * (q as f64)).ceil() as usize + ((max_adv_f * (q as f64)).ceil() as usize).max(12) + 8;

    let mut carry_pool: Vec<f32> = vec![0.0f32; c_stride];
    let mut buckets: Vec<Vec<BoxScoreEntry>> = (0..=max_b).map(|_| Vec::new()).collect();
    buckets[0].push(BoxScoreEntry {
        sort_key: init_cost,
        closed_tot: init_cost,
        closed_phys: init_cost,
        pen: 0.0,
        k_open: k0_init,
        carry_off: 0,
    });
    let mut best_term = INF_COST;
    let mut tmp_pred = vec![0.0f32; r_u];
    let mut tmp_g2 = if use_g2 { vec![0.0f32; r_u] } else { Vec::new() };
    let mut tmp_carry = vec![0.0f32; c_stride];
    let mut cur_carry = vec![0.0f32; c_stride];
    let can_prune = mp.model == MODEL_EXACT;

    for b in 0..max_b {
        let mut ents = std::mem::take(&mut buckets[b]);
        if ents.is_empty() {
            continue;
        }
        ents.sort_by(|a, b| a.sort_key.partial_cmp(&b.sort_key).unwrap_or(std::cmp::Ordering::Equal));
        if ents.len() > beam_ku {
            ents.truncate(beam_ku);
        }
        for ent in ents {
            if can_prune && ent.sort_key >= best_term + 0.05 {
                continue;
            }
            let p_int = round_even_i32(ent.pen);
            cur_carry.copy_from_slice(&carry_pool[ent.carry_off..ent.carry_off + c_stride]);
            let old_carry = &cur_carry[..];
            if ent.pen >= min_end {
                let tail = flush_open_cols(obs, ent.k_open, old_carry, &cum_bg, use_g2, mp, open_right);
                let cand = ent.closed_tot + tail;
                if cand < best_term {
                    best_term = cand;
                }
            }
            if p_int >= max_x {
                continue;
            }
            for ci in 0..n_c {
                let np_x = ent.pen + (advances[ci] as f64).max(1.0);
                let nb = round_even_i32(np_x * (q as f64));
                if nb < 0 || (nb as usize) > max_b {
                    continue;
                }
                let np_int = round_even_i32(np_x);
                let mut new_ko = ent.k_open;
                while new_ko < c_u && xs_int[new_ko] < np_int + g_min_l {
                    new_ko += 1;
                }
                let mut close_cost = 0.0f32;
                for kk in ent.k_open..new_ko {
                    let s = kk - ent.k_open;
                    if s < MAX_OPEN {
                        tmp_pred.copy_from_slice(&old_carry[s * r_u..(s + 1) * r_u]);
                        if use_g2 {
                            tmp_g2.copy_from_slice(&old_carry[MAX_OPEN * r_u + s * r_u..MAX_OPEN * r_u + (s + 1) * r_u]);
                        }
                    } else {
                        tmp_pred.fill(0.0);
                        if use_g2 {
                            tmp_g2.fill(0.0);
                        }
                    }
                    let xi = xs_int[kk] - p_int + sp.x_pad;
                    if xi >= 0 && (xi as usize) < wg_u {
                        let src_off = (ci * wg_u + (xi as usize)) * r_u;
                        let src_a = &sp_y[src_off..src_off + r_u];
                        for r in 0..r_u {
                            tmp_pred[r] += src_a[r];
                        }
                        if use_g2 {
                            let src_g = &g2_y[src_off..src_off + r_u];
                            for r in 0..r_u {
                                tmp_g2[r] += src_g[r];
                            }
                        }
                    }
                    let g2_opt = if use_g2 { Some(tmp_g2.as_slice()) } else { None };
                    close_cost += score_col_pred(obs, kk, &tmp_pred, g2_opt, mp);
                }
                let u_bonus = match char_unigram {
                    Some(u) if lm_weight != 0.0 => -lm_weight * u[ci],
                    _ => 0.0,
                };
                let n_phys = ent.closed_phys + close_cost;
                let n_tot = ent.closed_tot + close_cost + u_bonus;
                let lb = build_carry_and_lb(
                    obs, &sp_y, &g2_y, wg_u, sp.x_pad, &xs_int, ci, p_int, np_int, ent.k_open, new_ko,
                    old_carry, &mut tmp_carry, use_g2, mp, half_r, bw, open_right,
                );
                let skey = n_tot + lb;
                if can_prune && skey >= best_term + 0.05 {
                    continue;
                }
                let b_vec = &mut buckets[nb as usize];
                if b_vec.len() >= beam_ku {
                    let mut worst_i = 0usize;
                    let mut worst_k = b_vec[0].sort_key;
                    for (idx, e) in b_vec.iter().enumerate().skip(1) {
                        if e.sort_key > worst_k {
                            worst_k = e.sort_key;
                            worst_i = idx;
                        }
                    }
                    if skey >= worst_k {
                        continue;
                    }
                    let c_off = b_vec[worst_i].carry_off;
                    carry_pool[c_off..c_off + c_stride].copy_from_slice(&tmp_carry);
                    b_vec[worst_i] = BoxScoreEntry {
                        sort_key: skey,
                        closed_tot: n_tot,
                        closed_phys: n_phys,
                        pen: np_x,
                        k_open: new_ko,
                        carry_off: c_off,
                    };
                } else {
                    let c_off = carry_pool.len();
                    carry_pool.extend_from_slice(&tmp_carry);
                    b_vec.push(BoxScoreEntry {
                        sort_key: skey,
                        closed_tot: n_tot,
                        closed_phys: n_phys,
                        pen: np_x,
                        k_open: new_ko,
                        carry_off: c_off,
                    });
                }
            }
        }
    }
    best_term
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_box_mean_batch_score(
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
    box_mean_w: i32,
    beam_k: i32,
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
        let (g_min_l, _) = find_sprite_x_bounds(&sp_view, box_mean_w.max(1));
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
                        *dst = solve_dp_box_mean_single_score(
                            obs_ref, sp_ref, xr, yr, adv_s, sx_s[ji], br_s[ji],
                            mp, q, open_right != 0, uni_s, lm_weight, box_mean_w, beam_k, g_min_l,
                        );
                    }
                });
            }
        });
        0
    }));
    res.unwrap_or(-99)
}

#[derive(Clone, Copy)]
struct BoxDpEntry {
    sort_key: f32,
    closed_tot: f32,
    closed_phys: f32,
    pen: f64,
    k_open: usize,
    carry_off: usize,
    node: i32,
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_box_mean_variable_width(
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
    box_mean_w: i32,
    beam_k: i32,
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
        let sub_s = if n_sub > 0 { unsafe { slice::from_raw_parts(subseq_ids, n_sub as usize) } } else { &[] };
        let kmp_s = if n_forb > 0 { unsafe { slice::from_raw_parts(kmp_table, (n_forb as usize) * nc_u) } } else { &[] };
        let pref_s = if n_prefix > 0 { unsafe { slice::from_raw_parts(prefix_ids, n_prefix as usize) } } else { &[] };
        let suff_s = if n_suffix > 0 { unsafe { slice::from_raw_parts(suffix_ids, n_suffix as usize) } } else { &[] };
        let cand_raw = if !col_cand_ids.is_null() && m_cand > 0 {
            Some(unsafe { slice::from_raw_parts(col_cand_ids, c_u * (m_cand as usize)) })
        } else {
            None
        };
        let uni_s = if char_unigram.is_null() { None } else { Some(unsafe { slice::from_raw_parts(char_unigram, nc_u) }) };

        let obs_view = ObsView { data: obs_s, m_frames: m_u, n_rows: r_u, n_cols: c_u };
        let sp_view = SpriteView { sprites: sp_s, grad2: g2_s, n_c: nc_u, h_g: hg_u, w_g: wg_u, base_y, x_pad };
        let mp = ModelParams::new(model, pert_r, sigma_obs, sigma_pos);
        let bw = box_mean_w.max(1);
        let half_l = bw / 2;
        let half_r = bw - 1 - half_l;
        let (g_min_l, _) = find_sprite_x_bounds(&sp_view, bw);
        let col_masks = build_allowed_masks(cand_raw, m_cand.max(0) as usize, c_u, nc_u);

        let xs_int: Vec<i32> = xr.iter().map(|&v| sx0 + v).collect();
        let ys_int: Vec<i32> = yr.iter().map(|&v| base_y - br + v).collect();
        let mut cum_bg = Vec::with_capacity(c_u + 1);
        cum_bg.push(0.0f32);
        let mut run = 0.0f32;
        for k in 0..c_u {
            run += mp.bg_col_cost(&obs_view, k);
            cum_bg.push(run);
        }
        let k0_init = searchsorted_i32(&xs_int, g_min_l);
        let init_cost = cum_bg[k0_init];
        let mut max_adv_f = 1.0f64;
        for &a in adv_s {
            max_adv_f = max_adv_f.max((a as f64).max(1.0));
        }
        let last_x = *xs_int.last().unwrap_or(&0);
        let open_r = open_right != 0;
        let max_x = if open_r { (last_x + 1).max(1) } else { (last_x + half_l + 1).max(1) };
        let min_end = if open_r {
            (last_x as f64) + 0.5
        } else if c_u >= 2 {
            1.0f64.max((xs_int[c_u - 2] - half_l - 1) as f64)
        } else {
            1.0
        };
        let q = q.max(1);
        let n_sub_u = sub_s.len();
        let n_forb_u = if n_forb > 0 { n_forb as usize } else { 0 };
        let nf = n_forb_u.max(1);
        let per_state_cap = (beam_k.max(k_keep)).max(4) as usize;
        let use_g2 = mp.model == MODEL_CONTINUOUS_PSF;
        let c_stride = if use_g2 { 2 * MAX_OPEN * r_u } else { MAX_OPEN * r_u };
        let (sp_y, g2_y) = build_sp_y(&sp_view, &ys_int, use_g2);
        let max_b = ((max_x as f64) * (q as f64)).ceil() as usize + ((max_adv_f * (q as f64)).ceil() as usize).max(12) + 8;

        let mut arena: Vec<ArenaNode> = Vec::with_capacity(8192);
        let mut carry_pool: Vec<f32> = vec![0.0f32; c_stride];
        let mut buckets: Vec<HashMap<usize, Vec<BoxDpEntry>>> = (0..=max_b).map(|_| HashMap::new()).collect();
        buckets[0].insert(0, vec![BoxDpEntry {
            sort_key: init_cost,
            closed_tot: init_cost,
            closed_phys: init_cost,
            pen: 0.0,
            k_open: k0_init,
            carry_off: 0,
            node: -1,
        }]);
        let mut term: Vec<(f32, f32, usize, i32)> = Vec::new();
        let mut best_term = INF_COST;
        let can_prune = mp.model == MODEL_EXACT && n_sub_u == 0 && n_forb_u == 0 && suff_s.is_empty();
        let prune_margin = 0.5f32;
        let mut tmp_pred = vec![0.0f32; r_u];
        let mut tmp_g2 = if use_g2 { vec![0.0f32; r_u] } else { Vec::new() };
        let mut tmp_carry = vec![0.0f32; c_stride];
        let mut cur_carry = vec![0.0f32; c_stride];

        for b in 0..max_b {
            let st_map = std::mem::take(&mut buckets[b]);
            if st_map.is_empty() {
                continue;
            }
            for (st, mut entries) in st_map {
                let ss = st / nf;
                let ks = st % nf;
                entries.sort_by(|a, b| a.sort_key.partial_cmp(&b.sort_key).unwrap_or(std::cmp::Ordering::Equal));
                if entries.len() > per_state_cap {
                    entries.truncate(per_state_cap);
                }
                for ent in entries {
                    if can_prune && ent.sort_key >= best_term + prune_margin {
                        continue;
                    }
                    let p_int = round_even_i32(ent.pen);
                    let cur_depth = if ent.node >= 0 { arena[ent.node as usize].depth } else { 0 };
                    cur_carry.copy_from_slice(&carry_pool[ent.carry_off..ent.carry_off + c_stride]);
                    let old_carry = &cur_carry[..];
                    if ent.pen >= min_end
                        && (cur_depth as usize) >= pref_s.len()
                        && matches_suffix(&arena, ent.node, suff_s)
                    {
                        let tail = flush_open_cols(&obs_view, ent.k_open, old_carry, &cum_bg, use_g2, mp, open_r);
                        let t_tot = ent.closed_tot + tail;
                        let t_phys = ent.closed_phys + tail;
                        if t_tot < best_term {
                            best_term = t_tot;
                        }
                        term.push((t_tot, t_phys, ss, ent.node));
                    }
                    if p_int >= max_x || (cur_depth as usize) >= max_lu {
                        continue;
                    }
                    let ke = searchsorted_i32(&xs_int, p_int);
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
                        let mut new_ko = ent.k_open;
                        while new_ko < c_u && xs_int[new_ko] < np_int + g_min_l {
                            new_ko += 1;
                        }
                        let mut close_cost = 0.0f32;
                        for kk in ent.k_open..new_ko {
                            let s = kk - ent.k_open;
                            if s < MAX_OPEN {
                                tmp_pred.copy_from_slice(&old_carry[s * r_u..(s + 1) * r_u]);
                                if use_g2 {
                                    tmp_g2.copy_from_slice(&old_carry[MAX_OPEN * r_u + s * r_u..MAX_OPEN * r_u + (s + 1) * r_u]);
                                }
                            } else {
                                tmp_pred.fill(0.0);
                                if use_g2 {
                                    tmp_g2.fill(0.0);
                                }
                            }
                            let xi = xs_int[kk] - p_int + x_pad;
                            if xi >= 0 && (xi as usize) < wg_u {
                                let src_off = (ci * wg_u + (xi as usize)) * r_u;
                                let src_a = &sp_y[src_off..src_off + r_u];
                                for r in 0..r_u {
                                    tmp_pred[r] += src_a[r];
                                }
                                if use_g2 {
                                    let src_g = &g2_y[src_off..src_off + r_u];
                                    for r in 0..r_u {
                                        tmp_g2[r] += src_g[r];
                                    }
                                }
                            }
                            let g2_opt = if use_g2 { Some(tmp_g2.as_slice()) } else { None };
                            close_cost += score_col_pred(&obs_view, kk, &tmp_pred, g2_opt, mp);
                        }
                        let u_bonus = match uni_s {
                            Some(u) if lm_weight != 0.0 => -lm_weight * u[ci],
                            _ => 0.0,
                        };
                        let n_phys = ent.closed_phys + close_cost;
                        let n_tot = ent.closed_tot + close_cost + u_bonus;
                        let lb = build_carry_and_lb(
                            &obs_view, &sp_y, &g2_y, wg_u, x_pad, &xs_int, ci, p_int, np_int, ent.k_open, new_ko,
                            old_carry, &mut tmp_carry, use_g2, mp, half_r, bw, open_r,
                        );
                        let skey = n_tot + lb;
                        if can_prune && skey >= best_term + prune_margin {
                            continue;
                        }
                        let nss = if n_sub_u > 0 && ss < n_sub_u && (ci as i32) == sub_s[ss] { ss + 1 } else { ss };
                        let nst = nss * nf + nks;
                        let b_vec = buckets[nb as usize].entry(nst).or_default();
                        if b_vec.len() >= per_state_cap {
                            let mut worst_i = 0usize;
                            let mut worst_k = b_vec[0].sort_key;
                            for (idx, e) in b_vec.iter().enumerate().skip(1) {
                                if e.sort_key > worst_k {
                                    worst_k = e.sort_key;
                                    worst_i = idx;
                                }
                            }
                            if skey >= worst_k {
                                continue;
                            }
                            let c_off = b_vec[worst_i].carry_off;
                            carry_pool[c_off..c_off + c_stride].copy_from_slice(&tmp_carry);
                            let new_node = arena.len() as i32;
                            arena.push(ArenaNode { parent: ent.node, ch: ci as i32, depth: cur_depth + 1 });
                            b_vec[worst_i] = BoxDpEntry {
                                sort_key: skey,
                                closed_tot: n_tot,
                                closed_phys: n_phys,
                                pen: np_x,
                                k_open: new_ko,
                                carry_off: c_off,
                                node: new_node,
                            };
                        } else {
                            let c_off = carry_pool.len();
                            carry_pool.extend_from_slice(&tmp_carry);
                            let new_node = arena.len() as i32;
                            arena.push(ArenaNode { parent: ent.node, ch: ci as i32, depth: cur_depth + 1 });
                            b_vec.push(BoxDpEntry {
                                sort_key: skey,
                                closed_tot: n_tot,
                                closed_phys: n_phys,
                                pen: np_x,
                                k_open: new_ko,
                                carry_off: c_off,
                                node: new_node,
                            });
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

fn score_cjk_box_mean_job(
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
    k_slot: usize,
    g_min_l: i32,
    g_max_r: i32,
) -> (f32, f32) {
    if n_chars == 0 {
        let mut unc = 0.0f32;
        for k in 0..obs.n_cols {
            unc += mp.bg_col_cost(obs, k);
        }
        return (unc, unc);
    }
    let nc = sp.n_c;
    let r_u = obs.n_rows;
    let adv_f = (adv as f64).max(1.0);
    let ys_int: Vec<i32> = ys_rel.iter().map(|&v| sp.base_y - br + v).collect();
    let p_slots: Vec<i32> = (0..n_chars).map(|t| round_even_i32((t as f64) * adv_f)).collect();

    let mut unary_cols: Vec<Vec<(usize, i32)>> = vec![Vec::new(); n_chars];
    let mut pair_cols: Vec<Vec<(usize, i32, i32)>> = vec![Vec::new(); n_chars.saturating_sub(1)];
    let mut unc = 0.0f32;

    for (k, &xr) in xs_rel.iter().enumerate() {
        let xk = sx0 + xr;
        let mut touch: Vec<(usize, i32)> = Vec::new();
        for t in 0..n_chars {
            let dx = xk - p_slots[t];
            if dx >= g_min_l && dx <= g_max_r {
                let xi = dx + sp.x_pad;
                if xi >= 0 && (xi as usize) < sp.w_g {
                    touch.push((t, xi));
                }
            }
        }
        if touch.is_empty() {
            unc += mp.bg_col_cost(obs, k);
        } else if touch.len() == 1 {
            unary_cols[touch[0].0].push((k, touch[0].1));
        } else {
            // Pair adjacent touching slots (if >=3 overlap due to adv < bw, pick closest pair)
            let mut best_i = 0usize;
            if touch.len() > 2 {
                let mut best_dist = i32::MAX;
                for i in 0..(touch.len() - 1) {
                    if touch[i + 1].0 == touch[i].0 + 1 {
                        let d = (xk - p_slots[touch[i].0]).abs() + (xk - p_slots[touch[i + 1].0]).abs();
                        if d < best_dist {
                            best_dist = d;
                            best_i = i;
                        }
                    }
                }
            }
            let (t_l, xi_l) = touch[best_i];
            let (_, xi_r) = touch[best_i + 1];
            if t_l < pair_cols.len() {
                pair_cols[t_l].push((k, xi_l, xi_r));
            } else {
                unary_cols[t_l].push((k, xi_l));
            }
        }
    }

    // Precompute column-wise sprite max for admissible boundary undershoot LB (MODEL_EXACT)
    let use_g2 = mp.model == MODEL_CONTINUOUS_PSF;
    let col_max = if mp.model == MODEL_EXACT {
        let mut cm = vec![0.0f32; sp.w_g * r_u];
        for ci in 0..nc {
            for xi in 0..sp.w_g {
                let dst = &mut cm[xi * r_u..(xi + 1) * r_u];
                for r in 0..r_u {
                    let v = sp.alpha(ci, ys_int[r], xi as i32);
                    if v > dst[r] {
                        dst[r] = v;
                    }
                }
            }
        }
        cm
    } else {
        Vec::new()
    };

    let k_eff = k_slot.clamp(1, nc);
    let mut unary_all: Vec<Vec<f32>> = vec![vec![0.0f32; nc]; n_chars];
    let mut tops: Vec<Vec<usize>> = Vec::with_capacity(n_chars);
    let mut lb_buf = vec![0.0f32; nc];
    let mut idx_buf: Vec<usize> = (0..nc).collect();
    let mut pred_buf = vec![0.0f32; r_u];
    let mut g2_buf = if use_g2 { vec![0.0f32; r_u] } else { Vec::new() };

    for t in 0..n_chars {
        lb_buf.fill(0.0);
        if !unary_cols[t].is_empty() {
            for ci in 0..nc {
                let mut acc = 0.0f32;
                for &(k, xi) in &unary_cols[t] {
                    for r in 0..r_u {
                        pred_buf[r] = sp.alpha(ci, ys_int[r], xi);
                    }
                    let g2_opt = if use_g2 {
                        for r in 0..r_u {
                            g2_buf[r] = sp.g2(ci, ys_int[r], xi);
                        }
                        Some(g2_buf.as_slice())
                    } else {
                        None
                    };
                    acc += score_col_pred(obs, k, &pred_buf, g2_opt, mp);
                }
                unary_all[t][ci] = acc;
                lb_buf[ci] = acc;
            }
        }
        if mp.model == MODEL_EXACT {
            if t > 0 {
                for &(k, xi_l, xi_r) in &pair_cols[t - 1] {
                    let max_other = &col_max[(xi_l as usize) * r_u..((xi_l as usize) + 1) * r_u];
                    for ci in 0..nc {
                        let mut acc = 0.0f32;
                        for r in 0..r_u {
                            let v = sp.alpha(ci, ys_int[r], xi_r);
                            let mo = max_other[r];
                            for m in 0..obs.m_frames {
                                let o = obs.get(m, r, k);
                                let over = (v - o).max(0.0);
                                let under = (o - v - mo).max(0.0);
                                acc += over * over + under * under;
                            }
                        }
                        lb_buf[ci] += acc;
                    }
                }
            }
            if t + 1 < n_chars {
                for &(k, xi_l, xi_r) in &pair_cols[t] {
                    let max_other = &col_max[(xi_r as usize) * r_u..((xi_r as usize) + 1) * r_u];
                    for ci in 0..nc {
                        let mut acc = 0.0f32;
                        for r in 0..r_u {
                            let v = sp.alpha(ci, ys_int[r], xi_l);
                            let mo = max_other[r];
                            for m in 0..obs.m_frames {
                                let o = obs.get(m, r, k);
                                let over = (v - o).max(0.0);
                                let under = (o - v - mo).max(0.0);
                                acc += over * over + under * under;
                            }
                        }
                        lb_buf[ci] += acc;
                    }
                }
            }
        }
        idx_buf.clear();
        idx_buf.extend(0..nc);
        idx_buf.sort_by(|&a, &b| lb_buf[a].partial_cmp(&lb_buf[b]).unwrap_or(std::cmp::Ordering::Equal));
        tops.push(idx_buf[..k_eff].to_vec());
    }

    let mut dp: Vec<f32> = tops[0].iter().map(|&ci| unary_all[0][ci]).collect();
    for t in 0..(n_chars - 1) {
        let mut nxt = vec![INF_COST; k_eff];
        let pcols = &pair_cols[t];
        for (jr, &cr) in tops[t + 1].iter().enumerate() {
            let ur = unary_all[t + 1][cr];
            let mut best = INF_COST;
            for (jl, &cl) in tops[t].iter().enumerate() {
                let mut pw = 0.0f32;
                for &(k, xi_l, xi_r) in pcols {
                    for r in 0..r_u {
                        pred_buf[r] = sp.alpha(cl, ys_int[r], xi_l) + sp.alpha(cr, ys_int[r], xi_r);
                    }
                    let g2_opt = if use_g2 {
                        for r in 0..r_u {
                            g2_buf[r] = sp.g2(cl, ys_int[r], xi_l) + sp.g2(cr, ys_int[r], xi_r);
                        }
                        Some(g2_buf.as_slice())
                    } else {
                        None
                    };
                    pw += score_col_pred(obs, k, &pred_buf, g2_opt, mp);
                }
                let val = dp[jl] + pw + ur;
                if val < best {
                    best = val;
                }
            }
            nxt[jr] = best;
        }
        dp = nxt;
    }
    let mut best_v = INF_COST;
    for &v in &dp {
        if v < best_v {
            best_v = v;
        }
    }
    (unc + best_v + pen_n * (n_chars as f32), unc)
}

#[no_mangle]
pub extern "C" fn unmosaic_cjk_box_mean_batch(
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
    box_mean_w: i32,
    k_slot: i32,
    max_threads: i32,
    out_totals: *mut f32,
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
        let (g_min_l, g_max_r) = find_sprite_x_bounds(&sp_view, box_mean_w.max(1));
        let k_s = k_slot.max(1) as usize;

        if nj == 1 {
            let (tot, unc) = score_cjk_box_mean_job(
                &obs_view, &sp_view, xr, yr, adv, sx_s[0], br_s[0],
                nc_jobs[0].max(0) as usize, mp, pen_n, k_s, g_min_l, g_max_r,
            );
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
                        let (tot, _) = score_cjk_box_mean_job(
                            obs_ref, sp_ref, xr, yr, adv, sx_s[ji], br_s[ji],
                            nc_jobs[ji].max(0) as usize, mp, pen_n, k_s, g_min_l, g_max_r,
                        );
                        *dst = tot;
                    }
                });
            }
        });
        0
    }));
    res.unwrap_or(-99)
}

struct TrieView<'a> {
    edge_off: &'a [i32],
    edge_ch: &'a [i32],
    edge_to: &'a [i32],
    word_cost: &'a [f32],
    min_cost: &'a [f32],
    n_nodes: usize,
    space_id: i32,
}

#[derive(Clone, Copy)]
struct TrieBoxEntry {
    sort_key: f32,
    closed_tot: f32,
    closed_phys: f32,
    pen: f64,
    k_open: usize,
    carry_off: usize,
    trie_u: usize,
    lead_sp: u8,
    depth: u16,
    node: i32,
}

#[derive(Clone, Copy)]
struct TriePtEntry {
    tot: f32,
    phys: f32,
    pen: f64,
    prev_p: i32,
    trie_u: usize,
    lead_sp: u8,
    depth: u16,
    node: i32,
}

#[inline]
fn find_last_active_col(obs: &ObsView, thr: f32) -> usize {
    for k in (0..obs.n_cols).rev() {
        for m in 0..obs.m_frames {
            for r in 0..obs.n_rows {
                if obs.get(m, r, k) > thr {
                    return k;
                }
            }
        }
    }
    obs.n_cols.saturating_sub(2)
}

#[allow(clippy::too_many_arguments)]
fn solve_dp_trie_box_mean(
    obs: &ObsView,
    sp: &SpriteView,
    xr: &[i32],
    yr: &[i32],
    adv_s: &[f32],
    sx0: i32,
    br: i32,
    mp: ModelParams,
    q: i32,
    open_right: bool,
    pref_s: &[i32],
    suff_s: &[i32],
    trie: &TrieView,
    lm_scale: f32,
    bw: i32,
    beam_k: usize,
    max_len: usize,
    record_paths: bool,
) -> (f32, Vec<(f32, f32, Vec<i32>)>) {
    let r_u = obs.n_rows;
    let c_u = obs.n_cols;
    let wg_u = sp.w_g;
    let bw = bw.max(1);
    let half_l = bw / 2;
    let half_r = bw - 1 - half_l;
    let (g_min_l, _) = find_sprite_x_bounds(sp, bw);
    let xs_int: Vec<i32> = xr.iter().map(|&v| sx0 + v).collect();
    let ys_int: Vec<i32> = yr.iter().map(|&v| sp.base_y - br + v).collect();
    let mut cum_bg = Vec::with_capacity(c_u + 1);
    cum_bg.push(0.0f32);
    let mut run = 0.0f32;
    for k in 0..c_u {
        run += mp.bg_col_cost(obs, k);
        cum_bg.push(run);
    }
    let k0_init = searchsorted_i32(&xs_int, g_min_l);
    let init_cost = cum_bg[k0_init];
    let mut max_adv_f = 1.0f64;
    for &a in adv_s {
        max_adv_f = max_adv_f.max((a as f64).max(1.0));
    }
    let last_x = *xs_int.last().unwrap_or(&0);
    let max_x = if open_right { (last_x + 1).max(1) } else { (last_x + half_l + 1).max(1) };
    let last_act_k = find_last_active_col(obs, 0.04);
    let min_end = if open_right {
        (last_x as f64) + 0.5
    } else if c_u >= 2 {
        1.0f64.max((xs_int[last_act_k] - half_l - 1) as f64)
    } else {
        1.0
    };
    let q = q.max(1);
    let use_g2 = mp.model == MODEL_CONTINUOUS_PSF;
    let c_stride = if use_g2 { 2 * MAX_OPEN * r_u } else { MAX_OPEN * r_u };
    let (sp_y, g2_y) = build_sp_y(sp, &ys_int, use_g2);
    let max_b = ((max_x as f64) * (q as f64)).ceil() as usize + ((max_adv_f * (q as f64)).ceil() as usize).max(12) + 8;
    let raw_cap = (beam_k * 2).max(32);
    let prune_margin = if record_paths { 0.5f32 } else { 0.0f32 };
    let can_prune = mp.model == MODEL_EXACT && suff_s.is_empty();

    let need_arena = record_paths || !pref_s.is_empty() || !suff_s.is_empty();
    let mut arena: Vec<ArenaNode> = if need_arena { Vec::with_capacity(4096) } else { Vec::new() };
    let mut carry_pool: Vec<f32> = vec![0.0f32; c_stride];
    let mut buckets: Vec<Vec<TrieBoxEntry>> = (0..=max_b).map(|_| Vec::new()).collect();
    buckets[0].push(TrieBoxEntry {
        sort_key: init_cost,
        closed_tot: init_cost,
        closed_phys: init_cost,
        pen: 0.0,
        k_open: k0_init,
        carry_off: 0,
        trie_u: 0,
        lead_sp: 0,
        depth: 0,
        node: -1,
    });
    let mut node_cnt: Vec<u16> = vec![0u16; trie.n_nodes];
    let mut touched: Vec<usize> = Vec::with_capacity(beam_k * 2);
    let mut kept: Vec<TrieBoxEntry> = Vec::with_capacity(beam_k);
    let mut term_paths: Vec<(f32, f32, i32)> = Vec::new();
    let mut best_term = INF_COST;

    let mut tmp_pred = vec![0.0f32; r_u];
    let mut tmp_g2 = if use_g2 { vec![0.0f32; r_u] } else { Vec::new() };
    let mut tmp_carry = vec![0.0f32; c_stride];
    let mut cur_carry = vec![0.0f32; c_stride];

    for b in 0..max_b {
        let mut ents = std::mem::take(&mut buckets[b]);
        if ents.is_empty() {
            continue;
        }
        ents.sort_by(|a, b| {
            a.sort_key
                .partial_cmp(&b.sort_key)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.trie_u.cmp(&b.trie_u))
                .then_with(|| a.pen.partial_cmp(&b.pen).unwrap_or(std::cmp::Ordering::Equal))
        });
        kept.clear();
        for ent in ents {
            if can_prune && ent.sort_key >= best_term + prune_margin {
                break;
            }
            let u = ent.trie_u;
            let cap_u = if u == 0 { 4u16 } else { 2u16 };
            if node_cnt[u] == 0 {
                touched.push(u);
            }
            if node_cnt[u] < cap_u {
                node_cnt[u] += 1;
                kept.push(ent);
                if kept.len() >= beam_k {
                    break;
                }
            }
        }
        for &u in &touched {
            node_cnt[u] = 0;
        }
        touched.clear();

        for ent in &kept {
            if can_prune && ent.sort_key >= best_term + prune_margin {
                continue;
            }
            let u = ent.trie_u;
            let p_int = round_even_i32(ent.pen);
            let cur_depth = ent.depth as usize;
            cur_carry.copy_from_slice(&carry_pool[ent.carry_off..ent.carry_off + c_stride]);
            let old_carry = &cur_carry[..];
            let is_word_end = u > 0 && trie.word_cost[u] >= 0.0;
            if is_word_end
                && ent.lead_sp != 5
                && ent.pen >= min_end
                && cur_depth >= pref_s.len()
                && (suff_s.is_empty() || matches_suffix(&arena, ent.node, suff_s))
            {
                let tail = flush_open_cols(obs, ent.k_open, old_carry, &cum_bg, use_g2, mp, open_right);
                let end_lm = lm_scale * (trie.word_cost[u] - trie.min_cost[u]).max(0.0);
                let t_tot = ent.closed_tot + tail + end_lm;
                let t_phys = ent.closed_phys + tail;
                if t_tot < best_term {
                    best_term = t_tot;
                }
                if record_paths {
                    term_paths.push((t_tot, t_phys, ent.node));
                }
            }
            if p_int >= max_x || cur_depth >= max_len {
                continue;
            }

            let e0 = trie.edge_off[u] as usize;
            let e1 = trie.edge_off[u + 1] as usize;
            let allow_sp_word = is_word_end && ent.lead_sp != 5 && trie.space_id >= 0 && (trie.space_id as usize) < sp.n_c;
            let allow_sp_lead = u == 0 && ent.lead_sp == 0 && cur_depth == 0 && trie.space_id >= 0 && (trie.space_id as usize) < sp.n_c;
            let n_extra = (allow_sp_word as usize) + (allow_sp_lead as usize);
            let n_trans = (e1 - e0) + n_extra;
            for ti in 0..n_trans {
                let (ci, v, dlm, n_lead): (usize, usize, f32, u8) = if ti < (e1 - e0) {
                    let ei = e0 + ti;
                    let ch_i = trie.edge_ch[ei];
                    if ch_i < 0 || (ch_i as usize) >= sp.n_c {
                        continue;
                    }
                    let vu = trie.edge_to[ei] as usize;
                    let d = if u == 0 {
                        trie.min_cost[vu]
                    } else {
                        (trie.min_cost[vu] - trie.min_cost[u]).max(0.0)
                    };
                    let nl = if u == 0 { if ent.lead_sp == 4 { 5 } else { 3 } } else { 2 };
                    (ch_i as usize, vu, lm_scale * d, nl)
                } else if allow_sp_word && ti == (e1 - e0) {
                    let d = (trie.word_cost[u] - trie.min_cost[u]).max(0.0);
                    let nl = if ent.lead_sp == 3 { 4 } else { 2 };
                    (trie.space_id as usize, 0, lm_scale * d, nl)
                } else {
                    (trie.space_id as usize, 0, lm_scale * 1.0, 1)
                };
                if cur_depth < pref_s.len() && (ci as i32) != pref_s[cur_depth] {
                    continue;
                }
                let np_x = ent.pen + (adv_s[ci] as f64).max(1.0);
                let nb = round_even_i32(np_x * (q as f64));
                if nb < 0 || (nb as usize) > max_b {
                    continue;
                }
                let np_int = round_even_i32(np_x);
                let mut new_ko = ent.k_open;
                while new_ko < c_u && xs_int[new_ko] < np_int + g_min_l {
                    new_ko += 1;
                }
                let mut close_cost = 0.0f32;
                for kk in ent.k_open..new_ko {
                    let s = kk - ent.k_open;
                    if s < MAX_OPEN {
                        tmp_pred.copy_from_slice(&old_carry[s * r_u..(s + 1) * r_u]);
                        if use_g2 {
                            tmp_g2.copy_from_slice(&old_carry[MAX_OPEN * r_u + s * r_u..MAX_OPEN * r_u + (s + 1) * r_u]);
                        }
                    } else {
                        tmp_pred.fill(0.0);
                        if use_g2 {
                            tmp_g2.fill(0.0);
                        }
                    }
                    let xi = xs_int[kk] - p_int + sp.x_pad;
                    if xi >= 0 && (xi as usize) < wg_u {
                        let src_off = (ci * wg_u + (xi as usize)) * r_u;
                        let src_a = &sp_y[src_off..src_off + r_u];
                        for r in 0..r_u {
                            tmp_pred[r] += src_a[r];
                        }
                        if use_g2 {
                            let src_g = &g2_y[src_off..src_off + r_u];
                            for r in 0..r_u {
                                tmp_g2[r] += src_g[r];
                            }
                        }
                    }
                    let g2_opt = if use_g2 { Some(tmp_g2.as_slice()) } else { None };
                    close_cost += score_col_pred(obs, kk, &tmp_pred, g2_opt, mp);
                }
                let n_phys = ent.closed_phys + close_cost;
                let n_tot = ent.closed_tot + close_cost + dlm;
                let lb = build_carry_and_lb(
                    obs, &sp_y, &g2_y, wg_u, sp.x_pad, &xs_int, ci, p_int, np_int, ent.k_open, new_ko,
                    old_carry, &mut tmp_carry, use_g2, mp, half_r, bw, open_right,
                );
                let skey = n_tot + lb;
                if can_prune && skey >= best_term + prune_margin {
                    continue;
                }
                let b_vec = &mut buckets[nb as usize];
                if b_vec.len() >= raw_cap {
                    let mut worst_i = 0usize;
                    let mut worst_k = b_vec[0].sort_key;
                    for (idx, e) in b_vec.iter().enumerate().skip(1) {
                        if e.sort_key > worst_k {
                            worst_k = e.sort_key;
                            worst_i = idx;
                        }
                    }
                    if skey >= worst_k {
                        continue;
                    }
                    let c_off = b_vec[worst_i].carry_off;
                    carry_pool[c_off..c_off + c_stride].copy_from_slice(&tmp_carry);
                    let new_node = if need_arena {
                        let nn = arena.len() as i32;
                        arena.push(ArenaNode { parent: ent.node, ch: ci as i32, depth: (cur_depth + 1) as i32 });
                        nn
                    } else {
                        -1
                    };
                    b_vec[worst_i] = TrieBoxEntry {
                        sort_key: skey,
                        closed_tot: n_tot,
                        closed_phys: n_phys,
                        pen: np_x,
                        k_open: new_ko,
                        carry_off: c_off,
                        trie_u: v,
                        lead_sp: n_lead,
                        depth: ent.depth.saturating_add(1),
                        node: new_node,
                    };
                } else {
                    let c_off = carry_pool.len();
                    carry_pool.extend_from_slice(&tmp_carry);
                    let new_node = if need_arena {
                        let nn = arena.len() as i32;
                        arena.push(ArenaNode { parent: ent.node, ch: ci as i32, depth: (cur_depth + 1) as i32 });
                        nn
                    } else {
                        -1
                    };
                    b_vec.push(TrieBoxEntry {
                        sort_key: skey,
                        closed_tot: n_tot,
                        closed_phys: n_phys,
                        pen: np_x,
                        k_open: new_ko,
                        carry_off: c_off,
                        trie_u: v,
                        lead_sp: n_lead,
                        depth: ent.depth.saturating_add(1),
                        node: new_node,
                    });
                }
            }
        }
    }

    if !record_paths {
        return (best_term, Vec::new());
    }
    term_paths.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let out = term_paths
        .into_iter()
        .map(|(t, p, node)| (t, p, reconstruct_seq(&arena, node)))
        .collect();
    (best_term, out)
}

#[allow(clippy::too_many_arguments)]
fn solve_dp_trie_point(
    obs: &ObsView,
    sp: &SpriteView,
    xr: &[i32],
    yr: &[i32],
    adv_s: &[f32],
    sx0: i32,
    br: i32,
    mp: ModelParams,
    q: i32,
    open_right: bool,
    pref_s: &[i32],
    suff_s: &[i32],
    trie: &TrieView,
    lm_scale: f32,
    beam_k: usize,
    max_len: usize,
    record_paths: bool,
) -> (f32, Vec<(f32, f32, Vec<i32>)>) {
    let Some(mut gc) = build_grid_context(obs, xr, yr, adv_s, sp.base_y, sx0, br, mp, open_right) else {
        return (INF_COST, Vec::new());
    };
    if !open_right && obs.n_cols >= 2 {
        let last_act_k = find_last_active_col(obs, 0.04);
        let end_pad = if mp.model == MODEL_GMM_EXACT { mp.pert_r.max(2) } else { 2 };
        let mean_adv: f64 = adv_s.iter().map(|&a| (a as f64).max(1.0)).sum::<f64>() / (adv_s.len().max(1) as f64);
        gc.min_end = (0.5 * mean_adv).max((gc.xs_int[last_act_k] - end_pad) as f64);
    }
    let q = q.max(1);
    let c_u = obs.n_cols;
    let r_u = obs.n_rows;
    let nc_u = sp.n_c;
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
            for ci in 0..nc_u {
                let x_end = (p_int as i32 + gc.adv_i[ci] + delta).max(0) as usize;
                let k1 = gc.k_of_x[x_end.min(gc.k_of_x.len() - 1)];
                if k1 <= k0 {
                    continue;
                }
                let mut acc = 0.0f32;
                for ka in k0..k1 {
                    let xi = gc.xs_int[ka] - (p_int as i32) + sp.x_pad;
                    for ri in 0..r_u {
                        acc += mp.cell_cost(obs, sp, ci, gc.ys_int[ri], xi, ri, ka, &mut d2_buf);
                    }
                }
                cost_mat[delta_idx * stride_d + p_int * nc_u + ci] = acc;
            }
        }
    }

    let raw_cap = (beam_k * 2).max(32);
    let need_arena = record_paths || !pref_s.is_empty() || !suff_s.is_empty() || (mp.model == MODEL_GMM_EXACT && mp.pert_r > 0);
    let mut arena: Vec<ArenaNode> = if need_arena { Vec::with_capacity(4096) } else { Vec::new() };
    let mut buckets: Vec<Vec<TriePtEntry>> = (0..=max_b).map(|_| Vec::new()).collect();
    buckets[0].push(TriePtEntry {
        tot: gc.init_cost,
        phys: gc.init_cost,
        pen: 0.0,
        prev_p: 0,
        trie_u: 0,
        lead_sp: 0,
        depth: 0,
        node: -1,
    });
    let mut node_cnt: Vec<u16> = vec![0u16; trie.n_nodes];
    let mut touched: Vec<usize> = Vec::with_capacity(beam_k * 2);
    let mut kept: Vec<TriePtEntry> = Vec::with_capacity(beam_k);
    let mut term_paths: Vec<(f32, f32, i32)> = Vec::new();
    let mut best_term = INF_COST;
    let can_prune = mp.model == MODEL_EXACT && suff_s.is_empty();
    let prune_margin = if record_paths { 0.5f32 } else { 0.0f32 };

    for b in 0..max_b {
        let mut ents = std::mem::take(&mut buckets[b]);
        if ents.is_empty() {
            continue;
        }
        ents.sort_by(|a, b| {
            a.tot
                .partial_cmp(&b.tot)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.trie_u.cmp(&b.trie_u))
                .then_with(|| a.pen.partial_cmp(&b.pen).unwrap_or(std::cmp::Ordering::Equal))
        });
        kept.clear();
        for ent in ents {
            if can_prune && ent.tot >= best_term + prune_margin {
                break;
            }
            let u = ent.trie_u;
            let cap_u = if u == 0 { 4u16 } else { 2u16 };
            if node_cnt[u] == 0 {
                touched.push(u);
            }
            if node_cnt[u] < cap_u {
                node_cnt[u] += 1;
                kept.push(ent);
                if kept.len() >= beam_k {
                    break;
                }
            }
        }
        for &u in &touched {
            node_cnt[u] = 0;
        }
        touched.clear();

        for ent in &kept {
            if can_prune && ent.tot >= best_term + prune_margin {
                continue;
            }
            let u = ent.trie_u;
            let p_int = round_even_i32(ent.pen);
            let p_u = p_int.max(0) as usize;
            let ke = gc.k_of_x[p_u.min(gc.k_of_x.len() - 1)];
            let cur_depth = ent.depth as usize;
            let is_word_end = u > 0 && trie.word_cost[u] >= 0.0;
            if is_word_end
                && ent.lead_sp != 5
                && ent.pen >= gc.min_end
                && cur_depth >= pref_s.len()
                && (suff_s.is_empty() || matches_suffix(&arena, ent.node, suff_s))
            {
                let last_ci = if need_arena && ent.node >= 0 { arena[ent.node as usize].ch } else { -1 };
                let tail = if mp.model == MODEL_GMM_EXACT && mp.pert_r > 0 && last_ci >= 0 {
                    let ke_bg = searchsorted_i32(&gc.xs_int, p_int + mp.pert_r + 1).max(ke).min(c_u);
                    let mut t_acc = gc.cum_bg[c_u] - gc.cum_bg[ke_bg];
                    for ka in ke..ke_bg {
                        let xi = gc.xs_int[ka] - ent.prev_p + sp.x_pad;
                        for ri in 0..r_u {
                            t_acc += mp.cell_cost(obs, sp, last_ci as usize, gc.ys_int[ri], xi, ri, ka, &mut d2_buf);
                        }
                    }
                    t_acc
                } else {
                    gc.cum_bg[c_u] - gc.cum_bg[ke]
                };
                let end_lm = lm_scale * (trie.word_cost[u] - trie.min_cost[u]).max(0.0);
                let t_tot = ent.tot + tail + end_lm;
                let t_phys = ent.phys + tail;
                if t_tot < best_term {
                    best_term = t_tot;
                }
                if record_paths {
                    term_paths.push((t_tot, t_phys, ent.node));
                }
            }
            if p_int >= gc.max_x || p_u > max_x_u || cur_depth >= max_len {
                continue;
            }
            let e0 = trie.edge_off[u] as usize;
            let e1 = trie.edge_off[u + 1] as usize;
            let allow_sp_word = is_word_end && ent.lead_sp != 5 && trie.space_id >= 0 && (trie.space_id as usize) < nc_u;
            let allow_sp_lead = u == 0 && ent.lead_sp == 0 && cur_depth == 0 && trie.space_id >= 0 && (trie.space_id as usize) < nc_u;
            let n_extra = (allow_sp_word as usize) + (allow_sp_lead as usize);
            let n_trans = (e1 - e0) + n_extra;
            for ti in 0..n_trans {
                let (ci, v, dlm, n_lead): (usize, usize, f32, u8) = if ti < (e1 - e0) {
                    let ei = e0 + ti;
                    let ch_i = trie.edge_ch[ei];
                    if ch_i < 0 || (ch_i as usize) >= nc_u {
                        continue;
                    }
                    let vu = trie.edge_to[ei] as usize;
                    let d = if u == 0 {
                        trie.min_cost[vu]
                    } else {
                        (trie.min_cost[vu] - trie.min_cost[u]).max(0.0)
                    };
                    let nl = if u == 0 { if ent.lead_sp == 4 { 5 } else { 3 } } else { 2 };
                    (ch_i as usize, vu, lm_scale * d, nl)
                } else if allow_sp_word && ti == (e1 - e0) {
                    let d = (trie.word_cost[u] - trie.min_cost[u]).max(0.0);
                    let nl = if ent.lead_sp == 3 { 4 } else { 2 };
                    (trie.space_id as usize, 0, lm_scale * d, nl)
                } else {
                    (trie.space_id as usize, 0, lm_scale * 1.0, 1)
                };
                if cur_depth < pref_s.len() && (ci as i32) != pref_s[cur_depth] {
                    continue;
                }
                let np_x = ent.pen + (adv_s[ci] as f64).max(1.0);
                let nb = round_even_i32(np_x * (q as f64));
                if nb < 0 || (nb as usize) > max_b {
                    continue;
                }
                let np_int = round_even_i32(np_x);
                let d_idx = (np_int - p_int - gc.adv_i[ci] + 1).clamp(0, 2) as usize;
                let step_phys = cost_mat[d_idx * stride_d + p_u * nc_u + ci];
                let nphys = ent.phys + step_phys;
                let ntot = ent.tot + step_phys + dlm;
                if can_prune && ntot >= best_term + prune_margin {
                    continue;
                }
                let b_vec = &mut buckets[nb as usize];
                if b_vec.len() >= raw_cap {
                    let mut worst_i = 0usize;
                    let mut worst_t = b_vec[0].tot;
                    for (idx, e) in b_vec.iter().enumerate().skip(1) {
                        if e.tot > worst_t {
                            worst_t = e.tot;
                            worst_i = idx;
                        }
                    }
                    if ntot >= worst_t {
                        continue;
                    }
                    let new_node = if need_arena {
                        let nn = arena.len() as i32;
                        arena.push(ArenaNode { parent: ent.node, ch: ci as i32, depth: (cur_depth + 1) as i32 });
                        nn
                    } else {
                        -1
                    };
                    b_vec[worst_i] = TriePtEntry {
                        tot: ntot,
                        phys: nphys,
                        pen: np_x,
                        prev_p: p_int,
                        trie_u: v,
                        lead_sp: n_lead,
                        depth: ent.depth.saturating_add(1),
                        node: new_node,
                    };
                } else {
                    let new_node = if need_arena {
                        let nn = arena.len() as i32;
                        arena.push(ArenaNode { parent: ent.node, ch: ci as i32, depth: (cur_depth + 1) as i32 });
                        nn
                    } else {
                        -1
                    };
                    b_vec.push(TriePtEntry {
                        tot: ntot,
                        phys: nphys,
                        pen: np_x,
                        prev_p: p_int,
                        trie_u: v,
                        lead_sp: n_lead,
                        depth: ent.depth.saturating_add(1),
                        node: new_node,
                    });
                }
            }
        }
    }

    if !record_paths {
        return (best_term, Vec::new());
    }
    term_paths.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let out = term_paths
        .into_iter()
        .map(|(t, p, node)| (t, p, reconstruct_seq(&arena, node)))
        .collect();
    (best_term, out)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_trie_batch_score(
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
    sx_list: *const i32,
    br_list: *const i32,
    n_pairs: i32,
    model: i32,
    pert_r: i32,
    sigma_obs: f32,
    sigma_pos: f32,
    q: i32,
    open_right: i32,
    trie_edge_off: *const i32,
    trie_edge_ch: *const i32,
    trie_edge_to: *const i32,
    trie_word_cost: *const f32,
    trie_min_cost: *const f32,
    trie_n_nodes: i32,
    trie_n_edges: i32,
    space_id: i32,
    lm_scale: f32,
    box_mean_w: i32,
    beam_k: i32,
    max_threads: i32,
    out_scores: *mut f32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n_pairs <= 0 {
            return 0;
        }
        if obs_stack.is_null()
            || xs_rel.is_null()
            || ys_rel.is_null()
            || sprites.is_null()
            || advances.is_null()
            || sx_list.is_null()
            || br_list.is_null()
            || trie_edge_off.is_null()
            || trie_word_cost.is_null()
            || trie_min_cost.is_null()
            || out_scores.is_null()
        {
            return -1;
        }
        if trie_n_edges > 0 && (trie_edge_ch.is_null() || trie_edge_to.is_null()) {
            return -1;
        }
        if trie_n_nodes <= 0 || m_frames <= 0 || n_rows <= 0 || n_cols <= 0 || n_c <= 0 || h_g <= 0 || w_g <= 0 {
            let out_s = unsafe { slice::from_raw_parts_mut(out_scores, n_pairs as usize) };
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
        let np_u = n_pairs as usize;
        let tn_u = trie_n_nodes as usize;
        let te_u = trie_n_edges.max(0) as usize;

        let obs_s = unsafe { slice::from_raw_parts(obs_stack, m_u * r_u * c_u) };
        let xr = unsafe { slice::from_raw_parts(xs_rel, c_u) };
        let yr = unsafe { slice::from_raw_parts(ys_rel, r_u) };
        let sp_s = unsafe { slice::from_raw_parts(sprites, nc_u * hg_u * wg_u) };
        let g2_s = if grad2.is_null() { None } else { Some(unsafe { slice::from_raw_parts(grad2, nc_u * hg_u * wg_u) }) };
        let adv_s = unsafe { slice::from_raw_parts(advances, nc_u) };
        let sxs = unsafe { slice::from_raw_parts(sx_list, np_u) };
        let brs = unsafe { slice::from_raw_parts(br_list, np_u) };
        let e_off = unsafe { slice::from_raw_parts(trie_edge_off, tn_u + 1) };
        let e_ch = if te_u > 0 { unsafe { slice::from_raw_parts(trie_edge_ch, te_u) } } else { &[] };
        let e_to = if te_u > 0 { unsafe { slice::from_raw_parts(trie_edge_to, te_u) } } else { &[] };
        let w_cost = unsafe { slice::from_raw_parts(trie_word_cost, tn_u) };
        let m_cost = unsafe { slice::from_raw_parts(trie_min_cost, tn_u) };
        let out_s = unsafe { slice::from_raw_parts_mut(out_scores, np_u) };

        let obs_view = ObsView { data: obs_s, m_frames: m_u, n_rows: r_u, n_cols: c_u };
        let sp_view = SpriteView { sprites: sp_s, grad2: g2_s, n_c: nc_u, h_g: hg_u, w_g: wg_u, base_y, x_pad };
        let trie_view = TrieView { edge_off: e_off, edge_ch: e_ch, edge_to: e_to, word_cost: w_cost, min_cost: m_cost, n_nodes: tn_u, space_id };
        let mp = ModelParams::new(model, pert_r, sigma_obs, sigma_pos);
        let open_r = open_right != 0;
        let bk = beam_k.max(8) as usize;
        let max_l = (c_u * 3).max(32);

        let threads = (max_threads.clamp(1, 12) as usize).min(np_u);
        if threads <= 1 {
            for i in 0..np_u {
                let (val, _) = if box_mean_w > 0 {
                    solve_dp_trie_box_mean(&obs_view, &sp_view, xr, yr, adv_s, sxs[i], brs[i], mp, q, open_r, &[], &[], &trie_view, lm_scale, box_mean_w, bk, max_l, false)
                } else {
                    solve_dp_trie_point(&obs_view, &sp_view, xr, yr, adv_s, sxs[i], brs[i], mp, q, open_r, &[], &[], &trie_view, lm_scale, bk, max_l, false)
                };
                out_s[i] = val;
            }
            return 0;
        }
        let chunk = (np_u + threads - 1) / threads;
        thread::scope(|s| {
            for (ti, out_chunk) in out_s.chunks_mut(chunk).enumerate() {
                let start = ti * chunk;
                let obs_ref = &obs_view;
                let sp_ref = &sp_view;
                let trie_ref = &trie_view;
                s.spawn(move || {
                    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                        let ji = start + local_i;
                        let (val, _) = if box_mean_w > 0 {
                            solve_dp_trie_box_mean(obs_ref, sp_ref, xr, yr, adv_s, sxs[ji], brs[ji], mp, q, open_r, &[], &[], trie_ref, lm_scale, box_mean_w, bk, max_l, false)
                        } else {
                            solve_dp_trie_point(obs_ref, sp_ref, xr, yr, adv_s, sxs[ji], brs[ji], mp, q, open_r, &[], &[], trie_ref, lm_scale, bk, max_l, false)
                        };
                        *dst = val;
                    }
                });
            }
        });
        0
    }));
    res.unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_trie_variable_width(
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
    prefix_ids: *const i32,
    n_prefix: i32,
    suffix_ids: *const i32,
    n_suffix: i32,
    trie_edge_off: *const i32,
    trie_edge_ch: *const i32,
    trie_edge_to: *const i32,
    trie_word_cost: *const f32,
    trie_min_cost: *const f32,
    trie_n_nodes: i32,
    trie_n_edges: i32,
    space_id: i32,
    lm_scale: f32,
    box_mean_w: i32,
    beam_k: i32,
    top_k: i32,
    max_len: i32,
    out_seqs: *mut i32,
    out_lens: *mut i32,
    out_phys_costs: *mut f32,
    out_tot_costs: *mut f32,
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
            || trie_edge_off.is_null()
            || trie_word_cost.is_null()
            || trie_min_cost.is_null()
            || out_seqs.is_null()
            || out_lens.is_null()
            || out_phys_costs.is_null()
            || out_tot_costs.is_null()
        {
            return -1;
        }
        if trie_n_edges > 0 && (trie_edge_ch.is_null() || trie_edge_to.is_null()) {
            return -1;
        }
        if trie_n_nodes <= 0 || m_frames <= 0 || n_rows <= 0 || n_cols <= 0 || n_c <= 0 || h_g <= 0 || w_g <= 0 {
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
        let tn_u = trie_n_nodes as usize;
        let te_u = trie_n_edges.max(0) as usize;
        let top_ku = top_k as usize;
        let max_lu = max_len as usize;

        let obs_s = unsafe { slice::from_raw_parts(obs_stack, m_u * r_u * c_u) };
        let xr = unsafe { slice::from_raw_parts(xs_rel, c_u) };
        let yr = unsafe { slice::from_raw_parts(ys_rel, r_u) };
        let sp_s = unsafe { slice::from_raw_parts(sprites, nc_u * hg_u * wg_u) };
        let g2_s = if grad2.is_null() { None } else { Some(unsafe { slice::from_raw_parts(grad2, nc_u * hg_u * wg_u) }) };
        let adv_s = unsafe { slice::from_raw_parts(advances, nc_u) };
        let pref_s = if n_prefix > 0 && !prefix_ids.is_null() { unsafe { slice::from_raw_parts(prefix_ids, n_prefix as usize) } } else { &[] };
        let suff_s = if n_suffix > 0 && !suffix_ids.is_null() { unsafe { slice::from_raw_parts(suffix_ids, n_suffix as usize) } } else { &[] };
        let e_off = unsafe { slice::from_raw_parts(trie_edge_off, tn_u + 1) };
        let e_ch = if te_u > 0 { unsafe { slice::from_raw_parts(trie_edge_ch, te_u) } } else { &[] };
        let e_to = if te_u > 0 { unsafe { slice::from_raw_parts(trie_edge_to, te_u) } } else { &[] };
        let w_cost = unsafe { slice::from_raw_parts(trie_word_cost, tn_u) };
        let m_cost = unsafe { slice::from_raw_parts(trie_min_cost, tn_u) };

        let obs_view = ObsView { data: obs_s, m_frames: m_u, n_rows: r_u, n_cols: c_u };
        let sp_view = SpriteView { sprites: sp_s, grad2: g2_s, n_c: nc_u, h_g: hg_u, w_g: wg_u, base_y, x_pad };
        let trie_view = TrieView { edge_off: e_off, edge_ch: e_ch, edge_to: e_to, word_cost: w_cost, min_cost: m_cost, n_nodes: tn_u, space_id };
        let mp = ModelParams::new(model, pert_r, sigma_obs, sigma_pos);
        let open_r = open_right != 0;
        let bk = beam_k.max(8) as usize;

        let (_, paths) = if box_mean_w > 0 {
            solve_dp_trie_box_mean(&obs_view, &sp_view, xr, yr, adv_s, sx0, br, mp, q, open_r, pref_s, suff_s, &trie_view, lm_scale, box_mean_w, bk, max_lu, true)
        } else {
            solve_dp_trie_point(&obs_view, &sp_view, xr, yr, adv_s, sx0, br, mp, q, open_r, pref_s, suff_s, &trie_view, lm_scale, bk, max_lu, true)
        };

        let out_seqs_s = unsafe { slice::from_raw_parts_mut(out_seqs, top_ku * max_lu) };
        out_seqs_s.fill(-1);
        let out_lens_s = unsafe { slice::from_raw_parts_mut(out_lens, top_ku) };
        let out_phys_s = unsafe { slice::from_raw_parts_mut(out_phys_costs, top_ku) };
        let out_tot_s = unsafe { slice::from_raw_parts_mut(out_tot_costs, top_ku) };

        let mut seen: HashMap<Vec<i32>, ()> = HashMap::new();
        let mut written = 0usize;
        for (tot, phys, seq) in paths {
            if written >= top_ku {
                break;
            }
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
            written += 1;
        }
        unsafe { *out_count = written as i32 };
        0
    }));
    res.unwrap_or(-99)
}
