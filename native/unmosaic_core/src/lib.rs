//! Zero-dependency Rust native acceleration core for unmosaic (ABI v1).
mod block;
mod blur;
mod line;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;

const ABI_VERSION: u32 = 1;
const MODEL_EXACT: i32 = 0;
const MODEL_CONTINUOUS_PSF: i32 = 1;
const MODEL_GMM_EXACT: i32 = 2;
const INF_COST: f32 = 1.0e30;
const MAX_OPEN: usize = 5;

#[inline]
fn round_even_i32(x: f64) -> i32 { x.round_ties_even() as i32 }

#[inline]
fn searchsorted_i32(arr: &[i32], target: i32) -> usize {
    let (mut lo, mut hi) = (0usize, arr.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if arr[mid] < target { lo = mid + 1; } else { hi = mid; }
    }
    lo
}

#[inline]
fn update_global_best(best: &AtomicU32, val: f32) {
    if !val.is_finite() || val >= INF_COST * 0.5 { return; }
    let mut cur = best.load(Ordering::Relaxed);
    while val < f32::from_bits(cur) {
        match best.compare_exchange_weak(cur, val.to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

#[inline]
fn par_for_chunks<T: Send, F: Fn(usize, &mut [T]) + Sync>(data: &mut [T], max_threads: i32, f: F) {
    let n = data.len();
    if n == 0 { return; }
    let avail = thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    let threads = (if max_threads > 0 { (max_threads as usize).min(avail) } else { avail }).max(1).min(n);
    if threads <= 1 || n < 4 { f(0, data); return; }
    let chunk = (n + threads - 1) / threads;
    thread::scope(|s| {
        for (ti, sl) in data.chunks_mut(chunk).enumerate() {
            let f_ref = &f;
            s.spawn(move || f_ref(ti * chunk, sl));
        }
    });
}

#[inline]
fn d2_buf_len(pert_r: i32) -> usize { let w = (2 * pert_r.max(0) + 1) as usize; (w * w).max(1) }

#[inline]
fn cell_shift_total(obs: &ObsView, mp: ModelParams) -> f32 {
    if mp.model == MODEL_CONTINUOUS_PSF { (obs.m_frames * obs.n_rows * obs.n_cols) as f32 * mp.psf_cell_shift } else { 0.0 }
}

#[inline]
fn seed_gb(init_ext: f32, open_r: i32, c_shift: f32) -> AtomicU32 {
    let v = if open_r == 0 && init_ext.is_finite() && init_ext < INF_COST * 0.5 { (init_ext - c_shift).max(0.0) } else { INF_COST };
    AtomicU32::new(v.to_bits())
}

struct PsfTables { inv_var: Vec<f32>, half_lr: Vec<f32> }
impl PsfTables {
    fn build(sp: &SpriteView, mp: ModelParams) -> Option<Self> {
        if mp.model != MODEL_CONTINUOUS_PSF { return None; }
        let g2 = sp.grad2?;
        let (mut inv_var, mut half_lr) = (Vec::with_capacity(g2.len()), Vec::with_capacity(g2.len()));
        for &g in g2 {
            let var = (mp.var0 + mp.sp2 * g.max(0.0)).max(mp.var0);
            inv_var.push(0.5 / var);
            half_lr.push(0.5 * (var / mp.var0).ln());
        }
        Some(Self { inv_var, half_lr })
    }
}

struct ObsView<'a> { data: &'a [f32], m_frames: usize, n_rows: usize, n_cols: usize }
impl<'a> ObsView<'a> {
    #[inline] fn get(&self, m: usize, r: usize, c: usize) -> f32 { self.data[(m * self.n_rows + r) * self.n_cols + c] }
}

struct SpriteView<'a> { sprites: &'a [f32], grad2: Option<&'a [f32]>, n_c: usize, h_g: usize, w_g: usize, base_y: i32, x_pad: i32 }
impl<'a> SpriteView<'a> {
    #[inline]
    fn alpha(&self, ci: usize, y: i32, x: i32) -> f32 {
        if y < 0 || x < 0 || (y as usize) >= self.h_g || (x as usize) >= self.w_g { 0.0 }
        else { self.sprites[(ci * self.h_g + y as usize) * self.w_g + x as usize] }
    }
    #[inline]
    fn g2(&self, ci: usize, y: i32, x: i32) -> f32 {
        match self.grad2 {
            Some(g) if y >= 0 && x >= 0 && (y as usize) < self.h_g && (x as usize) < self.w_g => g[(ci * self.h_g + y as usize) * self.w_g + x as usize],
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct ModelParams { model: i32, pert_r: i32, sig2: f32, var0: f32, sp2: f32, inv_n_off: f32, psf_cell_shift: f32 }
impl ModelParams {
    fn new(model: i32, pert_r: i32, sigma_obs: f32, sigma_pos: f32) -> Self {
        let (pr, so, sp) = (pert_r.max(0), sigma_obs.max(1e-3), sigma_pos.max(0.0));
        let var0 = (so * so).max(1e-6);
        let win = (2 * pr + 1) as f32;
        Self { model, pert_r: pr, sig2: (2.0 * so * so).max(1e-6), var0, sp2: sp * sp, inv_n_off: 1.0 / (win * win), psf_cell_shift: 0.5 * (2.0 * PI * var0).ln() }
    }
    #[inline]
    fn bg_col_cost(&self, obs: &ObsView, k: usize) -> f32 {
        let mut acc = 0.0f32;
        let inv = match self.model { MODEL_EXACT => 1.0, MODEL_CONTINUOUS_PSF => 0.5 / self.var0, _ => 1.0 / self.sig2 };
        for m in 0..obs.m_frames { for r in 0..obs.n_rows { let v = obs.get(m, r, k); acc += v * v; } }
        acc * inv
    }
    #[inline]
    fn cell_cost_fast(&self, obs: &ObsView, sp: &SpriteView, psf: Option<&PsfTables>, ci: usize, yi: i32, xi: i32, ri: usize, ka: usize, d2_buf: &mut [f32]) -> f32 {
        if let Some(pt) = psf {
            if yi >= 0 && xi >= 0 && (yi as usize) < sp.h_g && (xi as usize) < sp.w_g {
                let idx = (ci * sp.h_g + yi as usize) * sp.w_g + xi as usize;
                let (val, iv, hl) = (sp.sprites[idx], pt.inv_var[idx], pt.half_lr[idx]);
                let mut acc = 0.0f32;
                for m in 0..obs.m_frames { let d = val - obs.get(m, ri, ka); acc += d * d * iv + hl; }
                return acc;
            }
            let inv = 0.5 / self.var0;
            let mut acc = 0.0f32;
            for m in 0..obs.m_frames { let o = obs.get(m, ri, ka); acc += o * o * inv; }
            return acc;
        }
        self.cell_cost(obs, sp, ci, yi, xi, ri, ka, d2_buf)
    }
    #[inline]
    fn cell_cost(&self, obs: &ObsView, sp: &SpriteView, ci: usize, yi: i32, xi: i32, ri: usize, ka: usize, d2_buf: &mut [f32]) -> f32 {
        match self.model {
            MODEL_EXACT => {
                let val = sp.alpha(ci, yi, xi);
                let mut acc = 0.0f32;
                for m in 0..obs.m_frames { let d = val - obs.get(m, ri, ka); acc += d * d; }
                acc
            }
            MODEL_CONTINUOUS_PSF => {
                let val = sp.alpha(ci, yi, xi);
                let var = (self.var0 + self.sp2 * sp.g2(ci, yi, xi).max(0.0)).max(self.var0);
                let lr = (var / self.var0).ln();
                let mut acc = 0.0f32;
                for m in 0..obs.m_frames { let d = val - obs.get(m, ri, ka); acc += 0.5 * ((d * d) / var + lr); }
                acc
            }
            _ => {
                let pr = self.pert_r;
                if yi < 0 || yi >= sp.h_g as i32 || xi < 0 || xi >= sp.w_g as i32 {
                    let mut acc = 0.0f32;
                    for m in 0..obs.m_frames { let o = obs.get(m, ri, ka); acc += o * o; }
                    return acc / self.sig2;
                }
                let step = if pr > 2 { (pr / 2).max(1) } else { 1 };
                let mut acc = 0.0f32;
                for m in 0..obs.m_frames {
                    let (o, mut mx, mut idx) = (obs.get(m, ri, ka), f32::NEG_INFINITY, 0usize);
                    let mut dy = -pr;
                    while dy <= pr {
                        let mut dx = -pr;
                        while dx <= pr {
                            let d = sp.alpha(ci, yi + dy, xi + dx) - o;
                            let d2 = -(d * d) / self.sig2;
                            if d2 > mx { mx = d2; }
                            d2_buf[idx] = d2; idx += 1; dx += step;
                        }
                        dy += step;
                    }
                    let sum_e: f32 = d2_buf[..idx].iter().map(|&d2| (d2 - mx).exp()).sum();
                    let inv_n = if idx > 0 { 1.0 / idx as f32 } else { self.inv_n_off };
                    acc -= mx + (sum_e * inv_n).ln();
                }
                acc.max(0.0)
            }
        }
    }
    #[inline]
    fn score_col_pred(&self, obs: &ObsView, k: usize, pred: &[f32], g2_opt: Option<&[f32]>) -> f32 {
        let mut acc = 0.0f32;
        match self.model {
            MODEL_EXACT => for r in 0..obs.n_rows {
                let vc = pred[r].clamp(0.0, 1.0);
                for m in 0..obs.m_frames { let d = vc - obs.get(m, r, k); acc += d * d; }
            },
            MODEL_CONTINUOUS_PSF => for r in 0..obs.n_rows {
                let vc = pred[r].clamp(0.0, 1.0);
                let var = (self.var0 + self.sp2 * g2_opt.map_or(0.0, |g| g[r].max(0.0))).max(self.var0);
                let lr = (var / self.var0).ln();
                for m in 0..obs.m_frames { let d = vc - obs.get(m, r, k); acc += 0.5 * ((d * d) / var + lr); }
            },
            _ => for r in 0..obs.n_rows {
                let vc = pred[r].clamp(0.0, 1.0);
                for m in 0..obs.m_frames { let d = vc - obs.get(m, r, k); acc += (d * d) / self.sig2; }
            },
        }
        acc
    }
    #[inline]
    fn open_col_lb(&self, obs: &ObsView, k: usize, pred: &[f32]) -> f32 {
        // Admissible for ALL non-negative sprites & arbitrary bearings (I1/I2).
        if self.model != MODEL_EXACT { return 0.0; }
        let mut acc = 0.0f32;
        for r in 0..obs.n_rows {
            let vc = pred[r].clamp(0.0, 1.0);
            for m in 0..obs.m_frames { let over = (vc - obs.get(m, r, k)).max(0.0); acc += over * over; }
        }
        acc
    }
}

struct GridContext { xs_int: Vec<i32>, ys_int: Vec<i32>, cum_bg: Vec<f32>, init_cost: f32, max_x: i32, min_end: f64, adv_i: Vec<i32>, k_of_x: Vec<usize> }
fn build_grid_context(obs: &ObsView, xr: &[i32], yr: &[i32], adv: &[f32], base_y: i32, sx0: i32, br: i32, mp: ModelParams, open_right: bool) -> Option<GridContext> {
    if obs.n_cols == 0 || obs.n_rows == 0 || adv.is_empty() { return None; }
    let xs_int: Vec<i32> = xr.iter().map(|&v| sx0 + v).collect();
    let ys_int: Vec<i32> = yr.iter().map(|&v| base_y - br + v).collect();
    let mut cum_bg = vec![0.0f32; obs.n_cols + 1];
    for k in 0..obs.n_cols { cum_bg[k + 1] = cum_bg[k] + mp.bg_col_cost(obs, k); }
    let init_cost = cum_bg[searchsorted_i32(&xs_int, 0)];
    let (mut sum_adv, mut max_adv_f) = (0.0f64, 1.0f64);
    let adv_i: Vec<i32> = adv.iter().map(|&a| { let af = (a as f64).max(1.0); sum_adv += af; max_adv_f = max_adv_f.max(af); round_even_i32(af) }).collect();
    let last_x = *xs_int.last().unwrap_or(&0);
    let max_x = if open_right { (last_x + 1).max(1) } else { last_x.max(1) };
    let min_end = if open_right { last_x as f64 + 0.5 }
        else if obs.n_cols >= 2 { (0.5 * sum_adv / adv.len() as f64).max((xs_int[obs.n_cols - 2] - if mp.model == MODEL_GMM_EXACT { mp.pert_r.max(2) } else { 2 }) as f64) }
        else { 1.0 };
    let k_len = (max_x + max_adv_f.ceil() as i32 + 16).max(1) as usize;
    let k_of_x = (0..(k_len as i32)).map(|x| searchsorted_i32(&xs_int, x)).collect();
    Some(GridContext { xs_int, ys_int, cum_bg, init_cost, max_x, min_end, adv_i, k_of_x })
}

#[derive(Clone, Copy)]
struct ArenaNode { parent: i32, ch: i32 }
fn reconstruct_seq(arena: &[ArenaNode], mut node: i32) -> Vec<i32> {
    let mut rev = Vec::new();
    while node >= 0 { let n = arena[node as usize]; rev.push(n.ch); node = n.parent; }
    rev.reverse(); rev
}
fn matches_suffix(arena: &[ArenaNode], mut node: i32, suff: &[i32]) -> bool {
    for &exp in suff.iter().rev() {
        if node < 0 || arena[node as usize].ch != exp { return false; }
        node = arena[node as usize].parent;
    }
    true
}
#[inline]
fn build_allowed_masks(col_cand_ids: Option<&[i32]>, m_cand: usize, n_cols: usize, n_c: usize) -> Option<Vec<Vec<bool>>> {
    let raw = col_cand_ids?;
    if m_cand == 0 || raw.len() < n_cols * m_cand { return None; }
    Some((0..n_cols).map(|k| {
        let mut mask = vec![false; n_c];
        for &cid in &raw[k * m_cand..(k + 1) * m_cand] { if cid >= 0 && (cid as usize) < n_c { mask[cid as usize] = true; } }
        mask
    }).collect())
}
#[inline]
fn unigram_nonneg(uni: Option<&[f32]>, lm_w: f32) -> bool {
    match uni { Some(u) if lm_w != 0.0 => u.iter().all(|&v| -lm_w * v >= 0.0), _ => true }
}
#[inline]
fn find_sprite_x_bounds(sp: &SpriteView, bw: i32) -> (i32, i32) {
    let (mut mn, mut mx) = (sp.w_g as i32, -1i32);
    for ci in 0..sp.n_c {
        let base = ci * sp.h_g * sp.w_g;
        for y in 0..sp.h_g {
            for (x, &v) in sp.sprites[base + y * sp.w_g..base + (y + 1) * sp.w_g].iter().enumerate() {
                if v > 1e-4 { let xi = x as i32; if xi < mn { mn = xi; } if xi > mx { mx = xi; } }
            }
        }
    }
    if mx >= mn { (mn - sp.x_pad, mx - sp.x_pad) } else { (-(bw / 2), bw / 2) }
}
#[inline]
fn find_last_active_col(obs: &ObsView, thr: f32) -> usize {
    for k in (0..obs.n_cols).rev() {
        for m in 0..obs.m_frames { for r in 0..obs.n_rows { if obs.get(m, r, k) > thr { return k; } } }
    }
    obs.n_cols.saturating_sub(2)
}

#[derive(Default)]
struct Scratch {
    d2_buf: Vec<f32>, cost_mat: Vec<f32>, carry_pool: Vec<f32>, cur_carry: Vec<f32>, tmp_carry: Vec<f32>,
    tmp_pred: Vec<f32>, tmp_g2: Vec<f32>, trans: Vec<(usize, usize, f32, u8)>,
    covered: Vec<bool>, slot_costs: Vec<f32>, pairs: Vec<(usize, i32)>, node_cnt: Vec<u16>,
}

struct DfaSpec<'a> {
    subseq: &'a [i32], kmp: Option<&'a [i32]>, n_forb: usize, pref: &'a [i32], suff: &'a [i32],
    accept_any_subseq: bool, masks: Option<&'a [Vec<bool>]>, uni: Option<&'a [f32]>, lm_weight: f32,
}
impl<'a> DfaSpec<'a> {
    #[inline] fn empty() -> Self { Self { subseq: &[], kmp: None, n_forb: 0, pref: &[], suff: &[], accept_any_subseq: false, masks: None, uni: None, lm_weight: 0.0 } }
    #[inline] fn unconstrained(&self) -> bool { self.subseq.is_empty() && self.n_forb == 0 && self.pref.is_empty() && self.suff.is_empty() && self.masks.is_none() }
    #[inline]
    fn step(&self, cur_depth: usize, ci: usize, s_st: usize, f_st: usize) -> Option<(usize, usize)> {
        if cur_depth < self.pref.len() && (ci as i32) != self.pref[cur_depth] { return None; }
        let ns = if s_st < self.subseq.len() && (ci as i32) == self.subseq[s_st] { s_st + 1 } else { s_st };
        let nf = if let Some(kmp) = self.kmp {
            let v = kmp[f_st * (kmp.len() / self.n_forb) + ci];
            if v as usize >= self.n_forb { return None; }
            v.max(0) as usize
        } else { 0 };
        Some((ns, nf))
    }
}

#[derive(Clone, Copy)]
struct PtEntry { tot: f32, phys: f32, pen: f64, last_ci: i32, prev_p: i32, s_st: u16, f_st: u16, depth: u16, node: i32 }
#[derive(Clone, Copy)]
struct BoxEntry { sort_key: f32, closed_tot: f32, closed_phys: f32, pen: f64, k_open: usize, carry_off: usize, s_st: u16, f_st: u16, depth: u16, node: i32 }
#[derive(Clone, Copy)]
struct TrieBoxEntry { sort_key: f32, closed_tot: f32, closed_phys: f32, pen: f64, k_open: usize, carry_off: usize, trie_u: usize, lead_sp: u8, depth: u16, node: i32 }
#[derive(Clone, Copy)]
struct TriePtEntry { tot: f32, phys: f32, pen: f64, prev_p: i32, trie_u: usize, lead_sp: u8, depth: u16, node: i32 }

#[inline]
fn eff_limit(best_term: f32, gb: Option<&AtomicU32>, g_slack: f32) -> f32 {
    if let Some(a) = gb {
        let g = f32::from_bits(a.load(Ordering::Relaxed));
        if g < INF_COST * 0.5 { return best_term.min(g + g_slack); }
    }
    best_term
}

#[inline]
fn point_tail(obs: &ObsView, sp: &SpriteView, gc: &GridContext, mp: ModelParams, p_int: i32, prev_p: i32, last_ci: i32, ke: usize, d2_buf: &mut [f32]) -> f32 {
    if mp.model == MODEL_GMM_EXACT && mp.pert_r > 0 && last_ci >= 0 {
        let ke_bg = searchsorted_i32(&gc.xs_int, p_int + mp.pert_r + 1).max(ke).min(obs.n_cols);
        let mut t = gc.cum_bg[obs.n_cols] - gc.cum_bg[ke_bg];
        for ka in ke..ke_bg {
            let xi = gc.xs_int[ka] - prev_p + sp.x_pad;
            for ri in 0..obs.n_rows { t += mp.cell_cost(obs, sp, last_ci as usize, gc.ys_int[ri], xi, ri, ka, d2_buf); }
        }
        t
    } else { gc.cum_bg[obs.n_cols] - gc.cum_bg[ke] }
}

fn fill_point_cost_mat(obs: &ObsView, sp: &SpriteView, psf: Option<&PsfTables>, gc: &GridContext, mp: ModelParams, max_x_u: usize, masks: Option<&[Vec<bool>]>, sc: &mut Scratch) {
    let nc = sp.n_c;
    let stride = (max_x_u + 1) * nc;
    sc.cost_mat.clear(); sc.cost_mat.resize(3 * stride, 0.0);
    sc.d2_buf.resize(d2_buf_len(mp.pert_r), 0.0);
    for d_idx in 0..3usize {
        let delta = d_idx as i32 - 1;
        for p_int in 0..=max_x_u {
            let k0 = gc.k_of_x[p_int];
            for ci in 0..nc {
                if let Some(ms) = masks {
                    if k0 < obs.n_cols && !ms[k0][ci] {
                        sc.cost_mat[d_idx * stride + p_int * nc + ci] = INF_COST;
                        continue;
                    }
                }
                let x_end = (p_int as i32 + gc.adv_i[ci] + delta).max(0) as usize;
                let k1 = gc.k_of_x[x_end.min(gc.k_of_x.len() - 1)];
                if k1 <= k0 { continue; }
                let mut acc = 0.0f32;
                for ka in k0..k1 {
                    let xi = gc.xs_int[ka] - p_int as i32 + sp.x_pad;
                    for ri in 0..obs.n_rows { acc += mp.cell_cost_fast(obs, sp, psf, ci, gc.ys_int[ri], xi, ri, ka, &mut sc.d2_buf); }
                }
                sc.cost_mat[d_idx * stride + p_int * nc + ci] = acc;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_dp_point(
    obs: &ObsView, sp: &SpriteView, psf: Option<&PsfTables>, xr: &[i32], yr: &[i32], adv: &[f32], sx0: i32, br: i32,
    mp: ModelParams, q: i32, open_right: bool, k_keep: usize, dfa: &DfaSpec, max_len: usize,
    record_paths: bool, gb: Option<&AtomicU32>, g_slack: f32, sc: &mut Scratch,
) -> (f32, Vec<(f32, f32, Vec<i32>, i32)>) {
    let Some(gc) = build_grid_context(obs, xr, yr, adv, sp.base_y, sx0, br, mp, open_right) else { return (INF_COST, Vec::new()); };
    let (q, nc, max_x_u, c_shift) = (q.max(1), sp.n_c, gc.max_x as usize, cell_shift_total(obs, mp));
    let max_adv_i = adv.iter().map(|&a| a.ceil() as i32).max().unwrap_or(1).max(1);
    let max_b = (gc.max_x as f64 * q as f64).ceil() as usize + (max_adv_i * q).max(20) as usize;
    let stride = (max_x_u + 1) * nc;
    let fast_single = !record_paths && dfa.unconstrained() && k_keep <= 1;
    fill_point_cost_mat(obs, sp, psf, &gc, mp, max_x_u, dfa.masks, sc);
    let can_prune = dfa.subseq.is_empty() && dfa.n_forb == 0 && dfa.suff.is_empty() && unigram_nonneg(dfa.uni, dfa.lm_weight);
    let gb_eff = if fast_single && can_prune && !open_right { gb } else { None };
    let mut buckets: Vec<Vec<PtEntry>> = vec![Vec::new(); max_b + 1];
    let mut arena: Vec<ArenaNode> = Vec::new();
    let mut term_paths: Vec<(f32, f32, i32, i32)> = Vec::new();
    let mut best_term = INF_COST;
    let mut cur = Vec::new();
    buckets[0].push(PtEntry { tot: gc.init_cost, phys: gc.init_cost, pen: 0.0, last_ci: -1, prev_p: 0, s_st: 0, f_st: 0, depth: 0, node: -1 });
    let n_sub = dfa.subseq.len();

    for b in 0..max_b {
        if buckets[b].is_empty() { continue; }
        std::mem::swap(&mut cur, &mut buckets[b]);
        let lim_b = eff_limit(best_term, gb_eff, g_slack);
        for ent in cur.drain(..) {
            if !record_paths && can_prune && ent.tot >= lim_b { continue; }
            let p_int = round_even_i32(ent.pen);
            let p_u = p_int.max(0) as usize;
            let ke = gc.k_of_x[p_u.min(gc.k_of_x.len() - 1)];
            let cd = ent.depth as usize;
            if ent.pen >= gc.min_end && (dfa.accept_any_subseq || ent.s_st as usize >= n_sub) && cd >= dfa.pref.len() && (dfa.suff.is_empty() || matches_suffix(&arena, ent.node, dfa.suff)) {
                let tail = point_tail(obs, sp, &gc, mp, p_int, ent.prev_p, ent.last_ci, ke, &mut sc.d2_buf);
                let t_tot = ent.tot + tail;
                if t_tot < best_term { best_term = t_tot; if let Some(a) = gb_eff { update_global_best(a, t_tot); } }
                if record_paths { term_paths.push((t_tot, ent.phys + tail, ent.node, ent.s_st as i32)); }
            }
            if p_int >= gc.max_x || p_u > max_x_u || (record_paths && cd >= max_len) { continue; }
            let cur_eff = eff_limit(best_term, gb_eff, g_slack);
            for ci in 0..nc {
                let (ns, nf) = if dfa.unconstrained() { (0, 0) } else if let Some(p) = dfa.step(cd, ci, ent.s_st as usize, ent.f_st as usize) { p } else { continue };
                let np_x = ent.pen + (adv[ci] as f64).max(1.0);
                let nb = round_even_i32(np_x * q as f64);
                if nb < 0 || nb as usize > max_b { continue; }
                let np_int = round_even_i32(np_x);
                if ent.pen >= gc.min_end && gc.k_of_x[(np_int.max(0) as usize).min(gc.k_of_x.len() - 1)] <= ke { continue; }
                let d_idx = (np_int - p_int - gc.adv_i[ci] + 1).clamp(0, 2) as usize;
                let step_phys = sc.cost_mat[d_idx * stride + p_u * nc + ci];
                if step_phys >= INF_COST * 0.5 { continue; }
                let u_b = dfa.uni.map_or(0.0, |u| if dfa.lm_weight != 0.0 { -dfa.lm_weight * u[ci] } else { 0.0 });
                let ntot = ent.tot + step_phys + u_b;
                if !record_paths && can_prune && ntot >= cur_eff { continue; }
                let nphys = ent.phys + step_phys;
                let bv = &mut buckets[nb as usize];
                if fast_single {
                    if let Some(p) = bv.first_mut() { if ntot < p.tot { *p = PtEntry { tot: ntot, phys: nphys, pen: np_x, last_ci: ci as i32, prev_p: p_int, s_st: 0, f_st: 0, depth: 0, node: -1 }; } }
                    else { bv.push(PtEntry { tot: ntot, phys: nphys, pen: np_x, last_ci: ci as i32, prev_p: p_int, s_st: 0, f_st: 0, depth: 0, node: -1 }); }
                    continue;
                }
                let node = if record_paths { let nn = arena.len() as i32; arena.push(ArenaNode { parent: ent.node, ch: ci as i32 }); nn } else { -1 };
                let entry = PtEntry { tot: ntot, phys: nphys, pen: np_x, last_ci: ci as i32, prev_p: p_int, s_st: ns as u16, f_st: nf as u16, depth: ent.depth.saturating_add(1), node };
                let key = (ns as u16, nf as u16);
                let (mut cnt, mut wi, mut wt) = (0usize, 0usize, f32::NEG_INFINITY);
                for (i, e) in bv.iter().enumerate() { if (e.s_st, e.f_st) == key { cnt += 1; if e.tot > wt { wt = e.tot; wi = i; } } }
                if cnt < k_keep.max(1) { bv.push(entry); } else if ntot < wt { bv[wi] = entry; }
            }
        }
    }
    let fb = if best_term < INF_COST * 0.5 { best_term + c_shift } else { INF_COST };
    if !record_paths { return (fb, Vec::new()); }
    term_paths.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    (fb, term_paths.into_iter().map(|(t, p, n, s)| (t + c_shift, p + c_shift, reconstruct_seq(&arena, n), s)).collect())
}

fn build_sp_y(sp: &SpriteView, ys_int: &[i32], use_g2: bool) -> (Vec<f32>, Vec<f32>) {
    let (r_u, wg_u) = (ys_int.len(), sp.w_g);
    let mut sp_y = vec![0.0f32; sp.n_c * wg_u * r_u];
    let mut g2_y = if use_g2 { vec![0.0f32; sp.n_c * wg_u * r_u] } else { Vec::new() };
    for ci in 0..sp.n_c {
        let base = ci * wg_u * r_u;
        for (r, &yi) in ys_int.iter().enumerate() {
            if yi < 0 || yi >= sp.h_g as i32 { continue; }
            for xi in 0..wg_u {
                let d = base + xi * r_u + r;
                sp_y[d] = sp.alpha(ci, yi, xi as i32);
                if use_g2 { g2_y[d] = sp.g2(ci, yi, xi as i32); }
            }
        }
    }
    (sp_y, g2_y)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn box_step_carry(
    obs: &ObsView, sp_y: &[f32], g2_y: &[f32], wg_u: usize, x_pad: i32, xs_int: &[i32],
    ci: usize, p_int: i32, old_ko: usize, new_ko: usize, use_g2: bool, mp: ModelParams, sc: &mut Scratch,
) -> (f32, f32) {
    let (r_u, c_u) = (obs.n_rows, obs.n_cols);
    let base_g = MAX_OPEN * r_u;
    let mut close_cost = 0.0f32;
    for kk in old_ko..new_ko {
        let s = kk - old_ko;
        if s < MAX_OPEN {
            sc.tmp_pred.copy_from_slice(&sc.cur_carry[s * r_u..(s + 1) * r_u]);
            if use_g2 { sc.tmp_g2.copy_from_slice(&sc.cur_carry[base_g + s * r_u..base_g + (s + 1) * r_u]); }
        } else { sc.tmp_pred.fill(0.0); if use_g2 { sc.tmp_g2.fill(0.0); } }
        let xi = xs_int[kk] - p_int + x_pad;
        if xi >= 0 && (xi as usize) < wg_u {
            let off = (ci * wg_u + xi as usize) * r_u;
            for r in 0..r_u { sc.tmp_pred[r] += sp_y[off + r]; }
            if use_g2 { for r in 0..r_u { sc.tmp_g2[r] += g2_y[off + r]; } }
        }
        close_cost += mp.score_col_pred(obs, kk, &sc.tmp_pred, if use_g2 { Some(&sc.tmp_g2) } else { None });
    }
    let sp_c = ci * wg_u * r_u;
    let mut lb = 0.0f32;
    let (all_a, all_g) = if use_g2 { sc.tmp_carry.split_at_mut(base_g) } else { (&mut sc.tmp_carry[..], &mut [][..]) };
    for s in 0..MAX_OPEN {
        let kk = new_ko + s;
        let dst = &mut all_a[s * r_u..(s + 1) * r_u];
        if kk >= c_u { dst.fill(0.0); if use_g2 { all_g[s * r_u..(s + 1) * r_u].fill(0.0); } continue; }
        let os = kk as isize - old_ko as isize;
        if os >= 0 && (os as usize) < MAX_OPEN {
            let ou = os as usize;
            dst.copy_from_slice(&sc.cur_carry[ou * r_u..(ou + 1) * r_u]);
            if use_g2 { all_g[s * r_u..(s + 1) * r_u].copy_from_slice(&sc.cur_carry[base_g + ou * r_u..base_g + (ou + 1) * r_u]); }
        } else { dst.fill(0.0); if use_g2 { all_g[s * r_u..(s + 1) * r_u].fill(0.0); } }
        let xi = xs_int[kk] - p_int + x_pad;
        if xi >= 0 && (xi as usize) < wg_u {
            let off = sp_c + xi as usize * r_u;
            for r in 0..r_u { dst[r] += sp_y[off + r]; }
            if use_g2 { let dg = &mut all_g[s * r_u..(s + 1) * r_u]; for r in 0..r_u { dg[r] += g2_y[off + r]; } }
        }
        lb += mp.open_col_lb(obs, kk, dst);
    }
    (close_cost, lb)
}

#[inline]
fn flush_open_cols(obs: &ObsView, k_open: usize, carry: &[f32], use_g2: bool, mp: ModelParams, cum_bg: &[f32], open_right: bool) -> f32 {
    let (r_u, c_u, base_g, mut tail) = (obs.n_rows, obs.n_cols, MAX_OPEN * obs.n_rows, 0.0f32);
    for s in 0..MAX_OPEN {
        let kk = k_open + s;
        if kk >= c_u { break; }
        tail += if open_right { mp.open_col_lb(obs, kk, &carry[s * r_u..(s + 1) * r_u]) }
            else { mp.score_col_pred(obs, kk, &carry[s * r_u..(s + 1) * r_u], if use_g2 { Some(&carry[base_g + s * r_u..base_g + (s + 1) * r_u]) } else { None }) };
    }
    if !open_right && k_open + MAX_OPEN < c_u { tail += cum_bg[c_u] - cum_bg[k_open + MAX_OPEN]; }
    tail
}

#[allow(clippy::too_many_arguments)]
fn solve_dp_box_mean(
    obs: &ObsView, sp: &SpriteView, sp_y_pre: Option<(&[f32], &[f32], i32)>, xr: &[i32], yr: &[i32], adv: &[f32], sx0: i32, br: i32,
    mp: ModelParams, q: i32, open_right: bool, k_keep: usize, dfa: &DfaSpec, bw_in: i32,
    beam_k: usize, max_len: usize, record_paths: bool, gb: Option<&AtomicU32>, g_slack: f32, sc: &mut Scratch,
) -> (f32, Vec<(f32, f32, Vec<i32>, i32)>) {
    if obs.n_cols == 0 || obs.n_rows == 0 || adv.is_empty() { return (INF_COST, Vec::new()); }
    let bw = bw_in.max(1);
    let half_l = bw / 2;
    let g_min_l = sp_y_pre.map_or_else(|| find_sprite_x_bounds(sp, bw).0, |p| p.2);
    let xs_int: Vec<i32> = xr.iter().map(|&v| sx0 + v).collect();
    let ys_int: Vec<i32> = yr.iter().map(|&v| sp.base_y - br + v).collect();
    let (r_u, c_u, nc, wg_u, use_g2) = (obs.n_rows, obs.n_cols, sp.n_c, sp.w_g, mp.model == MODEL_CONTINUOUS_PSF);
    let c_stride = if use_g2 { 2 * MAX_OPEN * r_u } else { MAX_OPEN * r_u };
    let c_shift = cell_shift_total(obs, mp);
    let mut cum_bg = vec![0.0f32; c_u + 1];
    for k in 0..c_u { cum_bg[k + 1] = cum_bg[k] + mp.bg_col_cost(obs, k); }
    let k0 = searchsorted_i32(&xs_int, g_min_l);
    let init_cost = cum_bg[k0];
    let last_x = *xs_int.last().unwrap_or(&0);
    let max_x = if open_right { (last_x + 1).max(1) } else { (last_x + half_l + 1).max(1) };
    let min_end = if open_right { last_x as f64 + 0.5 } else if c_u >= 2 { 1.0f64.max((xs_int[c_u - 2] - half_l - 1) as f64) } else { 1.0 };
    let q = q.max(1);
    let max_adv = adv.iter().map(|&a| (a as f64).max(1.0)).fold(1.0f64, f64::max);
    let max_b = (max_x as f64 * q as f64).ceil() as usize + (max_adv * q as f64).ceil().max(12.0) as usize + 8;
    let owned_sp;
    let (sp_y, g2_y): (&[f32], &[f32]) = if let Some((s, g, _)) = sp_y_pre { (s, g) } else { owned_sp = build_sp_y(sp, &ys_int, use_g2); (&owned_sp.0, &owned_sp.1) };
    let can_prune = dfa.subseq.is_empty() && dfa.n_forb == 0 && dfa.suff.is_empty() && unigram_nonneg(dfa.uni, dfa.lm_weight);
    let gb_eff = if !record_paths && can_prune && !open_right { gb } else { None };
    let raw_cap = if record_paths || !dfa.unconstrained() { (beam_k.max(k_keep) * 2).max(16) } else { beam_k.max(4) };
    sc.carry_pool.clear(); sc.carry_pool.resize(c_stride, 0.0);
    sc.cur_carry.resize(c_stride, 0.0); sc.tmp_carry.resize(c_stride, 0.0);
    sc.tmp_pred.resize(r_u, 0.0); if use_g2 { sc.tmp_g2.resize(r_u, 0.0); }
    let mut buckets: Vec<Vec<BoxEntry>> = vec![Vec::new(); max_b + 1];
    buckets[0].push(BoxEntry { sort_key: init_cost, closed_tot: init_cost, closed_phys: init_cost, pen: 0.0, k_open: k0, carry_off: 0, s_st: 0, f_st: 0, depth: 0, node: -1 });
    let mut arena: Vec<ArenaNode> = Vec::new();
    let mut term_paths: Vec<(f32, f32, i32, i32)> = Vec::new();
    let mut best_term = INF_COST;
    let mut ents = Vec::new();
    let n_sub = dfa.subseq.len();

    for b in 0..max_b {
        if buckets[b].is_empty() { continue; }
        std::mem::swap(&mut ents, &mut buckets[b]);
        ents.sort_by(|a, b| a.sort_key.partial_cmp(&b.sort_key).unwrap_or(std::cmp::Ordering::Equal));
        if record_paths && !dfa.unconstrained() {
            let mut per_st: HashMap<(u16, u16), usize> = HashMap::new();
            let lim = k_keep.max(4);
            ents.retain(|e| { let c = per_st.entry((e.s_st, e.f_st)).or_insert(0); if *c >= lim { false } else { *c += 1; true } });
        } else { ents.truncate(beam_k.max(4)); }
        let lim_b = eff_limit(best_term, gb_eff, g_slack);
        for ent in ents.drain(..) {
            if !record_paths && can_prune && ent.sort_key >= lim_b { continue; }
            let (p_int, cd) = (round_even_i32(ent.pen), ent.depth as usize);
            sc.cur_carry.copy_from_slice(&sc.carry_pool[ent.carry_off..ent.carry_off + c_stride]);
            if ent.pen >= min_end && (dfa.accept_any_subseq || ent.s_st as usize >= n_sub) && cd >= dfa.pref.len() && (dfa.suff.is_empty() || matches_suffix(&arena, ent.node, dfa.suff)) {
                let tail = flush_open_cols(obs, ent.k_open, &sc.cur_carry, use_g2, mp, &cum_bg, open_right);
                let t_tot = ent.closed_tot + tail;
                if t_tot < best_term { best_term = t_tot; if let Some(a) = gb_eff { update_global_best(a, t_tot); } }
                if record_paths { term_paths.push((t_tot, ent.closed_phys + tail, ent.node, ent.s_st as i32)); }
            }
            if p_int >= max_x || (record_paths && cd >= max_len) { continue; }
            let cur_eff = eff_limit(best_term, gb_eff, g_slack);
            for ci in 0..nc {
                let (ns, nf) = if dfa.unconstrained() { (0, 0) } else if let Some(p) = dfa.step(cd, ci, ent.s_st as usize, ent.f_st as usize) { p } else { continue };
                let np_x = ent.pen + (adv[ci] as f64).max(1.0);
                let nb = round_even_i32(np_x * q as f64);
                if nb < 0 || nb as usize > max_b { continue; }
                let new_ko = searchsorted_i32(&xs_int, round_even_i32(np_x) + g_min_l).max(ent.k_open).min(c_u);
                if let Some(ms) = dfa.masks { if ent.k_open < c_u && !ms[ent.k_open][ci] { continue; } }
                let (close_c, lb) = box_step_carry(obs, sp_y, g2_y, wg_u, sp.x_pad, &xs_int, ci, p_int, ent.k_open, new_ko, use_g2, mp, sc);
                let u_b = dfa.uni.map_or(0.0, |u| if dfa.lm_weight != 0.0 { -dfa.lm_weight * u[ci] } else { 0.0 });
                let (n_phys, n_tot) = (ent.closed_phys + close_c, ent.closed_tot + close_c + u_b);
                let skey = n_tot + lb;
                if !record_paths && can_prune && skey >= cur_eff { continue; }
                let bv = &mut buckets[nb as usize];
                let mk = |ar: &mut Vec<ArenaNode>| if record_paths { let nn = ar.len() as i32; ar.push(ArenaNode { parent: ent.node, ch: ci as i32 }); nn } else { -1 };
                if bv.len() >= raw_cap {
                    let (mut wi, mut wk) = (0usize, bv[0].sort_key);
                    for (i, e) in bv.iter().enumerate().skip(1) { if e.sort_key > wk { wk = e.sort_key; wi = i; } }
                    if skey >= wk { continue; }
                    let co = bv[wi].carry_off;
                    sc.carry_pool[co..co + c_stride].copy_from_slice(&sc.tmp_carry);
                    bv[wi] = BoxEntry { sort_key: skey, closed_tot: n_tot, closed_phys: n_phys, pen: np_x, k_open: new_ko, carry_off: co, s_st: ns as u16, f_st: nf as u16, depth: ent.depth.saturating_add(1), node: mk(&mut arena) };
                } else {
                    let co = sc.carry_pool.len();
                    sc.carry_pool.extend_from_slice(&sc.tmp_carry);
                    bv.push(BoxEntry { sort_key: skey, closed_tot: n_tot, closed_phys: n_phys, pen: np_x, k_open: new_ko, carry_off: co, s_st: ns as u16, f_st: nf as u16, depth: ent.depth.saturating_add(1), node: mk(&mut arena) });
                }
            }
        }
    }
    let fb = if best_term < INF_COST * 0.5 { best_term + c_shift } else { INF_COST };
    if !record_paths { return (fb, Vec::new()); }
    term_paths.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    (fb, term_paths.into_iter().map(|(t, p, n, s)| (t + c_shift, p + c_shift, reconstruct_seq(&arena, n), s)).collect())
}

fn score_cjk_slots_grouped(
    obs: &ObsView, sp: &SpriteView, psf: Option<&PsfTables>, xr: &[i32], yr: &[i32], adv: f32,
    sx0: i32, br: i32, jobs: &[(usize, usize)], mp: ModelParams, pen_n: f32,
    gb: Option<&AtomicU32>, sc: &mut Scratch,
) -> Vec<(usize, f32)> {
    let (nc, c_u, adv_f) = (sp.n_c, obs.n_cols, (adv as f64).max(1.0));
    let max_n = jobs.iter().map(|&(_, n)| n).max().unwrap_or(0);
    sc.d2_buf.resize(d2_buf_len(mp.pert_r), 0.0);
    let ys_int: Vec<i32> = yr.iter().map(|&v| sp.base_y - br + v).collect();
    let per_col_shift = if mp.model == MODEL_CONTINUOUS_PSF { (obs.m_frames * obs.n_rows) as f32 * mp.psf_cell_shift } else { 0.0 };
    let bg_cols: Vec<f32> = (0..c_u).map(|k| mp.bg_col_cost(obs, k) + per_col_shift).collect();
    let mut owner = vec![usize::MAX; c_u];
    let mut slot_pairs: Vec<Vec<(usize, i32)>> = vec![Vec::new(); max_n];
    for pos in 0..max_n {
        let (p0, p1) = (pos as f64 * adv_f, (pos + 1) as f64 * adv_f);
        let p0_i = round_even_i32(p0);
        for (ck, &xrv) in xr.iter().enumerate() {
            let x = (sx0 + xrv) as f64;
            if x >= p0 && x < p1 {
                let ix = sx0 + xrv - p0_i + sp.x_pad;
                if ix >= 0 && (ix as usize) < sp.w_g {
                    if owner[ck] == usize::MAX { owner[ck] = pos; }
                    slot_pairs[pos].push((ck, ix));
                }
            }
        }
    }
    let unc_for = |nch: usize| -> f32 { (0..c_u).filter(|&k| owner[k] >= nch).map(|k| bg_cols[k]).sum() };
    let mut out = Vec::with_capacity(jobs.len());
    let mut sum_min = 0.0f32;
    let mut ji = 0usize;
    let gb_init = gb.map_or(INF_COST, |a| f32::from_bits(a.load(Ordering::Relaxed)));
    let min_pen_all = jobs.iter().map(|&(_, n)| pen_n * n as f32).fold(f32::INFINITY, f32::min);
    let mut pruned = false;
    for pos in 0..max_n {
        let pairs = &slot_pairs[pos];
        if !pairs.is_empty() {
            let sh = pairs.len() as f32 * per_col_shift;
            let mut best_ci = INF_COST;
            for ci in 0..nc {
                let mut acc = sh;
                'rows: for (ri, &yi) in ys_int.iter().enumerate() {
                    for &(ck, xi) in pairs {
                        acc += mp.cell_cost_fast(obs, sp, psf, ci, yi, xi, ri, ck, &mut sc.d2_buf);
                        if acc >= best_ci { break 'rows; }
                    }
                }
                if acc < best_ci {
                    best_ci = acc;
                    // This batch only needs the minimum. The matrix pass still
                    // scores every glyph for posterior probabilities and ties.
                    if mp.model == MODEL_EXACT && best_ci == 0.0 { break; }
                }
            }
            if best_ci.is_finite() { sum_min += best_ci; }
        }
        while ji < jobs.len() && jobs[ji].1 == pos + 1 {
            let (orig_idx, nch) = jobs[ji];
            let tot = unc_for(nch) + sum_min + pen_n * nch as f32;
            out.push((orig_idx, tot));
            if let Some(a) = gb { update_global_best(a, tot); }
            ji += 1;
        }
        if ji >= jobs.len() { break; }
        let cur_gb = gb.map_or(gb_init, |a| f32::from_bits(a.load(Ordering::Relaxed)));
        // Preserve equal-score origins. The caller breaks ties in input order,
        // independent of hash iteration order and parallel worker scheduling.
        if cur_gb < INF_COST * 0.5 && sum_min + min_pen_all > cur_gb { pruned = true; break; }
    }
    if pruned {
        while ji < jobs.len() { out.push((jobs[ji].0, INF_COST)); ji += 1; }
    } else {
        while ji < jobs.len() {
            let (orig_idx, nch) = jobs[ji];
            out.push((orig_idx, unc_for(nch) + sum_min + pen_n * nch as f32));
            ji += 1;
        }
    }
    out
}

fn score_cjk_slot_job(obs: &ObsView, sp: &SpriteView, psf: Option<&PsfTables>, xr: &[i32], yr: &[i32], adv: f32, sx0: i32, br: i32, n_chars: usize, mp: ModelParams, pen_n: f32, mut slot_out: Option<&mut [f32]>, sc: &mut Scratch) -> (f32, f32) {
    let (nc, adv_f) = (sp.n_c, (adv as f64).max(1.0));
    sc.covered.clear(); sc.covered.resize(obs.n_cols, false);
    sc.slot_costs.resize(nc, 0.0);
    sc.d2_buf.resize(d2_buf_len(mp.pert_r), 0.0);
    let ys_int: Vec<i32> = yr.iter().map(|&v| sp.base_y - br + v).collect();
    let per_col_shift = if mp.model == MODEL_CONTINUOUS_PSF { (obs.m_frames * obs.n_rows) as f32 * mp.psf_cell_shift } else { 0.0 };
    let mut sum_min = 0.0f32;
    for pos in 0..n_chars {
        let (p0, p1) = (pos as f64 * adv_f, (pos + 1) as f64 * adv_f);
        let p0_i = round_even_i32(p0);
        sc.pairs.clear();
        for (ck, &xrv) in xr.iter().enumerate() {
            let x = (sx0 + xrv) as f64;
            if x >= p0 && x < p1 {
                let ix = sx0 + xrv - p0_i + sp.x_pad;
                if ix >= 0 && (ix as usize) < sp.w_g { sc.covered[ck] = true; sc.pairs.push((ck, ix)); }
            }
        }
        sc.slot_costs.fill(0.0);
        let sh = sc.pairs.len() as f32 * per_col_shift;
        if !sc.pairs.is_empty() {
            for ci in 0..nc {
                let mut acc = sh;
                for (ri, &yi) in ys_int.iter().enumerate() {
                    for &(ck, xi) in &sc.pairs { acc += mp.cell_cost_fast(obs, sp, psf, ci, yi, xi, ri, ck, &mut sc.d2_buf); }
                }
                sc.slot_costs[ci] = acc;
            }
        }
        let mn = sc.slot_costs.iter().copied().fold(f32::INFINITY, f32::min);
        sum_min += if mn.is_finite() { mn } else { 0.0 };
        if let Some(ref mut mat) = slot_out { mat[pos * nc..(pos + 1) * nc].copy_from_slice(&sc.slot_costs); }
    }
    let unc: f32 = (0..obs.n_cols).filter(|&k| !sc.covered[k]).map(|k| mp.bg_col_cost(obs, k) + per_col_shift).sum();
    (unc + sum_min + pen_n * n_chars as f32, unc)
}

#[allow(clippy::too_many_arguments)]
fn score_cjk_box_mean_job(obs: &ObsView, sp: &SpriteView, xr: &[i32], yr: &[i32], adv: f32, sx0: i32, br: i32, n_chars: usize, mp: ModelParams, pen_n: f32, k_slot: usize, g_min_l: i32, g_max_r: i32, max_alpha: &[f32], bound: f32) -> (f32, f32) {
    let c_shift = cell_shift_total(obs, mp);
    if n_chars == 0 { let u = (0..obs.n_cols).map(|k| mp.bg_col_cost(obs, k)).sum::<f32>() + c_shift; return (u, u); }
    let (nc, r_u, adv_f) = (sp.n_c, obs.n_rows, (adv as f64).max(1.0));
    let ys_int: Vec<i32> = yr.iter().map(|&v| sp.base_y - br + v).collect();
    let p_slots: Vec<i32> = (0..n_chars).map(|t| round_even_i32(t as f64 * adv_f)).collect();
    let mut unary: Vec<Vec<(usize, i32)>> = vec![Vec::new(); n_chars];
    let mut pair_cols: Vec<Vec<(usize, i32, i32)>> = vec![Vec::new(); n_chars.saturating_sub(1)];
    let per_col_shift = if mp.model == MODEL_CONTINUOUS_PSF { (obs.m_frames * obs.n_rows) as f32 * mp.psf_cell_shift } else { 0.0 };
    let mut unc = 0.0f32;
    for (k, &xrv) in xr.iter().enumerate() {
        let xk = sx0 + xrv;
        let mut touch: Vec<(usize, i32)> = Vec::new();
        for t in 0..n_chars { let dx = xk - p_slots[t]; if dx >= g_min_l && dx <= g_max_r { let xi = dx + sp.x_pad; if xi >= 0 && (xi as usize) < sp.w_g { touch.push((t, xi)); } } }
        if touch.is_empty() { unc += mp.bg_col_cost(obs, k) + per_col_shift; }
        else if touch.len() == 1 { unary[touch[0].0].push((k, touch[0].1)); }
        else {
            let mut bi = 0usize;
            if touch.len() > 2 {
                let mut bd = i32::MAX;
                for i in 0..(touch.len() - 1) { if touch[i + 1].0 == touch[i].0 + 1 { let d = (xk - p_slots[touch[i].0]).abs() + (xk - p_slots[touch[i + 1].0]).abs(); if d < bd { bd = d; bi = i; } } }
            }
            let (tl, xl) = touch[bi];
            if tl < pair_cols.len() { pair_cols[tl].push((k, xl, touch[bi + 1].1)); } else { unary[tl].push((k, xl)); }
        }
    }
    let use_g2 = mp.model == MODEL_CONTINUOUS_PSF;
    let col_max = if mp.model == MODEL_EXACT {
        let mut cm = vec![0.0f32; sp.w_g * r_u];
        for (r, &y) in ys_int.iter().enumerate() {
            if y >= 0 && (y as usize) < sp.h_g {
                for xi in 0..sp.w_g { cm[xi * r_u + r] = max_alpha[y as usize * sp.w_g + xi]; }
            }
        }
        cm
    } else { Vec::new() };
    let k_eff = k_slot.clamp(1, nc);
    // Background and unary columns are disjoint. Every remaining SSE is nonnegative.
    let mut lower = unc + pen_n * n_chars as f32;
    if lower > bound { return (INF_COST, unc); }
    let mut unary_all = vec![vec![0.0f32; nc]; n_chars];
    let mut tops = Vec::with_capacity(n_chars);
    let (mut lb_buf, mut idx_buf, mut pred_buf, mut g2_buf) = (vec![0.0f32; nc], (0..nc).collect::<Vec<_>>(), vec![0.0f32; r_u], if use_g2 { vec![0.0f32; r_u] } else { Vec::new() });
    for t in 0..n_chars {
        lb_buf.fill(0.0);
        if !unary[t].is_empty() {
            for ci in 0..nc {
                let mut acc = 0.0f32;
                for &(k, xi) in &unary[t] {
                    for r in 0..r_u { pred_buf[r] = sp.alpha(ci, ys_int[r], xi); }
                    let g2o = if use_g2 { for r in 0..r_u { g2_buf[r] = sp.g2(ci, ys_int[r], xi); } Some(g2_buf.as_slice()) } else { None };
                    acc += mp.score_col_pred(obs, k, &pred_buf, g2o) + per_col_shift;
                }
                unary_all[t][ci] = acc; lb_buf[ci] = acc;
            }
        }
        if mp.model == MODEL_EXACT {
            lower += unary_all[t].iter().copied().fold(INF_COST, f32::min);
            if lower > bound { return (INF_COST, unc); }
            let add_lb = |lb: &mut [f32], cols: &[(usize, i32, i32)], right: bool| {
                for &(k, xl, xr_) in cols {
                    let (xs_, xo) = if right { (xr_, xl) } else { (xl, xr_) };
                    let mo = &col_max[(xo as usize) * r_u..((xo as usize) + 1) * r_u];
                    for ci in 0..nc {
                        let mut acc = 0.0f32;
                        for r in 0..r_u { let v = sp.alpha(ci, ys_int[r], xs_); for m in 0..obs.m_frames { let o = obs.get(m, r, k); let ov = (v - o).max(0.0); let un = (o - v - mo[r]).max(0.0); acc += ov * ov + un * un; } }
                        lb[ci] += acc;
                    }
                }
            };
            if t > 0 { add_lb(&mut lb_buf, &pair_cols[t - 1], true); }
            if t + 1 < n_chars { add_lb(&mut lb_buf, &pair_cols[t], false); }
        }
        idx_buf.clear(); idx_buf.extend(0..nc);
        // Break equal-cost ties in alphabet order, including at the cutoff.
        let cmp = |&a: &usize, &b: &usize| lb_buf[a].total_cmp(&lb_buf[b]).then(a.cmp(&b));
        if k_eff < nc { idx_buf.select_nth_unstable_by(k_eff, cmp); }
        idx_buf[..k_eff].sort_unstable_by(cmp);
        tops.push(idx_buf[..k_eff].to_vec());
    }
    let mut dp: Vec<f32> = tops[0].iter().map(|&ci| unary_all[0][ci]).collect();
    for t in 0..(n_chars - 1) {
        let mut nxt = vec![INF_COST; k_eff];
        for (jr, &cr) in tops[t + 1].iter().enumerate() {
            let (ur, mut best) = (unary_all[t + 1][cr], INF_COST);
            for (jl, &cl) in tops[t].iter().enumerate() {
                if mp.model == MODEL_EXACT && dp[jl] + ur >= best { continue; }
                let mut pw = 0.0f32;
                for &(k, xl, xr_) in &pair_cols[t] {
                    for r in 0..r_u { pred_buf[r] = sp.alpha(cl, ys_int[r], xl) + sp.alpha(cr, ys_int[r], xr_); }
                    let g2o = if use_g2 { for r in 0..r_u { g2_buf[r] = sp.g2(cl, ys_int[r], xl) + sp.g2(cr, ys_int[r], xr_); } Some(g2_buf.as_slice()) } else { None };
                    pw += mp.score_col_pred(obs, k, &pred_buf, g2o) + per_col_shift;
                }
                best = best.min(dp[jl] + pw + ur);
            }
            nxt[jr] = best;
        }
        dp = nxt;
    }
    (unc + dp.into_iter().fold(INF_COST, f32::min) + pen_n * n_chars as f32, unc)
}

struct TrieView<'a> { edge_off: &'a [i32], edge_ch: &'a [i32], edge_to: &'a [i32], word_cost: &'a [f32], min_cost: &'a [f32], n_nodes: usize, space_id: i32 }

#[inline]
fn fill_trie_trans(trie: &TrieView, u: usize, lead: u8, cd: usize, n_c: usize, lm_scale: f32, buf: &mut Vec<(usize, usize, f32, u8)>) {
    buf.clear();
    let (e0, e1) = (trie.edge_off[u] as usize, trie.edge_off[u + 1] as usize);
    for ei in e0..e1 {
        let ch = trie.edge_ch[ei];
        if ch >= 0 && (ch as usize) < n_c {
            let vu = trie.edge_to[ei] as usize;
            let d = if u == 0 { trie.min_cost[vu] } else { (trie.min_cost[vu] - trie.min_cost[u]).max(0.0) };
            let nl = if u == 0 { if lead == 4 { 5 } else { 3 } } else { 2 };
            buf.push((ch as usize, vu, lm_scale * d, nl));
        }
    }
    if trie.space_id >= 0 && (trie.space_id as usize) < n_c {
        if u > 0 && trie.word_cost[u] >= 0.0 && lead != 5 {
            buf.push((trie.space_id as usize, 0, lm_scale * (trie.word_cost[u] - trie.min_cost[u]).max(0.0), if lead == 3 { 4 } else { 2 }));
        }
        if u == 0 && lead == 0 && cd == 0 { buf.push((trie.space_id as usize, 0, 0.0, 1)); }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_dp_trie_box_mean(
    obs: &ObsView, sp: &SpriteView, sp_y_pre: Option<(&[f32], &[f32], i32)>, xr: &[i32], yr: &[i32], adv: &[f32], sx0: i32, br: i32,
    mp: ModelParams, q: i32, open_right: bool, pref: &[i32], suff: &[i32], trie: &TrieView,
    lm_scale: f32, bw_in: i32, beam_k: usize, max_len: usize, record_paths: bool, gb: Option<&AtomicU32>, g_slack: f32, sc: &mut Scratch,
) -> (f32, Vec<(f32, f32, Vec<i32>)>) {
    if obs.n_cols == 0 || obs.n_rows == 0 || adv.is_empty() || trie.n_nodes == 0 { return (INF_COST, Vec::new()); }
    let bw = bw_in.max(1);
    let half_l = bw / 2;
    let g_min_l = sp_y_pre.map_or_else(|| find_sprite_x_bounds(sp, bw).0, |p| p.2);
    let xs_int: Vec<i32> = xr.iter().map(|&v| sx0 + v).collect();
    let ys_int: Vec<i32> = yr.iter().map(|&v| sp.base_y - br + v).collect();
    let (r_u, c_u, wg_u, use_g2) = (obs.n_rows, obs.n_cols, sp.w_g, mp.model == MODEL_CONTINUOUS_PSF);
    let c_stride = if use_g2 { 2 * MAX_OPEN * r_u } else { MAX_OPEN * r_u };
    let c_shift = cell_shift_total(obs, mp);
    let mut cum_bg = vec![0.0f32; c_u + 1];
    for k in 0..c_u { cum_bg[k + 1] = cum_bg[k] + mp.bg_col_cost(obs, k); }
    let k0 = searchsorted_i32(&xs_int, g_min_l);
    let init_cost = cum_bg[k0];
    let last_x = *xs_int.last().unwrap_or(&0);
    let max_x = if open_right { (last_x + 1).max(1) } else { (last_x + half_l + 1).max(1) };
    let min_end = if open_right { last_x as f64 + 0.5 } else if c_u >= 2 { 1.0f64.max((xs_int[find_last_active_col(obs, 0.04)] - half_l - 1) as f64) } else { 1.0 };
    let q = q.max(1);
    let max_b = (max_x as f64 * q as f64).ceil() as usize + (adv.iter().map(|&a| (a as f64).max(1.0)).fold(1.0f64, f64::max) * q as f64).ceil().max(12.0) as usize + 8;
    let owned_sp;
    let (sp_y, g2_y): (&[f32], &[f32]) = if let Some((s, g, _)) = sp_y_pre { (s, g) } else { owned_sp = build_sp_y(sp, &ys_int, use_g2); (&owned_sp.0, &owned_sp.1) };
    let can_prune = suff.is_empty() && lm_scale >= 0.0;
    let gb_eff = if !record_paths && can_prune && !open_right { gb } else { None };
    let (bk, raw_cap) = (beam_k.max(8), (beam_k.max(8) * 3).max(24));
    sc.carry_pool.clear(); sc.carry_pool.resize(c_stride, 0.0);
    sc.cur_carry.resize(c_stride, 0.0); sc.tmp_carry.resize(c_stride, 0.0);
    sc.tmp_pred.resize(r_u, 0.0); if use_g2 { sc.tmp_g2.resize(r_u, 0.0); }
    if sc.node_cnt.len() < trie.n_nodes { sc.node_cnt.resize(trie.n_nodes, 0); }
    let mut buckets: Vec<Vec<TrieBoxEntry>> = vec![Vec::new(); max_b + 1];
    buckets[0].push(TrieBoxEntry { sort_key: init_cost, closed_tot: init_cost, closed_phys: init_cost, pen: 0.0, k_open: k0, carry_off: 0, trie_u: 0, lead_sp: 0, depth: 0, node: -1 });
    let (mut arena, mut term_paths, mut best_term, mut ents, mut kept) = (Vec::new(), Vec::new(), INF_COST, Vec::new(), Vec::with_capacity(bk));

    for b in 0..max_b {
        if buckets[b].is_empty() { continue; }
        std::mem::swap(&mut ents, &mut buckets[b]);
        ents.sort_by(|a, b| a.sort_key.partial_cmp(&b.sort_key).unwrap_or(std::cmp::Ordering::Equal));
        kept.clear();
        for e in ents.drain(..) {
            if kept.len() >= bk { break; }
            if !record_paths && can_prune && e.sort_key >= best_term { continue; }
            if sc.node_cnt[e.trie_u] >= 2 { continue; }
            sc.node_cnt[e.trie_u] += 1; kept.push(e);
        }
        for e in &kept { sc.node_cnt[e.trie_u] = 0; }
        let lim_b = eff_limit(best_term, gb_eff, g_slack);
        for ent in kept.drain(..) {
            if !record_paths && can_prune && ent.sort_key >= lim_b { continue; }
            let (u, p_int, cd) = (ent.trie_u, round_even_i32(ent.pen), ent.depth as usize);
            sc.cur_carry.copy_from_slice(&sc.carry_pool[ent.carry_off..ent.carry_off + c_stride]);
            if u > 0 && trie.word_cost[u] >= 0.0 && ent.lead_sp != 5 && ent.pen >= min_end && cd >= pref.len() && (suff.is_empty() || matches_suffix(&arena, ent.node, suff)) {
                let tail = flush_open_cols(obs, ent.k_open, &sc.cur_carry, use_g2, mp, &cum_bg, open_right);
                let t_tot = ent.closed_tot + tail + lm_scale * (trie.word_cost[u] - trie.min_cost[u]).max(0.0);
                if t_tot < best_term { best_term = t_tot; if let Some(a) = gb_eff { update_global_best(a, t_tot); } }
                if record_paths { term_paths.push((t_tot, ent.closed_phys + tail, ent.node)); }
            }
            if p_int >= max_x || cd >= max_len { continue; }
            let cur_eff = eff_limit(best_term, gb_eff, g_slack);
            fill_trie_trans(trie, u, ent.lead_sp, cd, sp.n_c, lm_scale, &mut sc.trans);
            for ti in 0..sc.trans.len() {
                let (ci, v, dlm, nl) = sc.trans[ti];
                if cd < pref.len() && ci as i32 != pref[cd] { continue; }
                let np_x = ent.pen + (adv[ci] as f64).max(1.0);
                let nb = round_even_i32(np_x * q as f64);
                if nb < 0 || nb as usize > max_b { continue; }
                let new_ko = searchsorted_i32(&xs_int, round_even_i32(np_x) + g_min_l).max(ent.k_open).min(c_u);
                let (close_c, lb) = box_step_carry(obs, sp_y, g2_y, wg_u, sp.x_pad, &xs_int, ci, p_int, ent.k_open, new_ko, use_g2, mp, sc);
                let (n_phys, n_tot) = (ent.closed_phys + close_c, ent.closed_tot + close_c + dlm);
                let skey = n_tot + lb;
                if !record_paths && can_prune && skey >= cur_eff { continue; }
                let bv = &mut buckets[nb as usize];
                let mk = |ar: &mut Vec<ArenaNode>| if record_paths { let nn = ar.len() as i32; ar.push(ArenaNode { parent: ent.node, ch: ci as i32 }); nn } else { -1 };
                if bv.len() >= raw_cap {
                    let (mut wi, mut wk) = (0usize, bv[0].sort_key);
                    for (i, e) in bv.iter().enumerate().skip(1) { if e.sort_key > wk { wk = e.sort_key; wi = i; } }
                    if skey >= wk { continue; }
                    let co = bv[wi].carry_off;
                    sc.carry_pool[co..co + c_stride].copy_from_slice(&sc.tmp_carry);
                    bv[wi] = TrieBoxEntry { sort_key: skey, closed_tot: n_tot, closed_phys: n_phys, pen: np_x, k_open: new_ko, carry_off: co, trie_u: v, lead_sp: nl, depth: ent.depth.saturating_add(1), node: mk(&mut arena) };
                } else {
                    let co = sc.carry_pool.len();
                    sc.carry_pool.extend_from_slice(&sc.tmp_carry);
                    bv.push(TrieBoxEntry { sort_key: skey, closed_tot: n_tot, closed_phys: n_phys, pen: np_x, k_open: new_ko, carry_off: co, trie_u: v, lead_sp: nl, depth: ent.depth.saturating_add(1), node: mk(&mut arena) });
                }
            }
        }
    }
    let fb = if best_term < INF_COST * 0.5 { best_term + c_shift } else { INF_COST };
    if !record_paths { return (fb, Vec::new()); }
    term_paths.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    (fb, term_paths.into_iter().map(|(t, p, n)| (t + c_shift, p + c_shift, reconstruct_seq(&arena, n))).collect())
}

#[allow(clippy::too_many_arguments)]
fn solve_dp_trie_point(
    obs: &ObsView, sp: &SpriteView, psf: Option<&PsfTables>, xr: &[i32], yr: &[i32], adv: &[f32], sx0: i32, br: i32,
    mp: ModelParams, q: i32, open_right: bool, pref: &[i32], suff: &[i32], trie: &TrieView,
    lm_scale: f32, beam_k: usize, max_len: usize, record_paths: bool, gb: Option<&AtomicU32>, g_slack: f32, sc: &mut Scratch,
) -> (f32, Vec<(f32, f32, Vec<i32>)>) {
    let Some(mut gc) = build_grid_context(obs, xr, yr, adv, sp.base_y, sx0, br, mp, open_right) else { return (INF_COST, Vec::new()); };
    if !open_right && obs.n_cols >= 2 {
        let mean_adv = adv.iter().map(|&a| (a as f64).max(1.0)).sum::<f64>() / adv.len().max(1) as f64;
        gc.min_end = (0.5 * mean_adv).max((gc.xs_int[find_last_active_col(obs, 0.04)] - if mp.model == MODEL_GMM_EXACT { mp.pert_r.max(2) } else { 2 }) as f64);
    }
    let (q, nc, max_x_u, c_shift) = (q.max(1), sp.n_c, gc.max_x as usize, cell_shift_total(obs, mp));
    let max_adv_i = adv.iter().map(|&a| a.ceil() as i32).max().unwrap_or(1).max(1);
    let max_b = (gc.max_x as f64 * q as f64).ceil() as usize + (max_adv_i * q).max(20) as usize;
    let stride = (max_x_u + 1) * nc;
    fill_point_cost_mat(obs, sp, psf, &gc, mp, max_x_u, None, sc);
    let can_prune = suff.is_empty() && lm_scale >= 0.0;
    let gb_eff = if !record_paths && can_prune && !open_right { gb } else { None };
    let (bk, raw_cap) = (beam_k.max(8), (beam_k.max(8) * 3).max(24));
    if sc.node_cnt.len() < trie.n_nodes { sc.node_cnt.resize(trie.n_nodes, 0); }
    let mut buckets: Vec<Vec<TriePtEntry>> = vec![Vec::new(); max_b + 1];
    buckets[0].push(TriePtEntry { tot: gc.init_cost, phys: gc.init_cost, pen: 0.0, prev_p: 0, trie_u: 0, lead_sp: 0, depth: 0, node: -1 });
    let (mut arena, mut term_paths, mut best_term, mut ents, mut kept) = (Vec::new(), Vec::new(), INF_COST, Vec::new(), Vec::with_capacity(bk));

    for b in 0..max_b {
        if buckets[b].is_empty() { continue; }
        std::mem::swap(&mut ents, &mut buckets[b]);
        ents.sort_by(|a, b| a.tot.partial_cmp(&b.tot).unwrap_or(std::cmp::Ordering::Equal));
        kept.clear();
        for e in ents.drain(..) {
            if kept.len() >= bk { break; }
            if !record_paths && can_prune && e.tot >= best_term { continue; }
            if sc.node_cnt[e.trie_u] >= 2 { continue; }
            sc.node_cnt[e.trie_u] += 1; kept.push(e);
        }
        for e in &kept { sc.node_cnt[e.trie_u] = 0; }
        let lim_b = eff_limit(best_term, gb_eff, g_slack);
        for ent in kept.drain(..) {
            if !record_paths && can_prune && ent.tot >= lim_b { continue; }
            let (u, p_int, cd) = (ent.trie_u, round_even_i32(ent.pen), ent.depth as usize);
            let p_u = p_int.max(0) as usize;
            let ke = gc.k_of_x[p_u.min(gc.k_of_x.len() - 1)];
            if u > 0 && trie.word_cost[u] >= 0.0 && ent.lead_sp != 5 && ent.pen >= gc.min_end && cd >= pref.len() && (suff.is_empty() || matches_suffix(&arena, ent.node, suff)) {
                let last_ci = if ent.node >= 0 { arena[ent.node as usize].ch } else { -1 };
                let tail = point_tail(obs, sp, &gc, mp, p_int, ent.prev_p, last_ci, ke, &mut sc.d2_buf);
                let t_tot = ent.tot + tail + lm_scale * (trie.word_cost[u] - trie.min_cost[u]).max(0.0);
                if t_tot < best_term { best_term = t_tot; if let Some(a) = gb_eff { update_global_best(a, t_tot); } }
                if record_paths { term_paths.push((t_tot, ent.phys + tail, ent.node)); }
            }
            if p_int >= gc.max_x || p_u > max_x_u || cd >= max_len { continue; }
            let cur_eff = eff_limit(best_term, gb_eff, g_slack);
            fill_trie_trans(trie, u, ent.lead_sp, cd, nc, lm_scale, &mut sc.trans);
            for ti in 0..sc.trans.len() {
                let (ci, v, dlm, nl) = sc.trans[ti];
                if cd < pref.len() && ci as i32 != pref[cd] { continue; }
                let np_x = ent.pen + (adv[ci] as f64).max(1.0);
                let nb = round_even_i32(np_x * q as f64);
                if nb < 0 || nb as usize > max_b { continue; }
                let d_idx = (round_even_i32(np_x) - p_int - gc.adv_i[ci] + 1).clamp(0, 2) as usize;
                let step_phys = sc.cost_mat[d_idx * stride + p_u * nc + ci];
                let (nphys, ntot) = (ent.phys + step_phys, ent.tot + step_phys + dlm);
                if !record_paths && can_prune && ntot >= cur_eff { continue; }
                let bv = &mut buckets[nb as usize];
                let mk = |ar: &mut Vec<ArenaNode>| if record_paths { let nn = ar.len() as i32; ar.push(ArenaNode { parent: ent.node, ch: ci as i32 }); nn } else { -1 };
                if bv.len() >= raw_cap {
                    let (mut wi, mut wt) = (0usize, bv[0].tot);
                    for (i, e) in bv.iter().enumerate().skip(1) { if e.tot > wt { wt = e.tot; wi = i; } }
                    if ntot >= wt { continue; }
                    bv[wi] = TriePtEntry { tot: ntot, phys: nphys, pen: np_x, prev_p: p_int, trie_u: v, lead_sp: nl, depth: ent.depth.saturating_add(1), node: mk(&mut arena) };
                } else {
                    bv.push(TriePtEntry { tot: ntot, phys: nphys, pen: np_x, prev_p: p_int, trie_u: v, lead_sp: nl, depth: ent.depth.saturating_add(1), node: mk(&mut arena) });
                }
            }
        }
    }
    let fb = if best_term < INF_COST * 0.5 { best_term + c_shift } else { INF_COST };
    if !record_paths { return (fb, Vec::new()); }
    term_paths.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    (fb, term_paths.into_iter().map(|(t, p, n)| (t + c_shift, p + c_shift, reconstruct_seq(&arena, n))).collect())
}

#[inline]
fn write_vw(paths: Vec<(f32, f32, Vec<i32>, i32)>, top_k: usize, max_len: usize, out_seqs: *mut i32, out_lens: *mut i32, out_phys: *mut f32, out_tot: *mut f32, out_ss: Option<*mut i32>, out_count: *mut i32) {
    let seqs_s = unsafe { slice::from_raw_parts_mut(out_seqs, top_k * max_len) }; seqs_s.fill(-1);
    let (lens_s, phys_s, tot_s) = unsafe { (slice::from_raw_parts_mut(out_lens, top_k), slice::from_raw_parts_mut(out_phys, top_k), slice::from_raw_parts_mut(out_tot, top_k)) };
    let mut ss_s = out_ss.map(|p| unsafe { slice::from_raw_parts_mut(p, top_k) });
    let (mut seen, mut w) = (HashMap::new(), 0usize);
    for (t, p, seq, s) in paths {
        if w >= top_k { break; }
        if seq.is_empty() || seq.len() > max_len || seen.contains_key(&seq) { continue; }
        seen.insert(seq.clone(), ());
        for (i, &c) in seq.iter().enumerate() { seqs_s[w * max_len + i] = c; }
        lens_s[w] = seq.len() as i32; phys_s[w] = p; tot_s[w] = t;
        if let Some(ref mut ss) = ss_s { ss[w] = s; }
        w += 1;
    }
    unsafe { *out_count = w as i32 };
}

macro_rules! unpack_obs_sp {
    ($obs_p:expr, $m:expr, $r:expr, $c:expr, $xr:expr, $yr:expr, $sp_p:expr, $g2_p:expr, $nc:expr, $hg:expr, $wg:expr, $by:expr, $xp:expr, $model:expr) => {{
        if $obs_p.is_null() || $xr.is_null() || $yr.is_null() || $sp_p.is_null() { return -1; }
        if $model == MODEL_CONTINUOUS_PSF && $g2_p.is_null() { return -2; }
        let (mu, ru, cu, ncu, hgu, wgu) = ($m as usize, $r as usize, $c as usize, $nc as usize, $hg as usize, $wg as usize);
        let obs = ObsView { data: unsafe { slice::from_raw_parts($obs_p, mu * ru * cu) }, m_frames: mu, n_rows: ru, n_cols: cu };
        let xr = unsafe { slice::from_raw_parts($xr, cu) };
        let yr = unsafe { slice::from_raw_parts($yr, ru) };
        let g2 = if $g2_p.is_null() { None } else { Some(unsafe { slice::from_raw_parts($g2_p, ncu * hgu * wgu) }) };
        let sp = SpriteView { sprites: unsafe { slice::from_raw_parts($sp_p, ncu * hgu * wgu) }, grad2: g2, n_c: ncu, h_g: hgu, w_g: wgu, base_y: $by, x_pad: $xp };
        (obs, xr, yr, sp)
    }};
}

macro_rules! unpack_opt {
    ($ptr:expr, $n:expr) => { if $n > 0 && !$ptr.is_null() { unsafe { slice::from_raw_parts($ptr, $n as usize) } } else { &[] } };
}

#[no_mangle]
pub extern "C" fn unmosaic_core_version() -> u32 { ABI_VERSION }

#[no_mangle]
pub extern "C" fn unmosaic_prep_sprites(sprites_in: *const f32, n_c: i32, h_g: i32, w_g: i32, bh: i32, bw: i32, compute_grad2: i32, out_sprites: *mut f32, out_grad2: *mut f32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n_c <= 0 || h_g <= 0 || w_g <= 0 { return 0; }
        if sprites_in.is_null() || out_sprites.is_null() { return -1; }
        let (want_g2, nc_u, h_u, w_u) = (compute_grad2 != 0 && !out_grad2.is_null(), n_c as usize, h_g as usize, w_g as usize);
        let plane = h_u * w_u;
        let inp = unsafe { slice::from_raw_parts(sprites_in, nc_u * plane) };
        let out_sp = unsafe { slice::from_raw_parts_mut(out_sprites, nc_u * plane) };
        let (bh_u, bw_u) = (bh.max(1) as usize, bw.max(1) as usize);
        let (do_box, py0, px0, inv_a) = (bh_u > 1 || bw_u > 1, (bh_u / 2) as isize, (bw_u / 2) as isize, 1.0f64 / (bh_u * bw_u) as f64);
        let mut g2_s: Vec<&mut [f32]> = if want_g2 { unsafe { slice::from_raw_parts_mut(out_grad2, nc_u * plane) }.chunks_mut(plane).collect() } else { Vec::new() };
        let mut jobs: Vec<(usize, &mut [f32], Option<&mut [f32]>)> = if want_g2 {
            out_sp.chunks_mut(plane).zip(g2_s.drain(..)).enumerate().map(|(i, (a, b))| (i, a, Some(b))).collect()
        } else { out_sp.chunks_mut(plane).enumerate().map(|(i, a)| (i, a, None)).collect() };
        par_for_chunks(&mut jobs, 0, |_, chunk| {
            let (mut ii, st) = (if do_box { vec![0.0f64; (h_u + 1) * (w_u + 1)] } else { Vec::new() }, w_u + 1);
            for (ci, dsp, dg2) in chunk.iter_mut() {
                let src = &inp[*ci * plane..(*ci + 1) * plane];
                if do_box {
                    ii[..st].fill(0.0);
                    for y in 0..h_u {
                        ii[(y + 1) * st] = 0.0;
                        let mut rs = 0.0f64;
                        for x in 0..w_u { rs += src[y * w_u + x] as f64; ii[(y + 1) * st + x + 1] = ii[y * st + x + 1] + rs; }
                    }
                    for y in 0..h_u {
                        let (y0, y1) = ((y as isize - py0).max(0) as usize, (y as isize - py0 + bh_u as isize).clamp(0, h_u as isize) as usize);
                        for x in 0..w_u {
                            let (x0, x1) = ((x as isize - px0).max(0) as usize, (x as isize - px0 + bw_u as isize).clamp(0, w_u as isize) as usize);
                            dsp[y * w_u + x] = ((ii[y1 * st + x1] - ii[y0 * st + x1] - ii[y1 * st + x0] + ii[y0 * st + x0]) * inv_a) as f32;
                        }
                    }
                } else { dsp.copy_from_slice(src); }
                if let Some(go) = dg2.as_deref_mut() {
                    for y in 0..h_u {
                        for x in 0..w_u {
                            let gy = if h_u < 2 { 0.0 } else if y == 0 { dsp[w_u + x] - dsp[x] } else if y + 1 == h_u { dsp[(h_u - 1) * w_u + x] - dsp[(h_u - 2) * w_u + x] } else { 0.5 * (dsp[(y + 1) * w_u + x] - dsp[(y - 1) * w_u + x]) };
                            let gx = if w_u < 2 { 0.0 } else if x == 0 { dsp[y * w_u + 1] - dsp[y * w_u] } else if x + 1 == w_u { dsp[y * w_u + w_u - 1] - dsp[y * w_u + w_u - 2] } else { 0.5 * (dsp[y * w_u + x + 1] - dsp[y * w_u + x - 1]) };
                            go[y * w_u + x] = gy * gy + gx * gx;
                        }
                    }
                }
            }
        });
        0
    })).unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_batch_score(
    obs_p: *const f32, m: i32, r: i32, c: i32, xr_p: *const i32, yr_p: *const i32, sp_p: *const f32, g2_p: *const f32, adv_p: *const f32,
    nc: i32, hg: i32, wg: i32, by: i32, xp: i32, sx_p: *const i32, br_p: *const i32, nj: i32,
    model: i32, pr: i32, so: f32, sp_s: f32, q: i32, open_r: i32, uni_p: *const f32, lm_w: f32, mt: i32, out_p: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if nj <= 0 { return 0; }
        if out_p.is_null() { return -1; }
        if m <= 0 || r <= 0 || c <= 0 || nc <= 0 || hg <= 0 || wg <= 0 { unsafe { slice::from_raw_parts_mut(out_p, nj as usize) }.fill(INF_COST); return 0; }
        if adv_p.is_null() || sx_p.is_null() || br_p.is_null() { return -1; }
        let (obs, xr, yr, sp) = unpack_obs_sp!(obs_p, m, r, c, xr_p, yr_p, sp_p, g2_p, nc, hg, wg, by, xp, model);
        let (adv, sxs, brs, out) = unsafe { (slice::from_raw_parts(adv_p, nc as usize), slice::from_raw_parts(sx_p, nj as usize), slice::from_raw_parts(br_p, nj as usize), slice::from_raw_parts_mut(out_p, nj as usize)) };
        let dfa = DfaSpec { uni: if uni_p.is_null() { None } else { Some(unsafe { slice::from_raw_parts(uni_p, nc as usize) }) }, lm_weight: lm_w, ..DfaSpec::empty() };
        let (mp, max_l) = (ModelParams::new(model, pr, so, sp_s), (c as usize * 3).max(32));
        let (psf, c_shift) = (PsfTables::build(&sp, mp), cell_shift_total(&obs, mp));
        let gb = seed_gb(out[0], open_r, c_shift);
        let gb_opt = if nj >= 4 && open_r == 0 { Some(&gb) } else { None };
        par_for_chunks(out, mt, |start, ch| {
            let mut sc = Scratch::default();
            for (li, d) in ch.iter_mut().enumerate() { let ji = start + li; *d = solve_dp_point(&obs, &sp, psf.as_ref(), xr, yr, adv, sxs[ji], brs[ji], mp, q, open_r != 0, 1, &dfa, max_l, false, gb_opt, 0.0, &mut sc).0; }
        });
        0
    })).unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_variable_width(
    obs_p: *const f32, m: i32, r: i32, c: i32, xr_p: *const i32, yr_p: *const i32, sp_p: *const f32, g2_p: *const f32, adv_p: *const f32,
    nc: i32, hg: i32, wg: i32, by: i32, xp: i32, sx0: i32, br: i32,
    model: i32, pr: i32, so: f32, sp_s: f32, q: i32, open_r: i32, k_keep: i32,
    sub_p: *const i32, n_sub: i32, kmp_p: *const i32, n_forb: i32, pref_p: *const i32, n_pref: i32, suff_p: *const i32, n_suff: i32,
    any_sub: i32, col_p: *const i32, m_cand: i32, uni_p: *const f32, lm_w: f32, top_k: i32, max_len: i32,
    os_p: *mut i32, ol_p: *mut i32, op_p: *mut f32, ot_p: *mut f32, oss_p: *mut i32, oc_p: *mut i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if oc_p.is_null() { return -1; }
        unsafe { *oc_p = 0 };
        if top_k <= 0 || max_len <= 0 || m <= 0 || r <= 0 || c <= 0 || nc <= 0 || hg <= 0 || wg <= 0 { return 0; }
        if adv_p.is_null() || os_p.is_null() || ol_p.is_null() || op_p.is_null() || ot_p.is_null() { return -1; }
        let (obs, xr, yr, sp) = unpack_obs_sp!(obs_p, m, r, c, xr_p, yr_p, sp_p, g2_p, nc, hg, wg, by, xp, model);
        let adv = unsafe { slice::from_raw_parts(adv_p, nc as usize) };
        let kmp = if n_forb > 0 && !kmp_p.is_null() { Some(unsafe { slice::from_raw_parts(kmp_p, n_forb as usize * nc as usize) }) } else { None };
        let masks_v = if m_cand > 0 && !col_p.is_null() { build_allowed_masks(Some(unsafe { slice::from_raw_parts(col_p, c as usize * m_cand as usize) }), m_cand as usize, c as usize, nc as usize) } else { None };
        let dfa = DfaSpec { subseq: unpack_opt!(sub_p, n_sub), kmp, n_forb: if kmp.is_some() { n_forb as usize } else { 0 }, pref: unpack_opt!(pref_p, n_pref), suff: unpack_opt!(suff_p, n_suff), accept_any_subseq: any_sub != 0, masks: masks_v.as_deref(), uni: if uni_p.is_null() { None } else { Some(unsafe { slice::from_raw_parts(uni_p, nc as usize) }) }, lm_weight: lm_w };
        let (mp, mut sc) = (ModelParams::new(model, pr, so, sp_s), Scratch::default());
        let psf = PsfTables::build(&sp, mp);
        let (_, paths) = solve_dp_point(&obs, &sp, psf.as_ref(), xr, yr, adv, sx0, br, mp, q, open_r != 0, k_keep.max(1) as usize, &dfa, max_len as usize, true, None, INF_COST, &mut sc);
        write_vw(paths, top_k as usize, max_len as usize, os_p, ol_p, op_p, ot_p, if oss_p.is_null() { None } else { Some(oss_p) }, oc_p);
        0
    })).unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_cjk_slot_batch(
    obs_p: *const f32, m: i32, r: i32, c: i32, xr_p: *const i32, yr_p: *const i32, sp_p: *const f32, g2_p: *const f32,
    nc: i32, hg: i32, wg: i32, by: i32, xp: i32, adv: f32, sx_p: *const i32, br_p: *const i32, ncs_p: *const i32, nj: i32,
    model: i32, pr: i32, so: f32, sp_s: f32, pen_n: f32, mt: i32, out_t_p: *mut f32, out_mat_p: *mut f32, out_unc_p: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if nj <= 0 { return 0; }
        if out_t_p.is_null() { return -1; }
        if m <= 0 || r <= 0 || c <= 0 || nc <= 0 || hg <= 0 || wg <= 0 { unsafe { slice::from_raw_parts_mut(out_t_p, nj as usize) }.fill(INF_COST); return 0; }
        if sx_p.is_null() || br_p.is_null() || ncs_p.is_null() { return -1; }
        let (obs, xr, yr, sp) = unpack_obs_sp!(obs_p, m, r, c, xr_p, yr_p, sp_p, g2_p, nc, hg, wg, by, xp, model);
        let (sxs, brs, ncs, out_t) = unsafe { (slice::from_raw_parts(sx_p, nj as usize), slice::from_raw_parts(br_p, nj as usize), slice::from_raw_parts(ncs_p, nj as usize), slice::from_raw_parts_mut(out_t_p, nj as usize)) };
        let mp = ModelParams::new(model, pr, so, sp_s);
        let psf = PsfTables::build(&sp, mp);
        if nj == 1 && !out_mat_p.is_null() {
            let mut sc = Scratch::default();
            let nch = ncs[0].max(0) as usize;
            let (tot, unc) = score_cjk_slot_job(&obs, &sp, psf.as_ref(), xr, yr, adv, sxs[0], brs[0], nch, mp, pen_n, Some(unsafe { slice::from_raw_parts_mut(out_mat_p, nch * nc as usize) }), &mut sc);
            out_t[0] = tot; if !out_unc_p.is_null() { unsafe { *out_unc_p = unc }; } return 0;
        }
        let init_b = if out_t[0].is_finite() && out_t[0] < INF_COST * 0.5 { out_t[0] } else { INF_COST };
        let gb = AtomicU32::new(init_b.to_bits());
        let gb_opt = if nj >= 2 { Some(&gb) } else { None };
        let mut by_key: HashMap<(i32, i32), Vec<(usize, usize)>> = HashMap::new();
        for ji in 0..(nj as usize) { by_key.entry((brs[ji], sxs[ji])).or_default().push((ji, ncs[ji].max(0) as usize)); }
        let groups: Vec<(i32, i32, Vec<(usize, usize)>)> = by_key.into_iter().map(|((br_k, sx_k), mut v)| { v.sort_by_key(|&(_, n)| n); (br_k, sx_k, v) }).collect();
        let mut res_slots: Vec<Vec<(usize, f32)>> = vec![Vec::new(); groups.len()];
        let mut jobs_pack: Vec<((i32, i32, &[ (usize, usize) ]), &mut Vec<(usize, f32)>)> = groups.iter().zip(res_slots.iter_mut()).map(|(g, r)| ((g.0, g.1, g.2.as_slice()), r)).collect();
        par_for_chunks(&mut jobs_pack, mt, |_, ch| {
            let mut sc = Scratch::default();
            for ((br_k, sx_k, jlist), dst) in ch.iter_mut() {
                **dst = score_cjk_slots_grouped(&obs, &sp, psf.as_ref(), xr, yr, adv, *sx_k, *br_k, jlist, mp, pen_n, gb_opt, &mut sc);
            }
        });
        for v in res_slots { for (ji, val) in v { out_t[ji] = val; } }
        0
    })).unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_box_mean_batch_score(
    obs_p: *const f32, m: i32, r: i32, c: i32, xr_p: *const i32, yr_p: *const i32, sp_p: *const f32, g2_p: *const f32, adv_p: *const f32,
    nc: i32, hg: i32, wg: i32, by: i32, xp: i32, sx_p: *const i32, br_p: *const i32, nj: i32,
    model: i32, pr: i32, so: f32, sp_s: f32, q: i32, open_r: i32, uni_p: *const f32, lm_w: f32, bm_w: i32, bk: i32, mt: i32, out_p: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if nj <= 0 { return 0; }
        if out_p.is_null() { return -1; }
        if m <= 0 || r <= 0 || c <= 0 || nc <= 0 || hg <= 0 || wg <= 0 { unsafe { slice::from_raw_parts_mut(out_p, nj as usize) }.fill(INF_COST); return 0; }
        if adv_p.is_null() || sx_p.is_null() || br_p.is_null() { return -1; }
        let (obs, xr, yr, sp) = unpack_obs_sp!(obs_p, m, r, c, xr_p, yr_p, sp_p, g2_p, nc, hg, wg, by, xp, model);
        let (adv, sxs, brs, out) = unsafe { (slice::from_raw_parts(adv_p, nc as usize), slice::from_raw_parts(sx_p, nj as usize), slice::from_raw_parts(br_p, nj as usize), slice::from_raw_parts_mut(out_p, nj as usize)) };
        let dfa = DfaSpec { uni: if uni_p.is_null() { None } else { Some(unsafe { slice::from_raw_parts(uni_p, nc as usize) }) }, lm_weight: lm_w, ..DfaSpec::empty() };
        let (mp, max_l, use_g2) = (ModelParams::new(model, pr, so, sp_s), (c as usize * 3).max(32), model == MODEL_CONTINUOUS_PSF);
        let gb = seed_gb(out[0], open_r, cell_shift_total(&obs, mp));
        let gb_opt = if nj >= 4 && open_r == 0 { Some(&gb) } else { None };
        let g_min_l = if bm_w > 0 { find_sprite_x_bounds(&sp, bm_w).0 } else { 0 };
        let mut br_cache: HashMap<i32, (Vec<f32>, Vec<f32>)> = HashMap::new();
        for &br_v in brs { br_cache.entry(br_v).or_insert_with(|| { let ys: Vec<i32> = yr.iter().map(|&v| sp.base_y - br_v + v).collect(); build_sp_y(&sp, &ys, use_g2) }); }
        par_for_chunks(out, mt, |start, ch| {
            let mut sc = Scratch::default();
            for (li, d) in ch.iter_mut().enumerate() {
                let ji = start + li;
                let pair = br_cache.get(&brs[ji]).map(|(a, b)| (a.as_slice(), b.as_slice(), g_min_l));
                *d = solve_dp_box_mean(&obs, &sp, pair, xr, yr, adv, sxs[ji], brs[ji], mp, q, open_r != 0, 1, &dfa, bm_w, bk.max(4) as usize, max_l, false, gb_opt, 0.0, &mut sc).0;
            }
        });
        0
    })).unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_box_mean_variable_width(
    obs_p: *const f32, m: i32, r: i32, c: i32, xr_p: *const i32, yr_p: *const i32, sp_p: *const f32, g2_p: *const f32, adv_p: *const f32,
    nc: i32, hg: i32, wg: i32, by: i32, xp: i32, sx0: i32, br: i32,
    model: i32, pr: i32, so: f32, sp_s: f32, q: i32, open_r: i32, k_keep: i32,
    sub_p: *const i32, n_sub: i32, kmp_p: *const i32, n_forb: i32, pref_p: *const i32, n_pref: i32, suff_p: *const i32, n_suff: i32,
    any_sub: i32, col_p: *const i32, m_cand: i32, uni_p: *const f32, lm_w: f32, bm_w: i32, bk: i32, top_k: i32, max_len: i32,
    os_p: *mut i32, ol_p: *mut i32, op_p: *mut f32, ot_p: *mut f32, oss_p: *mut i32, oc_p: *mut i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if oc_p.is_null() { return -1; }
        unsafe { *oc_p = 0 };
        if top_k <= 0 || max_len <= 0 || m <= 0 || r <= 0 || c <= 0 || nc <= 0 || hg <= 0 || wg <= 0 { return 0; }
        if adv_p.is_null() || os_p.is_null() || ol_p.is_null() || op_p.is_null() || ot_p.is_null() { return -1; }
        let (obs, xr, yr, sp) = unpack_obs_sp!(obs_p, m, r, c, xr_p, yr_p, sp_p, g2_p, nc, hg, wg, by, xp, model);
        let adv = unsafe { slice::from_raw_parts(adv_p, nc as usize) };
        let kmp = if n_forb > 0 && !kmp_p.is_null() { Some(unsafe { slice::from_raw_parts(kmp_p, n_forb as usize * nc as usize) }) } else { None };
        let masks_v = if m_cand > 0 && !col_p.is_null() { build_allowed_masks(Some(unsafe { slice::from_raw_parts(col_p, c as usize * m_cand as usize) }), m_cand as usize, c as usize, nc as usize) } else { None };
        let dfa = DfaSpec { subseq: unpack_opt!(sub_p, n_sub), kmp, n_forb: if kmp.is_some() { n_forb as usize } else { 0 }, pref: unpack_opt!(pref_p, n_pref), suff: unpack_opt!(suff_p, n_suff), accept_any_subseq: any_sub != 0, masks: masks_v.as_deref(), uni: if uni_p.is_null() { None } else { Some(unsafe { slice::from_raw_parts(uni_p, nc as usize) }) }, lm_weight: lm_w };
        let mut sc = Scratch::default();
        let (_, paths) = solve_dp_box_mean(&obs, &sp, None, xr, yr, adv, sx0, br, ModelParams::new(model, pr, so, sp_s), q, open_r != 0, k_keep.max(1) as usize, &dfa, bm_w, bk.max(4) as usize, max_len as usize, true, None, INF_COST, &mut sc);
        write_vw(paths, top_k as usize, max_len as usize, os_p, ol_p, op_p, ot_p, if oss_p.is_null() { None } else { Some(oss_p) }, oc_p);
        0
    })).unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_cjk_box_mean_batch(
    obs_p: *const f32, m: i32, r: i32, c: i32, xr_p: *const i32, yr_p: *const i32, sp_p: *const f32, g2_p: *const f32,
    nc: i32, hg: i32, wg: i32, by: i32, xp: i32, adv: f32, sx_p: *const i32, br_p: *const i32, ncs_p: *const i32, nj: i32,
    model: i32, pr: i32, so: f32, sp_s: f32, pen_n: f32, bm_w: i32, ks: i32, mt: i32, out_t_p: *mut f32, out_unc_p: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if nj <= 0 { return 0; }
        if out_t_p.is_null() { return -1; }
        if m <= 0 || r <= 0 || c <= 0 || nc <= 0 || hg <= 0 || wg <= 0 { unsafe { slice::from_raw_parts_mut(out_t_p, nj as usize) }.fill(INF_COST); return 0; }
        if sx_p.is_null() || br_p.is_null() || ncs_p.is_null() { return -1; }
        let (obs, xr, yr, sp) = unpack_obs_sp!(obs_p, m, r, c, xr_p, yr_p, sp_p, g2_p, nc, hg, wg, by, xp, model);
        let (sxs, brs, ncs, out_t) = unsafe { (slice::from_raw_parts(sx_p, nj as usize), slice::from_raw_parts(br_p, nj as usize), slice::from_raw_parts(ncs_p, nj as usize), slice::from_raw_parts_mut(out_t_p, nj as usize)) };
        let (mp, (gml, gmr)) = (ModelParams::new(model, pr, so, sp_s), find_sprite_x_bounds(&sp, bm_w.max(1)));
        // The glyph envelope is independent of the baseline, origin and length.
        let mut max_alpha = Vec::new();
        if model == MODEL_EXACT {
            let stride = sp.h_g * sp.w_g;
            max_alpha.resize(stride, 0.0f32);
            for glyph in sp.sprites.chunks_exact(stride) {
                for (v, &x) in max_alpha.iter_mut().zip(glyph) { *v = v.max(x); }
            }
        }
        let bound = if model == MODEL_EXACT && nj > 1 && out_t[0] < INF_COST * 0.5 {
            out_t[0] + 1e-5 * (1.0 + out_t[0].abs())
        } else { f32::INFINITY };
        if nj == 1 {
            let (tot, unc) = score_cjk_box_mean_job(&obs, &sp, xr, yr, adv, sxs[0], brs[0], ncs[0].max(0) as usize, mp, pen_n, ks.max(1) as usize, gml, gmr, &max_alpha, bound);
            out_t[0] = tot; if !out_unc_p.is_null() { unsafe { *out_unc_p = unc }; } return 0;
        }
        par_for_chunks(out_t, mt, |start, ch| {
            for (li, d) in ch.iter_mut().enumerate() { let ji = start + li; *d = score_cjk_box_mean_job(&obs, &sp, xr, yr, adv, sxs[ji], brs[ji], ncs[ji].max(0) as usize, mp, pen_n, ks.max(1) as usize, gml, gmr, &max_alpha, bound).0; }
        });
        0
    })).unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_trie_batch_score(
    obs_p: *const f32, m: i32, r: i32, c: i32, xr_p: *const i32, yr_p: *const i32, sp_p: *const f32, g2_p: *const f32, adv_p: *const f32,
    nc: i32, hg: i32, wg: i32, by: i32, xp: i32, sx_p: *const i32, br_p: *const i32, np: i32,
    model: i32, pr: i32, so: f32, sp_s: f32, q: i32, open_r: i32,
    eo_p: *const i32, ec_p: *const i32, et_p: *const i32, wc_p: *const f32, mc_p: *const f32, tn: i32, te: i32,
    sp_id: i32, lm_sc: f32, bm_w: i32, bk: i32, mt: i32, out_p: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if np <= 0 { return 0; }
        if out_p.is_null() { return -1; }
        if tn <= 0 || m <= 0 || r <= 0 || c <= 0 || nc <= 0 || hg <= 0 || wg <= 0 { unsafe { slice::from_raw_parts_mut(out_p, np as usize) }.fill(INF_COST); return 0; }
        if adv_p.is_null() || sx_p.is_null() || br_p.is_null() || eo_p.is_null() || wc_p.is_null() || mc_p.is_null() || (te > 0 && (ec_p.is_null() || et_p.is_null())) { return -1; }
        let (obs, xr, yr, sp) = unpack_obs_sp!(obs_p, m, r, c, xr_p, yr_p, sp_p, g2_p, nc, hg, wg, by, xp, model);
        let (adv, sxs, brs, out) = unsafe { (slice::from_raw_parts(adv_p, nc as usize), slice::from_raw_parts(sx_p, np as usize), slice::from_raw_parts(br_p, np as usize), slice::from_raw_parts_mut(out_p, np as usize)) };
        let trie = TrieView { edge_off: unsafe { slice::from_raw_parts(eo_p, tn as usize + 1) }, edge_ch: unpack_opt!(ec_p, te), edge_to: unpack_opt!(et_p, te), word_cost: unsafe { slice::from_raw_parts(wc_p, tn as usize) }, min_cost: unsafe { slice::from_raw_parts(mc_p, tn as usize) }, n_nodes: tn as usize, space_id: sp_id };
        let (mp, max_l, bku, use_g2) = (ModelParams::new(model, pr, so, sp_s), (c as usize * 3).max(32), bk.max(8) as usize, model == MODEL_CONTINUOUS_PSF);
        let gb = seed_gb(out[0], open_r, cell_shift_total(&obs, mp));
        let gb_opt = if np >= 4 && open_r == 0 { Some(&gb) } else { None };
        let psf = if bm_w > 0 { None } else { PsfTables::build(&sp, mp) };
        let g_min_l = if bm_w > 0 { find_sprite_x_bounds(&sp, bm_w).0 } else { 0 };
        let mut br_cache: HashMap<i32, (Vec<f32>, Vec<f32>)> = HashMap::new();
        if bm_w > 0 {
            for &br_v in brs { br_cache.entry(br_v).or_insert_with(|| { let ys: Vec<i32> = yr.iter().map(|&v| sp.base_y - br_v + v).collect(); build_sp_y(&sp, &ys, use_g2) }); }
        }
        par_for_chunks(out, mt, |start, ch| {
            let mut sc = Scratch::default();
            for (li, d) in ch.iter_mut().enumerate() {
                let ji = start + li;
                *d = if bm_w > 0 {
                    let pair = br_cache.get(&brs[ji]).map(|(a, b)| (a.as_slice(), b.as_slice(), g_min_l));
                    solve_dp_trie_box_mean(&obs, &sp, pair, xr, yr, adv, sxs[ji], brs[ji], mp, q, open_r != 0, &[], &[], &trie, lm_sc, bm_w, bku, max_l, false, gb_opt, 0.0, &mut sc).0
                } else { solve_dp_trie_point(&obs, &sp, psf.as_ref(), xr, yr, adv, sxs[ji], brs[ji], mp, q, open_r != 0, &[], &[], &trie, lm_sc, bku, max_l, false, gb_opt, 0.0, &mut sc).0 };
            }
        });
        0
    })).unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn unmosaic_dp_trie_variable_width(
    obs_p: *const f32, m: i32, r: i32, c: i32, xr_p: *const i32, yr_p: *const i32, sp_p: *const f32, g2_p: *const f32, adv_p: *const f32,
    nc: i32, hg: i32, wg: i32, by: i32, xp: i32, sx0: i32, br: i32,
    model: i32, pr: i32, so: f32, sp_s: f32, q: i32, open_r: i32, pref_p: *const i32, n_pref: i32, suff_p: *const i32, n_suff: i32,
    eo_p: *const i32, ec_p: *const i32, et_p: *const i32, wc_p: *const f32, mc_p: *const f32, tn: i32, te: i32,
    sp_id: i32, lm_sc: f32, bm_w: i32, bk: i32, top_k: i32, max_len: i32,
    os_p: *mut i32, ol_p: *mut i32, op_p: *mut f32, ot_p: *mut f32, oc_p: *mut i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if oc_p.is_null() { return -1; }
        unsafe { *oc_p = 0 };
        if top_k <= 0 || max_len <= 0 || tn <= 0 || m <= 0 || r <= 0 || c <= 0 || nc <= 0 || hg <= 0 || wg <= 0 { return 0; }
        if adv_p.is_null() || eo_p.is_null() || wc_p.is_null() || mc_p.is_null() || os_p.is_null() || ol_p.is_null() || op_p.is_null() || ot_p.is_null() || (te > 0 && (ec_p.is_null() || et_p.is_null())) { return -1; }
        let (obs, xr, yr, sp) = unpack_obs_sp!(obs_p, m, r, c, xr_p, yr_p, sp_p, g2_p, nc, hg, wg, by, xp, model);
        let adv = unsafe { slice::from_raw_parts(adv_p, nc as usize) };
        let trie = TrieView { edge_off: unsafe { slice::from_raw_parts(eo_p, tn as usize + 1) }, edge_ch: unpack_opt!(ec_p, te), edge_to: unpack_opt!(et_p, te), word_cost: unsafe { slice::from_raw_parts(wc_p, tn as usize) }, min_cost: unsafe { slice::from_raw_parts(mc_p, tn as usize) }, n_nodes: tn as usize, space_id: sp_id };
        let (pref, suff, mp, mut sc) = (unpack_opt!(pref_p, n_pref), unpack_opt!(suff_p, n_suff), ModelParams::new(model, pr, so, sp_s), Scratch::default());
        let psf = if bm_w > 0 { None } else { PsfTables::build(&sp, mp) };
        let (_, paths) = if bm_w > 0 { solve_dp_trie_box_mean(&obs, &sp, None, xr, yr, adv, sx0, br, mp, q, open_r != 0, pref, suff, &trie, lm_sc, bm_w, bk.max(8) as usize, max_len as usize, true, None, INF_COST, &mut sc) }
            else { solve_dp_trie_point(&obs, &sp, psf.as_ref(), xr, yr, adv, sx0, br, mp, q, open_r != 0, pref, suff, &trie, lm_sc, bk.max(8) as usize, max_len as usize, true, None, INF_COST, &mut sc) };
        write_vw(paths.into_iter().map(|(t, p, s)| (t, p, s, 0)).collect(), top_k as usize, max_len as usize, os_p, ol_p, op_p, ot_p, None, oc_p);
        0
    })).unwrap_or(-99)
}
