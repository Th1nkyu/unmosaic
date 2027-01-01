//! All-frame sentence scoring and robust shared gain / translation fitting.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

// Match the reference least-squares rcond=1e-5 on the singular values
// of J. The eigenvalues of J^T W J are their squares. Most matrices
// pass the cheap trace bound without needing a spectral calculation.
fn full_rank(a: &[[f64; 4]; 3]) -> bool {
    let (x, y, z) = (a[0][0], a[1][1], a[2][2]);
    let (b, c, d) = (a[0][1], a[0][2], a[1][2]);
    let det =
        |u: f64, v: f64, w: f64| u * (v * w - d * d) - b * (b * w - c * d) + c * (b * d - c * v);
    let trace = x + y + z;
    if trace <= 0. {
        return false;
    }
    if det(x, y, z) > 1e-10 * trace.powi(3) {
        return true;
    }
    let q = trace / 3.;
    let p = (((x - q).powi(2) + (y - q).powi(2) + (z - q).powi(2) + 2. * (b * b + c * c + d * d))
        / 6.)
        .sqrt();
    if p == 0. {
        return true;
    }
    let r = (det(x - q, y - q, z - q) / (2. * p.powi(3))).clamp(-1., 1.);
    let cutoff = (q + 2. * p * (r.acos() / 3.).cos()) * 1e-10;
    // Sylvester's criterion for G - cutoff*I.
    x > cutoff
        && (x - cutoff) * (y - cutoff) > b * b
        && det(x - cutoff, y - cutoff, z - cutoff) > 0.
}

// Pivoted 3x3 normal equations, in f64 even though glyph storage is f32.
// An unobservable axis (e.g. a solid row of ink) leaves the prior fit intact.
fn solve(mut a: [[f64; 4]; 3]) -> Option<[f64; 3]> {
    if !full_rank(&a) {
        return None;
    }
    for i in 0..3 {
        for j in i + 1..3 {
            if a[j][i].abs() > a[i][i].abs() {
                a.swap(i, j);
            }
        }
        if a[i][i] == 0. {
            return None;
        }
        for j in i + 1..3 {
            let f = a[j][i] / a[i][i];
            for k in i..4 {
                a[j][k] -= f * a[i][k];
            }
        }
    }
    let mut x = [0.; 3];
    for i in (0..3).rev() {
        x[i] = (a[i][3] - (i + 1..3).map(|j| a[i][j] * x[j]).sum::<f64>()) / a[i][i];
    }
    Some(x)
}

fn loss(pred: &[f64], obs: &[f32]) -> (f64, f64) {
    let (mut sum, mut peak) = (0., 0_f64);
    for frame in obs.chunks_exact(pred.len()) {
        for (&p, &v) in pred.iter().zip(frame) {
            let e = (v as f64 - p.clamp(0., 1.)).powi(2);
            sum += e;
            peak = peak.max(e);
        }
    }
    let floor = (0.012_f64)
        .powi(2)
        .max(16. * (sum - peak) / (obs.len() - 1).max(1) as f64);
    (sum, sum - (peak - floor).max(0.))
}

fn fit(samples: &[[f64; 9]], obs: &[f32], target: &[f64]) -> [f64; 5] {
    let mut pred: Vec<_> = samples.iter().map(|v| v[4]).collect();
    let (sse, robust) = loss(&pred, obs);
    let mut best = [1., 0., 0., sse, robust];
    if pred.iter().filter(|&&v| v > 0.04).count() < 6 {
        return best;
    }
    let (mut gain, mut dx, mut dy) = (1., 0_f64, 0_f64);
    let mut jac: Vec<_> = samples
        .iter()
        .map(|s| [s[4], (s[5] - s[3]) * 0.5, (s[7] - s[1]) * 0.5])
        .collect();
    for _ in 0..5 {
        let mut a = [[0.; 4]; 3];
        for ((&p, &y), j) in pred.iter().zip(target).zip(&jac) {
            let r = y - p;
            let w = (0.012 / r.abs().max(1e-9)).min(1.);
            for i in 0..3 {
                for k in 0..3 {
                    a[i][k] += w * j[i] * j[k];
                }
                a[i][3] += w * j[i] * r;
            }
        }
        let Some(d) = solve(a) else { break };
        gain = (gain + d[0]).clamp(0.8, 1.12);
        dx = (dx + d[1]).clamp(-0.95, 0.95);
        dy = (dy + d[2]).clamp(-0.95, 0.95);
        let (sx, sy) = (if dx >= 0. { 1 } else { -1 }, if dy >= 0. { 1 } else { -1 });
        for ((s, p), j) in samples.iter().zip(&mut pred).zip(&mut jac) {
            let ax = s[(4 + sx) as usize] - s[4];
            let ay = s[(4 + 3 * sy) as usize] - s[4];
            let cross = s[(4 + sx + 3 * sy) as usize] - s[4] - ax - ay;
            let v = s[4] + dx.abs() * ax + dy.abs() * ay + (dx * dy).abs() * cross;
            *p = gain * v;
            *j = [
                v,
                gain * sx as f64 * (ax + dy.abs() * cross),
                gain * sy as f64 * (ay + dx.abs() * cross),
            ];
        }
        let (sse, robust) = loss(&pred, obs);
        if robust < best[4] {
            best = [gain, dx, dy, sse, robust];
        }
        if d.iter().all(|v| v.abs() < 1e-5) {
            break;
        }
    }
    best
}

/// Paths share a glyph bank and sampling grid. Offsets delimit packed glyph IDs.
/// Mode 0 reproduces float32 compositing and squared residuals for final scoring.
/// Mode 1 accumulates all nine translated samples in float64 for fitting.
#[no_mangle]
pub unsafe extern "C" fn unmosaic_line_batch(
    obs: *const f32,
    frames: i32,
    rows: i32,
    cols: i32,
    xs: *const i32,
    ys: *const i32,
    bank: *const f32,
    nc: i32,
    height: i32,
    width: i32,
    adv: *const f32,
    ids: *const i32,
    nids: i32,
    offsets: *const i32,
    paths: i32,
    mode: i32,
    out: *mut f64,
) -> i32 {
    if [frames, rows, cols, nc, height, width, nids, paths]
        .iter()
        .any(|&x| x <= 0)
        || obs.is_null()
        || xs.is_null()
        || ys.is_null()
        || bank.is_null()
        || adv.is_null()
        || ids.is_null()
        || offsets.is_null()
        || out.is_null()
        || !(0..=1).contains(&mode)
    {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let (h, w, n) = (
            height as usize,
            width as usize,
            rows as usize * cols as usize,
        );
        let xs = slice::from_raw_parts(xs, cols as usize);
        let ys = slice::from_raw_parts(ys, rows as usize);
        let obs = slice::from_raw_parts(obs, n * frames as usize);
        let sp = slice::from_raw_parts(bank, nc as usize * h * w);
        let adv = slice::from_raw_parts(adv, nc as usize);
        let ids = slice::from_raw_parts(ids, nids as usize);
        let offsets = slice::from_raw_parts(offsets, paths as usize + 1);
        let out = slice::from_raw_parts_mut(out, paths as usize * 5);
        if offsets[0] != 0
            || offsets[paths as usize] != nids
            || offsets.windows(2).any(|p| p[0] > p[1])
            || ids.iter().any(|&i| i < 0 || i >= nc)
        {
            return -2;
        }
        let mut target = vec![0.; n];
        if mode == 1 {
            for frame in obs.chunks_exact(n) {
                for (t, &v) in target.iter_mut().zip(frame) {
                    *t += v as f64;
                }
            }
            for t in &mut target {
                *t /= frames as f64;
            }
        }
        let mut samples = vec![[0.; 9]; if mode == 1 { n } else { 0 }];
        let mut pred = vec![0_f32; n];
        for (ends, result) in offsets.windows(2).zip(out.chunks_exact_mut(5)) {
            let mut pen = 0_f64;
            samples.fill([0.; 9]);
            pred.fill(0.);
            for &id in &ids[ends[0] as usize..ends[1] as usize] {
                let origin = super::round_even_i32(pen) as i64;
                pen += adv[id as usize] as f64;
                let start = id as usize * h * w;
                for (col, &x) in xs.iter().enumerate() {
                    let x = x as i64 - origin;
                    if x < -1 || x > w as i64 {
                        continue;
                    }
                    for (row, &y) in ys.iter().enumerate() {
                        let k = row * xs.len() + col;
                        if mode == 0 {
                            if (x as usize) < w && (y as usize) < h {
                                pred[k] += sp[start + y as usize * w + x as usize];
                            }
                        } else {
                            for dy in -1..=1 {
                                let iy = (y as i64 - dy) as usize;
                                if iy >= h {
                                    continue;
                                }
                                for dx in -1..=1 {
                                    let ix = (x - dx) as usize;
                                    if ix < w {
                                        samples[k][(4 + dy * 3 + dx) as usize] +=
                                            sp[start + iy * w + ix] as f64;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if mode == 1 {
                result.copy_from_slice(&fit(&samples, obs, &target));
            } else {
                let mut sse = 0.;
                for frame in obs.chunks_exact(n) {
                    for (&o, &v) in frame.iter().zip(&pred) {
                        sse += (o - v.clamp(0., 1.)).powi(2) as f64;
                    }
                }
                result.copy_from_slice(&[1., 0., 0., sse, sse]);
            }
        }
        0
    }))
    .unwrap_or(-3)
}

/// Cartesian product of left and right ink profiles on shared CJK columns.
/// Keep the per-column accumulation order used by the Python reference.
#[no_mangle]
pub unsafe extern "C" fn unmosaic_overlap_scores(
    left: *const f32,
    right: *const f32,
    obs: *const f32,
    nl: i32,
    nr: i32,
    frames: i32,
    cols: i32,
    rows: i32,
    out: *mut f32,
) -> i32 {
    if [nl, nr, frames, cols, rows].iter().any(|&n| n <= 0)
        || left.is_null()
        || right.is_null()
        || obs.is_null()
        || out.is_null()
    {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let (nl, nr, rows) = (nl as usize, nr as usize, rows as usize);
        let size = rows * cols as usize;
        let left = slice::from_raw_parts(left, nl * size);
        let right = slice::from_raw_parts(right, nr * size);
        let obs = slice::from_raw_parts(obs, frames as usize * size);
        let out = slice::from_raw_parts_mut(out, nl * nr);
        for (a, row) in left.chunks_exact(size).zip(out.chunks_exact_mut(nr)) {
            for (b, cost) in right.chunks_exact(size).zip(row) {
                let mut sse = 0.;
                for k in (0..size).step_by(rows) {
                    let mut sum = 0.;
                    for frame in obs.chunks_exact(size) {
                        for i in k..k + rows {
                            let d = (a[i] + b[i]).clamp(0., 1.) - frame[i];
                            sum += d * d;
                        }
                    }
                    sse += sum;
                }
                *cost = sse;
            }
        }
        0
    }))
    .unwrap_or(-3)
}
