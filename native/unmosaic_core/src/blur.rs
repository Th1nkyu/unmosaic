//! Separable zero-padded convolution on ink alpha. Each thread only needs
//! one temporary glyph instead of padding a full CJK bank twice.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

#[no_mangle]
pub unsafe extern "C" fn unmosaic_blur_bank(
    src: *const f32,
    n: i32,
    h: i32,
    w: i32,
    weights: *const f32,
    len: i32,
    dst: *mut f32,
) -> i32 {
    if src.is_null()
        || weights.is_null()
        || dst.is_null()
        || n < 1
        || h < 1
        || w < 1
        || len < 1
        || len % 2 == 0
    {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let (n, h, w, r) = (n as usize, h as usize, w as usize, len as usize / 2);
        let plane = h * w;
        let src = slice::from_raw_parts(src, n * plane);
        let k = slice::from_raw_parts(weights, len as usize);
        let dst = slice::from_raw_parts_mut(dst, n * plane);
        // Split exactly on glyph boundaries, never alias input and output.
        let mut jobs: Vec<_> = dst.chunks_exact_mut(plane).collect();
        super::par_for_chunks(&mut jobs, if n < 128 { 1 } else { 8 }, |start, chunk| {
            let mut tmp = vec![0_f32; plane];
            for (j, out) in chunk.iter_mut().enumerate() {
                let glyph = &src[(start + j) * plane..(start + j + 1) * plane];
                tmp.fill(0.);
                out.fill(0.);
                for (row, target) in glyph.chunks_exact(w).zip(tmp.chunks_exact_mut(w)) {
                    if row.iter().all(|&v| v == 0.) {
                        continue;
                    }
                    for (i, &weight) in k.iter().enumerate() {
                        let (a, b) = (r.saturating_sub(i), i.saturating_sub(r));
                        if a >= w || b >= w {
                            continue;
                        }
                        for (d, &s) in target[a..].iter_mut().zip(&row[b..]) {
                            *d += weight * s;
                        }
                    }
                }
                for (i, &weight) in k.iter().enumerate() {
                    let (a, b) = (r.saturating_sub(i), i.saturating_sub(r));
                    if a >= h || b >= h {
                        continue;
                    }
                    for (d, &s) in out[a * w..].iter_mut().zip(&tmp[b * w..]) {
                        *d += weight * s;
                    }
                }
            }
        });
        0
    }))
    .unwrap_or(-3)
}
