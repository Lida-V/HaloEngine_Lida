// RS04 読込比較。整数は固定長、添字はリトルエンディアン。所有権は呼び出し側。
use std::{panic::catch_unwind, slice};

#[no_mangle]
pub extern "C" fn rs_glb_version() -> u32 { 1 }

fn index(bytes: &[u8]) -> usize {
    bytes.iter().rev().fold(0, |a, &b| (a << 8) | usize::from(b))
}

fn expand(p: &[u64], src: &[u8], ids: &[u8], vals: &[u8], out: Option<&mut [u8]>) -> i32 {
    let [n, w, step, count, iw] = [p[0], p[1], p[2], p[3], p[4]].map(|x| x as usize);
    if w == 0 || w > 64 || count > n || !matches!(iw, 1|2|4) { return 1; }
    let Some(size) = n.checked_mul(w) else { return 1; };
    if size > isize::MAX as usize { return 1; }
    // step=0 表現は元の配列がなく、全要素を0から始める場合だけ。
    if step != 0 && (step < w || (n > 0 && (src.len() < w || (n-1) > (src.len()-w)/step))) {
        return 2;
    }
    if count > ids.len()/iw || count > vals.len()/w { return 3; }
    let indices = &ids[..count*iw];
    let mut prev = None;
    for i in indices.chunks_exact(iw).map(index) {
        if i >= n || prev.is_some_and(|j| j >= i) { return 4; }
        prev = Some(i);
    }
    let Some(dst) = out else { return 0; };
    if dst.len() != size { return 5; }
    if step == 0 { dst.fill(0); }
    else if step == w { dst.copy_from_slice(&src[..size]); }
    else {
        for (i, row) in dst.chunks_exact_mut(w).enumerate() {
            row.copy_from_slice(&src[i*step..i*step+w]);
        }
    }
    for (i, row) in indices.chunks_exact(iw).map(index).zip(vals.chunks_exact(w)) {
        dst[i*w..i*w+w].copy_from_slice(row);
    }
    0
}

// 入力3本は呼出中不変のbytes、出力は重ならない専用領域。全ポインタは呼出側で保持する。
#[no_mangle]
pub unsafe extern "C" fn rs_glb_expand(
    args: *const u64, src: *const u8, ids: *const u8, vals: *const u8, out: *mut u8
) -> i32 {
    if usize::BITS != 64 || args.is_null() || src.is_null() || ids.is_null() || vals.is_null() {
        return 6;
    }
    catch_unwind(|| {
        let p = slice::from_raw_parts(args, 9);
        if p[5..].iter().any(|&n| n > isize::MAX as u64) { return 6; }
        let data = slice::from_raw_parts(src, p[5] as usize);
        let indices = slice::from_raw_parts(ids, p[6] as usize);
        let values = slice::from_raw_parts(vals, p[7] as usize);
        let dst = if out.is_null() { None } else { Some(slice::from_raw_parts_mut(out, p[8] as usize)) };
        expand(p, data, indices, values, dst)
    }).unwrap_or(9)
}
