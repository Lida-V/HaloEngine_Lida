//! CAD用の辺検査。メモリは呼出元が所有し、呼出中だけ参照する。
use std::collections::HashMap;
use std::panic::catch_unwind;

#[no_mangle]
pub extern "C" fn ns_version() -> u32 { 1 }

fn count(indices: &[i64], vertices: usize) -> i64 {
    let mut edges = HashMap::<(i64, i64), (u32, i32)>::with_capacity(indices.len()/2);
    for f in indices.chunks_exact(3) {
        for j in 0..3 {
            let (a,b) = (f[j], f[(j+1)%3]);
            if a < 0 || a as usize >= vertices { return -3; }
            if a == b { return -1; }
            let e = edges.entry((a.min(b), a.max(b))).or_default();
            if e.0 < 3 {
                e.0 += 1;
                e.1 += if a > b { 1 } else { -1 };
            }
        }
    }
    let mut free = 0;
    for &(n, direction) in edges.values() {
        if n > 2 || (n == 2 && direction != 0) { return -2; }
        if n == 1 { free += 1; }
    }
    free
}

/// Safety: ptr は長さ len の連続 i64。呼出終了まで有効で変更されないこと。
#[no_mangle]
pub unsafe extern "C" fn ns_boundary(ptr: *const i64, len: usize, vertices: usize) -> i64 {
    if ptr.is_null() || !ptr.is_aligned() || len % 3 != 0 || len > isize::MAX as usize/8 {
        return -3;
    }
    catch_unwind(|| {
        let indices = unsafe { std::slice::from_raw_parts(ptr, len) };
        count(indices, vertices)
    }).unwrap_or(-4)
}

type Point = [f64; 3];

fn sub(a: Point,b: Point) -> Point {
    [a[0]-b[0],a[1]-b[1],a[2]-b[2]]
}

fn dot(a: Point,b: Point) -> f64 {
    a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
}

fn cross(a: Point,b: Point) -> Point {
    [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
}

// p + t*d と三角網。元の肉厚の中点を挟む2交点の区間を探す。
fn interval(tris: &[[Point;3]], line: &[Point;2]) -> [f64;2] {
    let p = line[0];
    let d = sub(line[1],p);
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for &[a,b,c] in tris {
        let e = sub(b,a);
        let f = sub(c,a);
        let h = cross(d,f);
        let det = dot(e,h);
        if det.abs() < 1e-14 { continue; }
        let v = sub(p,a);
        let u = dot(v,h)/det;
        if !(-1e-10..=1.0000000001).contains(&u) { continue; }
        let q = cross(v,e);
        let w = dot(d,q)/det;
        if w < -1e-10 || u+w > 1.0000000001 { continue; }
        let t = dot(f,q)/det;
        if t < 0.5 { lo = lo.max(t); } else { hi = hi.min(t); }
    }
    [lo,hi]
}

/// Safety: 入力は連続したf64の三角(n,3,3)と線(m,2,3)。出力(m,2)は両入力と重ならない。
#[no_mangle]
pub unsafe extern "C" fn ns_intervals_v1(
    tri: *const [Point;3], n: usize, line: *const [Point;2], m: usize, out: *mut [f64;2]
) -> i32 {
    if tri.is_null() || line.is_null() || out.is_null() || !tri.is_aligned() ||
        !line.is_aligned() || !out.is_aligned() || n > isize::MAX as usize/72 ||
        m > isize::MAX as usize/48 { return -1; }
    catch_unwind(|| {
        let tris = unsafe { std::slice::from_raw_parts(tri,n) };
        let lines = unsafe { std::slice::from_raw_parts(line,m) };
        let result = unsafe { std::slice::from_raw_parts_mut(out,m) };
        for (v,l) in result.iter_mut().zip(lines) { *v = interval(tris,l); }
        0
    }).unwrap_or(-2)
}

/// 法線が向き合い、両点の内側にある相手を各点に一つ選ぶ。出力は相手の番号。候補なしは-1。
/// Safety: points と normals は n 個の Point、out は n 個の独立した i32。
#[no_mangle]
pub unsafe extern "C" fn ns_opposed_v1(
    points: *const Point, normals: *const Point, n: usize, out: *mut i32
) -> i32 {
    if n > 4096 || points.is_null() || normals.is_null() || out.is_null()
        || !points.is_aligned() || !normals.is_aligned() || !out.is_aligned() { return -1; }
    catch_unwind(|| {
        let x = unsafe { std::slice::from_raw_parts(points,n) };
        let normal = unsafe { std::slice::from_raw_parts(normals,n) };
        let ids = unsafe { std::slice::from_raw_parts_mut(out,n) };
        let mut scores = vec![f64::INFINITY;n];
        ids.fill(-1);
        for i in 0..n {
            for j in (i+1)..n {
                let (a,b) = (normal[i],normal[j]);
                if dot(a,b) >= -0.55 { continue; }
                let d = sub(x[j],x[i]);
                let length = dot(d,d).sqrt();
                if length <= 1e-6 || dot(d,a) >= -0.45*length || dot(d,b) <= 0.45*length { continue; }
                let score = length*(1.+4.*(2.+dot(sub(a,b),d)/length));
                for (p,q) in [(i,j),(j,i)] {
                    if score < scores[p] {
                        scores[p] = score;
                        ids[p] = q as i32;
                    }
                }
            }
        }
        0
    }).unwrap_or(-2)
}
