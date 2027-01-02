//! LidaHaloEngine の任意の計算ライブラリ（RS02）。Rust標準ライブラリだけを使う。
//!
//! 接続の決まり
//! - 配列は全て呼出元（Python）が持ち、呼出中は変更しない。戻った後に参照を残さない。
//! - 長さは要素数。i64・f64・u8 の連続配列で、自然な整列が必要。
//! - 0以上は成功（必要なら件数）、負は失敗。失敗時の出力配列の中身は使わない。
//! - 不正な長さ・番号・非有限値は検査する。無効なポインタそのものは検査できない。
use std::panic::{catch_unwind, AssertUnwindSafe};

pub const ABI: u32 = 1;
const BAD_INPUT: i64 = -1; // 長さ・整列・番号・非有限値
const PANIC: i64 = -9; // 計算中の異常。呼出元は結果を捨てる

#[no_mangle]
pub extern "C" fn hrs_abi() -> u32 {
    ABI
}

unsafe fn view<'a, T>(p: *const T, n: usize) -> Option<&'a [T]> {
    if p.is_null() || !p.is_aligned() || n.checked_mul(size_of::<T>())? > isize::MAX as usize {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(p, n) })
}

unsafe fn view_mut<'a, T>(p: *mut T, n: usize) -> Option<&'a mut [T]> {
    if p.is_null() || !p.is_aligned() || n.checked_mul(size_of::<T>())? > isize::MAX as usize {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts_mut(p, n) })
}

fn guard(f: impl FnOnce() -> i64) -> i64 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(PANIC)
}

/// 破片ごとの行列を頂点数分に展開せず、局所座標から描画用の世界座標に移す。
/// # Safety
/// 入力は順に n×3、n、bodies×27、3 要素。出力は独立した n×3 要素。
#[no_mangle]
pub unsafe extern "C" fn hrs_rubble_vertices(
    points: *const [f64; 3], owners: *const i64, n: usize,
    states: *const [f64; 27], bodies: usize, origin: *const [f64; 3],
    output: *mut [f64; 3],
) -> i64 {
    guard(|| {
        let (Some(v), Some(ids), Some(rows), Some(base), Some(dst)) = (unsafe {
            (view(points, n), view(owners, n), view(states, bodies),
             view(origin, 1), view_mut(output, n))
        }) else { return BAD_INPUT };
        let offset = base[0];
        for ((&[x, y, z], &owner), p) in v.iter().zip(ids).zip(dst) {
            let Some(a) = rows.get(owner as usize) else { return BAD_INPUT };
            for k in 0..3 {
                let r = x * a[9 + k] + y * a[12 + k] + z * a[15 + k] + a[k] + offset[k];
                if !r.is_finite() { return BAD_INPUT; }
                p[k] = r;
            }
        }
        n as i64
    })
}

// ---- RS08　静止物の確認図（1方向） ----

struct Raster<'a> {
    points: &'a [f64],  // 画素座標へ移した点 x, y, 奥行き
    normals: &'a [f64], // 見る向きへ回した法線
    tri: &'a [i64],
    mat: &'a [i64],
    colors: &'a [f64],
    light: &'a [f64],
    size: usize,
}

fn p3(a: &[f64], i: i64) -> [f64; 3] {
    let i = i as usize * 3;
    [a[i], a[i + 1], a[i + 2]]
}

fn gamma(linear: f64) -> u8 {
    (255.0 * linear.clamp(0.0, 1.0).powf(1.0 / 2.2)).round_ties_even() as u8
}

/// 面の番号の若い順に描き、奥行きが同じなら先の面を残す。色は最前面が決まってから1回だけ塗る。
fn raster(r: &Raster, depth: &mut [f64], rgb: &mut [u8]) -> i64 {
    // 丸め後の値が一定の区間だけ表から読み、境界を含む区間は従来の式で計算。
    // 線形値の量子化や色の補間は行わない。比較用ビルドは全画素で元の式を使う。
    const N: usize = 8192;
    static LEVELS: std::sync::OnceLock<[u8; N + 1]> = std::sync::OnceLock::new();
    let levels = LEVELS.get_or_init(|| std::array::from_fn(|i| gamma(i as f64 / N as f64)));
    let encode = |linear: f64| {
        if !cfg!(direct_gamma) && (0.0..1.0).contains(&linear) {
            let i = (linear * N as f64) as usize;
            if levels[i] == levels[i + 1] {
                return levels[i];
            }
        }
        gamma(linear)
    };
    let size = r.size;
    // 最前面の番号だけを残す。補間係数2個を全画素に保存すると2048角で64 MiB増える。
    let mut owner = vec![usize::MAX; size * size];
    depth.fill(f64::NEG_INFINITY);
    for (k, t) in r.tri.chunks_exact(3).enumerate() {
        let (a, b, c) = (p3(r.points, t[0]), p3(r.points, t[1]), p3(r.points, t[2]));
        let low = |j: usize| a[j].min(b[j]).min(c[j]).ceil().max(0.0);
        let high = |j: usize| (a[j].max(b[j]).max(c[j]).floor() + 1.0).min(size as f64);
        let (x0, y0, x1, y1) = (low(0), low(1), high(0), high(1));
        let (dx, dy, ex, ey) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
        let det = dx * ey - dy * ex;
        if det.abs() < 1e-12 || x1 <= x0 || y1 <= y0 {
            continue;
        }
        // Keep a constant depth exact even when the barycentric weights round.
        let flat = a[2] == b[2] && b[2] == c[2];
        for y in y0 as usize..y1 as usize {
            let py = y as f64 - a[1];
            for x in x0 as usize..x1 as usize {
                let px = x as f64 - a[0];
                let u = (px * ey - py * ex) / det;
                let w = (dx * py - dy * px) / det;
                let v = 1.0 - u - w;
                if v < -1e-9 || u < -1e-9 || w < -1e-9 {
                    continue;
                }
                let z = if flat { a[2] } else { v * a[2] + u * b[2] + w * c[2] };
                let i = y * size + x;
                if z > depth[i] {
                    depth[i] = z;
                    owner[i] = k;
                }
            }
        }
    }
    rgb.fill(240);
    let (paint, clay) = rgb.split_at_mut(size * size * 3);
    let mut covered = 0;
    // 平面では隣の画素も同じ材質・照度になりやすい。補間誤差は丸めず、完全一致だけ使う。
    let mut recent = [(-1i64, 0u64, [0u8; 3], [0u8; 3]); 8];
    for (i, &k) in owner.iter().enumerate() {
        if k == usize::MAX {
            continue;
        }
        covered += 1;
        let t = &r.tri[k * 3..k * 3 + 3];
        // 深度判定と同じ順で再計算する。逆数の乗算に替えると丸め境界の色が変わる。
        let (a, b, c) = (p3(r.points, t[0]), p3(r.points, t[1]), p3(r.points, t[2]));
        let (dx, dy, ex, ey) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
        let det = dx * ey - dy * ex;
        let (px, py) = ((i % size) as f64 - a[0], (i / size) as f64 - a[1]);
        let u = (px * ey - py * ex) / det;
        let w = (dx * py - dy * px) / det;
        let (a, b, c) = (p3(r.normals, t[0]), p3(r.normals, t[1]), p3(r.normals, t[2]));
        let v = 1.0 - u - w;
        let mut n = [0f64; 3];
        for j in 0..3 {
            n[j] = v * a[j] + u * b[j] + w * c[j];
        }
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        let dot = n[0] / len * r.light[0] + n[1] / len * r.light[1] + n[2] / len * r.light[2];
        let shade = 0.23 + 0.77 * dot.clamp(0.0, 1.0);
        let mat = r.mat[k];
        let key = shade.to_bits();
        let slot = &mut recent[key as usize & 7];
        if slot.0 != mat || slot.1 != key {
            let color = p3(r.colors, mat);
            *slot = (mat, key, color.map(|x| encode(shade * x)),
                     [0.67, 0.7, 0.75].map(|x| encode(shade * x)));
        }
        paint[i * 3..i * 3 + 3].copy_from_slice(&slot.2);
        clay[i * 3..i * 3 + 3].copy_from_slice(&slot.3);
    }
    covered
}

/// 戻り値は描いた画素数。depth は size×size、rgb は 2×size×size×3（色付き、無地の順）。
/// # Safety
/// 各ポインタは、書かれた要素数だけ有効で、呼出中に変更・解放されないこと。
#[no_mangle]
pub unsafe extern "C" fn hrs_raster(
    points: *const f64, normals: *const f64, count: usize,
    tri: *const i64, mat: *const i64, triangles: usize,
    colors: *const f64, materials: usize, light: *const f64,
    size: usize, depth: *mut f64, rgb: *mut u8,
) -> i64 {
    if size == 0 || size > 16384 || count > usize::MAX / 3 || triangles > usize::MAX / 3
        || materials > usize::MAX / 3 {
        return BAD_INPUT;
    }
    let (Some(points), Some(normals), Some(tri), Some(mat), Some(colors), Some(light)) = (unsafe {
        (view(points, count * 3), view(normals, count * 3), view(tri, triangles * 3),
         view(mat, triangles), view(colors, materials * 3), view(light, 3))
    }) else {
        return BAD_INPUT;
    };
    let (Some(depth), Some(rgb)) =
        (unsafe { (view_mut(depth, size * size), view_mut(rgb, size * size * 6)) }) else {
        return BAD_INPUT;
    };
    guard(|| {
        if tri.iter().any(|&i| i < 0 || i as usize >= count)
            || mat.iter().any(|&i| i < 0 || i as usize >= materials)
            || [points, normals, colors, light].iter().any(|a| a.iter().any(|x| !x.is_finite())) {
            return BAD_INPUT;
        }
        raster(&Raster { points, normals, tri, mat, colors, light, size }, depth, rgb)
    })
}

// ---- RS03　網目の接続検査。採用を見送ったため、比較用のビルド（--cfg compare）だけに入る ----

#[cfg(compare)]
mod compare {
    use super::*;
    use std::collections::HashMap;

    const TOO_SMALL: i64 = -2; // 出力配列の不足

    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    fn join(parent: &mut [usize], a: usize, b: usize) {
        let (a, b) = (root(parent, a), root(parent, b));
        parent[a.max(b)] = a.min(b);
    }

    struct Edge {
        first: usize, // 最初にこの辺を作った角
        count: usize,
        same: bool, // 2枚目が同じ向きに通る
    }

    /// 面の角の列から、辺の数と問題の角を返す。順番は辺が最初に現れた順。
    fn topology(start: &[i64], corner: &[i64], ids: usize, out: &mut [i64], counts: &mut [i64]) -> i64 {
        let faces = start.len() - 1;
        let n = corner.len();
        let mut next = vec![0usize; n];
        let mut parent: Vec<usize> = (0..n).collect();
        for f in 0..faces {
            let (a, b) = (start[f] as usize, start[f + 1] as usize);
            for j in a..b {
                next[j] = if j + 1 == b { a } else { j + 1 };
                // 同じ点を2度通る面は、点のまわりでは1枚として扱う。
                for k in a..j {
                    if corner[k] == corner[j] {
                        join(&mut parent, k, j);
                    }
                }
            }
        }
        let mut lookup = HashMap::<(i64, i64), usize>::with_capacity(n);
        let mut edges = Vec::<Edge>::with_capacity(n);
        for j in 0..n {
            let (a, b) = (corner[j], corner[next[j]]);
            let e = *lookup.entry((a.min(b), a.max(b))).or_insert(edges.len());
            if e == edges.len() {
                edges.push(Edge { first: j, count: 1, same: false });
                continue;
            }
            let f = edges[e].first;
            edges[e].count += 1;
            let same = corner[f] == a;
            if edges[e].count == 2 {
                edges[e].same = same;
            }
            let (u, v) = if same { (j, next[j]) } else { (next[j], j) };
            join(&mut parent, f, u);
            join(&mut parent, next[f], v);
            if a == b {
                join(&mut parent, f, next[f]);
            }
        }
        // 点ごとに、つながった面のまとまりが2個以上あるか。
        let mut group = vec![usize::MAX; ids];
        let mut split = vec![false; ids];
        for j in 0..n {
            let r = root(&mut parent, j);
            let v = corner[j] as usize;
            if group[v] == usize::MAX {
                group[v] = r;
            } else if group[v] != r {
                split[v] = true;
            }
        }
        let mut disconnected = Vec::new();
        let mut crowded = Vec::new();
        let mut winding = Vec::new();
        for e in &edges {
            for j in [e.first, next[e.first]] {
                let v = corner[j] as usize;
                if std::mem::take(&mut split[v]) {
                    disconnected.push(j as i64);
                }
            }
            if e.count > 2 {
                crowded.push(e.first as i64);
            } else if e.count == 2 && e.same {
                winding.push(e.first as i64);
            }
        }
        let total = disconnected.len() + crowded.len() + winding.len();
        counts.copy_from_slice(&[disconnected.len() as i64, crowded.len() as i64, winding.len() as i64]);
        if total > out.len() {
            return TOO_SMALL;
        }
        for (slot, v) in out.iter_mut().zip(disconnected.iter().chain(&crowded).chain(&winding)) {
            *slot = *v;
        }
        edges.len() as i64
    }

    /// 戻り値は辺の数。counts は不連続な点・三面以上の辺・巻き順の不一致の件数、
    /// out はその順に並べた角の番号。out が足りなければ -2 と必要件数を返す。
    /// # Safety
    /// start は面数+1、corner は start の末尾の値だけ有効で、呼出中に変更・解放されないこと。
    #[no_mangle]
    pub unsafe extern "C" fn hrs_topology(
        start: *const i64, faces: usize, corner: *const i64, corners: usize, ids: usize,
        out: *mut i64, capacity: usize, counts: *mut i64,
    ) -> i64 {
        if faces == usize::MAX {
            return BAD_INPUT;
        }
        let (Some(start), Some(corner)) = (unsafe { (view(start, faces + 1), view(corner, corners)) }) else {
            return BAD_INPUT;
        };
        let (Some(out), Some(counts)) = (unsafe { (view_mut(out, capacity), view_mut(counts, 3)) }) else {
            return BAD_INPUT;
        };
        guard(|| {
            if start[0] != 0 || start[faces] != corners as i64 || ids > corners
                || start.windows(2).any(|w| w[1] < w[0] || w[1] - w[0] < 3)
                || corner.iter().any(|&i| i < 0 || i as usize >= ids) {
                return BAD_INPUT;
            }
            topology(start, corner, ids, out, counts)
        })
    }
}

/// 試験専用。通常のビルドには入らない。1は計算中の異常、2はプロセスの強制終了。
#[cfg(fault)]
#[no_mangle]
pub extern "C" fn hrs_fault(kind: u32) -> i64 {
    guard(|| match kind {
        1 => panic!("RS02の試験"),
        2 => std::process::abort(),
        _ => 0,
    })
}
