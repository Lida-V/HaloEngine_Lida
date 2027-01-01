// EI16 LidaHaloEngine 専用。Rapierのワールドを一度だけ読み取り、接触順と同値時の先頭を維持。
use crate::*;

/// # Safety
/// world は有効なワールド。ids は長さ len、out は capacity 行の独立した書込領域。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn halo_contact_rows_v1(
    world: *const RprWorld, ids: *const usize, len: usize,
    out: *mut [f64; 13], capacity: usize,
) -> i32 {
    let mut count = 0i32;
    let status = ffi(|| unsafe {
        if (capacity != 0 && out.is_null()) || (len != 0 && ids.is_null()) {
            return Err((RPR_NULL_POINTER, "contact rows".into()));
        }
        let access = get(world)?.read()?;
        let narrow = &(*access.raw()).0.narrow_phase;
        for pair in narrow.contact_pairs() {
            if !pair.has_any_active_contact() { continue; }
            let mut best = None;
            let mut largest = f64::NEG_INFINITY;
            for m in pair.manifolds() {
                for p in &m.points {
                    if best.is_none() || p.data.impulse > largest {
                        best = Some((p, m.data.normal));
                        largest = p.data.impulse;
                    }
                }
            }
            let Some((p, normal)) = best else { continue };
            let a: RprColliderHandle = pair.collider1.into();
            let b: RprColliderHandle = pair.collider2.into();
            if a.index as usize >= len || b.index as usize >= len {
                return Err((RPR_INVALID_HANDLE,"collider index".into()));
            }
            if (count as usize) < capacity {
                let l = p.local_p1;
                let r = p.local_p2;
                out.add(count as usize).write([
                    *ids.add(a.index as usize) as f64, *ids.add(b.index as usize) as f64,
                    l.x, l.y, l.z, r.x, r.y, r.z, normal.x, normal.y, normal.z,
                    pair.total_impulse_magnitude(), p.dist,
                ]);
            }
            count = count.checked_add(1).ok_or((RPR_INVALID_ARGUMENT, String::new()))?;
        }
        Ok(())
    });
    if status == RPR_OK { count } else { -1 }
}
