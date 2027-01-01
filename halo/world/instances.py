# Copyright (c) 2026 Lida
"""地面の草株の描画用データ。編集・衝突・GLB は従来どおり展開済みの Part を使う。"""
import zlib
import numpy as np
from ..core.geom import dll, ptr

BATCH = 16
FACES = 128


def _native(name):
    """DLLなしの場面作成、旧DLLは従来のNumPy計算を使う。"""
    try: return getattr(dll(), name, None)
    except (OSError, RuntimeError): return None


def group(o, pos, c, d, scale, tint, wind, height, z, response):
    """1つの株と位置・回転・風・色を格納。VSTuft と hr_tufts2 の並び。"""
    bend = (z / height) ** (1.7 if height > 1.5 else 1.3)
    vertices = np.ascontiguousarray(np.c_[o.V, bend, o.C[:, 0]], np.float32)
    # nature.tuft の先頭は地中の法線用三角形。各葉の裏面は表の逆順。
    n = (len(o.T) - 1) // 2
    if n <= 0 or n % 3 or not np.array_equal(o.T[1:n+1], o.T[n+1:, ::-1]):
        return None
    indices = np.ascontiguousarray(o.T, np.uint32)
    sc = scale.ravel()
    phase = np.round(response[::len(vertices), 2] * 255)
    peak = np.minimum(wind * height * sc, .48) * 510
    copies = np.column_stack((pos, sc, c*sc, d*sc, peak, phase, tint, np.zeros((len(pos), 2))))
    return vertices, indices, copies


def _stamp(part):
    # Part は直接編集も可。形・風・色が後から変わった場合は古い配置を送らない。
    return tuple(zlib.crc32(memoryview(np.ascontiguousarray(x)).cast("B")) if x is not None else None
                 for x in (part.V, part.T, part.col, part.wind, part.weld, part.mat))


def face_order(p, triangles):
    """hr_item と同じ、float32 の重心から作るモートン順。奥行き同値は後の面が勝つ。"""
    chunk = BATCH*FACES
    if len(triangles) < 4096:
        return np.arange(len(triangles)), np.tile(np.r_[p.min(0),p.max(0)],((len(triangles)+chunk-1)//chunk,1))
    sort = _native("hi_face_order")
    if (sort and p.dtype == np.float32 and p.shape == (len(p),3)
            and triangles.dtype == np.int64 and triangles.shape == (len(triangles),3)):
        order = np.empty(len(triangles), np.int64)
        bounds = np.empty(((len(triangles)+chunk-1)//chunk,6), np.float32)
        if sort(len(p), ptr(np.ascontiguousarray(p)), len(triangles),
                ptr(np.ascontiguousarray(triangles)), chunk, ptr(order), ptr(bounds)):
            return order, bounds
    a, b, c = triangles.T
    mid = (p[a] + p[b] + p[c]) / np.float32(3)
    lo = mid.min(axis=0)
    width = max((mid.max(axis=0)-lo).max(), np.float32(1.e-6))
    q = ((mid - lo) / width * 1023).astype(np.uint32)
    for shift, mask in ((16, 0x30000ff), (8, 0x300f00f), (4, 0x30c30c3), (2, 0x9249249)):
        q = (q | (q << shift)) & mask
    order = np.argsort(q[:,0] | (q[:,1] << 1) | (q[:,2] << 2), kind="stable")
    starts = np.arange(0,len(order),BATCH*FACES)
    points = p[triangles[order].ravel()]
    bounds = np.column_stack((np.minimum.reduceat(points, starts*3, axis=0),
                              np.maximum.reduceat(points, starts*3, axis=0)))
    return order, bounds


def _corrections(part, first, offset, v, copies):
    """VSTuft の float32 演算と展開済みの差を1頂点4Bへ。桁落ちは例外表へ退避。"""
    n, k = len(v), len(copies)
    copies[:, 12].view(np.uint32)[:] = offset + np.arange(k, dtype=np.uint32) * n
    native = _native("hi_tuft_fix")
    if (native and all(x.dtype == np.float64 and x.flags.c_contiguous and x.shape == (len(part.V),w)
                       for x,w in ((part.V,3), (part.col,3), (part.wind,4)))
            and first >= 0 and first+n*k <= len(part.V)):
        code = np.empty(k*n,np.uint32)
        if native(n, k, ptr(v), ptr(copies), ptr(part.V[first:]), ptr(part.col[first:]),
                  ptr(part.wind[first:]), ptr(code)):
            where = np.flatnonzero(code == 0xffffffff)
            if not len(where): return code
            ix = first + where
            extra = np.column_stack((part.V[ix],part.col[ix])).astype(np.float32).view(np.uint32)
            bend = np.rint(np.clip(part.wind[ix,0],0,1)*255).astype(np.uint32)
            code[where] = 0x80000000 | (offset+code.size+np.arange(len(where),dtype=np.uint32)*7)
            return np.concatenate((code,np.column_stack((extra,bend)).ravel()))
    def source(a):
        return np.asarray(a[first:first+k*n]).reshape(k, n, -1).astype(np.float32)
    target = source(part.V)
    color = source(part.col)
    bend = np.rint(np.clip(part.wind[first:first+k*n, 0], 0, 1)*255).reshape(k, n).astype(np.int32)
    def pack(exact, predicted, bits):
        nonlocal overflow
        delta = exact.view(np.int32) - predicted.view(np.int32)
        half = 1 << (bits - 1)
        overflow |= (delta < -half) | (delta >= half)
        return delta.view(np.uint32) & (2*half - 1)
    overflow = np.zeros((k,n), bool)
    x,y,z,w,tone = v.T
    tx,ty,tz,s,c,d,peak = copies[:, :7].T[...,None]
    code = pack(target[:,:,0], (x*c - y*d) + tx, 7)
    code |= pack(target[:,:,1], (y*c + x*d) + ty, 7) << 7
    code |= pack(target[:,:,2], z*s + tz, 7) << 14
    for j in range(3):
        code |= pack(color[:,:,j], np.minimum(copies[:,8+j,None] * tone, 6), 2) << (21+2*j)
    code |= pack(bend, np.rint(w*peak).astype(np.int32), 2) << 27
    if not overflow.any(): return code.ravel()
    extra = np.column_stack((target[overflow].view(np.uint32), color[overflow].view(np.uint32),
                             bend[overflow].view(np.uint32)))
    code[overflow] = 0x80000000 | (offset + code.size + np.arange(len(extra), dtype=np.uint32) * 7)
    return np.concatenate((code.ravel(), extra.ravel()))


def attach(part, groups, tint):
    if len(part.T) < 4096 or any(g is None for g in groups): return
    if sum(len(v)*len(c) for v, _, c in groups) != len(part.V): return
    count = sum(len(c) for _, _, c in groups)
    if count > 1 << 18 or any(len(i) > 64 for _, i, _ in groups): return
    shapes, placements, refs = [], [], []
    first, offset, base = 0, count*13, 0
    for v, idx, copies in groups:
        copies = copies.copy()
        copies[:, 8:11] *= tint
        copies = np.ascontiguousarray(copies, np.float32)
        copies[:,11].view(np.uint32)[:] = offset
        faces = np.zeros(64, np.uint32)
        faces[:len(idx)] = idx[:,0] | (idx[:,1] << 8) | (idx[:,2] << 16)
        shapes.extend([faces, v.ravel().view(np.uint32)])
        offset += 64 + v.size
        delta = _corrections(part, first, offset, v, copies)
        shapes.append(delta)
        offset += delta.size
        first += len(v) * len(copies)
        placements.append(copies.ravel().view(np.uint32))
        ids = np.arange(base, base+len(copies), dtype=np.uint32)
        refs.append(((ids[:,None] << 6) | np.arange(len(idx), dtype=np.uint32)).ravel())
        base += len(copies)
    order, bounds = face_order(np.ascontiguousarray(part.V,np.float32),part.T)
    # 三角形あたり株番号18bit、形状内の面番号6bit。端数は最後の同じ面で埋める。
    keys = np.concatenate(refs)[order]
    keys = np.pad(keys, (0,-len(keys)%FACES), mode="edge")
    packed = np.ascontiguousarray(keys.view(np.uint8).reshape(-1,4)[:,:3]).ravel().view(np.uint32)
    starts = offset + np.arange(len(keys)//FACES, dtype=np.uint32) * (FACES*3//4)
    data = np.concatenate(placements + shapes + [packed])
    part.tufts = (_stamp(part), np.arange(3*FACES, dtype=np.uint32), starts, bounds, data, count, len(groups))


def upload(renderer, part):
    stamp, idx, starts, bounds, data, _, _ = part.tufts
    if len(part.mats) != 1 or part.N is not None or part.W or part.uv is not None: return False
    m = part.mats[0]
    if (m.name != "blade" or m.shadow or m.ink > 0 or m.double or m.alpha < 1 or not m.visible
            or m.role != "world" or m.relief or m.solid is not None or stamp != _stamp(part)): return False
    material = renderer._m(m)
    k = renderer.d.hr_tufts2(idx.size, ptr(idx), len(starts), ptr(starts), BATCH, ptr(bounds),
                             material, data.size, ptr(data))
    if k < 0: raise RuntimeError(renderer._err())
    renderer.mesh[part.name] = (k, None)
    renderer._mesh_cache[part.name] = dict(tufts=[k])
    return True
