# Copyright (c) 2026 Lida
"""樹木・岩。形と面を共有し、各配置で変わる風と丸めの差を残す。"""
import numpy as np
from .instances import _stamp, _native
from ..core.geom import ptr


def attach(part, groups):
    if not any(len(p) > 1 for _, _, p in groups): return
    if sum(len(v)*len(p) for v, _, p in groups) != len(part.V): return
    if sum(nt*len(p) for _, nt, p in groups) != len(part.T): return
    part.grove = _stamp(part), groups


def _encode(local, info, actual, surface, world_uv):
    # placed() と同じ順序で float32 演算。座標・法線・色・材質座標の各差は
    # 1バイトで持つ。桁落ちなどで範囲外の頂点だけ表の末尾に正確な値を置く。
    count, n = actual.shape
    ref = actual[0].copy()
    ref["p"] = local
    loc = np.zeros((count,16),np.float32)
    loc[:,:4] = info[:,:4]
    angle = info[:,4]
    loc[:,4] = np.cos(angle)*info[:,3]
    loc[:,5] = np.sin(angle)*info[:,3]
    loc[:,6] = np.cos(angle-angle[0])
    loc[:,7] = np.sin(angle-angle[0])
    loc[:,8:11] = info[:,5:] / info[0,5:]
    p = actual["p"]
    if surface.any():
        loc[:,11] = 2 if world_uv else 1
        first = np.argmax(surface)
        loc[:,12:14] = actual["uv"][:,first]-local[first,:2]
        loc[:,14] = actual["c"][:,first,3]-local[first,2]
    code = np.empty((count,n,4),np.uint32)
    native = _native("hi_grove_fix")
    if native:
        from ..core.render import VTX
        if (actual.dtype == VTX and actual.flags.c_contiguous and local.dtype == np.float32
                and local.shape == (n,3) and surface.shape == (n,)
                and native(n, count, ptr(np.ascontiguousarray(local)), ptr(loc), ptr(actual),
                           ptr(np.ascontiguousarray(surface,np.uint8)), int(world_uv), ptr(code))):
            return ref,loc,_exceptions(actual,code,code[:,:,3]==0xffffffff)
    uv = np.concatenate((actual["uv"],actual["c"][:,:,3:]),axis=2)
    code[:,:,:3] = 0
    code[:,:,3] = actual["j"].copy().view(np.uint32).reshape(count,n)
    overflow = code[:,:,3] == 0xffffffff

    def pack(ch, shift, target, predicted, mask=None):
        diff = target.view(np.int32) - predicted.view(np.int32)
        if mask is not None: diff[:,~mask] = 0
        overflow[:] |= (diff < -128) | (diff > 127)
        code[:,:,ch] |= (diff.astype(np.uint32) & 255) << shift

    for j in range(3):
        if j < 2:
            other = 1-j
            sign = -1 if j == 0 else 1
            pos = local[:,j]*loc[:,4:5] + sign*local[:,other]*loc[:,5:6]
            normal = ref["n"][:,j]*loc[:,6:7] + sign*ref["n"][:,other]*loc[:,7:8]
        else:
            pos = local[:,j]*loc[:,3:4]
            normal = ref["n"][:,j]
        pos += loc[:,j:j+1]
        pack(j,0,p[:,:,j],pos)
        pack(j,8,actual["n"][:,:,j],normal)
        pack(j,16,actual["c"][:,:,j],ref["c"][:,j]*loc[:,8+j:9+j])
        if surface.any():
            predicted = pos if world_uv else local[:,j]+loc[:,12+j:13+j]
            pack(j,24,uv[:,:,j],predicted,surface)
    return ref,loc,_exceptions(actual,code,overflow)


def _exceptions(actual, code, overflow):
    if overflow.any():
        count,n = actual.shape
        subset = actual[overflow]
        extra = np.stack((subset["p"],subset["n"],subset["c"][:,:3]),axis=1)
        uv = np.column_stack((subset["uv"],subset["c"][:,3]))
        extra = np.concatenate((extra,uv[:,:,None]),axis=2)
        code[overflow,1] = subset["j"].copy().view(np.uint32).ravel()
        code[overflow,0] = count*n + np.arange(len(extra))*3
        code[overflow,3] = 0xffffffff
        code = np.vstack((code.reshape(-1,4),extra.view(np.uint32).reshape(-1,4)))
    return code.reshape(-1,4)


def upload(r, part, vertices):
    stamp, groups = part.grove
    if part.W or part.N is not None or part.uv is not None or stamp != _stamp(part): return False
    if any(m.alpha < 1 or m.texture is not None for m in part.mats): return False
    if len(vertices) > 1 << 22: return False
    # 場面内の材質順は従来と同じ。配置ごとに地面や風を計算し直さない。
    from .instances import FACES, BATCH, face_order
    total = sum(len(group[2]) for group in groups)
    if total>65536 or any(nt>65536 for _,nt,_ in groups): return False
    # 1配置5行の表から、原形と補正への参照を引く。1行はuint4。
    places = np.zeros((total,5,4),np.uint32)
    rows = [places.reshape(-1,4)]
    offset = 5*total
    first = face = start = 0
    keys = []
    active = np.array([m.solid is not None for m in part.mats])
    for local, nt, info in groups:
        n, k = len(local), len(info)
        mat = part.mat[face:face+nt]
        tri = part.T[face:face+nt] - first
        surface = np.zeros(n,bool)
        surface[tri[active[mat]]] = True
        a = vertices[first:first+n*k].reshape(k,n)
        ref,loc,fix = _encode(local, info, a, surface, part.solid_xyz is None)
        tab = places[start:start+k]
        tab[:,:4] = loc.reshape(k,4,4).view(np.uint32)
        tab[:,4,0] = offset
        rows.append(np.pad(tri.astype(np.uint32),((0,0),(0,1))))
        offset += nt
        tab[:,4,1] = offset
        shape = np.zeros((n,3,4),np.float32)
        shape[:,0,:3],shape[:,0,3] = local,ref["ink"]
        shape[:,1,:3],shape[:,2,:3] = ref["n"],ref["c"][:,:3]
        rows.append(shape.reshape(-1,4).view(np.uint32))
        offset += n*3
        tab[:,4,2] = offset + np.arange(k)*n
        exceptional = fix[:n*k,3]==0xffffffff
        fix[:n*k,0][exceptional] += offset
        rows.append(fix)
        offset += len(fix)
        ids = np.arange(start,start+k,dtype=np.uint32)
        keys.append(((ids[:,None]<<16) | np.arange(nt,dtype=np.uint32)).ravel())
        start += k
        first += n*k
        face += nt*k
    keys = np.concatenate(keys)
    draws, bounds, pointers = [], [], []
    pos = np.ascontiguousarray(vertices["p"])
    blocks = 0
    for q in np.unique(part.mat):
        take = np.flatnonzero(part.mat==q)
        order,boxes = face_order(pos, part.T[take])
        seq = keys[take[order]]
        seq = np.pad(seq,(0,-len(seq)%FACES),mode="edge")
        rows.append(seq.reshape(-1,4))
        count = len(seq)//FACES
        pointers.append(offset+np.arange(count,dtype=np.uint32)*(FACES//4))
        bounds.append(np.repeat(boxes,BATCH,axis=0)[:count])
        draws.append((part.mats[q],blocks,count))
        blocks += count
        offset += len(seq)//4
    data = np.concatenate(rows)
    addresses, boxes = np.concatenate(pointers), np.concatenate(bounds)
    index = np.arange(FACES*3,dtype=np.uint32)
    mesh = r.d.hr_grove_blocks(index.size,ptr(index),blocks,ptr(addresses),len(data),ptr(data),ptr(boxes))
    if mesh < 0: raise RuntimeError(r._err())
    for m,start,count in draws:
        flags = int(m.double) | 2*(not m.shadow) | 4*(m.ink<=0) | 16*(not m.visible) | 64*(part.wind is not None)
        r.d.hr_item(mesh,start,count,r._m(m),flags | (1024 if m.name == "leaf" else 0))
    r.mesh[part.name] = (mesh,None)
    size = index.nbytes + data.nbytes + addresses.nbytes
    r._mesh_cache[part.name] = dict(grove=[mesh],copies=total,templates=len(groups),blocks=blocks,buffer_bytes=size)
    return True
