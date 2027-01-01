# Copyright (c) 2026 Lida
"""気体の密度、弧の帯、粒の軌跡を同じカメラに投影。内部は乗算済み、出力はストレートα。"""
import cv2
import numpy as np
from ..core.render import orbit, ortho
from .sim import HZ, origin, arc_shape, animated, play_time
from .geometry import stroke, shell
from . import material
from . import motion


def over(rgb, rgba):
    a = rgba[..., 3:4].astype(np.float32)/255
    return np.rint(rgb*(1-a)+rgba[..., :3]*a).clip(0, 255).astype(np.uint8)


def palette(colors):
    a = np.array([list(bytes.fromhex(x[1:])) for x in colors])/255
    return np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(a)), x)
                     for x in a.T], axis=1).astype(np.float32)


class Camera:
    def __init__(self, matrix, size):
        self.w, self.h = size
        self.m = matrix
        self.scale = np.linalg.norm(matrix[1, :3])*self.h/2

    def project(self, p):
        clip = p @ self.m[:, :3].T + self.m[:, 3]
        w = np.maximum(clip[..., 3], .00001)
        xy = (clip[..., :2]/w[..., None]*[.5, -.5]+.5)*[self.w, self.h]
        valid = (clip[..., 2] >= 0) & (clip[..., 2] <= clip[..., 3])
        return xy.clip(-1e6, 1e6), np.where(valid, self.scale/w, 0.)

    def mask(self):
        return np.zeros((self.h, self.w), np.uint8)


def polygon(mask, xy, val):
    cv2.fillPoly(mask, [np.rint(16*xy).astype(np.int32)], int(val), cv2.LINE_AA, shift=4)


def arc(cam, q, t):
    axis, radius, thickness, gain = arc_shape(q, t)
    mask = cam.mask()
    for lo, hi, val in [(-1, .38, 76), (-.47, .28, 159), (-.10, .23, 255)]:
        a = radius + thickness*lo
        b = radius + thickness*hi
        p = np.concatenate([axis*a[:,None], (axis*b[:,None])[::-1]])+origin(q, t)
        xy, scale = cam.project(p)
        if np.all(scale):
            polygon(mask, xy, val)
    return mask, gain


def particles(cam, cloud, tick):
    mask = cam.mask()
    if cloud.q.get("petal"):
        from .emit import petal_faces
        faces=petal_faces(cloud,tick)
        if len(faces):
            xy,scale=cam.project(faces)
            for tri,z in zip(xy,scale):
                if np.all(z):
                    polygon(mask,tri,255)
        return mask,1
    age = (tick-cloud.birth)/cloud.lifetime
    idx = np.flatnonzero((age >= 0) & (age < 1))
    if not len(idx):
        return mask, 1
    hist = np.stack(cloud.history)[:, idx]
    xy, scale = cam.project(hist)
    tips = xy[-1]
    fade = np.minimum(1, 3*(1-age[idx]))
    widths = np.minimum(cam.h, scale[-1]*cloud.width[idx]) * (1-age[idx]**2)
    for i in np.argsort(widths):
        x, y = tips[i]
        w = widths[i]
        pad = w*max(9,4*cloud.q.get("star_aspect",2)+1)
        if w <= 0 or not (-pad <= x < cam.w+pad and -pad <= y < cam.h+pad):
            continue
        w = max(.55, w)
        val = round(255*fade[i])
        if len(hist) > 1 and np.all(scale[:, i]):
            path = xy[:, i]
            tangent = np.gradient(path, axis=0)
            norm = tangent[:, ::-1]*[1, -1]/np.maximum(.001, np.linalg.norm(tangent, axis=1, keepdims=True))
            offset = norm * np.linspace(0, w, len(path))[:, None]
            for k, v in [(1, .55), (.38, 1.)]:
                polygon(mask, np.concatenate([path+k*offset, (path-k*offset)[::-1]]), val*v)
        if cloud.stars[idx[i]]:
            shape = np.array([[0,-8],[.55,-.65],[4,0],[.55,.65],[0,8],[-.55,.65],[-4,0],[-.55,-.65]])
            shape[:,1] *= cloud.q.get("star_aspect",2)/2
            axis = cloud.v[idx[i]] if cloud.q.get("star_velocity") else cloud.q.get("star_axis")
            if axis is not None:
                basis = cam.m[:2,:3]
                direction = (basis/np.linalg.norm(basis,axis=1,keepdims=True)) @ axis
                if np.linalg.norm(direction)>1e-7:
                    a,b = direction/np.linalg.norm(direction)
                    shape = shape @ [[b,a],[-a,b]]
            polygon(mask, tips[i]+shape*w, val)
        else:
            center = tuple(np.rint(tips[i]*16).astype(int))
            cv2.circle(mask, center, round(w*16), val, -1, cv2.LINE_AA, shift=4)
    return mask, 1


def models(cam, cloud, tick):
    """立体の粒。3倍で描いて縮め、面の境目を出さない。戻り値は乗算済みの色と濃さ"""
    from . import model
    got = model.faces(cloud.q, cloud, tick)
    if got is None:
        return None
    p, n, rgb, s = got
    xy, scale = cam.project(p)
    eye = np.cross(cam.m[0, :3], cam.m[1, :3])
    eye /= np.linalg.norm(eye)
    k = 3 if cam.h <= 512 else 2
    color = np.rint(model.lit(n, rgb, s, eye)*255)
    big = np.zeros((cam.h*k, cam.w*k, 4), np.uint8)
    tri = np.rint(xy*k*16-8).astype(np.int32)
    for i in np.argsort(p.mean(1)@eye):
        if scale[i].min() > 0:
            cv2.fillConvexPoly(big, tri[i], (*color[i].tolist(), 255), cv2.LINE_8, 4)
    return cv2.resize(big, (cam.w, cam.h), interpolation=cv2.INTER_AREA).astype(np.float32)/255


def shape(cam,q,t):
    mask = cam.mask()
    if q["type"]=="stroke":
        lines,gain = stroke(q,t)
        if not len(lines):
            return mask, gain
        xy,scale = cam.project(lines[...,:3])
        tangent = xy[:,1]-xy[:,0]
        side = tangent[:,::-1]*[-1,1]/np.maximum(.0001,np.linalg.norm(tangent,axis=1,keepdims=True))
        for w, val in ((1,100),(.52,255)):
            delta = side[:,None]*np.maximum(.32,scale*lines[...,3]*w)[...,None]
            quads = np.concatenate([xy+delta,(xy-delta)[:,::-1]],axis=1)
            # 重なる線が偶奇規則で消えないように1区間ずつ描く
            for face in np.rint(quads[scale.min(axis=1)>0]*16).astype(np.int32):
                cv2.fillConvexPoly(mask,face,val,cv2.LINE_AA,shift=4)
    else:
        faces,normal,gain = shell(q,t)
        xy,scale = cam.project(faces)
        direction = np.cross(cam.m[0,:3],cam.m[1,:3])
        direction /= max(np.linalg.norm(direction),1e-9)
        rim = q.get("rim",.92)
        strength = 1-rim+rim*(1-np.abs(normal@direction).clip(0,1))**3
        for i in np.argsort(strength):
            if scale[i].min()>0:
                polygon(mask,xy[i,[0,1,3,2]],255*strength[i])
    return mask,gain


def volume(cam, gas, q, u):
    # 各格子の光学的厚さを投影面積で割り、4画素に配分。視点が動いても密度を保つ
    xy, scale = cam.project(gas.points)
    dx = gas.dx
    res = min(1, 1.15/max(.01, scale.max()*dx))
    w, h = max(2, round(cam.w*res)), max(2, round(cam.h*res))
    x, y = (xy*[w/cam.w, h/cam.h]-.5).T
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    x, y = x-i, y-j
    a = np.zeros(w*h, np.float32)
    mass = gas.d.ravel()*dx*(scale*dx*res)**2
    for xx, yy, wt in [(i,j,(1-x)*(1-y)), (i+1,j,x*(1-y)), (i,j+1,(1-x)*y), (i+1,j+1,x*y)]:
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        a += np.bincount((xx+w*yy)[ok], (wt*mass)[ok], minlength=w*h)
    a = cv2.GaussianBlur(a.reshape(h, w), (0, 0), .66)
    a = cv2.resize(a, (cam.w, cam.h), interpolation=cv2.INTER_CUBIC)
    k = np.clip(1-np.exp(-a*q.get("density", 7)), 0, 1)
    bands = q.get("bands", 0)
    if bands:
        k = np.floor(k*bands+.32)/bands
    return np.rint(k*255).astype(np.uint8), min(1, (1-u)*4)


def skin(cam, q, t, sim, i):
    """材質つきの層を 線形の光 と 不透明度 で返す。弧は平面なので、画面から面へ逆に写して1画素ずつ塗る"""
    s = material.pack(q, t)
    light, cover = np.zeros((cam.h, cam.w, 3), np.float32), np.zeros((cam.h, cam.w), np.float32)
    if q["type"] == "arc":
        axis, radius, inner, outer, phi, gain = material.ribbon(q, t)
        if phi[-1]-phi[0] < 1e-6:
            return light, cover
        from .sim import orientation
        m = cam.m[[0, 1, 3]]
        frame = orientation(q, t)
        h = np.column_stack((m[:, :3]@frame[:, :2], m[:, :3]@origin(q, t)+m[:, 3]))
        y, x = np.mgrid[0:cam.h, 0:cam.w]+.5
        p = np.stack([x/cam.w*2-1, 1-y/cam.h*2, np.ones_like(x)], -1)@np.linalg.inv(h).T
        p = p[..., :2]/np.where(np.abs(p[..., 2:]) < 1e-9, 1e-9, p[..., 2:])
        flat = axis@frame[:, :2]
        turn = np.unwrap(np.arctan2(flat[:, 1], flat[:, 0]))
        way = 1 if turn[-1] >= turn[0] else -1
        a = ((np.arctan2(p[..., 1], p[..., 0])-turn[0])*way) % (2*np.pi)
        ok = a < abs(turn[-1]-turn[0])
        k = np.interp(a, np.abs(turn-turn[0]), np.arange(len(phi)))
        at = lambda c: np.interp(k, np.arange(len(phi)), c)
        r = np.hypot(p[..., 0], p[..., 1])-at(radius)
        lo, hi = at(inner), at(outer)
        ok &= (r > -lo) & (r < hi) & (lo > 1e-6)
        if ok.any():
            v = (r[ok]+lo[ok])/(lo[ok]+hi[ok])*2-1
            rgb, alpha = material.shade(q, s, at(phi)[ok], v, "band")
            light[ok], cover[ok] = rgb, alpha*gain
        return light, cover
    if q["type"] == "stroke":
        parts, gain = stroke(q, t, flow=True)
        xy, scale = cam.project(parts[..., :3])
        half = np.maximum(scale*parts[..., 3], .45)
        for (a, b), (w0, w1), (u0, u1) in zip(xy[scale.min(axis=1) > 0], half[scale.min(axis=1) > 0], parts[scale.min(axis=1) > 0, :, 4]):
            d, w = b-a, max(w0, w1)
            length = np.hypot(*d)
            x0, y0 = np.maximum(np.minimum(a, b)-w, 0).astype(int)
            x1, y1 = np.minimum(np.maximum(a, b)+w+2, (cam.w, cam.h)).astype(int)
            if length < 1e-3 or x0 >= x1 or y0 >= y1:
                continue
            y, x = np.mgrid[y0:y1, x0:x1]+.5
            e = ((x-a[0])*d[0]+(y-a[1])*d[1])/length**2
            v = ((x-a[0])*d[1]-(y-a[1])*d[0])/length/(w0+(w1-w0)*np.clip(e, 0, 1))
            ok = (e >= 0) & (e < 1) & (np.abs(v) < 1)
            if ok.any():
                rgb, alpha = material.shade(q, s, u0+(u1-u0)*e[ok], v[ok], "line")
                box, thin = np.s_[y0:y1, x0:x1], min(1., scale.max()*parts[..., 3].max()/.45)
                if s[5, 2] > 0:
                    light[box][ok] += rgb*thin
                    cover[box][ok] = gain
                else:
                    light[box][ok], cover[box][ok] = rgb, np.maximum(cover[box][ok], alpha*gain)
        return light, cover
    cloud = sim.clouds[i]
    m, age = q["material"], (sim.tick-cloud.birth)/cloud.lifetime
    ids = np.flatnonzero((age >= 0) & (age < 1))
    looks = [dict(q, colors=c) for c in motion.tints(q)] if "tint" in q else None
    part = motion.split(cloud, sim.tick) if looks else None
    add = s[5, 2] > 0
    if not len(ids):
        return light, cover
    u = age[ids]
    hist = np.stack(cloud.history)[:, ids]+material.offset(m, ids)
    xy, scale = cam.project(hist)
    size = scale[-1]*cloud.width[ids]*material.life(m, "size", u)
    fade, wear = material.life(m, "fade", u), material.life(m, "wear", u)
    seconds = (sim.tick-cloud.birth[ids])/HZ
    old = material.ages(m, ids, u)
    angle, slim = material.angles(m, ids, seconds), material.flat(m, ids, seconds)
    tall = np.full(len(ids), float(material.value(m, "aspect")))
    if material.value(m, "align"):
        way = np.broadcast_to(q["star_axis"], cloud.v[ids].shape) if "star_axis" in q else cloud.v[ids]
        d = way@cam.m[:2, :3].T
        # 画面の横と縦の拡大率をそろえてから、向きと奥行きの縮みを取る
        basis = cam.m[:2, :3]/np.linalg.norm(cam.m[:2, :3], axis=1, keepdims=True)
        d = way/np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)@basis.T
        angle = np.where(np.hypot(*d.T) > 1e-7, np.arctan2(d[:, 0], d[:, 1]), angle)
        if "pivot" in m:
            unit = way/np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
            reach = cloud.width[ids]*material.life(m, "size", u)*tall*m["pivot"]
            xy[-1], scale[-1] = cam.project(hist[-1]+unit*reach[:, None])
            tall *= np.maximum(np.hypot(*d.T), .12)

    def put(x0, y0, x1, y1, get):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(cam.w, int(x1)+2), min(cam.h, int(y1)+2)
        if x0 >= x1 or y0 >= y1:
            return
        y, x = np.mgrid[y0:y1, x0:x1]+.5
        ok, rgb, alpha = get(x, y)
        if not ok.any():
            return
        box = np.s_[y0:y1, x0:x1]
        if add:
            light[box][ok] += rgb*alpha[:, None]
        else:
            light[box][ok] = light[box][ok]*(1-alpha[:, None])+rgb*alpha[:, None]
        cover[box][ok] = 1 if add else cover[box][ok]+alpha*(1-cover[box][ok])

    for j in (np.lexsort((-size, -part)) if looks else np.argsort(-size)):
        q = looks[part[j]] if looks else q
        for n in range(len(hist)-1):                         # 尾
            (ax, ay), (bx, by) = xy[n:n+2, j]
            w0, w1 = (.6*size[j]*k/(len(hist)-1) for k in (n, n+1))
            length = np.hypot(bx-ax, by-ay)
            if length < 1e-3 or not scale[n:n+2, j].all():
                continue
            w = max(w1, .6)
            def tail(x, y):
                e = ((x-ax)*(bx-ax)+(y-ay)*(by-ay))/length**2
                v = ((x-ax)*(by-ay)-(y-ay)*(bx-ax))/length/np.maximum(w0+(w1-w0)*e, .6)
                ok = (e >= 0) & (e < 1) & (np.abs(v) < 1)
                rgb, a = material.shade(q, s, np.ones(ok.sum()), v[ok], "line", wear=wear[j])
                return ok, rgb, a*fade[j]*min(1, w1/.6)
            put(min(ax, bx)-w, min(ay, by)-w, max(ax, bx)+w, max(ay, by)+w, tail)
        w, (cx, cy) = max(size[j], .6), xy[-1, j]
        aspect = tall[j]
        reach = w*np.hypot(1, aspect)
        c, d = np.cos(angle[j]), np.sin(angle[j])
        def tip(x, y):
            dx, dy = (x-cx)/w, (cy-y)/w
            a, b = (dx*c-dy*d)/slim[j], (dx*d+dy*c)/aspect
            ok = (np.abs(a) < 1) & (np.abs(b) < 1)
            uv = a[ok]*.5+.5, .5-b[ok]*.5
            if s[7, 3]:
                rgb, alpha = material.sheet(q, s, *uv, float(old[j]), wear[j], fade=min(1., float(fade[j])))
                return ok, rgb, np.clip(alpha*(1 if s[0, 0] else fade[j]), 0, 1)
            rgb, alpha = material.shade(q, s, np.ones(ok.sum()), b[ok], "sprite", uv, wear[j])
            return ok, rgb, alpha*fade[j]
        if scale[-1, j]:
            put(cx-reach, cy-reach, cx+reach, cy+reach, tip)
    return light, cover


def blur(m, sigma):
    factor = max(1, int(sigma/3))
    h, w = m.shape
    small = cv2.resize(m, (max(1, w//factor), max(1, h//factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), max(.6, sigma/factor)), (w, h))


def render(sim, time, *, yaw=None, pitch=None, size=None, matrix=None, clay=False):
    d = sim.design
    time = play_time(d,time)
    sim.seek(time)
    size = size or (d["size"],)*2
    if matrix is None:
        view = orbit(d["target"], d["yaw"] if yaw is None else yaw,
                     d["pitch"] if pitch is None else pitch, 100)[1]
        matrix = ortho(d["height"], size[0]/size[1]) @ view
    cam = Camera(matrix, size)
    frame = np.zeros((cam.h, cam.w, 4), np.float32)
    layers = enumerate(d["layers"])
    if d.get("depth_sort"):
        def depth(item):
            q = item[1]
            p = matrix @ np.r_[origin(q,time-q.get("start",0)),1]
            return -p[2]/max(p[3],1e-6)
        layers = sorted(layers,key=depth)
    layers = sorted(layers,key=lambda x:"model" not in x[1])         # 立体の粒は画面と同じく先に描く
    bright = d.get("backdrop",0)
    if bright and bright!="auto":                                    # 明るい背景用。光の後ろへ濃い色を敷く。シートに空は無いので auto は効かない
        dark = [(i,material.under(q,bright)) for i,q in layers]
        layers = [(i,q) for i,q in dark if q]+[(i,dict(q,opacity=q.get("opacity",1)*material.dim(bright)) if x[1] else q)
                                               for (i,q),x in zip(layers,dark)]
    for i, q in layers:
        t = time-q.get("start", 0)
        if not q.get("enabled", True) or q.get("muted") or t < 0 or q["type"] == "body":      # 体の効果は人物がいる場面だけ
            continue
        q = animated(q,t)
        if "model" in q:
            a = models(cam, sim.clouds[i], sim.tick)
            if a is not None:
                if clay:
                    a[..., :3] = a[..., :3].mean(-1, keepdims=True)
                frame = frame*(1-a[..., 3:])+a
            continue
        if "material" in q:
            if q["type"]!="particles" and t>=q.get("life",1):
                continue
            glow, cover = skin(cam, q, t, sim, i)
            if not cover.any():
                continue
            power = q.get("opacity",1)
            if q["material"].get("blend","add")=="add":
                # 透過シートに足し算は残せない。明るさを不透明度へ移し、暗い背景で同じ見え方にする
                e = glow*(cover*power)[...,None]
                if not clay and q.get("glow",.75):
                    span = min(cam.h,float(cam.project(origin(q,t))[1])*d["height"])
                    e += q.get("glow",.75)*sum(np.stack([blur(e[...,c],r*span) for c in range(3)],-1)*k
                                               for r,k in ((.008,.35),(.03,.30)))
                if clay:
                    e = np.repeat(.55*e.max(-1,keepdims=True)/max(1e-6,q["material"].get("gain",1) if isinstance(q["material"].get("gain",1),(int,float)) else 1),3,-1)
                c = (1-np.exp(-1.4*e))**(1/2.2)
                a = c.max(-1)
                frame[..., :3] += c*(1-frame[..., :3])
                frame[..., 3] += a*(1-frame[..., 3])
            else:
                a = np.clip(cover*power,0,1)[...,None]
                c = np.clip(glow/np.maximum(cover[...,None],1e-6) if q["type"]=="particles" else glow,0,1)**(1/2.2)
                if clay:
                    c = np.repeat(.35+.6*c.mean(-1,keepdims=True),3,-1)
                frame *= 1-a
                frame[..., :3] += c*a
                frame[..., 3:] += a
            continue
        if q["type"] == "particles":
            mask, gain = particles(cam, sim.clouds[i], sim.tick)
        elif t >= q.get("life", 1):
            continue
        elif q["type"] == "arc":
            mask, gain = arc(cam, q, t)
        elif q["type"] in ("stroke","shell"):
            mask, gain = shape(cam,q,t)
        else:
            mask, gain = volume(cam, sim.gas, q, t/q.get("life", 1))
        if not mask.any():
            continue
        lut = palette(["#949494", "#eeeeee"] if clay else q["colors"])
        strength = mask.astype(np.float32)/255
        alpha = np.minimum(1, strength*3.4)
        light = 0 if clay else q.get("glow", .75)
        if light:
            pixels = cam.project(origin(q, t))[1]
            span = min(cam.h, float(pixels)*d["height"])
            halo = np.minimum(1, light*(1.9*blur(strength, .012*span)+2.2*blur(strength, .045*span)))
            halo *= 1-alpha
            rgb = lut[mask]*alpha[..., None]+lut[48]*halo[..., None]
            alpha += halo
        else:
            rgb = lut[mask]*alpha[..., None]
        gain *= q.get("opacity", 1)
        frame *= 1-(alpha*gain)[..., None]
        frame[..., :3] += rgb*gain
        frame[..., 3] += alpha*gain
    frame[..., :3] /= np.maximum(frame[..., 3:], 1e-7)
    out = np.rint(frame.clip(0, 1)*255).astype(np.uint8)
    # 透明な隣接画素にも縁の色を残す。シートの別コマの色は参照しない
    empty = out[..., 3] == 0
    out[empty] = 0
    if not clay and empty.any() and not empty.all():
        border = empty & (cv2.dilate(out[..., 3], np.ones((5,5), np.uint8)) > 0)
        out[border, :3] = cv2.dilate(out[..., :3], np.ones((5,5), np.uint8))[border]
    return out
