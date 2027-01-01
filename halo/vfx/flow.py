# Copyright (c) 2026 Lida
"""煙と炎の連番の絵を、立体の流体計算から作る。python -m halo.vfx.flow（CUDA版の PyTorch が必要。約1分）

出力 assets/vfx/flow.npz を maps.py が読む。使う側に PyTorch は要らない。
1つの素材は 3×3 コマの絵が4枚（36コマ）。1コマ 170 画素で、512 画素の残りは空き。値は3組×2
  0 濃さ、熱（自分で光る分）　1 右から・左からの光の当たり　2 上から・下からの光の当たり
光の当たりは、その向きから来た光が煙の中でどれだけ残るかを積分した値。描くときに太陽の向きで混ぜる。"""
import sys
import numpy as np

FRAMES, SIDE, CELL, SIZE = 36, 3, 170, 512
N = 160


class Box:
    """周期境界の圧力ポアソン方程式（sim.Gas と同じ解き方）。細部を残すため、行って戻る輸送と渦の補強を足す"""
    def __init__(s, seed):
        import torch
        s.t = torch
        s.dev = "cuda"
        s.g = torch.Generator("cuda").manual_seed(seed)
        x = torch.linspace(-1, 1, N, device=s.dev)
        s.x, s.y, s.z = torch.meshgrid(x, x, x, indexing="ij")
        s.grid = torch.stack([s.z, s.y, s.x], -1)[None]              # grid_sample の順
        s.v = torch.zeros(3, N, N, N, device=s.dev)
        s.d = torch.zeros(N, N, N, device=s.dev)
        s.h = torch.zeros_like(s.d)
        a = -4*torch.sin(np.pi*torch.fft.fftfreq(N, device=s.dev))**2
        lap = a[:, None, None]+a[None, :, None]+a[None, None, :N//2+1]
        lap[0, 0, 0] = 1
        s.inv = 1/lap
        r = torch.stack([s.x, s.y, s.z]).abs().amax(0)
        s.edge = ((1-r)*N/2/6).clamp(0, 1)

    def noise(s, cells, octaves=3):
        """なめらかな乱れ −1〜1"""
        out, amp, F = 0, 1., s.t.nn.functional
        for k in range(octaves):
            a = s.t.randn(1, 1, *(cells*2**k,)*3, device=s.dev, generator=s.g)
            out = out+amp*F.interpolate(a, size=(N,)*3, mode="trilinear", align_corners=True)[0, 0]
            amp *= .55
        return out/out.abs().amax()

    def read(s, a, back):
        return s.t.nn.functional.grid_sample(a[None], back, align_corners=True, padding_mode="zeros")[0]

    def move(s, dt):
        v = s.t.stack([s.v[2], s.v[1], s.v[0]], -1)[None]
        a = s.t.cat([s.v, s.d[None], s.h[None]])
        b = s.read(a, s.grid-v*dt)
        fix = b+.5*(a-s.read(b, s.grid+v*dt))                          # 往復の差だけ戻して、にじみを減らす
        P = s.t.nn.functional
        lo, hi = -P.max_pool3d(-b[None], 3, 1, 1)[0], P.max_pool3d(b[None], 3, 1, 1)[0]
        a = s.t.minimum(s.t.maximum(fix, lo), hi)*s.edge
        s.v, s.d, s.h = a[:3], a[3].clamp(0, 4), a[4].clamp(0, 4)

    def swirl(s, k, dt):
        """格子に吸われた小さい渦を補う"""
        g = lambda a, i: (s.t.roll(a, -1, i)-s.t.roll(a, 1, i))*N/4
        w = s.t.stack([g(s.v[2], 1)-g(s.v[1], 2), g(s.v[0], 2)-g(s.v[2], 0), g(s.v[1], 0)-g(s.v[0], 1)])
        m = w.norm(dim=0)
        n = s.t.stack([g(m, i) for i in range(3)])
        n = n/(n.norm(dim=0)+1e-3)
        s.v = s.v+k*dt*2/N*s.t.cross(n, w, dim=0)*(s.d > .01)

    def stir(s, i, power, dt, cells=7, every=14):
        """煙のある所を、大小の渦でかき混ぜ続ける。渦は少しずつ別の渦へ移る"""
        k, w = divmod(i, every)
        if not hasattr(s, "eddy"):
            s.eddy = {}
        for j in (k, k+1):
            if j not in s.eddy:
                s.eddy[j] = s.t.stack([s.noise(cells, 3) for _ in range(3)])
        s.eddy = {j: a for j, a in s.eddy.items() if j >= k}
        w /= every
        s.v = s.v+power*dt*(s.eddy[k]*(1-w)+s.eddy[k+1]*w)*(1.5*s.d).clamp(0, 1)

    grow = None                                                     # 膨らむ割合（1秒あたり）。熱で広がる分

    def solve(s):
        div = sum(v-s.t.roll(v, 1, i) for i, v in enumerate(s.v))
        if s.grow is not None:
            g = s.grow*2/N*3
            div = div-(g-g.mean())
        p = s.t.fft.irfftn(s.t.fft.rfftn(div)*s.inv, s=s.d.shape)
        s.v = s.v-s.t.stack([s.t.roll(p, -1, i)-p for i in range(3)])

    def shot(s, thick, hot):
        """正面（−y の側）から見た (6,N,N)"""
        t, a = s.t, s.d*thick*2/N
        see = t.exp(-(t.cumsum(a, 1)-a))                                # 手前の煙を抜けて見える割合
        w = see*(1-t.exp(-a))
        alpha = w.sum(1)
        dark = lambda i, flip: t.exp(-1.5*((t.cumsum(a.flip(i), i).flip(i) if flip else t.cumsum(a, i))-a))
        lit = [(w*dark(i, f)).sum(1)/alpha.clamp(min=1e-3) for i, f in ((0, True), (0, False), (2, True), (2, False))]
        heat = (see*(1-t.exp(-s.h.clamp(0, 2)**1.6*hot*2/N))).sum(1)
        return t.stack([alpha, 1-t.exp(-heat), *lit]).transpose(1, 2).flip(1)       # 縦が z、上が先頭


def lumps(b, n, spread, size, low, seed):
    """大きさの違う玉の集まり → (濃さ, 玉ごとの外向きの速さ)"""
    g = np.random.default_rng(seed)
    d, v = b.t.zeros_like(b.d), b.t.zeros_like(b.v)
    rough = b.noise(9, 4)
    for _ in range(n):
        w = g.normal(size=3)
        w = w/np.linalg.norm(w)*[1, 1, .8]
        c = w*spread*g.uniform(.35, 1)+[0, 0, low]
        R = size*g.uniform(.6, 1.25)
        r = ((b.x-c[0])**2+(b.y-c[1])**2+(b.z-c[2])**2).sqrt()
        a = ((R*(1+.55*rough)-r)*20).clamp(0, 1)
        d = b.t.maximum(d, a*g.uniform(.8, 1.2))
        v = v+b.t.stack([a*float(x) for x in w*g.uniform(.7, 1.5)])
    return d, v


def blast(b, i, dt):
    """玉がいくつも重なってふくらみ、巻きながら昇る。火が先に消えて煙が残る"""
    s = i*dt
    if i == 0:
        b.d, v = lumps(b, 13, .20, .13, -.34, 5)
        b.h, b.d, b.v = 1.9*b.d, 1.7*b.d, 3.4*v
        b.lump = (1+1.7*b.noise(8, 3)).clamp(min=0)
    b.grow = (13*np.exp(-s/.07)+2.2*np.exp(-s/.3))*(b.h/1.9).clamp(0, 1)*(b.lump if s < .1 else 1)
    b.stir(i, 26*np.exp(-s/.35)+5, dt)
    b.v[2] += (5.*b.h+.5*b.d)*dt
    if i == 0:
        b.cold = (1+1.1*b.noise(6, 4)).clamp(min=.1)
    b.h *= b.t.exp(-dt*(.3+3.6*min(1, s/.3))*b.cold*(1.7-(b.d*.6).clamp(0, 1)))      # むらに冷める。薄い縁ほど早い
    b.d *= np.exp(-dt*(-.8 if s < .3 else .2 if s < .7 else 2.6))
    b.v *= np.exp(-dt*1.9)
    return 3.


def smoke(b, i, dt):
    """もくもくとふくらむ煙。縁が巻いて、薄れて消える"""
    s = i*dt
    if i == 0:
        b.d, v = lumps(b, 11, .24, .15, -.22, 9)
        b.d, b.v = 1.4*b.d, 1.5*v
    b.grow = 2.8*np.exp(-s/.3)*b.d.clamp(0, 1)
    b.stir(i, 13*np.exp(-s/.6)+2, dt)
    b.v[2] += .8*b.d*dt
    b.d *= np.exp(-dt*(-.4 if s < .5 else 1.7))
    b.v *= np.exp(-dt*.9)
    return 3.


def fire(b, i, dt):
    """根元から燃え上がり、舌に分かれてちぎれる炎"""
    s = i*dt
    if s < .82:
        if i % 5 == 0:
            b.n = b.noise(10, 2)
        src = 0
        for k, (x, y, R) in enumerate(((-.20, .04, .09), (.02, -.06, .13), (.22, .05, .09), (.08, .15, .08), (-.08, -.12, .08))):
            x, y = x+.07*np.sin(11*s+2*k), y+.06*np.cos(14*s+3*k)
            beat = .8+.35*np.sin(23*s+2.1*k)
            src = src+beat*b.t.exp(-(((b.x-x)/R)**2+((b.y-y)/R)**2+((b.z+.80)/.09)**2))
        src = src*(.6+1.9*b.n).clamp(min=0)
        k = min(1, 40*dt)
        b.h = b.h+(2.2*src-b.h).clamp(min=0)*k
        b.d = b.d+(1.2*src-b.d).clamp(min=0)*k
        b.v[2] += 60*src*dt
    b.grow = 1.2*b.h.clamp(0, 1)
    b.stir(i, 34, dt, 9, 8)
    b.v[2] += 34.*b.h*dt
    b.h *= np.exp(-dt*1.7)
    b.h = (b.h-dt*1.7).clamp(min=0)
    b.d *= np.exp(-dt*6.)
    b.v *= np.exp(-dt*1.5)
    return 3.


KIND = dict(blast=(blast, 1.05, 13., 11., 7, 0), smoke=(smoke, 1.2, 9., 0., 11, 0), fire=(fire, .95, 2.2, 7., 23, 8))      # 秒、煙の濃さ、火の濃さ、種


def run(name):
    """→ (FRAMES, 6, CELL, CELL) 0〜1"""
    import torch
    make, seconds, thick, hot, seed, early = KIND[name]        # early は、描き始める前に進めておくコマ
    b, sub = Box(seed), 5
    dt = seconds/(FRAMES*sub)
    out = []
    with torch.no_grad():
        for i in range(-early*sub, FRAMES*sub):
            curl = make(b, i+early*sub, dt)
            b.swirl(curl, dt)
            b.solve()
            if i >= 0 and i % sub == 0:
                out.append(b.shot(thick, hot))
            b.move(dt)
        a = torch.stack(out)
        # 中身のある範囲を、縦横比を変えずに画面いっぱいへ
        on = (a[:, 1 if name == 'fire' else 0].amax(0) > .06).nonzero()
        lo, hi = on.amin(0).float(), on.amax(0).float()+1
        half = float((hi-lo).max())/2*1.06
        c = (lo+hi)/2
        at = [(torch.linspace(-1, 1, CELL, device="cuda")*half+c[k])/N*2-1 for k in (0, 1)]
        y, x = torch.meshgrid(*at, indexing="ij")
        a = torch.nn.functional.grid_sample(a, torch.stack([x, y], -1)[None].expand(len(a), -1, -1, -1), mode="bicubic", align_corners=False)
    return a.clamp(0, 1).cpu().numpy()


def sheet(a):
    """コマ → 512×512×2 の8bit を12枚（3組×4枚）"""
    out = np.zeros((3, FRAMES//SIDE**2, SIZE, SIZE, 2), np.uint8)
    for i, f in enumerate(a):
        page, k = divmod(i, SIDE**2)
        y, x = (k//SIDE)*CELL, (k % SIDE)*CELL
        fade = np.ones(CELL)
        fade[:4] = fade[-4:][::-1] = np.linspace(0, .75, 4)
        g = f.copy()
        g[:2] *= np.minimum(*np.meshgrid(fade, fade))
        for c in range(3):
            out[c, page, y:y+CELL, x:x+CELL] = np.rint(255*g[2*c:2*c+2].transpose(1, 2, 0))
    return out.reshape(-1, SIZE, SIZE, 2)


def main(names=(), preview=None):
    from .maps import SHEETS
    from ..core.geom import ROOT
    rows = {n: run(n) for n in (names or SHEETS)}
    if preview:
        from PIL import Image
        line = []
        for n, a in rows.items():
            f = a[::4]
            sun, base = .16+.84*(.6*f[:, 2]+.4*f[:, 4]), f[:, 0]                     # 右上から照らした見本
            line += [np.hstack(base*sun*.8+(1-base)*.08), np.hstack(f[:, 1])]
        Image.fromarray(np.rint(255*np.vstack(line)).astype(np.uint8)).save(preview, quality=90)
        return
    np.savez_compressed(ROOT/"assets/vfx/flow.npz", data=np.concatenate([sheet(rows[n]) for n in SHEETS]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--preview"]:
        main(sys.argv[3:], sys.argv[2])
    else:
        main()
