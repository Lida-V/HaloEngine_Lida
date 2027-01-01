# Copyright (c) 2026 Lida
"""効果の光で人物と背景を照らす。描く面そのものから、色・位置・強さをコマごとに求める。

設計JSON（全部省略可。どこにも書かない作品は照らさない）
  作品全体   "light": {"power":1, "range":3.5, "spread":true, "shadow":false, "block":false, "color":"#ffb060"}
  層ごと     "light": {"power":2}  作品全体の値へ上書き。 "light": false でその層だけ切る
  配置ごと   {"source":"crescent", "light":1.5}  強さの倍率。0 で切る。設計に無ければ標準の値で点ける

power  明るさの倍率。元の明るさは、描く面の 面積×不透明度×色 の合計。層が消えれば0になる
range  光が届く距離 m（配置の倍率を掛ける）
spread 広がった効果を6方向へ分けて照らす。人物を囲む弧でも、体の外側から光が当たる
shadow 物の影を落とす。光は1点にまとめる。影の面は場面の灯りと合わせて4つまでで、場面の灯りが先
block  壁・柱・体の裏へ光を回さない（block.py）。影の面を使わないので数に限りがなく、広げた光にも効く。縁はぼける
       shadow と両方書くと、影の面が足りないときだけこちらを使う
color  光の色を固定する。省略すると、その瞬間に見えている色
"""
import numpy as np
from ..core.geom import lin

DEFAULT = dict(power=1., range=3.5, spread=True, shadow=False, block=False)
GAIN = 2.             # どこから見ても1 m² に見える白い効果が、場面の灯りの強さ2にあたる
LIMIT = 32           # 1コマの灯り。超えた分は弱い順に、なめらかに消す
FLOOR = .004         # これより弱い灯りは、8bitの絵に出ない
WAYS = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], float)


def check(q, path="light"):
    """作品全体・層の light。間違いは場所つきで止める"""
    if q is False:
        return
    if not isinstance(q, dict) or set(q)-{*DEFAULT, "color"}:
        raise ValueError(f"{path} は {', '.join((*DEFAULT,'color'))} の組、層では false も可")
    for key, hi in (("power",20), ("range",100)):
        v = q.get(key, 1)
        if type(v) not in (int,float) or not (0 if key=="power" else .05) <= v <= hi:
            raise ValueError(f"{path}.{key} は {0 if key=='power' else .05}〜{hi}、指定 {v}")
    for key in ("spread","shadow","block"):
        if type(q.get(key,False)) is not bool:
            raise ValueError(f"{path}.{key} は真偽値")
    if "color" in q:
        c = q["color"]
        if not isinstance(c,str) or len(c)!=7 or c[0]!="#" or set(c[1:].lower())-set("0123456789abcdef"):
            raise ValueError(f"{path}.color は #RRGGBB")


def spec(design, layer, gain=None):
    """この層の設定。照らさない層は None。gain は配置の倍率（書いていなければ None）"""
    whole, own = design.get("light"), layer.get("light")
    if own is False or gain==0 or (whole is None or whole is False) and own is None and gain is None:
        return None
    q = DEFAULT | (whole or {}) | (own or {})
    q["power"] *= 1 if gain is None else gain
    return q if q["power"]>0 else None


def _paint(params, k):
    """vfx.hlsl の paint と同じ色。k は 0〜1 の配列"""
    colors = params[4:4+int(params[1,0]),:3]
    t = np.clip(k,0,1)*(len(colors)-1)
    rgb = np.stack([np.interp(t,np.arange(len(colors)),c) for c in colors.T],-1)
    return rgb*(1+params[1,2]*(.04+.67*k**3))[...,None]


def _profile(params, disc):
    """線・粒の断面で平均した 色×不透明度"""
    r = (np.arange(24)+.5)/24
    s = np.clip((r-.1)/.9,0,1)
    a = np.clip((r-.75)/.25,0,1)
    w = (1-a*a*(3-2*a))*(2*r if disc else 1)
    return (_paint(params,1-.68*s*s*(3-2*s))*w[:,None]).mean(0)


def emission(params, data):
    """描く面を (位置 N×3, 放つ光 N×3) へ。設計の座標。単位は 見える面積の全方向の平均m²×線形の色"""
    opacity = float(params[1,1])
    if params[1,3]:                                     # 気体
        n = len(data)
        d = data.astype(np.float32)/255
        dx = params[2,3]/n
        scale = params[3,0]*dx
        total = np.zeros(3)
        for axis in range(3):                           # 3方向から見た面積の平均
            k = 1-np.exp(-scale*d.sum(axis))
            k = k[k>.004]
            if len(k):
                total += (_paint(params,k)*np.clip(3.4*k,0,1)[:,None]).sum(0)*dx*dx/3
        cut = np.arange(0,n,max(1,n//8))
        for axis in range(3):
            d = np.add.reduceat(d,cut,axis)
        mass = d.ravel()
        if mass.sum()<=0:
            return np.empty((0,3)), np.empty((0,3))
        mid = (cut+np.r_[cut[1:],n]-1)/2*dx-(n-1)/2*dx
        p = np.stack(np.meshgrid(mid,mid,mid,indexing="ij"),-1).reshape(-1,3)+params[2,:3]
        keep = mass>1e-3*mass.max()
        return p[keep], mass[keep,None]/mass.sum()*total*opacity
    a, b, c, d = np.moveaxis(data.astype(float),1,0)
    mode, gain = c[:,3], d[:,3]*opacity
    p, e = a[:,:3].copy(), np.zeros((len(a),3))
    edge = mode<0                                       # 弧と殻。四隅がある
    if edge.any():
        quad = [x[edge,:3] for x in (a,b,c,d)]
        # 面は表裏へ光る。全方向から見た平均の面積は、実際の面積の半分
        area = .25*np.linalg.norm(np.cross(quad[3]-quad[0],quad[2]-quad[1]),axis=1)
        p[edge] = sum(quad)/4
        dome = mode[edge]<-1.5
        k = np.array([.59,1,.62,.29])                   # 弧の断面の4段
        band = (_paint(params,k)*np.array([.10,.25,.27,.38])[:,None]).sum(0)
        light = band*np.where(dome,0,area*gain[edge])[:,None]
        if dome.any():                                  # 殻は縁が明るい。見る向きで平均した明るさ
            k = 1-.75*a[edge,3]
            light += _paint(params,k)*(np.clip(3.4*k,0,1)*np.where(dome,area*opacity,0))[:,None]
        e[edge] = light
    line = mode>2.5
    if line.any():
        p[line] = (a[line,:3]+b[line,:3])/2
        area = np.linalg.norm(b[line,:3]-a[line,:3],axis=1)*(a[line,3]+b[line,3])
        e[line] = _profile(params,False)*(area*gain[line])[:,None]
    dot = (mode>=0) & ~line
    if dot.any():
        size = a[dot,3]**2*np.where(mode[dot]<1.5,6*np.maximum(b[dot,3],.1)/2,np.pi)
        if len(params)==24 and params[23,3]>0:          # VX33 連番の粒。火が残っている間だけ光る。煙だけの粒は光らない
            u = params[17,0]+(params[17,1]-params[17,0])*(np.abs(c[dot,1])-1)
            size = size*np.clip(1-u/.6,0,1)**2*min(1.,params[21,1])*.5
        e[dot] = _profile(params,True)*(size*gain[dot])[:,None]
    return p, e


def lamps(params, data, q):
    """1層分の灯り。[(位置3, 色3, 強さ, 距離, 遮り方), …] 世界の座標。遮り方は 1 影の面、2 見通し、3 両方"""
    p, e = emission(params,data)
    w = e.sum(1)
    if not len(w) or w.sum()<=0:
        return []
    at, size = params[0,:3].astype(float), float(params[0,3])
    center = (p*w[:,None]).sum(0)/w.sum()
    if q["spread"] and not q["shadow"]:
        r = p-center
        length = np.linalg.norm(r,axis=1)
        reach = np.sqrt((w*length**2).sum()/w.sum())
        # 近い方向ほど重い。中心に固まった効果では、6つがほぼ同じ場所に重なる
        share = np.exp(6*(r@WAYS.T)/(length+.15*reach+1e-6)[:,None])
        share /= share.sum(1,keepdims=True)
        light = share.T@e                               # 6×3
        weight = share*w[:,None]
        spot = weight.T@p/np.maximum(weight.sum(0),1e-12)[:,None]
    else:
        light, spot = e.sum(0)[None], center[None]
    result = []
    for c, x in zip(light,spot):
        power = float(c.max())
        if power*GAIN*q["power"]<=FLOOR:
            continue
        rgb = lin(q["color"]) if "color" in q else c/power
        if "color" in q:                                # 明るさは変えず、色だけ替える
            rgb = rgb/max(rgb.max(),1e-6)
        result.append((*(at+size*x),np.asarray(rgb,float),power*GAIN*q["power"],q["range"]*size,q["shadow"]+2*q["block"]))
    return result


def limit(rows, most=LIMIT):
    """多すぎる灯りは、次に強い灯りの分を引いて弱い順に消す。数が変わる瞬間に明るさが跳ばない"""
    if len(rows)<=most:
        return rows
    cut = sorted((r[4] for r in rows),reverse=True)[most]
    return [(*r[:4],r[4]-cut,*r[5:]) for r in rows if r[4]-cut>FLOOR]


class Layers(list):
    """描く層の並び。lamps はこのコマだけの灯り（render._lamps と同じ6項目＋影の有無）"""
    lamps = ()
    gusts = ()                      # VX35 草をなびかせる風（land.py の gusts）
    body = ()                       # 人物の体に掛ける効果（body.py の gather）


def measure(source, scale=1., gain=None):
    """作品の灯りの強さの推移。設計を直すときに、絵を描かずに数で見る"""
    from .scene import Timeline
    from . import read
    design = read(source)
    if gain is None and design.get("light") is None and not any(q.get("light") for q in design["layers"]):
        gain = 1.
    cue = dict(source=source,scale=scale) | ({} if gain is None else dict(light=gain))
    line = Timeline([cue],".")
    rows = []
    for f in range(design["frames"]):
        group = line.layers(f/design["fps"]).lamps
        rows.append(dict(t=round(f/design["fps"],4),lamps=len(group),
                         power=round(sum(r[4] for r in group),3)))
    top = max(rows,key=lambda r:r["power"])
    return dict(source=source,peak=top,frames=rows)


if __name__ == "__main__":
    import json, sys
    print(json.dumps([measure(x) for x in sys.argv[1:]],ensure_ascii=False))
