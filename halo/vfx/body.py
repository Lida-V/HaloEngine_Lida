# Copyright (c) 2026 Lida
"""VX32 人物の体に掛ける効果。層の type は "body"。体の面そのものを溶かし、塗り、光らせる。

  "melt"    溶けて消える・現れる  amount 0（全部ある）〜1（全部消えた）、edge 光る縁の幅、size 模様の大きさ m、lean 進む向きのそろい方、heat 縁の手前で体が光に変わる幅（0〜1くらい。0 で無し）、pattern noise / blocks
  "wash"    全身を1色にする       amount、form 元の明暗を残す割合
  "outline" 体の縁が光る          amount、power 大きいほど細い
  "lines"   体の上を走る光        amount、kind vein 脈 / scan 通り抜ける帯 / grid 升目、size 模様の大きさ m（scan では使わない）、speed 1秒に進む割合（scan は体を1回通り抜けて1）、cover 光る広さ
  "ignite"    選んだ所が灯る          amount、gain、reach 光が届いた割合（0 起点だけ〜1.3 全身。時刻で動かすと順に灯る）、width 先端の明るい帯の幅、speed 脈の速さ、pulse 脈の強さ、from 起点（skin.py の POINTS）
  "dim"     人物のまわりを暗く落とす amount、color 残す色合い。人物は背景の半分だけ暗くなり、効果の灯りは暗くならない
  "where"   光らせる所と強さ。{"metal":1,"gem":1.4,"wing":.6}。種類は skin.py の KINDS。省略すると全部。溶ける所には効かない
  "light"   体の光で、顔・服・床を照らす。{"power":1.5,"range":3}。灯りは area の目印（無ければ胸）の前に置く
  "toward"  進む向き。up 足もとから上へ / down 頭から / front・back・left・right / [x,y,z]
  "area"    体の一部だけ。{"at":"hand_r","radius":0.35}
amount は 数 か [[一生の割合,値],…]。色は color（省略すると層の colors から）、明るさは gain。
melt は、始まる前は最初の値、終わった後は最後の値のまま続く（現れる前は見えず、消えた後は戻らない）。"hold": false で切る。
模様は休止の体の位置で決まるので、動いても体に貼り付く。カットの主役だけに掛かる。同時に3つまで。"""
import ctypes
import re
import sys
import numpy as np
from ..core.geom import lin, ptr
from ..core.gpu import lack
from . import skin

MOST = 3
SIDES = dict(up=(0, 0, 1), down=(0, 0, -1), front=(1, 0, 0), back=(-1, 0, 0), left=(0, 1, 0), right=(0, -1, 0))      # 休止の体の座標。正面 +X、本人の左 +Y
ROWS = 14
SPEC = dict(
    melt=dict(edge=(0, .5), size=(.004, 1), lean=(0, 1), gain=(0, 12), heat=(0, 4)),
    wash=dict(form=(0, 1), gain=(0, 12)),
    outline=dict(power=(.5, 12), gain=(0, 12)),
    lines=dict(size=(.004, 2), speed=(-20, 20), cover=(.01, 1), gain=(0, 12)),
    ignite=dict(width=(.01, 1), speed=(-20, 20), pulse=(0, 6), gain=(0, 12)),
    dim=dict())
WORDS = dict(melt=dict(pattern=("noise", "blocks")), lines=dict(kind=("vein", "scan", "grid")))
DEFAULT = dict(
    melt=dict(amount=[[0, 0], [1, 1]], edge=.07, size=.07, lean=.45, gain=2., pattern="noise", heat=0.),
    wash=dict(amount=1., form=.25, gain=1.),
    outline=dict(amount=1., power=2.6, gain=1.6),
    lines=dict(amount=1., size=.06, speed=1., cover=.5, gain=1.6, kind="vein"),
    ignite=dict(amount=1., reach=1.3, width=.10, speed=1., pulse=1.2, gain=1.6),
    dim=dict(amount=.6))
KEYS = (*SPEC, "toward", "area", "hold", "where")


def check(q, path):
    from . import fields, number
    for k, spec in SPEC.items():
        if k not in q:
            continue
        m, p = q[k], f"{path}.{k}"
        fields(m, {n: v for n, v in spec.items() if n != "size"}, ["amount", "color", "size", *(("reach", "from") if k == "ignite" else ()), *WORDS.get(k, ())], p)
        if "size" in m and not number(m["size"], *spec["size"]):
            raise ValueError(f"{p}.size は {spec['size'][0]}〜{spec['size'][1]} m、指定 {m['size']}")
        for w, names in WORDS.get(k, {}).items():
            if m.get(w, names[0]) not in names:
                raise ValueError(f"{p}.{w} は {' / '.join(names)}")
        if "color" in m and not (isinstance(m["color"], str) and re.fullmatch("#[0-9a-fA-F]{6}", m["color"])):
            raise ValueError(f"{p}.color は #RRGGBB")
        a = m.get("amount", 1)
        if isinstance(a, list):
            if not a or not all(isinstance(x, list) and len(x) == 2 and number(x[0], 0, 1) and number(x[1], 0, 1) for x in a) or any(x[0] >= y[0] for x, y in zip(a, a[1:])):
                raise ValueError(f"{p}.amount は [[一生の割合 0〜1, 値 0〜1], …] を昇順で")
        elif not number(a, 0, 1):
            raise ValueError(f"{p}.amount は 0〜1 か [[一生の割合,値],…]")
        if k == "ignite":
            a = m.get("reach", 1)
            if not (number(a, 0, 3) or isinstance(a, list) and a and all(isinstance(x, list) and len(x) == 2 and number(x[0], 0, 1) and number(x[1], 0, 3) for x in a) and all(x[0] < y[0] for x, y in zip(a, a[1:]))):
                raise ValueError(f"{p}.reach は 0〜3 か [[一生の割合,値],…]")
            skin.point(m.get("from", "chest"), p)
    skin.where(q.get("where"), path)
    t = q.get("toward", "up")
    if not (t in SIDES if isinstance(t, str) else isinstance(t, list) and len(t) == 3 and all(number(x, -1, 1) for x in t) and any(t)):
        raise ValueError(f"{path}.toward は {' / '.join(SIDES)} か [x,y,z]")
    if type(q.get("hold", True)) is not bool:
        raise ValueError(f"{path}.hold は真偽値")
    if "area" in q:
        a = q["area"]
        fields(a, dict(radius=(.02, 5)), ["at"], path+".area")
        if not isinstance(a.get("at"), str) or "radius" not in a:
            raise ValueError(f"{path}.area に at（目印の名前）と radius が必要です")


def value(m, k, name, u):
    v = m.get(name, DEFAULT[k][name])
    return float(np.interp(u, *zip(*v))) if isinstance(v, list) else float(v)


def shown(q, t):
    """層の時刻 t での (一生の割合, 有効な種類)。始まる前と終わった後は、溶けた量だけを保つ"""
    life = q.get("life", 1)
    u = min(1., max(0., t/life))
    kinds = [k for k in SPEC if k in q]
    if not 0 <= t < life:
        kinds = [k for k in kinds if k == "melt" and q.get("hold", True)]
    return u, [k for k in kinds if value(q[k], k, "amount", u) > 0]


def _hash(p):
    p = np.modf(p*np.float32(.1031))[0]
    p = np.where(p < 0, p+1, p).astype(np.float32)
    p = p+(p*(p[..., ::-1]+np.float32(31.32))).sum(-1, keepdims=True)
    return np.modf((p[..., 0]+p[..., 1])*p[..., 2])[0]


def _value_noise(x):
    i, out = np.floor(x), 0
    f = x-i
    f = f*f*(3-2*f)
    for c in np.ndindex(2, 2, 2):
        c = np.array(c, np.float32)
        out = out+_hash(i+c)*np.where(c > 0, f, 1-f).prod(-1)
    return out


def axis(q, box):
    """進む向き (3,) と、体の端を 0 にするずれ"""
    side = q.get("toward", "up")
    d = np.array(SIDES[side] if isinstance(side, str) else side, float)
    d /= np.linalg.norm(d)
    ends = np.array([[box[b][i] for i, b in enumerate(c)] for c in np.ndindex(2, 2, 2)])@d
    span = max(ends.max()-ends.min(), 1e-3)
    return d/span, -ends.min()/span


def rises(q):
    """進む向きが上下なら、今の姿勢の高さで進む"""
    return q.get("toward", "up") in ("up", "down")


def tall(q, rig, M, box):
    """今の姿勢の足の裏〜いちばん高い所を 0〜1 にする、世界の面 (3,), ずれ。rig は骨、M は描画用の行列"""
    M = np.asarray(M[:len(rig.names)], float)
    J = np.concatenate([np.einsum("nj,nj->n", M[:, 2, :3], x)+M[:, 2, 3] for x in (rig.H, rig.T)])
    size = np.linalg.norm(M[0, :, 0])
    lo = J.min()-size*max(min(rig.H[:, 2].min(), rig.T[:, 2].min())-box[0][2], 0)
    hi = J.max()+.03*size
    way = 1. if q.get("toward", "up") == "up" else -1.
    return np.array([0, 0, way/(hi-lo)]), -lo/(hi-lo) if way > 0 else hi/(hi-lo)


def field(q, V, box, base, line=None):
    """体の面の点が、効果の先端に触れる値。engine/shaders.hlsl の bodyKeep・bodyLine・bodyGlow と同じ式。line は進む向きの割合（今の姿勢の高さで進むとき）"""
    if line is None:
        d, off = axis(q, box)
        line = V@d+off
    if "melt" in q:
        m = DEFAULT["melt"] | q["melt"]
        x = V.astype(np.float32)*np.float32(1/m["size"])
        if m["pattern"] == "blocks":
            n = _hash(np.floor(x)+np.float32(.5))
        else:
            n = np.clip(((_value_noise(x)*.5+_value_noise(x*np.float32(2.03)+np.float32(17.1))*.25+_value_noise((x*np.float32(2.03)+np.float32(17.1))*np.float32(2.03)+np.float32(17.1))*.125)/.875-.5)*1.7+.5, 0, 1)
        return n+(line-n)*m["lean"]
    if "ignite" in q:
        return np.linalg.norm(V-skin.rest(base, q["ignite"].get("from", "chest")), axis=1)/max(.55*(box[1][2]-box[0][2]), 1e-3)
    return line


def front(q, t):
    """その時刻（層の秒の列）の、先端の値"""
    u = np.clip(np.asarray(t, float)/q.get("life", 1), 0, 1)
    if "melt" in q:
        e = value(q["melt"], "melt", "edge", 0)
        return np.array([value(q["melt"], "melt", "amount", x) for x in u])*(1+2*e)-e
    if "ignite" in q:
        return np.array([value(q["ignite"], "ignite", "reach", x) for x in u])
    c = value(q["lines"], "lines", "cover", 0)*.6
    return (value(q["lines"], "lines", "speed", 0)*np.asarray(t, float)*(.6+c))/.6


def leads(q):
    """粒を合わせられる先端を持つ層か"""
    return q.get("type") == "body" and ("melt" in q or "ignite" in q or q.get("lines", {}).get("kind") == "scan")


def pack(q, u, kinds, t, box, point=None, base=None, M=None):
    """1つ分の 14行×4。並びは engine/shaders.hlsl の bodyKeep・bodyColor"""
    r = np.zeros((ROWS, 4), np.float32)
    r[0, 1:] = .05, 1/.07, 0
    r[4, 3] = 1
    get = lambda k, n: value(q[k], k, n, u)
    pick = lambda k, i: lin(q[k].get("color", q["colors"][i]))*get(k, "gain")
    lo, hi = box
    live = rises(q) and base is not None and M is not None
    d, off = tall(q, base.rig, M, box) if live else axis(q, box)
    r[2] = *d, off
    r[1, 3] = 2*live
    if "melt" in kinds:
        m = q["melt"]
        r[0] = get("melt", "amount"), get("melt", "edge"), 1/get("melt", "size"), 10*(m.get("pattern", "noise") == "blocks")+get("melt", "heat")
        r[1] = *pick("melt", len(q["colors"])//2), get("melt", "lean")+2*live
    if "wash" in kinds:
        r[3] = *pick("wash", -1), get("wash", "amount")
        r[6, 2] = get("wash", "form")
    if "outline" in kinds:
        r[4] = *(pick("outline", len(q["colors"])//2)*get("outline", "amount")), get("outline", "power")
    if "lines" in kinds:
        m = q["lines"]
        kind = m.get("kind", "vein")
        size = get("lines", "size")
        r[5] = *(pick("lines", len(q["colors"])//2)*get("lines", "amount")), get("lines", "cover")
        r[6, :2] = 1/size, get("lines", "speed")*t
        if kind == "scan":                                 # 帯1本が体の外から入り、外へ抜ける。1周に一度
            r[5, 3] *= .6
            r[6, :2] = .6, get("lines", "speed")*t*(.6+r[5, 3])
        r[6, 3] = 1+WORDS["lines"]["kind"].index(kind)
    if "ignite" in kinds and base is not None:
        m = q["ignite"]
        r[8] = *pick("ignite", len(q["colors"])//2), get("ignite", "amount")
        r[9] = *skin.rest(base, m.get("from", "chest")), 1/max(.55*(hi[2]-lo[2]), 1e-3)
        r[10] = get("ignite", "reach"), get("ignite", "width"), get("ignite", "speed")*t, get("ignite", "pulse")
    r[11:14] = skin.shares(q.get("where"), base).reshape(3, 4)
    if point is not None:
        r[7] = *point, q["area"]["radius"]
    return r


def gather(items, instances, seconds, anchors, frame):
    """配置の並び → その時刻に掛ける物 [(層, 割合, 種類, 層の秒, 中心)]"""
    from .sim import play_time
    out = []
    for q, clip in zip(items, instances):
        d = clip.sim.design
        rows = [x for x in d["layers"] if x["type"] == "body" and x.get("enabled", True) and not x.get("muted")]
        if not rows:
            continue
        t = seconds-q.get("t", 0)
        if q.get("loop"):
            t %= clip.duration
        t = play_time(d, max(0., min(t, clip.duration))) if t >= 0 else t
        if t > q.get("seconds", np.inf):
            t = q["seconds"]
        for x in rows:
            local = t-x.get("start", 0)
            u, kinds = shown(x, local)
            if not kinds:
                continue
            point = None
            if "area" in x:
                name = x["area"]["at"]
                p = (anchors or {}).get(name)
                if np.ndim(p) != 2 or frame >= len(p):
                    raise ValueError(f"体の効果 {x['name']} の area.at {name!r} という目印がありません。あるのは {' / '.join(anchors or ())}")
                point = p[frame]
            out.append((x, u, kinds, local, point))
    over = [x for x in out if set(x[2]) != {"dim"}]
    if len(over) > MOST:
        raise ValueError(f"体の効果が同時に {len(over)} つ重なっています（{MOST} つまで）："+"、".join(x[0]["name"] for x in over))
    return out


def dark(rows):
    """まわりを暗くする割合 (3,)。いちばん濃い物を使う"""
    a = np.zeros(3)
    for q, u, kinds, _, _ in rows:
        if "dim" in kinds:
            keep = lin(q["dim"]["color"]) if "color" in q["dim"] else np.zeros(3)
            a = np.maximum(a, value(q["dim"], "dim", "amount", u)*(1-np.array([.02, .035, .085])-keep/max(keep.max(), 1e-6)*.12))
    return np.minimum(a, .97)


def lamps(rows, anchors, frame):
    """体の光が、顔・服・床を照らす分"""
    from . import light
    out = []
    for q, u, kinds, _, point in rows:
        s = q.get("light")
        on = [k for k in kinds if k in ("ignite", "lines", "outline", "wash", "melt")]
        if not s or not on or anchors is None:
            continue
        w = light.DEFAULT | dict(range=3.) | s
        k = on[0]
        a = value(q[k], k, "amount", u)
        if k == "melt":                                      # 光るのは溶けている間だけ。消えたまま・現れる前は照らさない
            a = min(1., 4*a*(1-a))
        if k == "ignite":                                    # 灯り始めと、届いた割合で強くなる
            a *= min(1., .35+value(q[k], k, "reach", u))
        yaw = np.radians(float(np.atleast_1d(anchors.get("facing", 0.))[min(frame, np.size(anchors.get("facing", 0.))-1)]))
        front, size = np.array([np.sin(yaw), -np.cos(yaw), 0]), float(anchors.get("scale", 1.))
        at = np.asarray(anchors["chest"][frame] if point is None else point, float)
        rgb = lin(w.get("color", q["colors"][len(q["colors"])//2]))
        rgb = rgb/max(rgb.max(), 1e-6)
        for shift, share in ((front*.42+[0, 0, .02], 1.), (front*.10-[0, 0, .95], .8)):      # 胸の前と、足もと
            if a*share*w["power"] > light.FLOOR:
                out.append((*(at+shift*size), rgb, a*share*w["power"]*light.GAIN, w["range"]*size, 0))
    return out


def bind(renderer, rows):
    """このコマの体の効果を描画へ渡す。無ければ外す"""
    d = renderer.d
    base = getattr(renderer, "_posed", None)
    shade = dark(rows)
    rows = [x for x in rows if set(x[2]) != {"dim"}]
    if not rows and not shade.any():
        if getattr(renderer, "_bodied", False):
            d.hr_body(None)
            renderer._bodied = False
        return
    if not hasattr(d, "hr_body"):
        raise RuntimeError(lack("人物の体に掛ける効果", "engine/build.cmd で更新したDLLが必要です"))
    box = renderer.body_box()
    a = np.zeros((1+MOST*ROWS, 4), np.float32)
    a[0] = len(rows), *shade
    for i, (q, u, kinds, t, point) in enumerate(rows):
        a[1+ROWS*i:1+ROWS*(i+1)] = pack(q, u, kinds, t, box, point, base, getattr(renderer, "_shade_pose", None))
    d.hr_body.argtypes = [ctypes.c_void_p]
    if not d.hr_body(ptr(a)):
        raise RuntimeError(renderer._err())
    renderer._bodied = True


def on(d, folder, out, steps=8):
    """作品の人物に付けた姿を、時刻順に1枚へ。体の効果は人物がいないと見えないので、これで確かめる"""
    import json
    from pathlib import Path
    from PIL import Image, ImageDraw
    from .. import drawn, spec
    from ..core.fonts import font
    folder, out = Path(folder), Path(out)
    if not (folder/"project.json").exists():
        raise ValueError(f"--on {folder} に project.json がありません。人物のいる作品フォルダを指定してください")
    out.parent.mkdir(parents=True, exist_ok=True)
    source = out.with_name("on_effect.json")
    source.write_text(json.dumps(d, ensure_ascii=False), encoding="utf8")
    T, size = d["frames"]/d["fps"], (480, 600)
    look = json.loads((folder/"project.json").read_text(encoding="utf-8-sig")).get("look", {})
    shot = dict(name="on", seconds=round(T+.3, 2), camera=dict(target="body", yaw=20, pitch=5, size=.78), vfx=[dict(source=str(source.resolve()))])
    c = spec.normalize(dict(character={"from": str(folder.resolve())}, look=look, world=dict(ground=dict(type="stone", size=40, hills=0)), movie=dict(size=list(size), fps=24, shots=[shot])))
    s = drawn.Stage(c, folder)
    for name, kinds in skin.missing(d, s.base):
        print(f"{name}：この人物に {'・'.join(skin.NAMES[k] for k in kinds)} が無いので出ません", file=sys.stderr)
    plan = s.plan(c["movie"]["shots"], 24, size)
    times = [min(plan.F-1, round(i/(steps-1)*(T+.2)*24)) for i in range(steps)]
    a = Image.new("RGB", (size[0]*(steps//2), (size[1]+24)*2), "#14161c")
    p = ImageDraw.Draw(a)
    for i, f in enumerate(times):
        x, y = i % (steps//2)*size[0], i//(steps//2)*(size[1]+24)
        a.paste(Image.fromarray(s.draw(plan, f)), (x, y+24))
        p.text((x+6, y+4), f"{f/24:.2f}秒", font=font(15), fill="#dfe8ff")
    a.save(out, quality=90)
    source.unlink()
    return str(out)
