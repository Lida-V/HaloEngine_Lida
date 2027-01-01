# Copyright (c) 2026 Lida
"""効果の後ろの絵を歪ませる層と、床・壁・体に当たる境目のなじませ。

どの種類の層にも書ける。色を描かず歪みだけにするときは "opacity":0。
  "refract": {"bend":.08, "noise":.03, "size":.18, "flow":[0,0,.8], "keys":[[0,1],[.4,0]]}
bend   面の形に沿ったずれ m。殻は外へ、帯・弧・粒は幅の中心から外へ。負は逆向き。衝撃波・剣圧
noise  ゆらぎのずれ m。陽炎・水の膜。気体は濃い所ほど強い
size   ゆらぎの1つの大きさ m
flow   ゆらぎが流れる向きと速さ m/秒（世界の軸）
keys   [層が始まってからの秒, 強さの倍率] の並び。書かなければ、層の消え方に合わせて弱まる
  "soft": .12   床・壁・体までの奥行きがこの m より近い所を薄くする。床に置く魔法陣には付けない（消える）
手前にある物と、画面の端は歪ませない。髪などの透ける面は奥行きが無いので、手前でも歪むことがある
"""
import numpy as np

LIMITS = dict(bend=(-2,2), noise=(0,2), size=(.005,10))


def check(q, kind, path="refract"):
    if not isinstance(q,dict) or set(q)-{*LIMITS,"flow","keys"} or not (q.get("bend") or q.get("noise")):
        raise ValueError(f"{path} は bend か noise を入れた {', '.join((*LIMITS,'flow','keys'))} の組")
    def number(v,lo,hi):
        return type(v) in (int,float) and lo<=v<=hi
    for k,(lo,hi) in LIMITS.items():
        if k in q and not number(q[k],lo,hi):
            raise ValueError(f"{path}.{k} は {lo}〜{hi}、指定 {q[k]}")
    if kind=="gas" and "bend" in q:
        raise ValueError(f"{path}.bend は気体では使えません。noise を指定してください")
    if "flow" in q and not (isinstance(q["flow"],list) and len(q["flow"])==3 and all(number(v,-100,100) for v in q["flow"])):
        raise ValueError(f"{path}.flow は [x,y,z] m/秒")
    if "keys" in q:
        from . import check_curve
        check_curve(q["keys"],(0,10),path+".keys")


def apply(params, q, t, gain):
    """native の定数の、色の4番目の空きへ書く。t は層が始まってからの秒"""
    if q.get("soft"):
        params[4,3] = q["soft"]
    r = q.get("refract")
    if not r:
        return
    from .sim import sample, origin
    power = sample(r["keys"],t) if "keys" in r else gain
    size = r.get("size",.18)
    params[5,3] = r.get("bend",0)
    params[6,3] = r.get("noise",0)
    params[7,3] = size
    # 流れの距離は周期で折り返さない。長い作品でも float32 の精度に収まる
    params[8:11,3] = np.asarray(r.get("flow",[0,0,.6]))*t/size
    params[11,3] = max(0.,power)
    if not params[1,3]:
        params[2,:3] = origin(q,t)


def notes(design):
    """透過シートに入らない物。書き出しの前に知らせる"""
    out = []
    names = [q["name"] for q in design["layers"] if q.get("refract") and q.get("enabled",True) and not q.get("muted")]
    if names:
        out.append(f"歪み（{', '.join(names)}）は透過シートに入りません。後ろの絵が無いためです。書き出し先の材質で屈折を足してください")
    if any(q.get("soft") for q in design["layers"] if q.get("enabled",True)):
        out.append("境目のなじませ soft は透過シートに入りません。書き出し先のソフトパーティクルを使ってください")
    if design.get("light") or any(q.get("light") for q in design["layers"] if q.get("enabled",True)):
        out.append("周りを照らす光 light は透過シートに入りません。書き出し先に光源を置いてください")
    if design.get("depth_slices"):
        out.append("depth_slices は透過シートに効きません。シートの前後は層の原点で決まります")
    return out
