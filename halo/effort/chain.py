# Copyright (c) 2026 Lida
"""力の伝わり。床から腰・胸・肩・ひじを通って拳（足）へ、速さと仕事がどう渡るかを測る。

    from halo.effort import chain
    r = chain.of_motion(fit, D, P, touch, dt)                  # どの動きでもよい
    q = chain.strike(r, hit=コマ番号, side="L")                 # 当たりの前を、部位ごとにまとめる

部位の境（関節）を通る仕事は、2つに分かれる（節ごとの仕事の釣り合い。逆動力学の関節の力とモーメントから求める）
  渡った分 : 根元の側の節が動いていることで、関節を押し引きして先の節へ渡る。胴の回る勢いが腕へ移る分
  足した分 : その関節の筋が、回すことで新しく加えた分"""
import numpy as np

from ..move.tools import diff, smooth, spin_rate

ROUTE = dict(arm=[("腰", "Pelvis"), ("胸", "UpperChest"), ("肩", "UpperArm"), ("ひじ", "Forearm"), ("拳", "Hand")],
             leg=[("腰", "Pelvis"), ("股", "UpperLeg"), ("ひざ", "LowerLeg"), ("足", "Foot")])


def of_motion(fit, D, P, touch, dt):
    """動き → 節ごとの速さと、関節を通る仕事の速さ（W）。fit: creature.human.Fit"""
    st, r, c = fit.solve(D, P, touch, dt)
    m = fit.m
    n, F = len(m.names), st["O"].shape[1]
    W = np.stack([spin_rate(st["R"][k], dt) for k in range(n)])
    V = np.stack([diff(st["O"][k], dt) for k in range(n)])
    push, gain = np.zeros((n, F)), np.zeros((n, F))
    for k in range(1, n):
        p = m.p[k]
        f, t = smooth(r["joint_f"][k], .008/dt), smooth(r["joint_m"][k], .008/dt)      # 先の節が、関節で受ける力とモーメント
        push[k] = (f*V[k]).sum(1)+(t*W[p]).sum(1)
        gain[k] = (t*(W[k]-W[p])).sum(1)
    return dict(names=m.names, i=m.i, t=np.arange(F)*dt, dt=dt, spin=np.linalg.norm(W, axis=2), yaw=W[..., 2], speed=np.linalg.norm(V, axis=2), push=push, gain=gain,
                floor=r["load"].sum(0), mass=m.total, use=c["use"], O=st["O"], lack=np.hypot(r["short_N"]/(m.total*9.80665), r["short_Nm"]/(m.total*9.80665*.8)))


def strike(r, hit, side="L", kind="arm", before=.35, after=.04):
    """当たりのコマ hit の前を測る → dict(order 山の順 [(部位, 当たりの何ミリ秒前, 山の高さ, 単位)], begin 速さが山の半分を超えた順, work [(関節, 渡った J, 足した J)], share 拳へ届いた仕事のうち胴から渡った割合)"""
    a, b = max(int(hit-before/r["dt"]), 1), min(int(hit+after/r["dt"]), len(r["t"])-1)
    s = slice(a, b)
    row, begin = [], []
    for name, bone in ROUTE[kind]:
        k = r["i"][bone if bone in r["i"] else f"{bone}.{side}"]
        last = name == ROUTE[kind][-1][0]
        v = r["speed"][k] if last else (np.abs(r["yaw"][k]) if bone in ("Pelvis", "UpperChest") else r["spin"][k])
        j = a+int(np.argmax(v[s]))
        i = j
        while i > a and v[i] > .5*v[j]:
            i -= 1
        begin.append((name, round(float((hit-i)*r["dt"]*1000))))
        row.append((name, round(float((hit-j)*r["dt"]*1000)), round(float(v[j] if last else np.degrees(v[j])), 1), "m/s" if last else "度/秒"))
    end = a+int(np.argmax(r["speed"][r["i"][f"{ROUTE[kind][-1][1]}.{side}"]][s]))                      # 拳がいちばん速くなるまで
    work = []
    for name, bone in ROUTE[kind][1:-1]+([("足首", "Foot")] if kind == "leg" else []):
        k = r["i"][bone if bone in r["i"] else f"{bone}.{side}"]
        u = slice(a, end+1)
        work.append((name, round(float(r["push"][k][u].sum()*r["dt"]), 1), round(float(r["gain"][k][u].sum()*r["dt"]), 1)))
    root = dict((n, (x, y)) for n, x, y in work)["肩" if kind == "arm" else "股"]
    full = root[0]+root[1]
    return dict(order=row, begin=begin, work=work, share=round(float(np.clip(root[0]/full, -1, 2)), 2) if full > .5 else None, peak=round((end-hit)*r["dt"]*1000))
