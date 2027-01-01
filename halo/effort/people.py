# Copyright (c) 2026 Lida
"""作った突きと蹴りを、人の動きを測った値と並べ、「どこを・いつ・どう直すか」を返す。

    python -m halo.effort.people <作品・素材・型の名前> [--side L|R] [--body 素体] [--shot カット] [--span 始まり 終わり] [--kind 突き|蹴り] [--kick 種類] [--json]
    from halo.effort import people
    m = people.measure(D, P, fps, "突き", "L")          # D・P：骨の名前 → 回転 (コマ,3,3)・位置 m (コマ,3)。z が上
    for x in people.advise(m): print(x["text"])

測る物（どれも動きの形だけから出る。筋の力や仕事は chart.py などの側）
  speed   拳がいちばん速い瞬間の速さ m/秒
  share   その速さの内訳。体ごとの移動・腰の回転・胴の回転・肩・ひじ・手首が、拳の進む向きへ足した分
  peak    腰・胸の回転、ももの振り、ひじ・ひざの伸びが山になる時刻（拳・足の山を0とした ms。負は先）
蹴りの種類は形から見分ける（which）。回し蹴りと横蹴りは見分けられないので、回し蹴りとして比べる。横蹴りなら --kick 横蹴り を付ける。
ひざで蹴らずに脚を振り上げる蹴り（飛脚など）は「振り上げ」とし、人の値が無いので直す所は返さない（compared が false）。
人の値は people.json。どれも録画1本なので、合格・不合格を決める線ではなく、見直す所を探す目安。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Ro

CUT = 12.                                   # Hz。人の録画と同じならし方で比べる
TRUNK = ["Pelvis", "Spine", "Chest", "UpperChest"]
LIMB = {"突き": ("Shoulder", "UpperArm", "Forearm", "Hand", "Middle1"), "投げ": ("Shoulder", "UpperArm", "Forearm", "Hand", "Middle1"),
        "蹴り": ("UpperLeg", "LowerLeg", "Foot", "Toes")}
LABEL = {"Pelvis": "腰", "Spine": "胴", "Chest": "胴", "UpperChest": "胴", "Shoulder": "肩", "UpperArm": "肩", "Forearm": "ひじ", "Hand": "手首",
         "UpperLeg": "股", "LowerLeg": "ひざ", "Foot": "足首"}
WAYS = ("突き", "蹴り")                     # 直す所まで返せる物。ほかは測るだけ
KICKS = ("前蹴り", "回し蹴り", "横蹴り", "旋風脚")


def reference():
    return json.loads(Path(__file__).with_name("people.json").read_text("utf8"))


def _flat(x, fps):
    b, a = butter(2, CUT/(fps/2))
    return filtfilt(b, a, x, axis=0, padlen=min(9, len(x)-1))


def _spin(R, fps):
    w = Ro.from_matrix(R[1:]@R[:-1].transpose(0, 2, 1)).as_rotvec()*fps
    return _flat(np.r_[w[:1], (w[1:]+w[:-1])/2, w[-1:]], fps)


def hits(speed, fps, least=.6, apart=.3):
    """先の速さの山 → 打ったコマの一覧。いちばん速い山の least 倍より速い物だけ"""
    k = np.flatnonzero((speed[1:-1] >= speed[:-2]) & (speed[1:-1] > speed[2:]))+1
    out = []
    for i in sorted(k[speed[k] >= least*speed.max()], key=lambda i: -speed[i]):
        if all(abs(i-j) > apart*fps for j in out):
            out.append(int(i))
    return sorted(out)


def which(knee, inward, front):
    """knee: 足の速さへひざが足した割合、inward: 足が体の内側へ進む割合、front: 蹴り終わりに脚が体の正面を向く割合 → 種類。
    境は、人の録画4本と、名前の付いた素材・型5本が正しく分かれる所に置いた（前蹴りの front は .74〜.96、回し・横は .02〜.36）"""
    if knee < .5:
        return "旋風脚" if inward > .35 else "振り上げ"
    return "前蹴り" if front > .55 else "回し蹴り"


def measure(D, P, fps, kind="突き", side="L", at=None, since=0, kick=None):
    """1回の打ちを測る。at: 打ったコマ（省くと、いちばん速い所）。since: 1つ前に打ったコマ（それより前の腰の回転は、前の打ちの物）"""
    if fps < 48:
        raise ValueError("毎秒48コマ以上で解いた動きを渡してください（速い突きの山が抜けます）")
    F = len(P["Pelvis"])
    if F < 20:
        raise ValueError("短すぎて測れません（20コマ以上）")
    limb = [f"{x}.{side}" for x in LIMB[kind]]
    chain, tip = TRUNK+limb[:-1] if kind != "蹴り" else ["Pelvis"]+limb[:-1], limb[-1]
    X = {n: _flat(np.asarray(P[n], float), fps) for n in {*chain, tip}}
    V = np.gradient(X[tip], 1/fps, axis=0)
    speed = np.linalg.norm(V, axis=1)
    p = int(speed[3:-3].argmax())+3 if at is None else int(at)
    w = {n: _spin(np.asarray(D[n], float), fps) for n in chain}
    d = V[p]/max(speed[p], 1e-9)
    share = {"体の移動": float(np.gradient(X["Pelvis"], 1/fps, axis=0)[p]@d)}
    before = np.zeros(3)
    for n in chain:
        k = LABEL[n.split(".")[0]]
        share[k] = share.get(k, 0.)+float(np.cross(w[n][p]-before, X[tip][p]-X[n][p])@d)
        before = w[n][p]
    a, b = max(p-int(.4*fps), since), min(p+int(.12*fps)+1, F)
    root, mid, end = (X[x] for x in (limb[1:4] if kind != "蹴り" else limb[:3]))
    u, v = mid-root, end-mid
    bend = np.arccos(np.clip((u*v).sum(1)/np.maximum(np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1), 1e-9), -1, 1))
    joint = "ひじの伸び" if kind != "蹴り" else "ひざの伸び"
    row = {"腰の回転": np.abs(w["Pelvis"][:, 2])}
    if kind != "蹴り":
        row["胸の回転"] = np.abs(w["UpperChest"][:, 2])
    else:
        n = u/np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
        row["ももの振り"] = np.linalg.norm(np.cross(n, np.gradient(n, 1/fps, axis=0)), axis=1)
    row[joint] = -np.gradient(bend, 1/fps)
    peak = {}
    for k, y in row.items():
        z = y[a:b]
        top = np.flatnonzero((z[1:-1] >= z[:-2]) & (z[1:-1] > z[2:]))+1      # 範囲の端は山ではない（もっと前に回り終えている）
        i = a+int(top[z[top].argmax()] if len(top) else z.argmax())
        peak[k] = dict(ms=round((i-p)/fps*1000) if len(top) else None, deg_s=round(float(np.degrees(y[i]))) if len(top) else 0, frame=i)
    more = {}
    if kind == "蹴り":
        unit = lambda x: x/max(np.linalg.norm(x), 1e-9)
        over = min(p+int(.1*fps), F-1)
        wide = [unit(P["UpperLeg.L"][i]-P["UpperLeg.R"][i]) for i in (p, over)]
        inward = float(wide[0]@d)*(-1 if side == "L" else 1)
        front = float(np.cross(wide[1], [0., 0., 1.])@unit(X[limb[2]][over]-X[limb[0]][over]))
        name = kick or which(share["ひざ"]/max(speed[p], 1e-9), inward, front)
        more = dict(kick=name, given=kick is not None, compared=name in KICKS)
    return dict(more, kind=kind, side=side, fps=fps, frame=p, seconds=round(p/fps, 3), speed=round(float(speed[p]), 2),
                share={k: round(float(v/max(speed[p], 1e-9)), 3) for k, v in share.items()}, peak=peak)


def _near(m, man):
    return max(1000/m["fps"], 1000/man["fps"])*1.5                  # 1コマ半。これより細かい時刻の差は言わない


def _notes(fps):
    out = []

    def add(weight, part, what, frame, text, ms=None):
        s = round(frame/fps, 2)
        out.append(dict(weight=weight, part=part, what=what, frame=int(frame), seconds=s, ms=ms, text=f"{s}秒 {part}：{text}"))
    return out, add


def _sort(out):
    return sorted(out, key=lambda x: (-x["weight"], x["seconds"]))


def _ago(ms):
    return "足と同時に" if ms == 0 else f"足の {-ms} ms 前に" if ms < 0 else f"足の {ms} ms 後に"


def _kick(m, man):
    """蹴り。腰 → もも → ひざ の順と、体が作る分。腰の回転は、人の録画で腰がはっきり回る蹴りだけを見る"""
    q, h, near, name = m["peak"], man["peak"], _near(m, man), m["kick"]
    out, add = _notes(m["fps"])
    hip, thigh, knee = q["腰の回転"], q["ももの振り"], q["ひざの伸び"]
    swing = name == "旋風脚"                                        # 伸ばした脚を体ごと回す。ひざでは蹴らない
    if name != "前蹴り":
        H = h["腰の回転"]
        if hip["deg_s"] < .5*H["deg_s"]:
            add(3, "腰", "回らない", hip["frame"], f"足の前後で回る速さが {hip['deg_s']} 度/秒で、人の {H['deg_s']} の半分に届きません。腰の向きの変化を大きくするか、短い時間で回してください")
        elif hip["ms"]-H["ms"] > 2*near:
            x = hip["ms"]-H["ms"]
            add(2, "腰", "遅れる", hip["frame"], f"{_ago(hip['ms'])}回っています（人は{_ago(H['ms'])}）。約 {round(x, -1):.0f} ms 早めてください", round(x))
    T = h["ももの振り"]
    if thigh["deg_s"] < .5*T["deg_s"]:
        add(3, "もも", "振れない", thigh["frame"], f"振る速さが {thigh['deg_s']} 度/秒で、人の {T['deg_s']} の半分に届きません。ひざから先だけで蹴っています" if not swing else f"振る速さが {thigh['deg_s']} 度/秒で、人の {T['deg_s']} の半分に届きません")
    elif not swing and knee["ms"] is not None and thigh["ms"] >= knee["ms"]-near/2:
        add(3, "もも", "ひざより後", thigh["frame"], f"{_ago(thigh['ms'])}振っていて、ひざの伸びより先になっていません（人は{_ago(T['ms'])}）。ももを先に上げ、止めながらひざを伸ばしてください", round(thigh["ms"]-T["ms"]))
    elif thigh["ms"]-T["ms"] > 2*near:
        x = thigh["ms"]-T["ms"]
        add(2, "もも", "遅れる", thigh["frame"], f"{_ago(thigh['ms'])}振っています（人は{_ago(T['ms'])}）。約 {round(x, -1):.0f} ms 早めてください", round(x))
    elif thigh["ms"]-T["ms"] < -5*near:
        x = T["ms"]-thigh["ms"]
        add(1, "もも", "早すぎる", thigh["frame"], f"{_ago(thigh['ms'])}振り終えています（人は{_ago(T['ms'])}）。ひざを伸ばす前に勢いが止まるので、約 {round(x, -1):.0f} ms 遅らせてください", -round(x))
    if not swing and knee["deg_s"] < .5*h["ひざの伸び"]["deg_s"]:
        add(2, "ひざ", "伸びが弱い", knee["frame"], f"伸びる速さが {knee['deg_s']} 度/秒で、人の {h['ひざの伸び']['deg_s']} の半分に届きません")
    mine, his = (x["share"]["体の移動"]+x["share"]["腰"] for x in (m, man))
    if mine < .5*his:
        add(2, "体", "脚だけ", m["frame"], f"足の速さのうち、体の移動と腰が作る分は {mine*100:.0f}% です（人は {his*100:.0f}%）。脚だけで蹴っています。腰を回すか、体を乗せてください")
    lo, hi = man["speed_range"]
    if round(m["speed"], 1) < lo:
        add(2, "足", "遅い", m["frame"], f"{m['speed']:.1f} m/秒で、人の{name}の目安（{lo}〜{hi}）より遅いです")
    elif round(m["speed"], 1) > hi:
        add(2, "足", "速すぎる", m["frame"], f"{m['speed']:.1f} m/秒で、人の{name}の目安（{lo}〜{hi}）より速いです。演出で速めたのでなければ、時間を延ばしてください")
    return _sort(out)


def advise(m, man=None):
    """測った値 → 直す所の一覧（重い順）。[dict(part, what, frame, seconds, ms, text)]。無ければ空"""
    if m["kind"] not in WAYS:
        raise ValueError(f"直す所を返せるのは {'・'.join(WAYS)} だけです（{m['kind']} は測るところまで）")
    if not m.get("compared", True):
        return []
    man = man or reference()["moves"][m["kick"] if m["kind"] == "蹴り" else "逆突き"]
    if m["kind"] == "蹴り":
        return _kick(m, man)
    q, h, near = m["peak"], man["peak"], _near(m, man)
    out, add = _notes(m["fps"])
    hip, chest, elbow = q["腰の回転"], q["胸の回転"], q["ひじの伸び"]
    still = hip["deg_s"] < .5*h["腰の回転"]["deg_s"]
    if still:
        add(3, "腰", "回らない", hip["frame"], f"拳の前後で回る速さが {hip['deg_s']} 度/秒で、人の {h['腰の回転']['deg_s']} の半分に届きません。腰の向きの変化を大きくするか、短い時間で回してください")
    else:
        late = hip["ms"]-h["腰の回転"]["ms"]
        if hip["ms"] > near/2:
            add(3, "腰", "遅れる", hip["frame"], f"拳がいちばん速い時より {hip['ms']} ms 後に回っています。回り始めを約 {round(late, -1):.0f} ms 早めてください", round(late))
        elif late > 2*near:
            when = "拳と同時に" if hip["ms"] >= 0 else f"拳の {-hip['ms']} ms 前に"
            add(2, "腰", "遅れる", hip["frame"], f"{when}回っています（人は {-h['腰の回転']['ms']} ms 前）。約 {round(late, -1):.0f} ms 早めてください", round(late))
        elif late < -3*near:
            add(1, "腰", "早すぎる", hip["frame"], f"拳の {-hip['ms']} ms 前に回り終えています（人は {-h['腰の回転']['ms']} ms 前）。勢いが腕へ渡る前に止まるので、約 {round(-late, -1):.0f} ms 遅らせてください", round(late))
        if chest["deg_s"] >= .5*h["胸の回転"]["deg_s"] and chest["ms"] < hip["ms"]-near:
            add(2, "胸", "腰より先", chest["frame"], f"腰より {hip['ms']-chest['ms']} ms 先に回っています。腰 → 胸の順になるよう、胸を後へずらしてください", hip["ms"]-chest["ms"])
    if chest["deg_s"] < .5*h["胸の回転"]["deg_s"]:
        add(2, "胸", "回らない", chest["frame"], f"拳の前後で回る速さが {chest['deg_s']} 度/秒で、人の {h['胸の回転']['deg_s']} の半分に届きません")
    body = lambda s: s["体の移動"]+s["腰"]+s["胴"]
    mine, his = body(m["share"]), body(man["share"])
    if mine < .5*his:
        add(3, "体", "腕だけ", m["frame"], f"拳の速さのうち、体の移動・腰・胴が作る分は {mine*100:.0f}% です（人は {his*100:.0f}%）。腕だけで突いています。踏み込みか腰の回転を足してください")
    early = h["ひじの伸び"]["ms"]-elbow["ms"] if elbow["ms"] is not None else 0
    if early > 3*near:
        add(1, "ひじ", "先に伸びる", elbow["frame"], f"拳がいちばん速い時の {-elbow['ms']} ms 前に伸び切っています（人は {-h['ひじの伸び']['ms']} ms 前）。伸ばし始めを遅らせてください", round(early))
    lo, hi = man["speed_range"]
    if round(m["speed"], 1) < lo:
        add(2, "拳", "遅い", m["frame"], f"{m['speed']:.1f} m/秒で、人の突き（{lo}〜{hi}）より遅いです")
    elif round(m["speed"], 1) > hi:
        add(2, "拳", "速すぎる", m["frame"], f"{m['speed']:.1f} m/秒で、人の突き（{lo}〜{hi}）より速いです。演出で速めたのでなければ、時間を延ばしてください")
    return _sort(out)


def of_rig(rig, scale, D, P, fps, kind="突き", side=None, kick=None):
    """骨の番号で並んだ動き（rig.fk や Plan の D・P）→ 打った所すべての [(測った値, 直す所)]"""
    d = {n: D[i] for n, i in rig.i.items()}
    p = {n: P[i]*scale for n, i in rig.i.items()}
    tip, sp = LIMB[kind][-1], {}
    for s in (side,) if side else ("L", "R"):
        x = _flat(p[f"{tip}.{s}"], fps)
        sp[s] = np.linalg.norm(np.gradient(x, 1/fps, axis=0), axis=1)
    best = max(v.max() for v in sp.values())
    out, last = [], 0
    for i, s in sorted((i, s) for s, v in sp.items() for i in hits(v, fps) if v[i] >= .6*best and 3 <= i < len(v)-3):
        m = measure(d, p, fps, kind, s, i, last if i-last > .1*fps else 0, kick)
        if kind != "蹴り" and m["peak"]["ひじの伸び"]["deg_s"] < 250:      # 引き手や構え直しは、突きに数えない
            continue
        if kind == "蹴り" and (m["speed"] < 5 or p[f"{tip}.{s}"][i:i+max(int(.25*fps), 1)+1, 2].max() < .5*np.median(p["Pelvis"][:, 2])):
            continue                                                            # 歩きや踏み込みは、足がひざの高さまで上がらない
        out.append((m, advise(m) if kind in WAYS else []))
        last = i
    return out


def _all(st, D, P, fps, kinds, kick):
    q = [x for k in kinds for x in of_rig(st.rig, st.scale, D, P, fps, k, kick=kick if k == "蹴り" else None)]
    return sorted(q, key=lambda x: x[0]["seconds"])


def _solve(name, body, shot, span, kinds=WAYS, kick=None, fps=60):
    from .. import move, spec
    from ..move import clips
    from ..stage import Stage
    f = Path(name)
    f = f/"project.json" if f.is_dir() else f
    if f.is_file():
        d, folder = spec.normalize(json.loads(f.read_text("utf8"))), f.parent
        st = Stage(d, folder, plan_only=True)
        shots = [x for x in (d.get("movie") or {}).get("shots", []) if shot in (None, x.get("name"))]
        if not shots:
            raise SystemExit(f"カット「{shot}」がありません。あるのは {'・'.join(str(x.get('name')) for x in (d.get('movie') or {}).get('shots', []))}")
    else:
        from ..dance import form
        whole = True
        try:
            form.score(name)
        except (KeyError, ValueError):
            whole = False
        if whole:                                                 # 型（長拳など）は、秒の区間だけを解く
            st = Stage(spec.normalize({"character": {"base": body}}), Path("."), plan_only=True)
            a, b = span or (0., form.length(dict(form=name)))
            G, pel, *_ = form.generate(st.rig, dict(type="dance", form=name), a+np.arange(int(round((b-a)*fps)))/fps, fps, st.scale)
            q = _all(st, *st.rig.fk(G, pel), fps, kinds, kick)
            for m, v in q:
                m["seconds"] = round(m["seconds"]+a, 3)
                for x in v:
                    x["seconds"] = round(x["seconds"]+a, 2)
                    x["text"] = f"{x['seconds']}秒"+x["text"][x["text"].index(" "):]
            return [(name, q)]
        c = clips.load(name)
        d = spec.normalize({"character": {"base": body}, "movie": {"shots": [{"name": name, "motion": name, "seconds": round(c["frames"]/c["fps"], 3)}]}})
        st, shots = Stage(d, Path("."), plan_only=True), d["movie"]["shots"]
    out = []
    for x in shots:
        m = move.solve(st.rig, st.base.chains, [x], fps, st.scale, base=st.base, do_sway=False)
        out.append((x.get("name", ""), _all(st, m.D, m.P, fps, kinds, kick)))
    return out


def text(m, a):
    name = "突き" if m["kind"] == "突き" else m["kick"]+("（横蹴りなら --kick 横蹴り）" if m["kick"] == "回し蹴り" and not m["given"] else "")
    top = f"{m['seconds']:.2f}秒 {'左' if m['side'] == 'L' else '右'}の{name}　{m['speed']:.1f} m/秒　"+"・".join(f"{k} {v*100:.0f}%" for k, v in m["share"].items() if k not in ("手首", "足首"))
    return "\n".join([top]+([f"  ・{x['text']}" for x in a] or ["  ・目立って離れた所はありません" if m.get("compared", True) else "  ・比べる人の値がありません（測った値だけ）。ひざで蹴るつもりの蹴りなら、--kick 前蹴り のように種類を付けてください"]))


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser(prog="python -m halo.effort.people", description="作った突きと蹴りを人の動きと比べ、直す所を返す")
    p.add_argument("name"); p.add_argument("--side", choices=["L", "R"]); p.add_argument("--body", default="std_full"); p.add_argument("--shot"); p.add_argument("--span", nargs=2, type=float, metavar="秒", help="型の区間"); p.add_argument("--kind", choices=WAYS); p.add_argument("--kick", choices=KICKS, help="蹴りの種類（省くと形から見分ける。横蹴りは指定が要る）"); p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    r = [(n, [x for x in q if a.side in (None, x[0]["side"])]) for n, q in _solve(a.name, a.body, a.shot, a.span, (a.kind,) if a.kind else WAYS, a.kick)]
    if a.json:
        print(json.dumps([dict(shot=n, hits=[dict(measured=m, advice=v) for m, v in q]) for n, q in r], ensure_ascii=False, indent=1))
        return
    for n, q in r:
        print(f"■ {n}" if q else f"■ {n}：{a.kind or '突きも蹴り'}{'が' if a.kind else 'も'}見つかりません")
        for m, v in q:
            print(text(m, v))
    print("人の値は、録画1本ずつと論文の幅です。合否ではなく、見直す所の目安です。")


if __name__ == "__main__":
    main()
