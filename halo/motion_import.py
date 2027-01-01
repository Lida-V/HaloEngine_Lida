# Copyright (c) 2026 Lida
"""外で公開されている動きを、小さい形にして同梱の素材へ入れる（書式は halo/move/packs.py）。元の置き場には、取り込む時だけ触る。
  python -m halo.motion_import --list                                                       入っている動きと出典
  python -m halo.motion_import booca <元のフォルダ> --add bg_einwurf=SP_throw_in:スローイン …     取り込む
  --dry 書き込まず、通るかどうかだけを見る ・ --into sports 入れるまとまり ・ --category 分類
断る動き（理由を返して書き込まない）：録画から起こした物（データとしての再配布に条件が付く）、人にはできない加速がある物、標準の体で動きの検査に通らない物。
booca：Booca All Sports（booca.org、CC BY 4.0）の app/a/daten.json・app/a/clips/*.bin・app/a/muskel/muskel.glb を読む。別の配布元は READERS へ1つ足す"""
import argparse, json, struct, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Ro
from .move import packs
from .move.tools import between
ACCEL = 25.          # 重心の加速の上限 m/秒²。人の走り・跳躍・投げは、これより下に収まる
RECORDED = ("aufnahme", "gemischt")
CREDIT = "Motions: Booca All Sports, booca.org, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), changed"
S = {"left": "Left", "right": "Right"}
NODE = dict(hips="Hips", spine="Spine", chest="Spine1", upperChest="Spine2", neck="Neck", head="Head") | {f"{a}{k}": A + v for a, A in S.items() for k, v in dict(Shoulder="Shoulder", UpperArm="ArmTw", LowerArm="ForeArm", Hand="Hand", UpperLeg="UpLeg", LowerLeg="Leg", Foot="Foot", Toes="ToeBase").items()}


class Booca:
    pack = dict(source="Booca All Sports", credit=CREDIT, license="CC-BY-4.0", url="https://github.com/marcohildebrandmh-ops/booca-all-sports", changes="骨を主な22本に絞り、手の休止の向きを変え、指は持つ相手から解き直すため省き、書式を変えた")

    def __init__(s, folder):
        s.dir = Path(folder); b = (s.dir / "app/a/muskel/muskel.glb").read_bytes(); nodes = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])["nodes"][:66]; s.N = [n["name"][2:] for n in nodes]; s.I = {k: i for i, k in enumerate(s.N)}; s.T = np.array([n["translation"] for n in nodes]); s.par = [-1] * 66
        for i, n in enumerate(nodes):
            for c in n.get("children", []): s.par[c] = i
        s.order = []
        while len(s.order) < 66: s.order += [i for i in range(66) if i not in s.order and (s.par[i] < 0 or s.par[i] in s.order)]
        s.rest = np.zeros((66, 3))
        for i in s.order: s.rest[i] = s.T[i] + (s.rest[s.par[i]] if s.par[i] >= 0 else 0)
        s.about = {e["key"]: e for e in json.loads((s.dir / "app/a/daten.json").read_text("utf8"))}; s.hand = Ro.from_rotvec([-np.pi / 2, 0, 0])      # 元の休止は手のひらが前、Halo は下

    def common(s):
        """全部の動きに共通の値：骨の休止の位置、手首から手のひらの真ん中まで"""
        return dict(rest={b: s.rest[s.I[NODE[b].replace("ArmTw", "Arm")]].round(5).tolist() for b in packs.BONES}, palm={a: (s.hand.inv().apply(s.T[s.I[f"{A}HandMiddle1"]]) / 2).round(5).tolist() for a, A in S.items()}, ball_radius=.11)

    def refuse(s, key):
        """録画から起こした動きなら、その理由"""
        e = s.about.get(key) or s.about.get(key.removesuffix("_b")); t = json.dumps(e, ensure_ascii=False).lower() if e else ""
        return "元の一覧にありません" if e is None else f"録画から起こした動きです（{e['art']}）" if e.get("art") in RECORDED else "作り方の説明に録画の記載があります" if "cmu" in t or "mocap" in t else "作り方の分類が不明です" if e.get("art") != "nachgebaut" else None

    def read(s, key):
        """→ encode へ渡す値"""
        b = (s.dir / f"app/a/clips/{key}.bin").read_bytes(); n = int.from_bytes(b[:4], "little"); h = json.loads(b[4:4 + n]); o = 4 + n; F = h["n"]; Q = np.zeros((F, 66, 4)); k, m = len(h["frei"]), len(h["fest"])
        Q[:, h["frei"]] = np.frombuffer(b, "<i2", F * k * 4, o).reshape(F, k, 4) / 32767; o += F * k * 8; Q[:, h["fest"]] = np.frombuffer(b, "<i2", m * 4, o).reshape(1, m, 4) / 32767; o += m * 8; o += (-(o - 4 - n)) % 4; root = np.frombuffer(b, "<f4", F * 3, o).reshape(F, 3).astype(float); o += F * 12; ball = None
        for d in h["ding"]:
            if d["art"] == "fussball" and ball is None: ball = np.frombuffer(b, "<f4", F * 3, o).reshape(F, 3).astype(float)
            o += F * 28
        D, P = {}, {}
        for i in s.order: q, p = Ro.from_quat(Q[:, i]), s.par[i]; D[s.N[i]] = q if p < 0 else D[s.N[p]] * q; P[s.N[i]] = root if p < 0 else P[s.N[p]] + D[s.N[p]].apply(s.T[i])
        for A in S.values():      # ひねり用の骨は軸が腕の線と少し違うので、ひじの位置が合う向きへ、いちばん小さく回す
            d = s.rest[s.I[f"{A}ForeArm"]] - s.rest[s.I[f"{A}Arm"]]; D[f"{A}ArmTw"] = Ro.from_matrix(between(D[f"{A}ArmTw"].apply(d), P[f"{A}ForeArm"] - P[f"{A}Arm"])) * D[f"{A}ArmTw"]
        rot = {b: (D[NODE[b]] if b == "hips" else D[NODE[packs.PAR[b]]].inv() * D[NODE[b]]).as_quat() for b in packs.BONES}
        for a in S: rot[f"{a}Hand"] = (Ro.from_quat(rot[f"{a}Hand"]) * s.hand).as_quat()
        v = lambda x: np.linalg.norm(np.gradient(x[:, [0, 2]], 1 / 60, axis=0), axis=1); low = lambda j: P[j][:, 1] < s.rest[s.I[j]][1] + .025; con = {a: low(f"{A}ToeBase") & (v(P[f"{A}ToeBase"]) < .35) | low(f"{A}Foot") & (v(P[f"{A}Foot"]) < .35) for a, A in S.items()}
        cut = int(np.argmax(con["left"] | con["right"])); cut = cut if cut <= 12 else 0      # 両足が浮いたコマから始まる動きは、最初に足が着くコマまで切る
        out = dict(rot={k: x[cut:] for k, x in rot.items()}, root=root[cut:], contact={a: c[cut:] for a, c in con.items()}); s.joints = {k: x[cut:] for k, x in P.items()}
        if ball is not None:
            ball = ball[cut:]; J = s.joints; f = min(max(int(round((h.get("kontakt") or 0) * 60)) - cut, 0), len(ball) - 1); mid = lambda *n: np.mean([J[x][f] for x in n], 0); C = {("Head",): mid("Head"), ("UpperChest",): mid("Spine2")} | {k: v for a, A in (("L", "Left"), ("R", "Right")) for k, v in {(f"Foot.{a}", f"Toes.{a}"): mid(f"{A}Foot", f"{A}ToeBase"), (f"LowerLeg.{a}", f"UpperLeg.{a}"): mid(f"{A}Leg", f"{A}UpLeg")}.items()}; w = min(C, key=lambda k: np.linalg.norm(C[k] - ball[f])); held = {}
            for a, A in S.items():
                L = [J[f"{A}Hand{g}{j}"] for g in ("Index", "Middle", "Ring", "Pinky") for j in "123"] + [(J[f"{A}Hand"] + J[f"{A}HandMiddle1"]) / 2]; near = np.sort([np.linalg.norm(x - ball, axis=1) for x in L], 0)[2] < .14; e = np.flatnonzero(np.diff(np.r_[0, near.astype(int), 0])); held[a] = [[int(i), int(j)] for i, j in zip(e[::2], e[1::2]) if j - i >= 5]
            out |= dict(ball=ball, held=held, hit=dict(frame=f, bones=list(w), ball_from=(ball[f] - C[w]).round(4).tolist()))
        return out


READERS = dict(booca=Booca)


def acceleration(rot, root, rest):
    """重心の加速のいちばん大きい値 m/秒²。体の重さの配り方は人の平均。両端の2コマは数えない"""
    from .move.tools import diff
    P = packs.world(rot, root, rest)[1]; W = [("hips", "neck", .43), ("neck", "head", .08)] + [x for a in S for x in ((f"{a}UpperArm", f"{a}LowerArm", .028), (f"{a}LowerArm", f"{a}Hand", .022), (f"{a}UpperLeg", f"{a}LowerLeg", .13), (f"{a}LowerLeg", f"{a}Foot", .045), (f"{a}Foot", f"{a}Toes", .015))]
    c = sum((P[a] + P[b]) / 2 * w for a, b, w in W) / sum(w for *_, w in W); return float(np.linalg.norm((c[2:] - 2 * c[1:-1] + c[:-2]) * 3600, axis=1)[2:-2].max())


def solved(m, body="std_full"):
    """標準の体で、Halo の補正と検査を通す → (通らない理由, 注意)。足首の角度は、使う人物の靴のかかとの高さで変わるので注意だけにする（使う時に、その体でもう一度検査される）"""
    from .core.base import Base
    from .move import ball, check, shape, whole
    b = Base(body); b.rig.shape = shape.measure(b.rig, b); b.rig.shape.digits = ball.radii(b); from .move import clips; was = clips.load; clips.load = lambda n: m
    try: w = whole.solve(b.rig, dict(motion=m["id"]), 0, 60, 1.054)
    finally: clips.load = was
    from .motion_studio.joints import out_of_range
    F = w["end"] + 1; D = b.rig.fk({k: v[:F] for k, v in w["G"].items()}, w["pel"][:F])[0]; far = out_of_range(b.rig, D, {k: v[:F] for k, v in w["touch"].items()}, shape.of(b.rig).pitch)
    far = [(e["joint"].startswith("足首"), f"{e['joint']} が {e['value']}度（{e['first']}〜{e['last']}コマ）") for e in far if e["grade"] == "故障"]; return check.issues(w["num"]) + [x for a, x in far if not a], [x for a, x in far if a]


def run(reader, folder, add, into="sports", category="12_スポーツ", dry=False):
    """add: [(元の名前, 新しい名前, 日本語の名前)] → 報告"""
    r = READERS[reader](folder); d = packs.HERE / into; f = d / "pack.json"; pack = r.pack | r.common() | dict(motions=[]); old = json.loads(f.read_text("utf8")) if f.is_file() else None; out = dict(added=[], refused=[])
    if old:
        if any(old.get(k) != pack[k] for k in pack if k != "motions"): raise ValueError(f"{into} は別の配布元か、別の骨のまとまりです。--into で別の名前を付けてください")
        pack = old
    for key, name, title in add:
        why = r.refuse(key); done = {e["id"] for e in pack["motions"]}
        if not why and (not name.replace("_", "").isascii() or not name.replace("_", "").isalnum() or name[:1] in "KMPS" and name[1:2].isdigit()): why = "名前は英数字と _ で、K・M・P・S と数字で始まらない物にしてください"
        if not why and name in packs.names() and name not in done: why = "同じ名前の動きが、別のまとまりにあります"
        if not why:
            v = r.read(key); a = acceleration(v["rot"], v["root"], pack["rest"])
            if a > ACCEL: why = f"人にはできない加速があります（重心 {a:.0f} m/秒²、上限 {ACCEL:.0f}）"
        if why: out["refused"].append(dict(key=key, why=why)); continue
        z = packs.encode(v["rot"], v["root"], v["contact"], v.get("ball"), **{k: v[k] for k in ("held", "hit") if k in v}); h, rot, root, on, ball = packs.decode(z); P = packs.world(rot, root, pack["rest"])[1]; gap = max(float(np.linalg.norm(P[b] - r.joints[NODE[b].replace("ArmTw", "Arm")], axis=1).max()) for b in packs.BONES) * 1000
        if gap > 2: out["refused"].append(dict(key=key, why=f"小さい形から戻した関節が {gap:.1f} mm ずれます")); continue
        entry = dict(id=name, name=title, category=category, original=key, frames=h["F"], seconds=round(h["F"] / 60, 2)); t = packs.table; packs.table = lambda: {name: (pack, entry, _Bytes(z))}
        try: m = packs.load(name)
        finally: packs.table = t
        why, note = solved(m)
        if why: out["refused"].append(dict(key=key, why="標準の体で検査に通りません：" + "、".join(why))); continue
        pack["motions"] = sorted([e for e in pack["motions"] if e["id"] != name] + [entry], key=lambda e: e["id"]); out["added"].append(dict(id=name, bytes=len(z), joint_gap_mm=round(gap, 2), accel=round(a, 1), **({"notes": note} if note else {})))
        if not dry: d.mkdir(parents=True, exist_ok=True); (d / f"{name}.hm").write_bytes(z)
    if out["added"] and not dry: f.write_text(json.dumps(pack, ensure_ascii=False, indent=1) + "\n", "utf8"); packs.table.cache_clear()
    return out


class _Bytes:
    def __init__(s, b): s.b = b
    def read_bytes(s): return s.b


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.motion_import", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("reader", nargs="?", choices=READERS); p.add_argument("folder", nargs="?"); p.add_argument("--add", nargs="+", default=[], metavar="元の名前=名前:日本語名"); p.add_argument("--into", default="sports"); p.add_argument("--category", default="12_スポーツ"); p.add_argument("--dry", action="store_true"); p.add_argument("--list", action="store_true"); a = p.parse_args(argv)
    if a.list or not a.reader: r = [dict(id=e["id"], name=e["name"], seconds=e["seconds"], credit=k["credit"]) for k, e, _ in packs.table().values()]
    else:
        if not a.folder or not a.add: p.error("元のフォルダと --add が要ります")
        try: add = [(k, *v.split(":", 1)) for k, v in (x.split("=", 1) for x in a.add)]; assert all(len(x) == 3 for x in add)
        except (ValueError, AssertionError): p.error("--add は 元の名前=名前:日本語名 の形で書いてください")
        r = run(a.reader, a.folder, add, a.into, a.category, a.dry)
    print(json.dumps(r, ensure_ascii=False, indent=1)); return 1 if isinstance(r, dict) and r["refused"] else 0


if __name__ == "__main__": sys.exit(main())
