# Copyright (c) 2026 Lida
"""外から取り込んだ動きを、小さい形のまま読む。置き場は assets/motions/packs/<まとまり>/ で、pack.json（一覧・出典・骨の休止の位置）と <名前>.hm（動き）が入る。
"motion": "<名前>" と書けば、ほかの素材と同じに使える。取り込むのは python -m halo.motion_import。
.hm の中身（LZMA2 の生の列）：頭の JSON の長さ int32、頭の JSON、動く骨の向き（四元数の3成分 int16、前のコマとの差）、動かない骨の向き、腰とボールの位置（0.1mm きざみ int32、前のコマとの差）、左右の足の接地（1ビットずつ）。
足首・つま先の位置と、ボールから見た手のひらの向きは、骨から計算で戻す"""
import functools, json, lzma
import numpy as np
from ..core.geom import ROOT
HERE = ROOT / "assets/motions/packs"
PAR = {"spine": "hips", "chest": "spine", "upperChest": "chest", "neck": "upperChest", "head": "neck"}
for a in ("left", "right"): PAR |= {f"{a}Shoulder": "upperChest", f"{a}UpperArm": f"{a}Shoulder", f"{a}LowerArm": f"{a}UpperArm", f"{a}Hand": f"{a}LowerArm", f"{a}UpperLeg": "hips", f"{a}LowerLeg": f"{a}UpperLeg", f"{a}Foot": f"{a}LowerLeg", f"{a}Toes": f"{a}Foot"}
BONES = ["hips", *PAR]
RAW = [dict(id=lzma.FILTER_LZMA2, preset=9 | lzma.PRESET_EXTREME)]


@functools.lru_cache(None)
def table():
    """{名前: (まとまりの pack.json, 1本の項目, ファイル)}"""
    r = {}
    for p in sorted(HERE.glob("*/pack.json")):
        k = json.loads(p.read_text("utf8"))
        for e in k["motions"]:
            if e["id"] in r: raise ValueError(f"動きの名前 {e['id']} が、2つのまとまりにあります")
            r[e["id"]] = (k, e, p.parent / f"{e['id']}.hm")
    return r


def names(): return list(table())
def path(name): return table()[name][2] if name in table() else None
def credit(name): return table()[name][0]["credit"] if name in table() else None


def _planes(x): x = np.ascontiguousarray(x); return np.frombuffer(x.tobytes(), "u1").reshape(-1, x.dtype.itemsize).T.tobytes()
def _back(b, dtype, shape): t = np.dtype(dtype); n = int(np.prod(shape)); return np.frombuffer(b, "u1", n * t.itemsize).reshape(t.itemsize, n).T.copy().view(t).reshape(shape)
def _diff(x): return np.diff(x, axis=0, prepend=np.zeros((1,) + x.shape[1:], x.dtype)).T


def encode(rot, root, contact, ball=None, **head):
    """rot {骨: (F,4)}、root 腰の世界の位置 (F,3) m、contact {left/right: (F,)}、ball (F,3) m か None → .hm の中身"""
    F = len(root); q = [np.asarray(rot[b], float) for b in BONES]; q = [np.round(x[:, :3] * np.where(x[:, 3:] < 0, -1, 1) * 32767).astype("<i2") for x in q]; free = [i for i, x in enumerate(q) if np.abs(x - x[0]).max() > 6]; fixed = [i for i in range(len(q)) if i not in free]
    pos = np.round(np.concatenate([root] + ([ball] if ball is not None else []), 1) * 1e4).astype("<i4"); h = json.dumps(dict(F=F, free=free, ball=ball is not None, **head), separators=(",", ":"), ensure_ascii=False).encode()
    body = (_planes(_diff(np.concatenate([q[i] for i in free], 1))) if free else b"") + (_planes(np.stack([q[i][0] for i in fixed])) if fixed else b"") + _planes(_diff(pos)) + np.packbits([np.asarray(contact[s]) > 0 for s in ("left", "right")]).tobytes()
    return lzma.compress(len(h).to_bytes(4, "little") + h + body, format=lzma.FORMAT_RAW, filters=RAW)


def decode(data):
    """→ (頭の JSON, 向き {骨: (F,4)}, 腰の位置 (F,3), 接地 (2,F), ボール (F,3) か None)"""
    b = lzma.decompress(data, format=lzma.FORMAT_RAW, filters=RAW); n = int.from_bytes(b[:4], "little"); h = json.loads(b[4:4 + n]); o = 4 + n; F, free = h["F"], h["free"]; fixed = [i for i in range(len(BONES)) if i not in free]; q = np.zeros((len(BONES), F, 3), "<i2")
    def take(dtype, shape):
        nonlocal o
        x = _back(b[o:], dtype, shape); o += x.nbytes; return x
    if free: x = np.cumsum(take("<i2", (len(free) * 3, F)), 1, dtype="<i2"); q[free] = x.reshape(len(free), 3, F).transpose(0, 2, 1)
    if fixed: q[fixed] = take("<i2", (len(fixed), 3))[:, None]
    c = 6 if h["ball"] else 3; pos = np.cumsum(take("<i4", (c, F)), 1).T / 1e4; on = np.unpackbits(np.frombuffer(b[o:], "u1"))[:2 * F].reshape(2, F); x = q / 32767.; w = np.sqrt(np.maximum(1 - (x ** 2).sum(2, keepdims=True), 0)); x = np.concatenate([x, w], 2); x /= np.linalg.norm(x, axis=2, keepdims=True); rot = {}
    for i, k in enumerate(BONES): s = np.where((x[i, 1:] * x[i, :-1]).sum(1) < 0, -1, 1); rot[k] = x[i] * np.r_[1, np.cumprod(s)][:, None]      # となりのコマと同じ側の四元数にそろえる
    return h, rot, pos[:, :3], on, pos[:, 3:] if h["ball"] else None


def world(rot, root, rest):
    """→ (世界の向き {骨: (F,3,3)}, 世界の位置 {骨: (F,3)})"""
    from .tools import quat_m
    D, P = {"hips": quat_m(rot["hips"])}, {"hips": np.asarray(root, float)}
    for b, a in PAR.items(): D[b] = D[a] @ quat_m(rot[b]); P[b] = P[a] + D[a] @ (np.asarray(rest[b]) - rest[a])
    return D, P


def load(name):
    """clips.load と同じ書式（version 2）の素材"""
    k, e, f = table()[name]; h, rot, root, on, ball = decode(f.read_bytes()); rest = k["rest"]; D, P = world(rot, root, rest)
    m = dict(version=2, id=name, name=e["name"], category=e["category"], source=k["source"], credit=k["credit"], non_commercial=False, fps=60, frames=h["F"], hips_height=rest["hips"][1], ankle_height=rest["leftFoot"][1], toe_height=rest["leftToes"][1], loop=dict(type="none"), hands=dict(left="relax", right="relax"), bones=BONES, rest=rest,
             hips_pos=root - rest["hips"], foot={s: P[f"{s}Foot"] for s in ("left", "right")}, toe={s: P[f"{s}Toes"] for s in ("left", "right")}, contact={s: on[i] for i, s in enumerate(("left", "right"))}, rot=rot)
    if ball is not None: u = {s: P[f"{s}Hand"] + D[f"{s}Hand"] @ np.asarray(k["palm"][s]) - ball for s in ("left", "right")}; m["ball"] = dict(path=ball, radius=k["ball_radius"], held=h["held"], hit=h["hit"], palm={s: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6) for s, v in u.items()})
    return m


def credit_lines(report):
    """動画と場面GLBが同じ出典を使う。文字列1つを文字ごとに分割しない。"""
    lines = (report or {}).get("credits", ())
    if not isinstance(lines, (list, tuple)) or not all(isinstance(item, str) and item.strip() for item in lines):
        raise ValueError("動作の出典は空でない文字列の一覧で指定してください")
    return lines


def write_credits(path, report):
    """出典の表示が要る動きを使った出力の横へ、<名前>.credits.txt を書く。要らなければ書かない → 書いたファイルか None"""
    import os
    import tempfile
    from pathlib import Path
    from ..file_move import move_new
    from ..graphics import read_saved_bytes, save_state, _cleanup_temp

    c = credit_lines(report)
    if not c:
        return None
    dest = Path(path).with_suffix(".credits.txt")
    text = ("この作品を公開するときは、次の表示を付けてください。\n"
            "Include the following credits when you publish this work.\n\n" + "\n".join(c) + "\n")
    payload = text.encode("utf8")
    parent = dest.parent.resolve(strict=True)
    directory = parent.stat()

    def check_parent():
        if dest.parent.resolve(strict=True) != parent or not os.path.samestat(directory, parent.stat()):
            raise ValueError(f"出典の保存先が変わっています（{dest}）")

    # 動画と同名の手書きメモもあり得る。既存のファイルは同じ出典のときだけ再利用する。
    before = save_state(dest)
    if before is not None:
        variants = (payload, text.replace("\n", "\r\n").encode("utf8"))
        if (before[2] not in {len(v) for v in variants}
                or read_saved_bytes(dest, label="出典") not in variants or save_state(dest) != before):
            raise FileExistsError(f"既存の出典ファイルを残しました。動画に別の名前を指定してください（{dest}）")
        check_parent()
        return dest

    temp = None
    written = False
    try:
        with tempfile.NamedTemporaryFile(dir=parent, delete=False) as out:
            owner = os.fstat(out.fileno())
            temp = Path(out.name)
            out.write(payload)
            out.flush()
            os.fsync(out.fileno())
            written = True
        check_parent()
        ready = save_state(temp)
        if (not os.path.samestat(owner, temp.lstat()) or read_saved_bytes(temp, label="出典") != payload
                or save_state(temp) != ready):
            raise ValueError(f"出典の書き込み中に内容が変わっています（{dest}）")
        check_parent()
        move_new(temp, dest)
        temp = None
        check_parent()
        placed = save_state(dest)
        if (not os.path.samestat(owner, dest.lstat()) or read_saved_bytes(dest, label="出典") != payload
                or save_state(dest) != placed):
            raise ValueError(f"出典の保存直後に内容が変わっています（{dest}）")
        return dest
    finally:
        if temp is not None:
            _cleanup_temp(temp, owner, payload, written=written)
