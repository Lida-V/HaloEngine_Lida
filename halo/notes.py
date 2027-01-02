# Copyright (c) 2026 Lida
"""3Dに直接付けた指摘（印・ひとこと・視点・姿勢）の記録と、AIが読むための一覧・図。

作品の notes.json に1件ずつ書く。印は面の番号でなく「部品と、休止の体の上の場所」で覚えるので、体を直しても付いて行く。
    python -m halo notes projects/lida              画面を開いて印を付ける（halo/notes_window.py）
    python -m halo notes projects/lida --ask "この形で確定してよいですか？"   ユーザーに確認を頼む：エージェントのアプリの中のブラウザで開き、返事を待つ（halo/notes_ask.py）
    python -m halo notes projects/lida --round      自動：人物を組み直し、違う所を探して印を付け、前の回と比べる（halo/notes_auto.py）
    python -m halo notes projects/lida --list       未対応の指摘を読む（場所・骨・高さつき）
    python -m halo notes projects/lida --sheet      指摘した時の絵と、今の絵を並べる
    python -m halo notes projects/lida --done 3 --say "わきの線を短くした"
"""
import copy, json, os, pickle, sys, threading, time
from hashlib import sha256
from io import BytesIO
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .core.geom import ROOT, Tree, unit
from .core.render import Renderer, orbit, perspective

FOV = 20.
STATUS = ("未対応", "直した", "まだ", "OK", "消えた", "保留")      # 直した＝AIが直し、確かめ待ち。まだ＝見てもらって、直っていなかった。消えた＝自動の印で、もう見つからない。保留＝直さないと決めた（理由は say）
DONE = ("OK", "消えた", "保留")
OPEN = ("未対応", "まだ")
KINDS = {"pin": "ピン", "trace": "なぞった線", "ideal": "理想の線", "area": "囲んだ所"}
COLORS = {"pin": "#e8325a", "trace": "#e8325a", "ideal": "#1f9d63", "area": "#e07b00"}
BONES = {"Head": "頭", "Neck": "首", "UpperChest": "胸の上", "Chest": "胸", "Spine": "おなか", "Pelvis": "腰", "Shoulder": "肩", "UpperArm": "二の腕", "Forearm": "ひじから先", "ElbowBend": "ひじ", "Hand": "手", "Thumb": "親指", "Index": "人差し指", "Middle": "中指", "Ring": "薬指", "Little": "小指", "Jaw": "あご", "Wing": "羽", "Quill": "羽", "UpperLeg": "もも", "KneeBend": "ひざ", "LowerLeg": "すね", "Foot": "足", "Toes": "つま先"}
X, Y, Z = np.eye(3)


# ── 記録 ──────────────────────────────────────────────

def folder_of(project):
    p = Path(project).resolve(); p = p if p.is_dir() else p.parent
    if not (p / "project.json").is_file(): raise ValueError(f"作品が見つかりません: {project}")
    return p


def _check_record(record):
    if (type(record.get("schema")) is not int or record["schema"] != 1
            or not isinstance(record.get("notes"), list)):
        raise ValueError("notes.json の形式が違います")
    numbers = set()
    for note in record["notes"]:
        number = note.get("number") if isinstance(note, dict) else None
        if type(number) is not int or number < 1 or number in numbers:
            raise ValueError("notes.json の指摘番号が不正か重複しています")
        numbers.add(number)
    last = record.get("last_number", 0)
    if type(last) is not int or last < 0:
        raise ValueError("notes.json の最終番号が不正です")
    return max(last, max(numbers, default=0))


def _record(path):
    from .graphics import read_saved_json
    try:
        path.lstat()
    except FileNotFoundError:
        return dict(schema=1, notes=[], last_number=0)
    record = read_saved_json(path, label="指摘")
    record["last_number"] = _check_record(record)
    return record


def read(folder):
    return _record(Path(folder) / "notes.json")["notes"]


def edit_record(folder):
    """手動・自動のどちらも、この時点の版が残っている場合だけ保存する。"""
    from .graphics import save_state
    path = Path(folder) / "notes.json"
    before = save_state(path)
    record = _record(path)
    if save_state(path) != before:
        raise ValueError("読み込み中に指摘が変更されました。開き直してください")
    return record, before


def _put(q, p, wait=90.):
    """書き終えた一時ファイル q を p へ置く。Windows では、ほかの処理が p を読んでいる間は置き換えを断られる（WinError 5・32）ので、読み終わるまで待つ。
    待っても置けないときは、組み立て直さずに済むよう q を残し、場所を知らせて止まる"""
    end = time.monotonic() + wait
    while True:
        try: return os.replace(q, p)
        except OSError as e:
            if getattr(e, "winerror", None) not in (5, 32): raise
            if time.monotonic() > end: raise OSError(f"{Path(p).name} が {wait:.0f} 秒たっても使用中で、置き換えられません。できた物は {q} に残してあります") from e
            time.sleep(.5)


def save_record(folder, record, before, pictures=None):
    from .graphics import read_for_save, save_json, save_state
    path = Path(folder) / "notes.json"
    record["last_number"] = _check_record(record)
    if pictures:
        from . import portable
        text = json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False)
        read_for_save(text)
        files = {path: text.encode("utf8")}
        child = next(iter(pictures.values()))[0]
        states, retire = {}, []
        for picture, (parent, state, data) in pictures.items():
            if parent != child or parent[0] != path.parent / "notes" or picture.parent != parent[0]:
                raise ValueError("確認画像の保存先が変わりました")
            states[picture] = state
            if data is None:
                retire.append(picture)
            else:
                files[picture] = data
        # 画像を先に置き、指摘を最後に確定する。途中の失敗では両方を戻す。
        states[path] = portable._output_state(path)
        if save_state(path) != before:
            raise ValueError("画像の作成中に指摘が変更されました。開き直してください")
        portable.save_documents(files, states, {}, retire=retire, child=child)
        return
    end = time.monotonic() + 10
    while True:
        try:
            save_json(path, record, before, indent=1)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32) or time.monotonic() >= end:
                raise
            time.sleep(.5)


def write(folder, notes):
    record, before = edit_record(folder)
    record["notes"] = notes
    save_record(folder, record, before)


def _find(record, number, expected):
    notes = record["notes"]
    n = next((n for n in notes if n["number"] == number), None)
    if n is None: raise ValueError(f"#{number} がありません（{'・'.join('#' + str(n['number']) for n in notes) or 'まだ0件'}）")
    if expected is not None and n != expected:
        raise ValueError(f"#{number} は別の画面で更新されました。開き直してください")
    return n


def change(folder, number, *, expected=None, **fields):
    """1件だけ書き換える。画面とAIが同時に開いていても、ほかの件を消さないように毎回読み直す"""
    record, before = edit_record(folder)
    n = _find(record, number, expected)
    if fields.get("status", STATUS[0]) not in STATUS: raise ValueError("status: " + "・".join(STATUS))
    n.update(fields, updated=now())
    save_record(folder, record, before)
    return n


def _append(record, note):
    note = dict(number=record["last_number"] + 1, status="未対応", created=now(), updated=now(), **note)
    record["notes"].append(note)
    return note


def add(folder, note):
    record, before = edit_record(folder)
    note = _append(record, note)
    save_record(folder, record, before)
    return note


def _original(folder, note, new):
    from .portable import child_directory, snapshot_output
    path = Path(folder) / "notes" / f"{note['number']:04d}.jpg"
    parent = child_directory(path.parent)
    state, data = snapshot_output(path)
    if data is not None:
        if new or ("image_sha256" in note and sha256(data).hexdigest() != note["image_sha256"]):
            raise ValueError(f"別の確認画像があるため保存・削除できません（{path}）")
    return path, parent, state


def remove(folder, number, *, expected=None):
    record, before = edit_record(folder)
    n = _find(record, number, expected)
    record["notes"].remove(n)
    pictures = {}
    if (Path(folder) / "notes").exists():
        path, parent, state = _original(folder, n, False)
        if state is not None:
            pictures[path] = (parent, state, None)
    save_record(folder, record, before, pictures)


def picture(scene, note, size, *, new, quality=90):
    """確認画像はメモリ上で完成させ、読めることを確かめてから指摘と一緒に保存する。"""
    from PIL import Image
    (Path(scene.folder) / "notes").mkdir(exist_ok=True)
    path, parent, state = _original(scene.folder, note, new)
    previous = scene.size
    try:
        image = paint(scene, scene.draw(size, 2), note["marks"], note["number"])
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        raw = buf.getvalue()
        with Image.open(BytesIO(raw)) as saved:
            if saved.format != "JPEG" or saved.size != size or not raw.endswith(b"\xff\xd9"):
                raise ValueError("確認画像の大きさまたは形式が違います")
            saved.load()
    finally:
        scene.size = previous
    note["image_sha256"] = sha256(raw).hexdigest()
    return {path: (parent, state, raw)}


def keep(scene, number, text, want, marks, *, view=None, expected=None, **more):
    """印とひとことを、今の視点と絵と一緒に残す。number が None なら新しい印 → 1件"""
    record, before = edit_record(scene.folder)
    if view is None:
        view = scene.view()
    fields = dict(text=text, want=want, marks=marks, view=view, scale=scene.scale, built=scene.built, **more)
    if number is None:
        n = _append(record, fields)
    else:
        n = _find(record, number, expected)
        n.update(fields, updated=now())
    pictures = picture(scene, n, (int(1000 * view["aspect"]) // 2 * 2, 1000), new=number is None)
    save_record(scene.folder, record, before, pictures)
    return n


def now(): return datetime.now().strftime("%Y-%m-%d %H:%M")


# ── 組んだ人物 ─────────────────────────────────────────

def snapshot_path(folder):
    """同名の試験作品から配布作品の人物を上書きしない。"""
    from hashlib import sha256
    folder = Path(folder).resolve()
    cache = ROOT / "work/cache/notes"
    if folder.parent == (ROOT / "projects").resolve():
        return cache / f"{folder.name}.pkl"
    key = sha256(os.fsencode(os.path.normcase(str(folder)))).hexdigest()[:20]
    return cache / "other" / f"{key}.pkl"


def stamps(folder):
    """人物の形を決める作品のファイル。これが変わったら、画面の人物は古い"""
    f = Path(folder); L = [*f.glob("*.json"), *f.glob("models/*.json"), *f.glob("face/*.json")]
    seen = {p.relative_to(f).as_posix(): p.stat().st_mtime_ns for p in L if p.name not in ("notes.json", "measure.json", "likeness.json", "parts.json", "hair_undo.json", "slim.json")}      # slim.json は、組んだ後の人物を軽くする決まり。元の形は変わらない
    if (f/"project.json").is_file():
        from .spec import borrow
        _, home = borrow(json.loads((f/"project.json").read_text("utf-8-sig")))
        if home and home != f.resolve():
            seen.update({"actor/"+k: v for k,v in stamps(home).items()})
    return seen


def build(folder):
    """今の作品から人物を組んで保存する（数分）。画面と図は、これを読むだけで開く"""
    from . import spec
    from .stage import Stage
    folder = folder_of(folder); t = time.time(); seen = stamps(folder)
    d = json.loads((folder / "project.json").read_text("utf8")); q = spec.normalize({k: v for k, v in d.items() if k in ("character", "look", "world")}); st = Stage(q, folder, world=False, plan_only=True, detail="元"); b = st.base; before = set(b.parts)
    from .stage import fabric      # ここから4行は Stage と同じ仕上げ。描画の準備をせずに済むよう、ここで掛ける
    f = b.face; h = f.W["Head"][f.T].mean(1); n = np.maximum(np.bincount(f.mat, minlength=len(f.mats)), 1)
    for m, w in zip(f.mats, np.bincount(f.mat, h, len(f.mats)) / n): m.receive = st.look["face_shadow"] if w > .8 else 1.
    for m in st.base.parts["Cheek.Blush"].mats if "Cheek.Blush" in st.base.parts else (): m.receive = st.look["face_shadow"]
    fabric.apply(b, q["character"]["outfit"], q["character"].get("surfaces"))
    if (folder / "hair.json").is_file() and not any("髪" in n or "Hair" in n for n in b.parts):      # 髪は通常の組み立てに入っていないので、ここで足す
        from . import hair
        p = hair.Hair(b, hair.load(folder / "hair.json")).part(); b.parts[p.name] = p
    groups = {"髪": [n for n in b.parts if n not in before or "髪" in n or "Hair" in n], "羽と飾り": [n for n in b.parts if n.startswith(("背中の羽", "冠", "頭の羽", "頭の花", "Wing", "Feather"))]}
    out = snapshot_path(folder); out.parent.mkdir(parents=True, exist_ok=True); q = out.with_suffix(f".{os.getpid()}.tmp")
    q.write_bytes(pickle.dumps(dict(schema=1, base=b, sky=st.sky, look=st.look, root=st.root, scale=st.scale, stamps=seen, built=now(), groups=groups), protocol=5)); _put(q, out)
    return dict(人物=str(out), 部品=len(b.parts), MB=round(out.stat().st_size / 1e6), 秒=round(time.time() - t))


def turn(axis, deg):
    """軸のまわりの回転（右ねじ）"""
    a = np.radians(deg); K = np.cross(np.eye(3), np.asarray(axis, float)); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def poses(rig, folder):
    """選べる姿勢 {名前: (D, P)}。回転は、休止の体の軸（前+X・本人の左+Y・上+Z）で書く"""
    down = {"UpperArm.L": (X, -70), "UpperArm.R": (X, 70)}; T = {}
    T["T字"] = {}
    T["腕を前"] = {"UpperArm.L": (Z, -75), "UpperArm.R": (Z, 75)}
    T["腕を上"] = {"UpperArm.L": (X, 55), "UpperArm.R": (X, -55)}
    T["ひじを曲げる"] = dict(down, **{"Forearm.L": (Z, -100), "Forearm.R": (Z, 100)})
    T["前かがみ"] = dict(down, Spine=(Y, 18), Chest=(Y, 34), UpperChest=(Y, 40))
    T["ひざを曲げる"] = dict(down, **{"UpperLeg.L": (Y, -70), "LowerLeg.L": (Y, 15), "Foot.L": (Y, 10)})
    out = {}
    from .see import stand
    k = dict(arms=70, hands="soft")
    for p in sorted((Path(folder) / "design").glob("body*.json")):
        q = json.loads(p.read_text("utf8"))
        if q.get("arms"): k = dict(arms=q["arms"], hands=q.get("hands"), swing=q.get("swing", 0), elbow=q.get("elbow")); break
    out["立ち"] = stand(rig, **k)[:2]
    for n, q in T.items(): out[n] = rig.fk({b: turn(*r)[None] for b, r in q.items() if b in rig.i}, np.zeros((1, 3)))
    return out


FACES = {"なし": None, "まばたき": "blink", "笑顔": "smile", "目を閉じた笑い": "joy", "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o", "怒り": "angry", "悲しみ": "sad", "驚き": "surprised", "てへぺろ": "tehe", "べー": "beh"}


class Scene:
    """保存した人物を、姿勢・表情・視点を替えて描き、画面の点から体の上の場所を読む"""
    more = {}      # 髪・羽のほかに隠せる組 {組の名前: [部品]}。書き足すときは作り直す（人物どうしで混ざらないように）

    def __init__(s, project):
        s.folder = folder_of(project); s.R = None; s._busy = threading.Lock(); s.load()

    def load(s):
        p = snapshot_path(s.folder)
        if not p.is_file(): raise FileNotFoundError(f"人物がまだ組まれていません。先に: python -m halo notes \"{s.folder}\" --build")
        q = pickle.loads(p.read_bytes())
        from .identity import LIDA, REQUIRED
        if s.folder == LIDA and not REQUIRED.issubset(q["base"].parts):
            raise ValueError("リダの保存に必要な部品がありません。python -m halo notes projects/lida --build")
        s.base, s.sky, s.look, s.root, s.scale, s.stamps, s.built, s.groups = (q[k] for k in ("base", "sky", "look", "root", "scale", "stamps", "built", "groups"))
        s.sent = False
        s.poses = poses(s.base.rig, s.folder); s.hidden = set(); s.pose_name, s.face, s.look_name, s.fix = "立ち", "なし", "toon", True; s._frame, s._rest = {}, {}
        s.yaw, s.pitch, s.dist, s.target, s.size = 0., 4., 5.6, np.array([0., 0., .84 * s.scale]), (900, 900); s.has = {k for p in s.base.parts.values() for k in p.keys}
        s.more = {}; L = [n for n, p in s.base.parts.items() if len(p.V) and sum((float(w.mean()) for k, w in p.W.items() if k.startswith("Skirt")), 0.) > .08]
        if L: s.more["スカート"] = L      # 揺れるスカートの骨に付く部品。隠すと、下の脚と腰が見える

    @property
    def sets(s): return {**s.groups, **s.more}      # 画面で隠せる組

    def group(s, name, words):
        """部品の名前に words のどれかを含む物を、隠せる組にする"""
        L = [n for n in s.base.parts if any(w in n for w in words)]
        if not L: raise ValueError(f"{name}：{'・'.join(words)} を名前に含む部品がありません")
        s.more = {**s.more, name: L}

    def old(s):
        """保存した後に変わった作品のファイル"""
        a = stamps(s.folder); return sorted(k for k in set(a) | set(s.stamps) if a.get(k) != s.stamps.get(k))

    def view(s):
        x = {n: s.more[n] for n in sorted(s.hidden) if n in s.more}; return dict(yaw=round(s.yaw, 2), pitch=round(s.pitch, 2), dist=round(s.dist, 4), target=[round(float(v), 4) for v in s.target], pose=s.pose_name, face=s.face, look=s.look_name, hidden=sorted(s.hidden), fix=s.fix, aspect=round(s.size[0] / s.size[1], 4), **({"more": x} if x else {}))

    def go(s, v):
        """記録した視点へ戻る。無くなった姿勢・表情は、立ち・なしにする"""
        s.yaw, s.pitch, s.dist, s.target = v["yaw"], v["pitch"], v["dist"], np.array(v["target"], float); s.pose_name = v["pose"] if v["pose"] in s.poses else "立ち"; s.face = v["face"] if v["face"] in FACES else "なし"; s.look_name = v.get("look", "toon"); s.more = {**{n: [p for p in L if p in s.base.parts] for n, L in v.get("more", {}).items()}, **s.more}; s.hidden = set(v.get("hidden", ())) & set(s.sets); s.fix = v.get("fix", True)

    near = 2.             # 顔や手へ寄るとき、カメラはこれ（m）より近づけず、画角を狭めて大きく写す。近くから撮ると、奥にある頬とあごの角が小さく写り、顔が逆三角形に見える

    def lens(s):
        """(カメラの距離 m, 画角 度)。写る広さは dist と FOV で決めたまま"""
        d = max(s.dist, min(s.near, 5.6)); return d, float(np.degrees(2 * np.arctan(s.dist * np.tan(np.radians(FOV / 2)) / d)))

    @property
    def usual(s):
        """画面を開いたときの見た目。luster.json のある作品は、ふだんの見た目と同じ「つや」。測る道具（印・色・体つき）は、これまでどおり色つきで比べる"""
        return "luster" if (s.folder / "luster.json").is_file() else "toon"

    def matrices(s): d, a = s.lens(); e, v = orbit(s.target, s.yaw, s.pitch, d); return e, v, perspective(a, s.size[0] / s.size[1])

    def weights(s, fix=None):
        """表情と、向きごとの形の補正"""
        from .film.face import solve
        from .film.view import correct
        w = {}
        if s.mix: w = {k: float(np.ravel(v)[0]) for k, v in solve(*s.mix, **({} if len(s.mix) > 2 else {"marks": s.base})).items()}      # 顔ごとの強さと口の作りを渡す。渡さないと、動画と違う目と口になる
        elif FACES[s.face]: w = {k: float(np.ravel(v)[0]) for k, v in solve({FACES[s.face]: 1.}, marks=s.base).items()}
        if s.fix if fix is None else fix:
            D, P = s.poses[s.pose_name]; eye = np.asarray(s.matrices()[0], float)[None]
            for k, v in correct([SimpleNamespace(eye=eye)], s.base.rig, np.asarray(D)[:, :1], np.asarray(P)[:, :1], s.root, {k: np.array([v]) for k, v in w.items()}, marks=s.base).items(): w[k] = w.get(k, 0.) + float(np.ravel(v)[0])      # 動画と同じ測り方（頭の傾きと、カメラの近さも入る）
        return {k: v for k, v in w.items() if k in s.has and abs(v) > 1e-4}

    def off(s): return {n for g in s.hidden for n in s.sets.get(g, ())}

    mix = None            # 表情の混ぜ方（film.face.solve の引数）。書くと face より先に使う（halo/face/sheet.py）
    sun = -14., None      # 光の向き：カメラから横へ何度、上へ何度（None は作品のまま）
    bloom = 0.            # 光のにじみ。形を見る画面なので切ってある。静止画・動画の色を測るときは作品の値にする（日なたが約4%明るくなる）

    def draw(s, size, ss=1):
        return s._finish(s._picture(size, ss, True), s.look_name)

    @staticmethod
    def _finish(image, look):
        return (image * .74).astype(np.uint8) if look == "clay" else image

    def draw_views(s, views, size):
        """指定順に返す。補助線や重ね絵など独自の draw は従来の手順で描く。"""
        if getattr(s.draw, "__func__", None) is not Scene.draw:
            for view in views:
                s.go(view)
                yield s.draw(size)
            return
        from itertools import tee
        pending, submitted = tee(views)
        s.R = s.R or Renderer()
        def draw(view, read):
            s.go(view)
            return s._picture(size, 1, read)
        # 先行描画中の s.look_name と今返ってきた画像の見た目は異なる場合がある。
        for view, image in zip(pending, s.R.frames(submitted, draw), strict=True):
            yield s._finish(image, view.get("look", "toon"))

    def _picture(s, size, ss, read):
        shiny = s.look_name == "luster"
        if not s.sent or getattr(s, "_shiny", False) != shiny:      # 描画の準備は、描く時まで待つ（探すだけなら要らない）
            b = s.base
            if shiny:
                from .shade import luster
                b = luster.wear(b, luster.read(s.folder) or "gloss")
            s.R = s.R or Renderer(); s.R.clear(); [s.R.add(p, s.base.rig.i) for p in b.parts.values()]; s.sent, s._shiny = True, shiny
        s.size = size; off = s.off(); [s.R.show(n, n not in off) for n in s.base.parts]; D, P = s.poses[s.pose_name]; s.R.pose(s.base, D, P, 0, s.root, s.weights()); _, v, p = s.matrices(); look = dict(s.look, preset="toon" if shiny else s.look_name, bloom=max(s.bloom, float(s.look.get("bloom", .25))) if shiny else s.bloom)
        sky = dict(s.sky, clouds=0., stars=0., top="#e8eaee", horizon="#e8eaee", sun_color="#ffffff", sun_yaw=float((s.yaw + s.sun[0] + 180) % 360 - 180), **({} if s.sun[1] is None else {"sun_pitch": float(s.sun[1])}))
        return s.R.frame(v, p, sky, look, size, ss=ss, head=s.target, focus=s.target, radius=max(1.3, s.dist * .25), vignette=0., read=read)

    # 画面の点 ⇔ 体の上の場所

    def frame(s):
        """今の姿勢の面。向きの補正は顔で数 mm なので、読み取りには掛けない（視点を回すたびに作り直さないため）"""
        from .pick import build_frame_from_base
        with s._busy:
            k = s.now_key()
            if k not in s._frame:
                off = s.off(); D, P = s.poses[s.pose_name]; b = copy.copy(s.base); b.parts = {n: p for n, p in s.base.parts.items() if n not in off}; f = build_frame_from_base(b, D, P, 0, s.root, weights=s.weights(False), sky=s.sky, look=s.look)
                if len(s._frame) > 2: s._frame.pop(next(iter(s._frame)))
                s._frame[k] = f
            return s._frame[k]

    def now_key(s): return s.pose_name, s.face, tuple(sorted(s.hidden))

    def ready(s): return s.now_key() in s._frame      # 面の読み取りが、待たずにできるか

    def posed(s):
        """印の場所を出すための面。隠した部品だけが違うなら、今ある物を使う（作り直しの数秒を待たせない）"""
        k = s.now_key(); return next((f for q, f in list(s._frame.items()) if q[:2] == k[:2]), None) if k not in s._frame else s._frame[k]

    def warm(s):
        """面の読み取りの準備（約2秒）を、裏で先に済ませる"""
        threading.Thread(target=s.frame, daemon=True).start()

    def ray(s, xy):
        e, v, p = s.matrices(); u, w = (np.asarray(xy, float) / s.size - .5) * [2, -2]; return e, unit(v[:3, :3].T @ [u / p[0, 0], w / p[1, 1], -1.]) + 0.

    def project(s, W):
        """世界の点 → 画面の画素 (n,2) と、手前かどうか"""
        _, v, p = s.matrices(); m = p @ v; q = np.atleast_2d(W) @ m[:, :3].T + m[:, 3]; return (.5 + q[:, :2] / np.maximum(q[:, 3:], 1e-9) * [.5, -.5]) * s.size, q[:, 3] > 0

    def hit(s, xy):
        """画面の点の下の、いちばん手前の面 → 場所の記録。何も無ければ None"""
        e, d = s.ray(xy); f = s.frame(); h = f.trace_layers(e, d, e, False, 1)
        if not h: return None
        h = h[0]; p = s.base.parts[h["part"]]; t = p.T[h["face"]]; a, b, c = p.V[t]; n = unit(np.cross(b - a, c - a)); W = sorted(h["weights"].items(), key=lambda q: -q[1])[:4]
        return dict(part=h["part"], material=h["material"], rest=[round(float(v), 5) for v in h["rest_pos"]], normal=[round(float(v), 3) for v in n], bones={k: round(float(v), 2) for k, v in W if v > .02}, world=[round(float(v), 5) for v in h["world_pos"]])

    def free(s, xy, near=None):
        """体に沿わない線の点：視線に直角で、near（世界の点）か画面の中心を通る面の上"""
        e, d = s.ray(xy); n = unit(s.target - e); o = s.target if near is None else np.asarray(near, float); return [round(float(v), 5) for v in e + d * float((o - e) @ n / (d @ n))]

    def rest_tree(s, name):
        if name not in s._rest: p = s.base.parts[name]; q = Tree(p.V, p.T); s._rest[name] = q, q.normal(np.arange(len(p.T)))
        return s._rest[name]

    def place(s, a):
        """記録した場所が、今の体・今の姿勢でどこにあるか → (世界の点, 休止でのずれ mm)。部品が無ければ、記録した世界の点と None"""
        f = s.posed()
        if f is None or a.get("part") not in f.part_names: f = s.frame()
        if a.get("part") not in f.part_names: return np.array(a["world"], float), None
        r, n = np.array(a["rest"], float), np.array(a["normal"], float); tree, N = s.rest_tree(a["part"]); q, t = tree.near(r[None]); q, t = q[0], int(t[0])
        if N[t] @ n < 0:      # わきのように面が近い所で、向かいの面を拾わない
            p = s.base.parts[a["part"]]; i = np.flatnonzero((np.abs(p.V[p.T].mean(1) - r) < .06).all(1) & (N @ n > .2))
            if len(i): u = Tree(p.V, p.T[i]); q, t = u.near(r[None]); q, t = q[0], int(i[int(t[0])])
        p = s.base.parts[a["part"]]; A, B, C = p.V[p.T[t]]; M = np.stack([B - A, C - A], 1); u = np.linalg.lstsq(M, q - A, rcond=None)[0]; k = f.part_voffset[f.part_names.index(a["part"])] + p.T[t]; w = f.world_V[k]
        return w[0] * (1 - u.sum()) + w[1] * u[0] + w[2] * u[1], float(np.linalg.norm(q - r) * s.scale * 1000)

    def points(s, mark):
        """1つの印の、今の世界の点。理想の線は空間に固定"""
        return np.array(mark["free"], float) if mark["kind"] == "ideal" else np.array([s.place(a)[0] for a in mark["at"]])

    def seen(s, W):
        """手前の面に隠れていない点か"""
        W = np.atleast_2d(W); e = s.matrices()[0]; d = W - e; L = np.linalg.norm(d, axis=1); return s.frame().tree.ray(np.broadcast_to(e, W.shape), d / L[:, None] + 0., 1e3)[0] > L - .012

    def stroke(s, kind, path, near=None):
        """画面の線（画素の並び）→ 印。なぞった線・囲んだ所は、体に当たった点だけを残す"""
        path = thin(path, 6 if kind != "ideal" else 4)
        if kind == "ideal": return dict(kind=kind, free=[s.free(q, near) for q in path])
        at = [h for h in map(s.hit, path) if h]
        if kind == "area": at, inside = at or [], s.inside(path); return dict(kind=kind, at=at, inside=inside) if inside else None
        return dict(kind=kind, at=at) if len(at) > 1 else None

    def inside(s, path, most=60):
        """囲んだ中を格子で読む"""
        P = np.asarray(path, float); lo, hi = P.min(0), P.max(0); k = max(6., float(np.sqrt(max((hi - lo).prod(), 1.) / most))); G = np.stack(np.meshgrid(np.arange(lo[0] + k / 2, hi[0], k), np.arange(lo[1] + k / 2, hi[1], k)), -1).reshape(-1, 2); a, b = P, np.roll(P, -1, 0); x, y = G[:, :1], G[:, 1:]; dy = b[:, 1] - a[:, 1]; dy = np.where(np.abs(dy) < 1e-9, 1e-9, dy)
        c = (((a[:, 1] > y) != (b[:, 1] > y)) & (x < a[:, 0] + (y - a[:, 1]) / dy * (b[:, 0] - a[:, 0]))).sum(1) % 2 == 1; return [h for h in map(s.hit, G[c]) if h]


def thin(path, step):
    """近すぎる点を間引く。最後の点は残す"""
    P = [np.asarray(path[0], float)]
    for q in path[1:]:
        if np.hypot(*(np.asarray(q, float) - P[-1])) >= step: P.append(np.asarray(q, float))
    if len(path) > 1 and np.hypot(*(np.asarray(path[-1], float) - P[-1])) > 1: P.append(np.asarray(path[-1], float))
    return P


# ── 言葉と図 ────────────────────────────────────────────

def anchors(note): return [a for m in note["marks"] for a in m.get("inside") or m.get("at", ())]


def where(L, scale=1.):
    """場所の記録の並び → 言葉。左右は本人の側"""
    if not L: return "体の外"
    R, N = np.array([a["rest"] for a in L]) * scale * 100, np.array([a["normal"] for a in L]).mean(0); y = R[:, 1]; W, C = {}, {}
    for a in L:
        C[a["part"]] = C.get(a["part"], 0) + 1
        for k, v in a["bones"].items(): k = k.split(".")[0].rstrip("0123456789").removesuffix("Twist"); W[k] = W.get(k, 0) + v / len(L)
    side = "左右にまたがる" if y.min() < -1.5 and y.max() > 1.5 else "まん中" if abs(np.median(y)) < 1.5 else "本人の左" if np.median(y) > 0 else "本人の右"; face = "前" if N[0] > .45 else "後ろ" if N[0] < -.45 else "上向き" if N[2] > .6 else "下向き" if N[2] < -.6 else "横"; h = R[:, 2]
    tall = f"高さ{np.median(h):.0f}cm" if np.ptp(h) < 3 else f"高さ{h.min():.0f}〜{h.max():.0f}cm"; part = "・".join(k for k, _ in sorted(C.items(), key=lambda q: -q[1])[:3]); bone = "・".join(f"{BONES.get(k, k)}{v * 100:.0f}%" for k, v in sorted(W.items(), key=lambda q: -q[1])[:3] if v > .1)
    return f"{side}・{face}・{tall}｜部品 {part}｜骨 {bone or 'なし'}"


def facing(yaw):
    y = (yaw + 180) % 360 - 180; a = abs(y); s = "本人の左" if y > 0 else "本人の右"; return "正面" if a < 12 else "真後ろ" if a > 168 else f"{s}の真横" if 78 < a < 102 else f"{s}の斜め{'前' if a < 90 else '後ろ'}（{a:.0f}度）"


def told(note):
    """AIが読む1件"""
    v, scale = note["view"], note.get("scale", 1.); out = dict(番号=note["number"], 状態=note["status"], 付けた人="自動" if note.get("source") == "auto" else "ユーザー", 気になる所=note["text"], どうしてほしいか=note.get("want", ""), 見た向き=f"{facing(v['yaw'])}・上下{v['pitch']:.0f}度", 姿勢=v["pose"], 表情=v["face"], 場所=where(anchors(note), scale), 印=[])
    for m in note["marks"]:
        q = dict(種類=KINDS[m["kind"]])
        if m["kind"] == "ideal": q["世界の点m"] = m["free"][::max(1, len(m["free"]) // 12)]
        else: L = m.get("inside") or m["at"]; q.update(場所=where(L, scale), 休止の点m=[a["rest"] for a in L][::max(1, len(L) // 8)])
        out["印"].append(q)
    if note.get("say"): out["前の返事"] = note["say"]
    if note.get("history"): out["値の動き"] = [f"{v}{note.get('unit', '')}" for _, v in note["history"]]
    out["絵"] = f"notes/{note['number']:04d}.jpg"; return out


def paint(scene, image, marks, number=None):
    """絵へ印を描く"""
    from PIL import Image, ImageDraw, ImageFont
    from .core import fonts
    im = Image.fromarray(image).convert("RGB"); d = ImageDraw.Draw(im); k = max(im.height / 900, .6); first = None
    try: font = fonts.font(int(20 * k), True, "YuGothB.ttc")
    except (OSError, RuntimeError): font = ImageFont.load_default()
    for m in marks:
        U, ok = scene.project(scene.points(m)); c = COLORS[m["kind"]]; L = [tuple(map(float, q)) for q in U]
        if m["kind"] == "pin":
            for x, y in L: r = 8 * k; d.ellipse([x - r, y - r, x + r, y + r], fill=c, outline="white", width=max(2, int(2 * k)))
        else:
            if m["kind"] == "area": L = L + L[:1]
            d.line(L, fill="white", width=int(7 * k), joint="curve"); d.line(L, fill=c, width=int(4 * k), joint="curve")
        first = first or L[0]
    if number is not None and first: x, y = first; t = f"#{number}"; b = d.textbbox((x + 12 * k, y - 30 * k), t, font=font); d.rounded_rectangle([b[0] - 6, b[1] - 4, b[2] + 6, b[3] + 4], 6, fill="#1b2730"); d.text((x + 12 * k, y - 30 * k), t, font=font, fill="white")
    return im


def sheet(project, out=None, numbers=None, every=False, size=560):
    """指摘した時の絵（左）と、今の人物を同じ視点で描いた絵（右）を、1件1段で並べる"""
    from PIL import Image, ImageDraw
    from .core import fonts
    from .diagnostic import png_bytes
    from .graphics import read_for_save, read_saved_bytes
    from .portable import _output_state, _path_key, save_documents
    folder = folder_of(project)
    directory = folder / "notes"
    out = Path(out or directory / "一覧.png")
    fmt = Image.registered_extensions().get(out.suffix.lower())
    if not fmt or fmt not in Image.SAVE:
        raise ValueError("一覧の出力にはPNGなど保存できる画像形式を指定してください")
    if (_path_key(out.parent) == _path_key(directory) and out.stem.isdecimal()
            and out.suffix.lower() == ".jpg"):
        raise ValueError("個別の確認画像に一覧を上書きできません")
    before = _output_state(out)
    path = folder / "notes.json"
    if not path.exists():
        raise ValueError("並べる指摘がありません")
    sources = {path: read_saved_bytes(path, label="指摘")}
    record = read_for_save(sources[path].decode("utf-8-sig"))
    _check_record(record)
    L = [n for n in record["notes"] if (n["number"] in numbers if numbers else every or n["status"] not in DONE)]
    L.sort(key=lambda n: (n.get("source") == "auto", -n.get("score", 0)))
    if not L: raise ValueError("並べる指摘がありません")
    if numbers and set(numbers) != {n["number"] for n in L}:
        raise ValueError("一覧に指定された指摘番号がありません")
    if directory.is_symlink() or directory.resolve() != folder / "notes":
        raise ValueError("確認画像フォルダのリンク先には書き出せません")
    s = Scene(project)
    font, rows = fonts.font(21, True, "YuGothB.ttc"), []
    for n in L:
        w = int(round(size * n["view"].get("aspect", 1.)))
        p = directory / f"{n['number']:04d}.jpg"
        if p.is_file():
            sources[p] = read_saved_bytes(p, label="確認画像")
            if "image_sha256" in n and sha256(sources[p]).hexdigest() != n["image_sha256"]:
                raise ValueError(f"指摘と確認画像が一致しません（{p}）")
            with Image.open(BytesIO(sources[p])) as saved:
                old = saved.convert("RGB").resize((w, size))
        else:
            if "image_sha256" in n:
                raise ValueError(f"保存時の確認画像がありません（{p}）")
            old = Image.new("RGB", (w, size), "#dddddd")
        s.go(n["view"])
        new = paint(s, s.draw((w, size), 2), n["marks"], n["number"])
        q = Image.new("RGB", (w * 2 + 8, size + 74), "#1b2730"); q.paste(old, (0, 74)); q.paste(new, (w + 8, 74)); d = ImageDraw.Draw(q); d.text((12, 8), f"#{n['number']}  {n['status']}   {n['text'][:52]}", font=font, fill="white"); d.text((12, 40), f"左：指摘した時   右：今   {facing(n['view']['yaw'])}・{n['view']['pose']}", font=font, fill="#9fc4bd"); rows.append(q)
    W = Image.new("RGB", (max(q.width for q in rows), sum(q.height for q in rows)), "#1b2730"); y = 0
    for q in rows: W.paste(q, (0, y)); y += q.height
    if fmt == "PNG":
        raw = png_bytes(W)
    else:
        buf = BytesIO()
        W.save(buf, format=fmt)
        raw = buf.getvalue()
        with Image.open(BytesIO(raw)) as saved:
            if saved.size != W.size or saved.format != fmt:
                raise ValueError("一覧画像の大きさまたは形式が違います")
            saved.load()
    out.parent.mkdir(parents=True, exist_ok=True)
    save_documents({out: raw}, {out: before}, sources)
    return dict(絵=str(out), 件数=len(rows), 人物を組んだ時刻=s.built, 組んだ後に変わったファイル=s.old())


def command(a):
    shot = getattr(a, "shot", None)
    if shot is not None and not a.ask:
        raise ValueError("--shot には --ask が必要です")
    if a.ask_close is not None:
        from .film.shot_review import withdraw
        if result := withdraw(a.project, a.ask_close):
            return result
    elif a.ask and not getattr(a, "model_review", False):
        from .notes_ask import request
        from .film.shot_review import select, run
        question = request(a.ask, a.choices)
        target = select(a.project, question, shot)
        if target is not None:
            return run(*target, question, a.hours)
    folder = folder_of(a.project)
    if a.build: return build(folder)
    if a.auto or a.round is not None:
        from .notes_auto import FIND, update
        if a.only_find and set(a.only_find) - set(FIND): raise ValueError("--find: " + "・".join(FIND))
        made = build(folder) if a.round is not None else None; r = update(Scene(folder), a.only_find); return r if made is None else dict(組み直し秒=made["秒"], **r)
    if a.spin is not None:
        from .spin import run
        return run(Scene(folder), folder, a.spin, a.at, a.wide, look=a.look, out=a.out, on=a.on)
    if a.skip and not a.say: raise ValueError("--skip には、直さない理由を --say で書いてください")
    if a.done or a.ok or a.again or a.skip:
        record, before = edit_record(folder)
        selected = {}
        for v, st in ((a.done, "直した"), (a.ok, "OK"), (a.again, "まだ"), (a.skip, "保留")):
            for number in v or ():
                if selected.setdefault(number, st) != st:
                    raise ValueError(f"#{number} に異なる状態が指定されています")
                note = _find(record, number, None)
                note.update(status=st, updated=now())
                if a.say:
                    note["say"] = a.say
        save_record(folder, record, before)
        a.list = True
    if a.sheet is not None: return sheet(folder, a.sheet or None, a.only, a.all)
    if a.list:
        L = sorted(read(folder), key=lambda n: (n.get("source") == "auto", -n.get("score", 0)))      # 人が付けた印が先
        return dict(未対応=sum(n["status"] in OPEN for n in L), 確かめ待ち=sum(n["status"] == "直した" for n in L), 指摘=[told(n) for n in L if (n["number"] in a.only if a.only else a.all or n["status"] not in DONE)])
    if a.ask_close is not None:
        from .notes_ask import close
        return close(folder, a.ask_close)
    if a.ask:
        from .notes_ask import run
        return run(folder, a.ask, a.choices, a.hours, a.open)
    from .notes_window import window
    from .softbody.panel import attach
    window(folder,script=attach)


def register(p):
    p.set_defaults(f=command)
    p.add_argument("--list", action="store_true", help="終わっていない指摘を、場所・骨・高さつきで返す")
    p.add_argument("--sheet", nargs="?", const="", metavar="PNG", help="指摘した時の絵と、今の絵を同じ視点で並べる")
    p.add_argument("--only", type=int, nargs="+", metavar="番号"); p.add_argument("--all", action="store_true", help="OK になった物も入れる")
    p.add_argument("--done", type=int, nargs="+", metavar="番号", help="直した（確かめ待ち）にする"); p.add_argument("--ok", type=int, nargs="+", metavar="番号"); p.add_argument("--again", type=int, nargs="+", metavar="番号", help="まだ直っていない、に戻す"); p.add_argument("--say", help="直した内容のひとこと")
    p.add_argument("--round", action="store_const", const=1, help="自動で1回り：組み直して、違う所に印を付け、前の回と比べる（数分）"); p.add_argument("--auto", action="store_true", help="保存した人物から、違う所を自動で探して印を付ける")
    p.add_argument("--find", dest="only_find", nargs="+", metavar="種類", help="探す種類を絞る：左右 肌の出 段 折れ 検査 輪郭 陰影"); p.add_argument("--skip", type=int, nargs="+", metavar="番号", help="直さないと決めた印を保留にする（--say に理由）")
    p.add_argument("--spin", nargs="*", metavar="姿勢", help="人物を一周回した動画と、15度おきの一覧を作る（既定は 立ち と T字）。形を直したら必ず見る"); p.add_argument("--at", type=float, help="--spin で見る高さ（0=足、1=頭の先）"); p.add_argument("--wide", type=float, default=.62, help="--spin で写す高さ m"); p.add_argument("--on", metavar="骨", help="--spin で中心にする骨（Hand.L・Foot.L など）"); p.add_argument("--look", choices=("clay", "toon"), default="clay"); p.add_argument("--out", help="--spin の書き出し先 mp4")
    review = p.add_mutually_exclusive_group()
    review.add_argument("--shot", help="--ask で指定カットの構図メモを自動表示（1始まりの番号か名前）")
    review.add_argument("--model-review", action="store_true", help="--ask で人物の3D Notesを指定")
    p.add_argument("--ask", metavar="質問か依頼.json", help="カット・構図は構図メモを開く。人物は3D NotesのURLを出す。返事まで待つ"); p.add_argument("--choices", nargs="+", metavar="返事", help="--ask の返事のボタン（既定は これでOK・直してほしい）"); p.add_argument("--hours", type=float, default=12., help="--ask で待つ長さ（時間）"); p.add_argument("--open", action="store_true", help="--ask の画面を、いつものブラウザで開く（アプリの中のブラウザが無いとき）"); p.add_argument("--ask-close", nargs="?", type=int, const=0, metavar="番号", help="出したままの確認を取り下げる")
    p.add_argument("--build", action="store_true", help="今の作品から人物を組み直す（数分）")
