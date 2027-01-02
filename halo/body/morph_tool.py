# Copyright (c) 2026 Lida
"""体型のつまみの命令（形は halo/body/morph.py、設計と使い方は docs/体型モーフ設計.md）

  python -m halo morph projects/lida                              つまみの一覧と、今の値
  python -m halo morph projects/lida --set 腰幅=0.4 胸の大きさ=-0.3   値を morph.json に書く（書かなかったつまみは今のまま、0 で元へ）
  python -m halo morph projects/lida --reset                      全部 0 に戻す（morph.json を消す）
  python -m halo morph projects/lida --look                       今の値の人物を、元の形と並べて一周見る
  python -m halo morph projects/lida --sheet [腰幅 …]              つまみごとに −1・元の形・＋1 を並べた図
  python -m halo morph projects/lida --glb 人物.glb [--sliders]     今の値で GLB に書き出す。--sliders は、元の形に全部のつまみをモーフとして入れる"""
import copy, json, sys, time
from pathlib import Path
import numpy as np
from .. import notes as N
from . import morph as M


def _i18n():
    try:
        from .. import i18n as _m
        return _m
    except Exception:
        return None


def _get_lang():
    m = _i18n()
    return m.get_lang() if m is not None and hasattr(m, "get_lang") else "ja"


def _is_en():
    return _get_lang() == "en"


def _is_zh():
    return _get_lang() == "zh"


def _t(ja, en, zh=None):
    m = _i18n()
    if m is not None and hasattr(m, "t"):
        return m.t(ja, en=en, zh=zh)
    lang = _get_lang()
    return en if lang == "en" else (zh if lang == "zh" and zh is not None else ja)


MORPH_LABELS_ZH = {
    "weight": "体重", "muscle": "肌肉", "shoulders": "肩宽", "torso": "躯干",
    "waist": "腰围", "hips": "臀宽", "seat": "臀部", "thighs": "大腿",
    "calves": "小腿", "arms": "手臂", "leg_length": "腿长",
    "bust": "胸围", "bust_height": "胸高", "bust_gap": "胸距",
}
MORPH_ZH_TO_KEY = {v: k for k, v in MORPH_LABELS_ZH.items()}


def _resolve_morph_name(name):
    if name in M.BY_NAME:
        return M.BY_NAME[name].key
    if name in MORPH_ZH_TO_KEY:
        return MORPH_ZH_TO_KEY[name]
    return name


def person(folder, shade=True):
    """体型を当てる前の人物と、作品の設計値"""
    from .. import person as make, spec as S
    from ..cloth_lining import adopt
    folder = N.folder_of(folder); spec = S.normalize(json.loads((folder / "project.json").read_text("utf8")))
    if not spec["character"]: raise S.SpecError("project.json に character がありません")
    c = spec["character"]; last = [n for n, *_ in make.chain(c, folder, shade=shade).steps if n != "体型"][-1]; b = make.build(c, folder, shade=shade, upto=last)[0]; adopt(b, None); return folder, spec, b


class Hold:
    """人物を元の形へ戻す控え。apply は配列を差し替えるだけなので、参照を持っておけばよい"""
    def __init__(s, b): s.b = b; s.P = [(p, p.V, getattr(p, "N", None), dict(p.keys)) for p in {id(p): p for p in [*b.parts.values(), *getattr(b, "cloth_proxy", ())]}.values()]; s.H, s.T, s.bones, s.face, s.height, s.marks = b.rig.H.copy(), b.rig.T.copy(), copy.deepcopy(b.rig.b), b.landmarks, b.height, getattr(b, "marks", None)

    def back(s):
        for p, V, n, K in s.P:
            p.V, p.keys = V, dict(K)
            if n is not None: p.N = n
        r = s.b.rig; r.b = copy.deepcopy(s.bones); r.refresh(r.names); r.H, r.T = s.H.copy(), s.T.copy(); s.b.landmarks, s.b.height, s.b.marks = s.face, s.height, s.marks; M.settle(s.b); s.b.__dict__.pop("morphed", None)


def groups(b):
    """図で隠す部品の組。「スカート」は、揺れる骨で動く布（下ばきは残る）"""
    return {"髪": [n for n in b.parts if "髪" in n or "Hair" in n], "羽と飾り": [n for n in b.parts if n.startswith(("背中の羽", "冠", "頭の羽", "頭の花", "Wing", "Feather"))], "スカート": [n for n, p in b.parts.items() if any(k.startswith("Skirt") for k in p.W)]}


class View(N.Scene):
    """つまみを替えながら描く。保存した人物（halo notes --build）を使わず、体型を当てる前の人物を組む"""
    def load(s):
        from .. import spec as S
        from ..shade import fabric
        s.folder, spec, b = person(s.folder); s.base, s.look, s.sky = b, spec["look"], S.normalize({})["world"]["sky"]; s.scale = spec["character"]["body"]["height"] / b.height; s.root = np.eye(4); s.root[:3, :3] = s.scale * np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]])
        f = b.face; h = np.asarray(f.W["Head"])[f.T].mean(1); n = np.maximum(np.bincount(f.mat, minlength=len(f.mats)), 1)      # ここから3行は Stage と同じ仕上げ
        for m, w in zip(f.mats, np.bincount(f.mat, h, len(f.mats)) / n): m.receive = s.look["face_shadow"] if w > .8 else 1.
        for m in b.parts["Cheek.Blush"].mats if "Cheek.Blush" in b.parts else (): m.receive = s.look["face_shadow"]
        fabric.apply(b, spec["character"]["outfit"], spec["character"].get("surfaces")); s.stamps, s.built, s.sent = N.stamps(s.folder), N.now(), False; s.groups, s.more = groups(b), {}
        s.poses = N.poses(b.rig, s.folder); s.hidden = set(); s.pose_name, s.face, s.look_name, s.fix = "立ち", "なし", "toon", True; s._frame, s._rest = {}, {}; s.yaw, s.pitch, s.dist, s.target, s.size = 0., 4., 5.6, np.array([0., 0., .84 * s.scale]), (900, 900); s.has = {k for p in b.parts.values() for k in p.keys}; s.body, s.hold, s.drawn = M.Body(b), Hold(b), {}

    def put(s, values):
        """この値の体にする → apply の記録（全部 0 なら None）"""
        if not s.sent: s.draw((64, 64)); s.drawn = {n: p.V for n, p in s.base.parts.items()}
        s.hold.back(); r = M.apply(s.base, values) if values else None; s.root[:3, :3] = s.scale * s.hold.height / s.base.height * np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]])      # 身長は設定のまま（脚を伸ばした分、全体を縮めて写す）
        for n, p in s.base.parts.items():
            if p.V is not s.drawn[n]: s.R.add(p, edited=True)
        s.drawn = {n: p.V for n, p in s.base.parts.items()}; s.poses = N.poses(s.base.rig, s.folder); s._frame, s._rest = {}, {}; return r

    def inside(s):
        """直前に描いた向きで、人物が写っている画素。淡い服を背景と取り違えないよう、背景だけ色を変えて描く"""
        _, v, p = s.matrices(); a, b = (s.R.frame(v, p, dict(s.sky, clouds=0., stars=0., top=c, horizon=c), dict(s.look, preset="toon", bloom=0.), s.size, ss=2, head=s.target, focus=s.target, radius=1.3, vignette=0.)[..., :3].astype(int) for c in ("#00ff00", "#ff00ff")); return np.abs(a - b).max(2) < 120

    def shot(s, yaw, z, wide, size, hide=(), look="toon", pose="立ち", pitch=2., ss=2):
        """高さ z m を中心に、縦 wide m を写す"""
        s.hidden = set(hide) & set(s.groups); s.go(dict(yaw=yaw, pitch=pitch, dist=wide / (2 * np.tan(np.radians(N.FOV / 2))), target=[0, 0, z], pose=pose, face="なし", look=look, hidden=sorted(s.hidden))); return np.ascontiguousarray(s.draw(size, ss)[..., :3])


def outline(inside):
    from scipy.ndimage import binary_dilation as grow, binary_erosion as thin
    e = grow(inside) & ~thin(inside, border_value=1); e[:2], e[-2:], e[:, :2], e[:, -2:] = False, False, False, False; return e


def frames(s, key):
    """つまみごとの見せ方 → (向き, 見る高さ m, 写す高さ m, 隠す組)。高さは人物から測る"""
    m, k = s.body, s.scale; chest = float(m.bust["top"][2]); arm = lambda w: m.neck + .035 - w / 2; two = ("羽と飾り", "髪"); one = ("羽と飾り",)      # arm：首のすぐ上までを写す
    y, z, w, h = {"weight": ((0, 50), arm(1.02), 1.02, two), "muscle": ((0, 180), arm(.60), .60, two), "shoulders": ((0, 180), arm(.44), .44, two), "torso": ((0, 90), m.waist + .04, .46, two), "waist": ((0, 180), m.waist + .01, .46, two), "hips": ((0, 180), m.wide + .05, .78, two), "seat": ((90, 140), m.wide + .03, .60, two + ("スカート",)), "thighs": ((0, 50), (m.knee + m.hip) / 2 - .10, .44, two + ("スカート",)),
                  "calves": ((0, 50), m.knee * .55, .56, two + ("スカート",)), "arms": ((0, 180), arm(.60), .60, two), "leg_length": ((0, 50), .81, 1.82, one), "bust": ((45, 90), chest, .48, one), "bust_height": ((45, 90), chest, .48, one), "bust_gap": ((0, 45), chest, .48, one)}[key]; return y, z * k, w * k, h


def bar(text, w, h=44):
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    p = Image.new("RGB", (w, h), (250, 250, 252)); ImageDraw.Draw(p).text((14, 8), text, font=font(22, True), fill=(40, 44, 60)); return np.asarray(p)


class _Figure:
    """人物を組む前の保存先に、完成した図だけを渡す。"""
    def __init__(self, path, folder=None):
        from PIL import Image
        from ..diagnostic import image_guard
        from ..portable import _output_state
        self.path = Path(path)
        self.check_destination = image_guard(folder, self.path)
        self.before = _output_state(self.path)
        self.fmt = Image.registered_extensions().get(self.path.suffix.lower())
        if not self.fmt or self.fmt not in Image.SAVE:
            raise ValueError(f"体型の図を保存できる拡張子を指定してください（{self.path}）")

    def save(self, pixels):
        from io import BytesIO
        from PIL import Image
        from ..diagnostic import png_bytes
        from ..portable import save_documents
        image = Image.fromarray(pixels)
        if self.fmt == "PNG":
            data = png_bytes(image)
        else:
            with BytesIO() as stream:
                image.save(stream, format=self.fmt)
                data = stream.getvalue()
                # 書き出し専用形式と、読み込みに外部変換が必要なEPSは従来通り。
                if self.fmt in Image.OPEN and self.fmt != "EPS":
                    if self.fmt == "JPEG" and not data.endswith(b"\xff\xd9"):
                        raise ValueError("体型の図のJPEGの終端が不正です")
                    stream.seek(0)
                    try:
                        with Image.open(stream, formats=[self.fmt]) as saved:
                            if saved.size != image.size or saved.format != self.fmt:
                                raise ValueError("体型の図の大きさ・形式が一致しません")
                            saved.load()
                    except OSError as e:
                        raise ValueError("体型の図を保存前に読み直せませんでした") from e
        self.check_destination()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        save_documents({self.path: data}, {self.path: self.before}, {}, check_destination=self.check_destination)
        return str(self.path)


def sheet(s, keys, out, size=(300, 390)):
    """つまみごとに、−1・元の形・＋1 を並べる。赤い線は元の形の輪郭"""
    dest = out if isinstance(out, _Figure) else _Figure(out)
    R = []
    for key in keys:
        yaws, z, wide, hide = frames(s, key); x = M.BY_NAME[key]; pics, line = {}, {}
        for v in (0, -1, 1):
            s.put({key: v} if v else {})
            for y in yaws:
                # 輪郭や次の向きの描画で同じ画素領域が使われる前に写す。
                height = round(size[1] * (1.35 if key == "leg_length" else 1))
                pics[v, y] = s.shot(y, z, wide, (size[0], height), hide).copy()
                if not v: line[y] = outline(s.inside())
        row = []
        for v, t in ((-1, f"{x.name} −1  {x.minus}"), (0, "元の形"), (1, f"＋1  {x.plus}")): q = np.concatenate([np.where(line[y][..., None] & (v != 0), np.uint8([232, 40, 60]), pics[v, y]).astype(np.uint8) for y in yaws], 1); row += [np.concatenate([bar(t, q.shape[1]), q]), np.full((q.shape[0] + 44, 8, 3), 255, np.uint8)]
        R += [np.concatenate(row[:-1], 1), np.full((10, sum(c.shape[1] for c in row[:-1]), 3), 255, np.uint8)]
    s.put({})
    return dest.save(np.concatenate(R[:-1]))


def around(s, values, out, size=(330, 500), step=45):
    """値を当てた人物と元の形を、上下に並べて一周する（襟から足もとまで）。赤い線は元の形の輪郭"""
    dest = out if isinstance(out, _Figure) else _Figure(out)
    top, low = s.body.neck + .035, -.04; z, wide = (top + low) / 2 * s.scale, (top - low) * s.scale; Y = range(0, 360, step); line, r, R = {}, None, []
    for v, t in (({}, "元の形"), (values, "・".join(f"{M.BY_NAME[n].name} {x:+g}" for n, x in values.items()) or "今の値（全部 0）")):
        r = s.put(v) or r; q = []
        for y in Y:
            frame = s.shot(y, z, wide, size, ("羽と飾り", "髪"))
            if y not in line:
                q.append(frame.copy())
                line[y] = outline(s.inside())
            else:
                q.append(np.where(line[y][..., None], np.uint8([232, 40, 60]), frame).astype(np.uint8))
        q = np.concatenate(q, 1); R += [bar(t, q.shape[1]), q]
    s.put({})
    return dest.save(np.concatenate(R)), r


def _glb_output(path):
    from ..export import GlbOutput
    if Path(path).suffix.lower() == ".json":
        raise ValueError(f"作品の設定ファイル名に体型を出力できません。.glb を指定してください（{path}）")
    return GlbOutput(path)


def glb(b, path, scale, values, sliders=False, mode="standard", *, output=None):
    """GLB へ。scale は、値を当てる前の人物の倍率（身長の設定 ÷ 休止の高さ）。sliders=False は値を焼き込んだ形。True は元の形に、つまみを Morph.<名前>.plus／minus のモーフとして入れる。
    モーフだけでは骨の休止の位置が動かないので、骨の移動を extras.haloMorph に入れる：重み×移動を、節の位置（親からの差）と逆バインド行列の両方に足すと、エンジンと同じ形になる"""
    from .. import export
    if output is None:
        output = _glb_output(path)
    w = export.ExportWriter()
    if not sliders:
        tall = b.height
        applied = M.apply(b, values)
        r = export.glb(path, b, scale * tall / b.height, mode=mode, writer=w)
        output.save(w)
        return dict(r, 焼き込んだ値=(applied or {}).get("used", {}))
    q = M.Live(b)
    r = export.glb(path, b, scale, mode=mode, writer=w)
    def yz(v):
        return (np.asarray(v)[..., [1, 2, 0]] * scale).round(7).tolist()
    w.j["extras"]["haloMorph"] = dict(units="m", note="weight * offset を、骨の世界の休止位置に足す。節の translation は親との差、inverseBindMatrices は新しい休止位置から作り直す。leg_length を使うときは、全体を height / (height + Head の移動の y) 倍すると身長が保たれる", sliders={f"Morph.{k}.{'plus' if g > 0 else 'minus'}": dict(name=M.BY_NAME[k].name, weight=[0, 1], joints={n: yz(d) for n, d in zip(b.rig.names, dH) if np.abs(d).max() > 1e-6}) for (k, g), (dH, _) in q.move.items()}, limits={n: list(v) for n, v in M.MOST.items()}, height=round(b.height * scale, 5))
    output.save(w)
    return dict(r, モーフ=len(q.move))


def table(folder):
    q = M.load(folder); return [dict(名前=s.name, 英語=s.key, 今の値=q.get(s.key, 0.), マイナス=s.minus, プラス=s.plus) for s in M.SLIDERS]


def command(a):
    output = _glb_output(a.glb) if a.glb else None
    folder = N.folder_of(a.project); t = time.time(); r = {}
    from ..portable import _path_key
    chart = _Figure(a.out or folder / "parts" / "体型のつまみ.png", folder) if a.sheet is not None else None
    turn = _Figure(a.out if a.out and chart is None else folder / "parts" / "体型_一周.png", folder) if a.look else None
    paths = [Path(_path_key(item.path)) for item in (output, chart, turn) if item]
    if paths:
        # 未作成のファイル名が他の出力先の親になっていれば、設定を変える前に止める。
        paths.append(Path(_path_key(folder / M.FILE)))
        files = set(paths)
        if len(files) != len(paths) or any(files.intersection(p.parents) for p in files):
            raise ValueError("GLB・並べ図・一周の図・体型設定には別々の保存先を指定してください")
    if chart:
        keys = [_resolve_morph_name(n) if (n in M.BY_NAME or n in MORPH_ZH_TO_KEY) else M.read({n: 0}) for n in a.sheet] or [x.key for x in M.SLIDERS]
    if a.reset and not a.set: M.save(folder, {}); r["値"] = {}
    if a.reset and not a.set and (_is_en() or _is_zh()): r["values"] = {}
    if a.set:
        new = {}
        for x in a.set:
            n, eq, v = x.partition("=")
            n = _resolve_morph_name(n)
            if n in new:
                raise ValueError(_t(f"体型のつまみ「{n}」が2回書かれています", f"Morph slider '{n}' specified twice", f"体型滑块「{n}」重复指定"))
            try: new[n] = float(v)
            except ValueError: raise ValueError(_t(f"--set は 名前=値 で書いてください（例 腰幅=0.4。今は {x!r}）", f"--set expects name=value (e.g. hips=0.4, got {x!r})", f"--set 需要 名称=数值 格式（例：腰围=0.4，当前为 {x!r}）")) from None
        q = M.save(folder, new, merge=not a.reset)
        r["値"] = {M.BY_NAME[k].name: v for k, v in q.items()}
        r["ファイル"] = str(folder / M.FILE) if q else None
        if _is_en() or _is_zh():
            r["values"] = dict(q)
        if q:      # 重なって上限を超えた所があれば、ここで知らせる
            _, spec, b = person(folder, False); k = M.Work(b); f = M.Mix(k.body, q); r["実際に掛ける値"] = {M.BY_NAME[k_].name: round(v, 3) for k_, v in f.used.items()}; r["重なりすぎて弱めた部位"] = f.weak; r["肌の動き_mm"] = round(float(np.linalg.norm(k.ride(f, b.face), axis=1).max()) * 1000, 1)
            if _is_en() or _is_zh():
                r["effective_values"] = {k_: round(v, 3) for k_, v in f.used.items()}
                r["clamped_parts"] = f.weak
                r["skin_move_mm"] = r["肌の動き_mm"]
            if "leg_length" in q: up = float(f.F[[x.key for x, _ in f.F].index("leg_length")][0].arm["L"][2] * abs(f.used["leg_length"])); face = b.height - float(np.asarray(b.landmarks["chin"])[2]); r["頭身"] = {"元": round(b.height / face, 2), "今": round((b.height + up) / face, 2)}; r["身長_m"] = spec["character"]["body"]["height"]      # 身長は設定のまま
    if a.glb:
        _, spec, b = person(folder)
        r["glb"] = glb(b, a.glb, spec["character"]["body"]["height"] / b.height,
                       M.load(folder), a.sliders, a.mode, output=output)
    if a.sheet is not None or a.look:
        s = View(folder)
        if chart:
            r["並べ図"] = sheet(s, keys, chart)
        if turn:
            r["一周"], q = around(s, M.load(folder), turn)
            r["当てた記録"] = q
    if not r:
        r = dict(つまみ=table(folder), 値のファイル=str(folder / M.FILE))
        if _is_en() or _is_zh():
            q_cur = M.load(folder)
            r["sliders"] = [
                dict(
                    key=s.key,
                    name=MORPH_LABELS_ZH.get(s.key, s.name) if _is_zh() else s.name,
                    value=q_cur.get(s.key, 0.),
                    minus=s.minus,
                    plus=s.plus,
                )
                for s in M.SLIDERS
            ]
            r["values"] = dict(q_cur)
    return dict(r, 秒=round(time.time() - t, 1))


def register(p):
    p.add_argument("project", help=_t("作品のフォルダ", "Project folder"))
    p.add_argument("--set", nargs="+", metavar="KEY=VAL", help=_t("つまみの値（−1〜1、0 で元の形）。morph.json に書く", "Set slider values (-1..1, 0 resets). Writes morph.json"))
    p.add_argument("--reset", action="store_true", help=_t("全部 0 に戻す", "Reset all sliders to 0 (remove morph.json)"))
    p.add_argument("--look", action="store_true", help=_t("今の値の人物を、元の形と並べて一周見る", "Render turnaround comparing current morph vs base"))
    p.add_argument("--sheet", nargs="*", metavar="NAME", help=_t("つまみごとに −1・元の形・＋1 を並べた図（省くと全部）", "Render -1 / base / +1 sheet for sliders (all if omitted)"))
    p.add_argument("--glb", metavar="FILE", help=_t("GLB に書き出す", "Export character to GLB"))
    p.add_argument("--sliders", action="store_true", help=_t("GLB に、つまみをモーフとして入れる", "Embed all morph sliders as blendshapes in GLB"))
    p.add_argument("--mode", default="standard", choices=("standard", "replay"), help=_t("GLB の種類（既定は外部のソフト向け）", "GLB mode (default: standard for external tools)"))
    p.add_argument("--out", help=_t("図の書き出し先", "Output path for rendered sheet/turnaround PNG"))
