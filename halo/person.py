# Copyright (c) 2026 Lida
"""設計値と作品のフォルダから、人物を組み上げる所。場面・検査・見比べ・書き出しは、必ずここを通る。

    b, made = person.build(spec["character"], folder)       # b は core.base.Base。made は組み立ての記録

組む順番：素体 → 面（faces.json）→ 体の形（form.json、手順ごと）→ 足先（outline.json の foot）→ かかと（shoes.json）→ 体の線（outline.json）→ お尻の輪（同 rings）→ 付け根の線（同 crease）→ 腰を留める（同 steady）→ 直し（edits.json）→ 服（models/*.json、ファイルごと）
→ 服の仕上げ → 服の直し → 揺れの骨 → 服の面を減らす（models の thin）→ 髪（hair.json）→ 飾り（deco.json）→ 体の比率（form.json の figure）→ 掃除（どの作品にも）→ 開いた内もも（outline.json の straddle）→ 網目の直し（mesh.json）→ 曲げ崩れの直し（bends.json）→ 曲げたひざ（outline.json の knee）→ 曲げたひじ（同 elbow）→ 股の肉（同 hip）→ 股の陰影（同 steady）→ 表情の崩れの直し（expressions.json）→ 体型のつまみ（morph.json）

段ごとの結果を残すので、2度目からは変わった段より後だけを計算する（halo/core/stages.py）。edits.json も faces.json の model_edits も無い作品では、
体の形〜服の直しを行わない（前からの決まり）。"""
import json
from pathlib import Path
import numpy as np
from .core.stages import Chain


def _body(c, shade):
    def fn(s):
        from .face import makeup
        from .make import character
        s["b"] = character.build(c, shade=shade)       # 処理の中の使い回しで飛ばした分の依存は、core/cache.py が足す
        makeup.settle(s["b"])
    return fn


def home(c, folder):
    """人物の形のファイル（form.json・models/ など）を読むフォルダ。character.from で呼んだ人物は、呼び先の作品"""
    return Path((c or {}).get("from") or folder)


def chain(c, folder, *, shade=True, partial=False, edits=True, ops=..., upto=None):
    """人物を組む段の列。c は spec.normalize の character。partial 髪・服・飾りを外した組み立て、edits=False 素体と面だけ、ops 直しの一覧（省くと edits.json）、
    upto ここまで（"かかと"・"服の直し" など、段の名前）"""
    from . import carry, edit
    folder = home(c, folder).resolve(); c = {k: v for k, v in c.items() if k != "from"}; there = lambda *n: [(folder / x).exists() for x in n]; q = Chain("人物", [c, bool(shade)], folder); q.add("素体", _body(c, shade))
    q.add("面", lambda s: carry.apply(s["b"], folder, partial), [bool(partial), there("faces.json")])
    if not edits: return q
    ops = edit.saved_ops(folder) if ops is ... else ops
    from .body import loops, outline
    loop = loops.load(folder); line = outline.load(folder)      # outline.json（halo bodyfit が作る体の線）。無い作品には、段を足さない
    late = ("knee", "elbow", "rings", "crease", "straddle", "steady", "hip", "armpit", "heel"); knee, elbow, rings, crease, straddle, steady, hip, armpit, q.heel = ((line or {}).get(k) for k in late); line = {k: v for k, v in (line or {}).items() if k not in late} or None      # late は、体の線とは別の段で当てる
    def groin():
        if rings is not None: q.add("お尻の輪", _seat(rings), rings)
        if crease is not None: q.add("付け根の線", _crease(crease, getattr(q, "figure", None)), [crease, getattr(q, "figure", None)])      # 形は、比率まで済んだ仕上がりの体で決める
        if steady is not None: q.add("腰を留める", _pin(steady), steady)
    if ops is not None or carry.instructions(folder)[1]:
        _shape(q, folder, there, line); line and q.add("体の線", _outline(line), line); groin(); q.add("直し", lambda s: edit.apply(s["b"], ops or []), json.loads(edit.serialized(ops or [])))
        if knee is not None: q.add("皿の輪", *_plate(knee))      # 点が増えると edits.json のならし方が変わるので、直しの後。服を着せる前
        if loop: q.add("網目の輪", _loops(loop), loop)      # loops.json（halo loops）。胸・おへそ・肩・わきの網目。無い作品には、段を足さない
        if there("shoes.json", "models") != [False, False] or carry.instructions(folder)[1]:
            if knee is not None or elbow is not None or armpit is not None: q.add("肌の面", _skin)      # 服で隠した所の肌の面は外れるので、曲げた形を解くために覚えておく
            _wear(q, folder, there, ops or [])
    elif line or rings is not None or crease is not None or steady is not None or q.heel is not None: _foot(q, line); q.heel is not None and q.add("かかとの丸み", _heel(q.heel), q.heel); line and q.add("体の線", _outline(line), line); groin()
    if knee is not None and "皿の輪" not in [x[0] for x in q.steps]: q.add("皿の輪", *_plate(knee))
    if loop and "網目の輪" not in [x[0] for x in q.steps]: q.add("網目の輪", _loops(loop), loop)
    q.add("揺れ", _sway(folder), there("models"))
    from .sew import thin
    if fewer := thin.read(folder): q.add("服の面", _thin(fewer, elbow is not None), fewer if elbow is None else [fewer, "ひじを残す"])      # models/*.json の thin。書いていない作品には、段を足さない
    q.add("髪", _hair(folder, partial), [bool(partial), there("hair.json")]); q.add("飾り", _deco(folder, partial), [bool(partial), there("deco.json")]); q.add("比率", _figure(getattr(q, "figure", None)), getattr(q, "figure", None))
    from . import bends, expressions, mesh
    q.add("掃除", _clean)      # 重複した点・面積0の面・5本以上の骨。絵が変わらない物だけなので、書かなくても当てる
    if straddle is not None: q.add("開いた内もも", _straddle(straddle), straddle)      # 比率で ももの太さが変わった後の形から解く。網目と曲げの直しは、この形を見て作る
    if steady is not None: q.add("布の腰", _belt(steady), steady)      # 肌に沿う布も、腰の後ろを骨盤に留める。曲げの直しは、留めた形を見て作る
    if net := mesh.load(folder): q.add("網目", _mesh(net), net)      # mesh.json（立ち姿の網目の直し）。無い作品には、段を足さない
    if fixes := bends.load(folder): q.add("曲げ", _bends(fixes), fixes)      # bends.json（曲げ崩れの直し）。無い作品には、段を足さない
    if knee is not None: q.add("ひざ", _knee(knee), knee)      # 曲げた形と陰影の向きは、比率と曲げの直しが終わった形から解く。先に作ると、後の段で形が変わった分だけ影が乱れる
    if elbow is not None: q.add("ひじ", _elbow(elbow), elbow)      # 手袋などの服も一緒に作り直すので、服の直しがすべて終わった後
    if armpit is not None: q.add("わき", _armpit(armpit), armpit)      # 腕を前へ深く回した姿のわき。服で隠れた肌は服と同じ動きに留めるので、服を着せて直した後
    if hip is not None: q.add("股の肉", _flesh(hip), hip)      # 股の曲がり方を、骨盤・ももの骨・肉の模型で解き直す（hip_bend.py）。前の段までの股の補正は、ももの下の方だけに残る
    if steady is not None: q.add("股の陰影", _light(steady), steady)      # 曲げの補正が全部決まった形から、向きだけを解き直す
    from .sew import sway
    if tidy := [[w, {k: x[k] for k in ("apart", "pin") if x.get(k)}] for w, x in sway.read(folder) if isinstance(x, dict) and (x.get("apart") or x.get("pin"))]: q.add("揺れの仕上げ", lambda s: sway.settle(s["b"], folder), tidy)      # models/*.json の sway の apart・pin。書いていない作品には、段を足さない
    if faces := expressions.load(folder): q.add("表情", _moods(faces), faces)      # expressions.json（表情の崩れの直し）。無い作品には、段を足さない
    from .body import morph
    if body := morph.load(folder): q.add("体型", _morph(body), body)      # morph.json（体型のつまみ）。無い作品・全部 0 の作品には、段を足さない。網目と曲げの直しは、直す場所を元の体の位置で覚えているので、その後に当てる（先に脚の長さや肩幅を変えると、指や袖の直しが外れる）
    if upto is not None:
        names = [x[0] for x in q.steps]
        if upto not in names: raise ValueError(f"人物の段 {upto} がありません（{'・'.join(names)}）")
        del q.steps[names.index(upto) + 1:]
    return q


def _shape(q, folder, there, line=None):
    """体の形。form.json の手順を1つずつ別の段にする"""
    from .body import form
    f = folder / "form.json"; L = json.loads(f.read_text("utf8")) if f.exists() else None
    if L is not None:
        form.validate(L); kinds = [next(iter(x)) for x in L]
        q.add("形の用意", lambda s: s.update(keep=form.begin(s["b"], L)), ["refine" in x for x in L if "refine" in x][:1])
        for i, x in enumerate(L):
            if kinds[i] == "figure": q.figure = x["figure"]; continue      # 服と髪まで付いた最後に当てる。ここの段に入れると、比率を直すたびに服から組み直しになる
            q.add(f"形 {i} {kinds[i]}", lambda s, x=x: form.step(s["b"], x, folder, s["keep"]), [kinds[i], x])
        q.add("形の仕上げ", lambda s: form.end(s["b"], L, s.pop("keep")), sorted(set(kinds)))
    heel = getattr(q, "heel", None)
    def heels(s):
        from . import edit
        from .body import heel as made
        was = made.keep(s["b"]) if heel is not None else None; s["shoes"] = edit.heeled(s["b"], folder)
        if was is not None: made.apply(s["b"], was, heel)      # 足首を伸ばした姿のかかとは、上げる前の素足の丸みへ戻す
        if getattr(s["b"], "foot_made", None):      # 作り直した足（foot の shape）。上げた角度の形と、曲げた形の補正を作る
            from .body import foot_bend
            foot_bend.settle(s["b"])
    _foot(q, line); q.add("かかと", heels, there("shoes.json") if heel is None else [there("shoes.json"), heel])


def _wear(q, folder, there, ops):
    """服。models/*.json のファイルごとに別の段にする"""
    from . import carry, edit
    from .sew import fit
    fits = fit.written(folder)
    def own(s):
        def add(p): s["b"].parts[p.name] = p; s["made"].append(p.name)
        return add
    def begin(s): s["made"] = []; s["work"] = edit.parts_begin(s["b"], folder, s["shoes"], fits)
    q.add("服の用意", begin, [list(x) for x in fits])
    for f in sorted((folder / "models").glob("*.json")): q.add(f"服 {f.name}", lambda s, f=f: edit.parts_file(s["b"], f, s["work"], own(s)), [f.name, there("sew.json", "body.json")])
    q.add("服の仕上げ", lambda s: edit.parts_end(s["b"], s.pop("work"), own(s))); q.add("服の直し", lambda s: edit.own_edits(s["b"], ops, s["made"]), json.loads(edit.serialized(ops)))


def _sway(folder):
    def fn(s):
        from .sew import sway
        sway.attach(s["b"], folder)
    return fn


def _thin(q, elbows=False):
    def fn(s):
        from .sew import thin
        from .body import elbow
        held = elbow.hold(s["b"]) if elbows else []
        s["b"].thinned = thin.apply(s["b"], q, s.get("made", [])); elbow.release(s["b"], held)
    return fn


def _hair(folder, partial):
    def fn(s):
        from .hair import scene
        scene.attach(s["b"], folder, partial)
    return fn


def _deco(folder, partial):
    def fn(s):
        from .deco import scene
        scene.attach(s["b"], folder, partial)
    return fn


def _figure(v):
    def fn(s):
        if v is not None: s["b"].figure = v
        if getattr(s["b"], "figure", None):
            from .body import figure
            figure.apply(s["b"])
    return fn


def _foot(q, line):
    """足先の形（outline.json の foot）。かかとを上げる前の素足へ当てる"""
    if not line or "foot" not in line: return
    def fn(s):
        from .body import foot_form
        foot_form.apply(s["b"], line["foot"])
    q.add("足先", fn, line["foot"])


def _skin(s): s["b"].skin_T = np.array(s["b"].face.T)


def _ring(s):
    from .body import kneecap
    kneecap.ring(s["b"])


def _plate(q):
    """皿の輪の段。auto なら、ひざを作り直せない素体では何もしない"""
    def fn(s):
        from .body import kneecap
        if kneecap.fits(s["b"]): kneecap.ring(s["b"])
    return (fn, ["使えない素体では飛ばす"]) if q.get("auto") else (_ring,)


def _knee(q):
    def fn(s):
        from .body import kneecap
        if q.get("auto"): from .joints import settle; s["b"] = settle(s["b"], "ひざ", q)      # halo new が入れた設定。悪くなる服では元のまま
        else: kneecap.apply(s["b"], q)
    return fn


def _elbow(q):
    def fn(s):
        from .body import elbow
        if q.get("auto"): from .joints import settle; s["b"] = settle(s["b"], "ひじ", q)
        else: elbow.apply(s["b"], q)
    return fn


def _loops(q):
    def fn(s):
        from .body import loops
        loops.apply(s["b"], q)
    return fn


def _seat(q):
    def fn(s):
        from .body import seat_rings
        seat_rings.apply(s["b"], q)
    return fn


def _crease(q, figure):
    def fn(s):
        from .body import crease
        crease.apply(s["b"], q, figure)
    return fn


def _pin(q):
    def fn(s):
        from .body import steady
        steady.pin(s["b"], q)
    return fn


def _belt(q):
    def fn(s):
        from .body import steady
        steady.cloth(s["b"], q)
    return fn


def _armpit(q):
    def fn(s):
        from .body import armpit
        armpit.apply(s["b"], q)
    return fn


def _heel(q):
    def fn(s):
        from .body import heel
        heel.apply(s["b"], heel.keep(s["b"]), q)
    return fn


def _flesh(q):
    def fn(s):
        from .body import hip_bend
        hip_bend.apply(s["b"], q)
    return fn


def _light(q):
    def fn(s):
        from .body import steady
        steady.light(s["b"], q)
    return fn


def _straddle(q):
    def fn(s):
        from .body import straddle
        straddle.apply(s["b"], q)
    return fn


def _outline(line):
    def fn(s):
        from .body import outline
        outline.apply(s["b"], line)
    return fn


def _morph(values):
    def fn(s):
        from .body import morph
        morph.apply(s["b"], values)
    return fn


def _clean(s):
    from .mesh.clean import clean
    clean(s["b"])


def _mesh(ops):
    def fn(s):
        from .mesh import fix
        fix.apply(s["b"], ops)
    return fn


def _bends(ops):
    def fn(s):
        from .bends import mend
        mend.apply(s["b"], ops)
    return fn


def _moods(ops):
    def fn(s):
        from .expressions import mend
        mend.apply(s["b"], ops)
    return fn


def build(c, folder, *, cached=True, **k):
    """人物を組む → (Base, 記録)。記録：used 使った段、ran 計算した段、seconds 秒、made 足した服の名前、shoes 靴の設計"""
    q = chain(c, folder, **k); s = q.run(cached=cached); r = dict(q.report, made=s.get("made", []), shoes=s.get("shoes")); from .core import cache
    cache.CACHE.last["person"] = dict(q.report)
    if cached and not (k.get("upto") or k.get("partial")) and k.get("edits", True):      # 最後まで組んだ人物だけを控える。次に1か所だけ直したとき、速報の図の元にする
        from . import quick
        quick.note(q)
    if "素体" not in q.report["ran"]: cache.CACHE.last["character"] = dict.fromkeys(("base", "outfit", "hair", "decor", "shade"), "hit")      # 保存した人物を使ったので、character.build は動いていない
    return s["b"], r


def unlit(b):
    """陰影のためだけに足した部品（影の代理・鼻の印）を外す。形の検査や、部品の一覧に使う"""
    for n in [n for n, p in b.parts.items() if n in getattr(b, "helpers", ()) and (n == "鼻の印" or not any(m.visible for m in p.mats))]: del b.parts[n]
    return b


def _until_worn(c, folder, ops, partial):
    """服の仕上げまでの段。服が無い作品では None"""
    q = chain(c, folder, ops=ops, partial=partial); names = [x[0] for x in q.steps]
    if "服の仕上げ" not in names: return None
    del q.steps[names.index("服の仕上げ") + 1:]; return q


def worn(c, folder, ops, partial=False):
    """dressed が、計算せずに保存した物だけで済むか"""
    q = _until_worn(c, folder, ops, partial); return q is None or q.ready()


def dressed(b, c, folder, ops, partial=False):
    """体の形と直しまで当てた人物 b に、服を着せた結果を写す → 足す部品の列（登録は呼ぶ側）。服が無い作品では空。着せると無くなる部品（靴の中の足の爪）は、b から外す"""
    q = _until_worn(c, folder, ops, partial)
    if q is None: return []
    s = q.run(); a = s["b"]
    for n in [n for n in b.parts if n not in a.parts]: del b.parts[n]
    for n, p in b.parts.items():      # 着せると変わるのは、服の下の肌。材質は、場面が受け取った物を使う
        x = a.parts[n]
        if len(x.V) == len(p.V) and x.T.shape == p.T.shape and np.array_equal(x.V, p.V) and np.array_equal(x.T, p.T): continue
        mats = p.mats; vars(p).update(vars(x)); p.mats = mats if len(mats) == len(x.mats) else x.mats
    b.helpers, b.notes = a.helpers, a.notes; return [a.parts[n] for n in s["made"]]
