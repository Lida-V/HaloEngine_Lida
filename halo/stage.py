# Copyright (c) 2026 Lida
"""設計値から場面を組み立て、静止画・確認図・動画にする。各担当の機能をつなぐ所。"""
import copy, inspect, time
from pathlib import Path
import numpy as np
from . import film, move, person, spec as S, world as W
from .core import cache
from .core.geom import *
from .core.render import Renderer, look_at, orbit, ortho, perspective, save
from .deco import scene as deco
from .make.wing import flap
from .shade import fabric, nose
from .world import footsteps
REST = {"type": "idle"}


def with_look(name, look): return dict(look, preset=name)


def ground_color(w):
    """人物の足元の地面の平均の色（夜の色を掛ける前）。照り返しに使う"""
    p = next((p for p in w.parts if p.name == "world.ground"), None)
    if p is None or p.col is None: return None
    i = np.hypot(p.V[:, 0], p.V[:, 1]) < 6; return p.col[i, :3].mean(0) / np.maximum(w.tint, .05) if i.any() else None


def _world_asset_paths(w, folder):
    """world.items 内の asset ファイルを解決して返す（更新時刻ハッシュ用）"""
    from .world.models import asset_path
    out = [asset_path(it.get("file"), folder) for it in w.get("items", ()) if it.get("type") == "asset"]
    models = {p for p in out if p.suffix.lower() == ".json"}
    if models:
        from .poly import baked_paths
        out.append(Path(__file__).parent / "poly.py")
        for model in sorted(models):
            out.extend(baked_paths(model))
    return out


def _build_world(w, folder):
    """world.build() を安全な段階キャッシュ経由で呼ぶ"""
    if not cache.enabled():
        return W.build(w, folder)
    world_py = sorted((Path(__file__).parent / "world").glob("*.py"))
    deps = [*world_py, Path(__file__).parent / "core/geom.py", Path(__file__).parent / "spec.py", *_world_asset_paths(w, folder)]
    if "surfaces" in w: deps.append(Path(__file__).parent / "shade/solid.py")
    key = cache.digest("world.build", w, str(Path(folder).resolve()), cache.stamp_files(deps))
    hit = cache.CACHE.get("world.build", key)
    if hit is not None:
        cache.CACHE.last["world"] = "hit"
        return hit
    cache.CACHE.last["world"] = "miss"
    built = W.build(w, folder)
    return cache.CACHE.put("world.build", key, built)


def _supports_actor_pos(frame_fn):
    """Renderer.frame が actor_pos 引数を受け入れるか調べる"""
    try:
        params = inspect.signature(frame_fn).parameters
        return "actor_pos" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def _angle_fix(look):
    """写実モードで angle_fix 未指定なら 0.0、それ以外は既定 1.0 を返す"""
    v = look.get("angle_fix")
    if v is not None: return float(v)
    return 0.0 if look.get("preset") == "real" else 1.0


def _pick_kwargs(fn, **candidates):
    """fn が受け付けるキーワード引数だけを返す（段階整合用）"""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {k: v for k, v in candidates.items() if v is not None}
    return {k: v for k, v in candidates.items() if k in params and v is not None}


def _floor_series(s, shots, fr):
    """カットごとの立ち位置から、全コマの床高さ (F,)（世界 m）を作る"""
    out = np.zeros(fr[-1][0] + fr[-1][1], float)
    for q, (a, n) in zip(shots, fr):
        xy = q.get("place", (0, 0))[:2]
        out[a:a + n] = s.height(*xy)
    return out


KEEP = None     # 単体のアプリ（halo/package）だけが使う。組み立て終えた人物の受け渡し（load(folder) → 人物か None、save(folder, 人物)）


class Stage:
    """spec: spec.normalize の結果。folder: 素材の相対パスの元。world=False で背景を作らない（確認図用）"""
    def __init__(s, spec, folder=".", world=True, *, plan_only=False, partial=False, texture_max=0, split_scenery=False, defer_edits=False, model_target='film', shade=True, detail=None):
        if not shade and not plan_only:
            raise ValueError("人物の陰影を省けるのは計算だけのときです")
        t = time.time(); s.spec, s.folder = spec, Path(folder); s.actor = person.home(spec["character"], s.folder)      # actor：人物の形のファイルがある所
        from . import lighting
        s.lighting = lighting.load(s.folder, spec)
        from .world import climate
        s.climate = climate.load(s.folder) if world else None        # R25 時刻・天候・季節
        from . import modifiers
        s.conversions = {}
        recipes = modifiers.recipes(s.folder, s.actor) if model_target is not None and not defer_edits else {}
        s.fit_parts, s.trimmed = [], []
        if spec["character"] and not defer_edits:
            from .edit import saved_ops
            ops = saved_ops(s.actor)
        s.world = _build_world(s.climate.world(spec["world"]) if s.climate else spec["world"], s.folder) if world else None; s.sky = s.world.sky if world else S.normalize({})["world"]["sky"]; s.look = spec["look"]; s.height = (lambda x, y: float(np.asarray(s.world.height(x, y)))) if world else (lambda x, y: 0.)
        if world and recipes.get("world"):
            modifiers.scene(s.world, recipes["world"], model_target, s.conversions)
        if s.climate and s.world and getattr(s.world, "fluid", None) is not None and hasattr(s.world.fluid, "set_climate"):
            s.world.fluid.set_climate(s.climate)
        made = KEEP.load(s.folder) if KEEP and spec["character"] and model_target == "game" else None
        s.base, s.person = made, None
        if spec["character"] and made is None:      # 素体から髪・飾り・体の比率まで。defer_edits は、直しを当てる前の形（True 素体と面だけ、"体の形" 体の形まで）を渡す
            part = dict(edits=False) if defer_edits is True else dict(ops=[], upto="かかと") if defer_edits else dict(ops=ops)
            s.base, s.person = person.build(spec["character"], s.folder, shade=shade, partial=partial, cached=KEEP is None, **part)
        s.R = None if plan_only else Renderer(); s.scale = 1.; s._cleared = False
        if s.R is not None:
            s.R.texture_max = texture_max
            if s.lighting and "materials" in s.lighting:
                s.R.optical_materials=s.lighting["materials"]
        if s.base:
            if not defer_edits and made is None:
                if model_target is not None:
                    from .cloth_lining import adopt
                    s.trimmed = adopt(s.base, recipes.get("parts"))     # 素体の trim.npz：採用済みの裏地
                if recipes.get("parts"):
                    modifiers.character(s.base, recipes["parts"], model_target, s.conversions, partial)
                    if model_target=="film":
                        s.fit_parts = [n for n,r in recipes["parts"].items()
                                       if r.get("fit_skin") and n in s.base.parts]
            if made is None and model_target is not None and not defer_edits:
                from .slim import use
                s.detail = use.basic(s.base, s.folder, s.actor, detail)      # slim.json のある作品は、ふだんは軽い人物を使う。detail="元" で元の人物
            if KEEP and made is None and model_target == "game": KEEP.save(s.folder, s.base)
            s.rig = s.base.rig; s.marks = film.marks(s.base); s.scale = spec["character"]["body"]["height"] / s.base.height; s.root = np.eye(4); s.root[:3, :3] = s.scale * np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]])
            if (spec.get("physics") or {}).get("ipc") and not defer_edits:
                from .move.contact import prepare_lining
                prepare_lining(s.base,s.scale)
            if plan_only: return  # 人物GLBでも映像と共通の姿勢・表情を解く。描画器には送らない
            if world: s._light()
            marks = s.base.landmarks
            if "head_center" in marks and "chin" in marks:
                s.R.face_fill_head = (s.rig.i["Head"], np.linalg.norm(np.subtract(marks["chin"], marks["head_center"])))
            f = s.base.face; h = f.W["Head"][f.T].mean(1); n = np.maximum(np.bincount(f.mat, minlength=len(f.mats)), 1)
            for m, w in zip(f.mats, np.bincount(f.mat, h, len(f.mats)) / n): m.receive = s.look["face_shadow"] if w > .8 else 1.
            for m in s.base.parts["Cheek.Blush"].mats if "Cheek.Blush" in s.base.parts else (): m.receive = s.look["face_shadow"]      # 頬の赤みは顔の肌に重ねる面なので、影の濃さもそろえる
            fabric.apply(s.base, spec["character"]["outfit"], spec["character"].get("surfaces"))
            if s.look["preset"] == "toon":
                from .shade import luster
                shine = luster.read(s.folder, s.actor)
                if shine: luster.wear(s.base, shine, inplace=True)      # つやを重ねるアニメ塗り
            if s.lighting and s.lighting.get("rim_materials"):
                roles=s.lighting["rim_materials"]
                mats=[m for p in s.base.parts.values() for m in p.mats if m.role in lighting.ROLES]
                missing=set(roles)-{m.name for m in mats}
                if missing: lighting.fail("rim_materials","人物の対象材質がありません "+", ".join(sorted(missing)))
                for m in mats:
                    if m.name in roles: m.rim_role=roles[m.name]
            for p in s.base.parts.values(): s.R.add(p, s.rig.i)
        if world and not plan_only:
            if s.world.tracked or any(hasattr(fn,"bounce") for _,fn in s.world._move):
                from .world.tracks import DiffuseObjects
                s.R.moving_light=DiffuseObjects(s.world)
            if s.base or any(p.wind is not None for p in s.world.parts):
                from .world.indirect import Shade
                s._dynamic_shade=s.R.dynamic_shade=Shade(s.world,s.rig if s.base else None,s.base)
            from .graphics import scenery
            for p in (scenery(s.world) if split_scenery else s.world.parts): s.R.add(p)
            for lod in getattr(s.world,"model_lods",{}).values(): lod.register(s.R)
        if not plan_only and world and s.lighting and s.lighting.get("materials"):
            missing=set(s.lighting["materials"])-{m.name for _,m in s.R.mat.values() if m.role not in ("flat","water")}
            if missing: lighting.fail("materials","対象の材質がありません "+", ".join(sorted(missing)))
        s.ground = ground_color(s.world) if world else None
        s.seconds = round(time.time() - t, 2)
    def _ensure_scene(s):
        if not s._cleared: return
        s.R.clear(); s.moving = None
        s.R.dynamic_shade=getattr(s,"_dynamic_shade",None)
        if s.base:
            for p in s.base.parts.values(): s.R.add(p, s.rig.i)
        if s.world:
            for p in s.world.parts: s.R.add(p)
            for lod in getattr(s.world,"model_lods",{}).values(): lod.register(s.R)
        s._cleared = False
    def _light(s):
        """夜は、ワールドと同じ割合で人物の色も暗くする（自分で光る物は除く）。目は見えるように半分だけ"""
        t = np.asarray(s.world.tint, float); s.dim = 1 - (1 - t) * .85
        if np.allclose(t, 1): return
        for m in {id(m): m for p in s.base.parts.values() for m in p.mats}.values():   # 材質は部品の間で共有しているので、1つにつき1回だけ
            if m.emit > 0: continue
            k = 1 - (1 - t) * (.5 if m.role == "flat" else .85); m.color = tuple(np.asarray(m.color[:3]) * k)
            if m.iris: m.iris = tuple(np.asarray(c) * k for c in m.iris)
    def roots(s, shots, fr):
        """カットごとに、立つ場所の地面の高さへ置く"""
        r = np.repeat(s.root[None], fr[-1][0] + fr[-1][1], 0)
        for q, (a, n) in zip(shots, fr): r[a:a + n, 2, 3] = s.height(*q.get("place", (0, 0))[:2])
        return r

    def plan(s, shots, fps, size):
        """カットの列から、全コマの姿勢・カメラ・表情・演出を決める"""
        if any("reframe" in (q.get("camera") or {}) for q in shots):
            from .film.reframe import placed
            shots = [placed(q) for q in shots]
        footsteps.reset(s.world)
        if getattr(s,"damage",None):
            s.damage.detach(s)
            s.damage = None
        P = Plan(); P.shots, P.fps, P.size = shots, fps, size; fr = film.shot_frames(shots, fps); F = P.F = fr[-1][0] + fr[-1][1]; P.report = {}; asp = size[0] / size[1]
        from .core import sim_policy
        P.sim_plan = dict(getattr(s, "sim_override", None) or sim_policy.runtime("film"))
        P.sim_plan["film_cache"] = dict(P.sim_plan["film_cache"])
        if not cache.enabled():
            P.sim_plan["film_cache"]["reuse_physics_bake"] = False
        P.impacts = [item | dict(t=a/fps+item.get("t",0)) for q,(a,_) in zip(shots,fr)
                     for item in q.get("vfx",[]) if "crater" in item or "demolition" in item]
        if P.impacts:
            from .vfx.terrain import bind
            s.damage = bind(s,P.impacts,plan=P)
        if s.base is None:
            A = {"face": np.zeros((1, 3)) + [0, 0, 1.4], "chest": np.zeros((1, 3)) + [0, 0, 1.2], "hips": np.zeros((1, 3)) + [0, 0, .9], "scale": 1.}; P.cams = film.cameras(shots, fps, {**A, "body": A["hips"]}, s.height, asp); P.root = np.repeat(np.eye(4)[None], F, 0); P.A = None; P.fx = film.track(shots, fps, P.cams, A); P.w = {}; return P
        P.root = s.roots(shots, fr); wind = s.spec["world"].get("wind"); wind = wind if wind and wind["speed"] > 0 else None
        mv_shots = [{k: v for k, v in q.items() if k != "look_at_camera"} for q in shots]
        # 映像はPCにかかわらず全コマを解く。自動設定では接触・揺れの精度を下げない。
        enabled = P.sim_plan["effective_mode"] != "off"
        settings = (s.spec.get("physics") or {}) if enabled else {}
        phys = {k:v for k,v in settings.items() if k not in ("ipc","ipc_gap_mm")}
        phys_custom = phys if (isinstance(phys, dict) and any(abs(float(v) - 1.0) > 1e-6 for v in phys.values())) else None
        floor_z = _floor_series(s, shots, fr)
        has_dict_physics = "physics" in inspect.signature(move.resway).parameters
        extra_solve = _pick_kwargs(move.solve, floor_z=floor_z)
        if phys_custom is not None and has_dict_physics:
            extra_solve["physics"] = dict(phys_custom, enabled=True)
        from .dance import form
        if not hasattr(s.rig, "_palms") and any(isinstance(x.get("motion"), dict) and x["motion"].get("form") for x in shots):
            form.grip.measure(s.rig, *move.shape.points(s.base, True))         # 拳を握る角度は、掌と指の厚みから決める
        if "physics" not in extra_solve and all(form.settled(x.get("motion")) for x in shots):
            extra_solve["physics"] = False      # 突き・蹴り・跳躍の型は、自分で重心と空中の道筋を解いてある。もう一度直すと蹴り足が下がる
        from .split_pose import motion_base
        body = motion_base(s.base)
        # 髪とスカートの揺れは、頭の向きを決めた後に1回だけ解く。
        resume = getattr(s, "motion_resume", None)
        def pose():
            return move.solve(s.rig, s.base.chains, mv_shots, fps, s.scale, wind=wind, base=body, do_sway=False, **extra_solve)
        m = resume.step("pose", s, body, fr, pose) if resume else pose()
        if getattr(s.base, "arms_out", 0): m.D, m.P = open_arms(s.rig, m.D, m.P, s.base.arms_out)
        if "Wing1.L" in s.rig.i and not getattr(s.base, "deco", None): m.D, m.P = flap(s.rig, m.D, m.P, fps, s.spec["character"]["wings"]["motion"])
        rig = s.rig; H = s.spec["character"]["body"]["height"]; mk = dict(marks=s.marks)
        A = film.anchors(rig, m.D, m.P, P.root, H, **mk); cams = film.cameras(shots, fps, A, s.height, asp); g = film.gaze(shots, fps, rig, m.D, m.P, P.root, cams, **mk)
        turned = max(np.abs(g["head_yaw"]).max(), np.abs(g["head_pitch"]).max()) > .05
        if turned:
            D, _ = film.turn_head(rig, m.D, m.P, g["head_yaw"], g["head_pitch"])
        extra_resway = _pick_kwargs(move.resway, floor_z=floor_z)
        if phys_custom is not None and has_dict_physics:
            extra_resway["physics"] = dict(phys_custom, enabled=True)
        sway_cache = None
        if P.sim_plan["film_cache"]["reuse_physics_bake"] and s.base.chains and not resume:
            from .move.sway import CutCache
            limit = min(128, P.sim_plan["vfx"]["cache_mb"] // 4) * 1024**2
            if getattr(getattr(s, "_sway_cache", None), "limit", None) != limit:
                s._sway_cache = CutCache(limit, persist=True)
            sway_cache = s._sway_cache
            before = sway_cache.hits, sway_cache.misses, sway_cache.disk_hits
            extra_resway["cut_cache"] = sway_cache
        else:
            s._sway_cache = None
        heading = D if turned else m.D
        def sway():
            return move.resway(rig, s.base.chains if enabled else [], m, heading, fps, s.scale, wind, base=body, **extra_resway)
        m = resume.step("sway", s, body, fr, sway, heading) if resume and enabled else sway()
        P.report = m.report
        if sway_cache is not None:
            P.sim_plan["film_cache"].update(hits=sway_cache.hits-before[0], misses=sway_cache.misses-before[1],
                                            disk_hits=sway_cache.disk_hits-before[2], bytes=sway_cache.size)
        # 手を、揺れないスカートの布の外へ。踊りは拍と決めの時刻に合わせた腕なので動かさない（開く間に、決めが数コマ遅れる）
        from .bends import arms; dances = [isinstance(x.get("motion"), dict) and x["motion"].get("type") == "dance" for x in shots]; fixed = [True if on else (m.props[k] if len(m.props) else None) for k, on in enumerate(dances)]
        m.D, m.P, opened = arms.clear(s.base, m.D, m.P, fr and [(a, a + n) for a, n in fr], fps, fixed)
        if opened: P.report = m.report = {**m.report, "sway": {**(m.report.get("sway") or {}), "arm_clearance": opened}}
        from . import drawn
        if type(s) in (Stage, drawn.Stage):      # 手首と指の自動の演技。手を自分で決める場面（運搬・日常動作・戦闘）には足さない
            from .acting import hands
            m.D, m.P, made = hands.live(s.base, m.D, m.P, shots, fr, fps, s.scale, m.props, m.balls)
            P.free = made.pop("free", None)
            P.report = m.report = {**m.report, "hands": made}
        m.D, m.P = deco.move(s.base, m.D, m.P, shots, fr, fps)      # 羽の開閉。揺れの解き直しは知らない骨の動きを捨てるので、その後に入れる
        P.props, P.motion_series = m.props, m.series  # 制作検査用。時間演出前のカット別データ
        P.balls, P.ball_cuts, P.solved = m.balls, [(a, a + n) for a, n in fr], m
        x = film.clock(shots, fps); P.motion_clock = x; resampled = np.abs(x - np.arange(F)).max() > 1e-6
        P.D, P.P = film.sample(m.D, m.P, x) if resampled else (m.D, m.P); at = np.clip(np.round(x).astype(int), 0, F - 1)
        if any(dances) and not settings.get("ipc") and m.report.get("sway"):
            from .shade.cloth_dance import smooth, prepare_hem
            ranges = [pair for pair, dance in zip(fr, dances) if dance]
            original = P.D
            P.D, P.P = smooth(s.base, rig, P.D, P.P, ranges)
            if original is not P.D and not getattr(P, "skins", None):
                P.dance_hem = prepare_hem(s.base, ranges)
        if settings.get("ipc"):
            from .move.contact import movie
            P.report["ipc"],ipc_keys = movie(s.base,s.scale,P,fr,settings)
        if footsteps.enabled(s):
            P.footsteps = footsteps.timeline(s, P, m.touch, at, fr)
        if footsteps.snowy(s):
            P.trail = footsteps.trail(s, P, m.touch, at, fr)
        # 布をよけて手の位置が変わったときは、手を追うカメラと演出の基準も更新する。
        if turned or resampled or m.report.get("sway", {}).get("arm_clearance"):
            P.A = film.anchors(rig, P.D, P.P, P.root, H, **mk); P.cams = film.cameras(shots, fps, P.A, s.height, asp)
        else:
            P.A, P.cams = A, cams
        w = film.face_weights(shots, fps, g, folder=str(s.folder), marks=s.marks)
        if settings.get("ipc"):
            w.update(ipc_keys)
        for k, v in m.keys.items(): w[k] = np.maximum(w.get(k, 0), v[at])
        w |= film.correct(P.cams, rig, P.D, P.P, P.root, w, gain=_angle_fix(s.look), **mk); eye = np.concatenate([c.eye for c in P.cams]); w[nose.HIDE] = nose.hide(film.angles(rig, P.D, P.P, P.root, eye, s.marks)[0], px=s.pixels(P, size), part=s.base.parts.get("鼻の印")); P.w = w; P.fx = film.track(shots, fps, P.cams, P.A); P.touch = m.touch
        if s.fit_parts:
            from .modifiers import fit_plan
            fit_plan(s,P)
        from .modifiers import cloth_keys, correct_cloth
        correct_cloth(s, P, cloth_keys(s.base))
        if getattr(s.world, "fluid", None) is not None and s.world.fluid.rain:
            from .world.rain_contact import Timeline
            P.rain_actor = Timeline(s,P,fr)
        return P

    def draw(s, P, f, size=None, look=None):
        """通しの f コマ目を1枚描く"""
        return film.post(s._picture(P, f, size, look, True), P.fx[f])

    def _batchable(s, P):
        return getattr(s.draw, "__func__", None) is Stage.draw

    def frames(s, P, indices):
        """本番と間引き下見。独自の作画や複数人物の重ね描きは従来の順序を守る。"""
        if not s._batchable(P) or not hasattr(s.R, "frames"):
            for f in indices:
                yield s.draw(P, f)
            return
        from itertools import tee
        pending, submitted = tee(indices)
        def draw(f, read):
            return s._picture(P, f, None, None, read)
        def stream():
            for f, image in zip(pending, s.R.frames(submitted, draw), strict=True):
                yield film.post(image, P.fx[f])
        hem = getattr(P, "dance_hem", None)
        if hem and not getattr(P, "skins", None) and sum(length for _, length in hem[2]) == P.F:
            # 全編ダンスなら登録は一度だけ。途中で出力を中止しても登録を戻す。
            from .shade.cloth_dance import use_hem
            s._ensure_scene()
            with use_hem(s, hem):
                yield from stream()
        else:
            yield from stream()

    def _picture(s, P, f, size, look, read):
        s._ensure_scene()
        hem = getattr(P, "dance_hem", None)
        if hem and not getattr(P, "skins", None) and s.base.parts.get("段4") is hem[0] and any(a <= f < a+n for a, n in hem[2]):
            from .shade.cloth_dance import use_hem
            with use_hem(s, hem):
                return s._render_picture(P, f, size, look, read)
        return s._render_picture(P, f, size, look, read)

    def _render_picture(s, P, f, size, look, read):
        if getattr(P,"skins",None):
            from .modifiers import apply_skins
            apply_skins(s,P)
        if getattr(s,"damage",None) or getattr(P,"impacts",None):
            from .vfx.terrain import draw_ground
            draw_ground(s,P,f)
        if s.climate and hasattr(s.climate, "apply_world"): s.climate.apply_world(s.R, s.world, f / P.fps)
        if s.climate: s.climate.surface(s.R, f / P.fps, P.footsteps is not None)
        if P.footsteps is not None: P.footsteps.draw(s.R, f / P.fps)
        if P.rain_actor is not None: s.world.fluid.set_actor(P.rain_actor)
        c = next(c for c in P.cams if c.start <= f < c.start + c.n); i = f - c.start; size = size or P.size; q = P.shots[P.cams.index(c)]; look = look or s.look
        if s.world:
            lods = getattr(s.world,"model_lods",{})
            for n, V in s.world.update(f / P.fps).items():
                if n in lods: continue
                p = s._part(n); flat_only = s._flat_moving[n]
                s.R.add(p, V=V, recalc_normals=not flat_only, skip_weld=flat_only)
            for lod in lods.values(): lod.draw(s.R,c.eye[i],f/P.fps)
        k = {}
        if s.base:
            limb = q.get("foreshorten"); s.R.pose(s.base, P.D, P.P, f, P.root[f], film.frame_of(P.w, f)); k = dict(head=s.point(P, f, "head_center"), focus=P.A["body"][f])
            if any(q is not None for q in getattr(P, "balls", ())) or getattr(s, "_ball", None) is not None:
                from .move.ball import draw as draw_ball
                draw_ball(s, P, f)
            if limb: s.R.bones(film.foreshorten(s.rig.matrices(P.D, P.P, f, P.root[f]), s.rig, limb, c.eye[i]))
            if P.A is not None and _supports_actor_pos(s.R.frame):
                xy = P.A["feet"][f, :2]; gz = s.height(float(xy[0]), float(xy[1]))
                sole_z = float(min(P.A["foot_l"][f, 2], P.A["foot_r"][f, 2])) - .08 * s.scale
                strength = float(np.clip(1. - max(0., sole_z - gz - .15) / .45, 0., 1.))
                k["actor_pos"] = (float(xy[0]), float(xy[1]), gz, float(.38 * s.scale), strength)
        if not read:
            k["read"] = False
        proj = perspective(c.fov(i), size[0] / size[1])
        sky, lights = s.sky, s.world.lights if s.world else ()
        if s.climate:
            sky = s.climate.sky(f / P.fps, sky, look)
            if "held" in sky: sky["held"] += (lambda t: s.world.drift(s.R, t, s),)
            s.climate.cover(s.R, s.world, f / P.fps, P.trail)
            s.climate.flakes(s.R, s.world, f / P.fps, c.eye[i], -c.view[i][2, :3])
        if s.lighting:
            from .lighting import resolve
            sky, look, lights, s.light_report = resolve(s.lighting, sky, look, lights, float(f/P.fps), q.get("name"), float(i/P.fps))
        if q.get("vfx"):
            from .vfx.scene import shot_layers
            k["vfx"] = shot_layers(P, f, c.start, q["vfx"], s.folder, sky, s.base, s.world)
        img = s.R.frame(c.view[i], proj, sky, look, size, time=f / P.fps, lamps=lights, dim=getattr(s, "dim", (1, 1, 1)), world_dim=s.world.tint if s.world else (1, 1, 1), ground=s.ground, focal=(s.sharp(P, f, c, i, q), float(c.lens[i])), wind=q.get("wind") or s.spec["world"].get("wind"), **k, **film.split(P.fx[f]))
        return img
    def sharp(s, P, f, c, i, q):
        """ピントを合わせる奥行き m。人物をねらうカメラでは目に合わせる"""
        t = (q.get("camera") or {}).get("target", "body")
        if s.base is None or not isinstance(t, str): return float(c.focus()[i])
        p = s.point(P, f, "nose"); d = -float(c.view[i][2, :3] @ p + c.view[i][2, 3]); return d if d > .1 else float(c.focus()[i])
    def _part(s, n):
        if getattr(s, "moving", None) is None:
            s.moving = {p.name: p for p in s.world.parts}
            s._flat_moving = {p.name: all(m.role == "flat" and m.ink <= 0 for m in p.mats) for p in s.world.parts}
        return s.moving[n]
    def pixels(s, P, size):
        """素体の 1mm が、顔の所で何画素に写るか (F,)。小さく写るときに細い印を消すのに使う"""
        A = P.A["face"]; d = np.concatenate([-(np.einsum("fij,fj->fi", c.view[:, :3, :3], A[c.start:c.start + c.n]) + c.view[:, :3, 3])[:, 2] for c in P.cams]); return size[1] / (2 * film.camera.tan_half(np.concatenate([c.lens for c in P.cams])) * np.maximum(d, 1e-3)) / 1000 * s.scale
    def point(s, P, f, name):
        """頭に付いた目印の、f コマ目の世界の位置"""
        i = s.rig.i["Head"]; M = s.rig.matrices(P.D, P.P, f, P.root[f])[i]; return M[:, :3] @ s.base.landmarks[name] + M[:, 3]

    def still(s, q):
        """静止画の設計値（カットと同じ書き方＋ t・size）→ 絵"""
        t = float(q.get("t", .5)); fps = 24; sh = {k: v for k, v in q.items() if k not in ("t", "size")}; sh["seconds"] = max(float(q.get("seconds", 2.5)), t + 1 / fps); P = s.plan([sh], fps, tuple(q.get("size", (1280, 720))))
        from .softbody.movie import moving
        from .overlap.movie import solved
        i = min(int(round(t * fps)), P.F - 1)
        with moving(s, P) as Q, solved(s, Q) as Q: return s.draw(Q, i)          # 動画と同じ、作品の softbody.json の揺れと overlap.json の布。使うかどうかはカット全体で決まるので、途中のコマまでで済ませない（同じ瞬間でも動画と違う絵になる）

    def movie(s, path, scale=1., step=1):
        from .acoustics import load as audio_design
        from .film.video import MovieFiles, audio_tracks
        cfg = audio_design(s.folder)
        m = s.spec["movie"]
        files = MovieFiles(path)
        au = list(audio_tracks(m.get("audio"), s.folder))
        for track in au:
            files.add(track["path"])
        shots, fps = m["shots"], m["fps"]
        size = film.video.movie_size(m, scale)
        t = time.time(); P = s.plan(shots, fps, size); t1 = time.time()
        files.check()
        if cfg and cfg["movie"]:
            from .acoustics.render import render
            output = render(s, P, cfg, files.path.with_suffix(".audio"), protect=[files.path, *files.sources])
            files.check()
            P.report["audio"] = output
            au.append(output["wav"])
        indices = range(0, P.F, step if step > 1 else 1)
        # plan と draw だけを提供する小さな場面も movie を利用する。
        from contextlib import nullcontext
        from .softbody.movie import moving
        from .overlap.movie import solved
        full = isinstance(s, Stage) and step <= 1 and scale >= 1          # 布の計算は1カットに数分かかるので、コマ飛ばし・縮小の下見では省く
        with (moving(s, P) if isinstance(s, Stage) else nullcontext(P)) as Q, (solved(s, Q) if full else nullcontext(Q)) as Q:          # 作品の softbody.json の揺れと、overlap.json の布
            images = s.frames(Q, indices) if isinstance(s, Stage) else (s.draw(Q, f) for f in indices)
            if step > 1:
                r = film.video.preview_frames(path, images, fps, step, au)
            else:
                cap = film.Captions(shots, fps, size)
                edited = film.edit(images, shots, fps)
                r = film.write(path, (cap.draw(a, f) for f, a in enumerate(edited)), fps, au)
        from .move.packs import write_credits
        write_credits(path, P.report)
        return dict(movie=str(path), frames=P.F, plan_seconds=round(t1 - t, 1), render_seconds=round(time.time() - t1, 1),
                    film_cache=getattr(P,"sim_plan",{}).get("film_cache",{}),
                    motion=P.report, notes=[f"{c.name}: {n}" for c in P.cams for n in c.notes]), P


class Plan:
    footsteps = None
    trail = None                # 積もった雪の足跡（R25）
    rain_actor = None


def open_arms(rig, D, P, deg):
    """下げた腕を、体の前後の軸のまわりに外へ開く。すでに deg 以上開いているコマは動かさない"""
    D, P = D.copy(), P.copy()
    for sd, sg in (("L", 1), ("R", -1)):
        i, h = rig.i[f"UpperArm.{sd}"], rig.i[f"Forearm.{sd}"]; v = np.einsum("fji,fj->fi", D[rig.i["UpperChest"]], P[h] - P[i]); now = np.degrees(np.arctan2(v[:, 1] * sg, -v[:, 2])); a = np.radians(np.clip(deg - now, 0, deg)) * (now > -20) * sg; c, s, z = np.cos(a), np.sin(a), 0 * a; R = np.stack([np.stack([z + 1, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2); U = D[rig.i["UpperChest"]]; Q = U @ R @ np.swapaxes(U, 1, 2); own = {i}
        for b in range(len(rig.names)):
            if rig.p[b] in own: own.add(b)
        o = P[i].copy()
        for b in own: P[b] = o + np.einsum("fij,fj->fi", Q, P[b] - o); D[b] = Q @ D[b]
    return D, P


# ---- 確認図 ----
VIEWS = dict(front=0, left45=45, left=90, back=180, right=-90)


def label(a, t):
    from PIL import Image, ImageDraw
    im = Image.fromarray(a); ImageDraw.Draw(im).text((8, 6), t, font=film.video.font(18), fill="#ffffff", stroke_width=3, stroke_fill="#333344"); return np.asarray(im)


def grid(rows): w = max(len(r) for r in rows); return np.concatenate([np.concatenate(r + [np.full_like(r[0], 255)] * (w - len(r)), 1) for r in rows])


EXPRESSIONS = {k: {k: 1.} for k in S.EXPR} | {
    "smile_a": {"smile": 1., "a": 1.},
    "smile_blink": {"smile": 1., "blink": 1.},
    "smile_a_half": {"smile": 1., "a": 1., "blink": .5},
}


def review(s, out, expressions=None):
    """正面・斜め・横・後ろ × トゥーン・無地、頭の寄り、表情、動かした姿勢。図のパスを返す"""
    s._ensure_scene()
    out = Path(out); out.mkdir(parents=True, exist_ok=True); H = s.spec["character"]["body"]["height"]; r = {}
    def shot(motion, t, expr=None): P = s.plan([dict(name="r", seconds=2.4, motion=motion, expression=[dict(expr or {}, t=0)] if expr else [])], 24, (480, 640)); return P, int(round(t * 24))
    def cell(P, f, yaw, pitch, kind, look, size=(420, 560), shadows_once=False):
        s.R.pose(s.base, P.D, P.P, f, P.root[f], film.frame_of(P.w, f) | s.angle(P, f, yaw, pitch, kind)); hc = s.point(P, f, "head_center"); tg, d, fov = (hc - [0, 0, .03 * s.scale], 1.25 * s.scale, 22) if kind == "head" else (s.point(P, f, "nose") * [1, 1, 0] * .5 + hc * [1, 1, 0] * .5 + [0, 0, s.point(P, f, "nose")[2]], 1.0 * s.scale, 13) if kind == "face" else (P.A["hips"][f] * [1, 1, 0] + [0, 0, H * .52], 4.3 * s.scale * H / 1.58, 28); e, v = orbit(tg, yaw, pitch, d); return s.R.frame(v, perspective(fov, size[0] / size[1]), s.sky, look, size, head=hc, focus=P.A["body"][f], shadows_once=shadows_once)
    P, f = shot(REST, .8); T, C = with_look("toon", s.look), with_look("clay", s.look); jp = dict(front="正面", left45="斜め", left="左", back="後ろ", right="右")
    if expressions:
        # 姿勢と光を固定。自動まばたきと視線を混ぜず、指定した表情だけを比較する。
        results = {}
        for name in dict.fromkeys(expressions):
            rows = {"toon": [], "clay": []}
            for yaw in (0, 45, -45, 90, -90):
                for cells in rows.values(): cells.append([])
                for percent in (0, 25, 50, 75, 100):
                    mix = {k: v * percent / 100 for k, v in EXPRESSIONS[name].items()}
                    P.w = {k: np.full(P.F, float(np.ravel(v)[0])) for k, v in film.solve(mix, marks=s.marks).items()}
                    for look in (T, C):
                        preset = look["preset"]
                        a = cell(P, f, yaw, 0, "face", look, (360, 360), shadows_once=preset == "clay")
                        rows[preset][-1].append(label(a, f"{yaw:+}°  {percent}%"))
            for preset, values in rows.items():
                key = f"{name}_{preset}"
                save(out / f"{key}.png", grid(values))
                results[key] = str(out / f"{key}.png")
        return results
    # 同じ視点の toon → clay は姿勢・光が同一なので shadows_once=True でシャドウを再利用
    body_t, body_c = [], []
    for n, y in VIEWS.items():
        body_t.append(label(cell(P, f, y, 0, "body", T), jp[n]))
        body_c.append(label(cell(P, f, y, 0, "body", C, shadows_once=True), jp[n]))
    r["body"] = grid([body_t, body_c])
    head_t, head_c = [], []
    for n, y, p in (("正面", 0, 0), ("斜め", 45, 0), ("左", 90, 0), ("上から", 0, 30), ("下から", 0, -25), ("後ろ", 180, 0)):
        head_t.append(label(cell(P, f, y, p, "head", T, (420, 420)), n))
        head_c.append(label(cell(P, f, y, p, "head", C, (420, 420), shadows_once=True), n))
    r["head"] = grid([head_t, head_c])
    rows, w0 = [], P.w; names = list(S.EXPR.items())
    for part in (names[:7], names[7:]):
        grid_cells = [[None] * len(part) for _ in range(3)]
        for j, (e, t) in enumerate(part):
            P.w = {k: v for k, v in w0.items() if k not in s.base.face.keys or k.startswith("eyeLook")} | {k: np.full(P.F, float(np.ravel(v)[0])) for k, v in film.solve({e: 1.}, marks=s.marks).items()}
            for i, y in enumerate((0, 45, 90)):
                grid_cells[i][j] = label(cell(P, f, y, 0, "face", T, (320, 320)), t)
        rows.extend(grid_cells)
    P.w = w0; r["face"] = grid(rows)
    pose_rows = [[None] * 5 for _ in range(2)]
    for j, (n, m, t) in enumerate((("歩き", {"type": "walk"}, 1.), ("走り", {"type": "run"}, .8), ("跳躍", {"type": "jump"}, .75), ("回転", {"type": "spin"}, .9), ("構え K001", "K001", 1.))):
        Pm, fm = shot(m, t)
        for i, y in enumerate((0, 90)):
            pose_rows[i][j] = label(cell(Pm, fm, y, 0, "body", T, (360, 480)), n)
    r["pose"] = grid(pose_rows)
    for n, a in r.items(): save(out / f"{n}.png", a)
    return {n: str(out / f"{n}.png") for n in r}


def _angle(s, P, f, yaw, pitch, kind):
    """確認図のカメラから見た画角補正"""
    e = orbit(P.A["face"][f], yaw, pitch, 3.)[0]; from types import SimpleNamespace as N
    D, Q = P.D[:, f:f + 1], P.P[:, f:f + 1]
    w = film.correct([N(eye=e[None])], s.rig, D, Q, P.root[f:f + 1], {k: np.atleast_1d(v[f]) if np.ndim(v) else v for k, v in P.w.items()}, gain=_angle_fix(s.look), marks=s.marks); w[nose.HIDE] = nose.hide(film.angles(s.rig, D, Q, P.root[f:f + 1], e[None], s.marks)[0], part=s.base.parts.get("鼻の印")); return {k: float(np.ravel(v)[0]) for k, v in w.items()}


Stage.angle = _angle


def silhouette(s, view, part, size=(1200, 1600)):
    """外形だけの絵（True が人物）と 1画素の mm。T字の休止のまま、平行投影。
    注意: 描画器 s.R の内容を置き換える（次回の draw/review 時に自動で再登録される）"""
    base = s.base; R = s.R; R.clear(); s._cleared = True; blk = {}
    for n, p in base.parts.items():
        if n in base.helpers: continue
        q = copy.copy(p); q.name = n; q.mats = [Material(m.name, (0, 0, 0), "flat", ink=0., shadow=False) if m.alpha > .5 else Material(m.name, (0, 0, 0), "flat", alpha=.01, ink=0., shadow=False) for m in p.mats]; blk[n] = q; R.add(q, s.rig.i)
    D, P = s.rig.fk({}, np.zeros((1, 3))); M = s.rig.matrices(D, P, 0, s.root); R.bones(M); H = base.height * s.scale; h = (.36 if part == "head" else 1.12 * H); c = s.root[:3, :3] @ base.landmarks["head_center"] - [0, 0, .02] if part == "head" else np.array([0, 0, H * .52]); asp = size[0] / size[1]
    if part != "head": h = max(h, 1.75 * H * .95 / asp)
    v = orbit(c, dict(front=0, left=90, back=180, right=-90)[view], 0, 10.)[1]; sky = dict(s.sky, clouds=0., stars=0., top="#ffffff", horizon="#ffffff"); a = R.frame(v, ortho(h, asp, .1, 60.), sky, dict(S.normalize({})["look"], preset="toon", bloom=0., outline_mm=0.), size, vignette=0.); mm = h * 1000 / size[1]
    pt = {}
    for n in ("eye", "mouth", "nose", "chin"):
        for sd in ((1, "_L"), (-1, "_R")) if n == "eye" else ((1, ""),): x = v @ np.r_[s.root[:3, :3] @ (base.landmarks[n] * [1, sd[0], 1]), 1]; pt[n + sd[1]] = [size[0] / 2 + x[0] * 1000 / mm, size[1] / 2 - x[1] * 1000 / mm]
    return a.max(2) < 128, mm, pt
