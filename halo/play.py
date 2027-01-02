# Copyright (c) 2026 Lida
"""窓に出して動かす。設計値（project.json）の場面を歩き回り、保存すると作り直して映す。

    python -m halo play <プロジェクト>
    W A S D 移動（カメラの向きが基準）　Shift 走る　Space 跳ぶ　1〜6 表情　0 真顔
    左ドラッグ 回り込む　ホイール 近づく　右ドラッグ 太陽の向きと高さ　[ ] レンズ　T トゥーンと写実の切り替え
    7 8 9 Q F G Z X C 素材の動きをする（play.actions.json に書いたとき。play_act.py）
    M 音を消す　E 調べる／会話を進める　V VFXを最初から再生
    F5 画質　F6 垂直同期　F7 fps上限　F8 画面設定を保存　F9 既定に戻す　F11 全画面
    Mac の標準設定では、Fキーは fn と一緒に押す。⌘1〜⌘9・⌘0 でも F1〜F10 と同じ。全画面は ⌃⌘F か緑のボタン（fn+F11 は macOS が使う）
    project.json に "game" があれば、集める・よける・たどり着く遊びになる（game.py）。相手は上から跳んで踏む。Enter でやり直す
    作品に play.dress.json があれば、書いたキーで着替える（docs/着脱.md）
    Ctrl+S 今の太陽・見た目・カメラを project.json へ書く　R 作り直す　Esc 終わる
    F1 従来制御とquestを切替　F2 進行を保存　F3 最後の保存から再開（遊びのある作品はquest）。合図は play.cues.json（play_control.py）
"""
import ctypes, gc, inspect, json, math, sys, time
from pathlib import Path
import numpy as np
from . import film, game, graphics, move, play_act, play_control, play_fx, play_shape, spec as S
from dataclasses import replace
from .core.geom import *
from .core.render import perspective
from .film.camera import direction
from .move import act, live_pose
from .move.sway import Live, wind_at
from .move.tools import slerp
from .sound import Bank
from .stage import Stage, _angle_fix
from .world.contacts import solid_tree
from .world import footsteps, platforms
from .world.sole_fit import Fit
FACES = dict(zip("123456", ("smile", "joy", "angry", "sad", "surprised", "shy")))
FPS, WALK, RUN, READY = 60, 1.3, 3.2, .20
FIXED_DT = 1. / 120.   # 固定物理刻み（120Hz）
BAKED = None           # 単体のアプリ（halo/package）だけが入れる。場面のファイル → 統一ベイク辞書（clips/sway/bank）または旧 Clips.state


def _baked_part(data, key):
    """統一ベイク辞書（clips/sway/bank）から指定部品を返す（旧 Clips.state 辞書にも後方互換）"""
    if not isinstance(data, dict):
        return None
    if any(k in data for k in ("clips", "sway", "bank")):
        return data.get(key)
    return data if key == "clips" else None


class Input(ctypes.Structure):
    _fields_ = [("down", ctypes.c_uint8 * 256), ("hit", ctypes.c_uint8 * 256), ("dx", ctypes.c_float), ("dy", ctypes.c_float), ("wheel", ctypes.c_float)] + [(n, ctypes.c_int) for n in ("left", "right", "w", "h", "closed", "focused")]


def upright(D):
    """混ぜた回転を、ゆがみのない回転へ直す (骨,3,3)"""
    x = unit(D[:, :, 0])
    z = unit(_cross(x, D[:, :, 1]))
    return np.stack([x, _cross(z, x), z], 2)


def _cross(a, b):
    """骨ごとの3成分。軸移動とブロードキャストの準備を省く。"""
    out = np.empty_like(a)
    out[:, 0] = a[:, 1]*b[:, 2] - a[:, 2]*b[:, 1]
    out[:, 1] = a[:, 2]*b[:, 0] - a[:, 0]*b[:, 2]
    out[:, 2] = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    return out


def _sway_key(rig, base):
    """揺れと腕・裾の補正に使う入力。大きな配列は部品ごとに照合用の値へまとめる。"""
    if not base.chains:
        return None
    import hashlib
    import pickle
    from .move.surface import lowered
    from .move.sway import resolve_kind
    keys = {}
    if any(resolve_kind(c.get("kind", "cloth")) == "hair" for c in base.chains):
        # 髪の衝突計算が使う、腕を下げたときの形状補正。
        keys = lowered(rig, base)[2]
    bare = base.bare[0] if hasattr(base, "bare") else None
    h = hashlib.sha256(pickle.dumps((base.chains, base.height, base.landmarks, base.face.name,
                                     bare, sorted(getattr(base, "helpers", ())), keys), protocol=5))
    for name, part in base.parts.items():
        changes = {k: v for k, v in part.keys.items() if keys.get(k)}
        h.update(pickle.dumps((name, part.name, part.V, part.T, part.W, changes,
                               [m.role for m in part.mats]), protocol=5))
    return h.digest()


class Clips:
    """立つ・歩く・走る・跳ぶを先に解いておき、毎コマ混ぜる。姿勢は骨格の座標で、その場に置いたもの"""
    def __init__(s, st, previous=None, baked=None):
        s.gait_lead = (getattr(st,"spec",{}).get("game") or {}).get("gait_lead",0.)
        rig, base, k = st.rig, st.base, st.scale; s.rig, s.kind = rig, {}; s.levels = []; dep = np.zeros(len(rig.names), int)
        for b in range(len(dep)):
            q = b
            while rig.p[q] >= 0: q = rig.p[q]; dep[b] += 1
        s._key, s.reused = None, False
        hip = rig.i["Pelvis"]; s.levels = [np.array([b for b in np.flatnonzero(dep == d) if b != hip and rig.p[b] != rig.p[hip]], int) for d in range(1, dep.max() + 1)]; s.par = np.asarray(rig.p)
        if baked is not None:                       # 作品を書き出した時に解いた結果。読むだけで始める
            if list(baked["names"]) != list(rig.names):
                raise ValueError("書き出した動きと人物の骨が合いません")
            rig.shape, rig.mass = move.shape.measure(rig, base), None
            rig.swing = {b for c in base.chains for b in c["bones"]}
            s.kind = {n: (D.copy(), P.copy()) for n, (D, P) in baked["kind"].items()}
            s.time, s.lift, s.off, s.air = dict(baked["time"]), baked["lift"], baked["off"], None
            s.reset_phase()
            return
        # 周期の計算は最初の骨格寸法、姿勢の計算は衣装と靴を含む再計測値に依存する。
        import pickle
        initial = move.shape.of(rig)
        from .bends.arms import key as arms_key
        sway_key = _sway_key(rig, base), arms_key(base)

        def signature(measured):
            return pickle.dumps((FPS, WALK, RUN, READY, k, rig.names, rig.p, rig.b, rig.H, rig.T,
                                 initial, measured, sway_key), protocol=5)

        s.reused = False
        if previous is not None and previous._key is not None:
            measured = move.shape.measure(rig, base)
            if previous._key == signature(measured):
                # Live の揺れ・風・接触は場面側で新規に作り、保存時点の状態を別に戻す。
                rig.shape, rig.mass = measured, None
                rig.swing = {b for c in base.chains for b in c["bones"]}
                s._key, s.reused = previous._key, True
                s.kind = {n: (D.copy(), P.copy()) for n, (D, P) in previous.kind.items()}
                s.time, s.lift, s.off = previous.time.copy(), previous.lift, previous.off
                s.air = None
                s.reset_phase()
                return
        from .core.cache import enabled
        bank = None
        from .identity import REQUIRED
        if base.chains and enabled() and REQUIRED.issubset(base.parts):
            from .shade import cloth_bank
            measured = move.shape.measure(rig, base)
            key = signature(measured)
            try:
                bank = cloth_bank.location(key)
            except OSError:
                pass
            saved = cloth_bank.read(*bank, len(rig.names)) if bank else None
            if saved is not None:
                rig.shape, rig.mass = measured, None
                rig.swing = {b for c in base.chains for b in c["bones"]}
                s._key, s.reused = key, True
                s.kind, s.time, s.lift, s.off = saved
                s.air = None
                s.reset_phase()
                return
        T = {n: act.cycle(rig, k, v, n).T for n, v in (("walk", WALK), ("run", RUN))}
        for n, m, sec in (("idle", {"type": "idle"}, 6.), ("walk", {"type": "walk", "speed": WALK}, T["walk"]), ("run", {"type": "run", "speed": RUN}, T["run"])):
            lead = sec if n != "idle" else 1.; lead *= max(1, math.ceil(1.6 / lead)); N = max(8, int(round(sec * FPS))); fps = N / sec; F = int(round(lead * fps)) + N + (N // 4 if n == "idle" else 1)
            # 操作中は指定速度の物理計算と合否を使い、別の速度の調査は制作時に行う。
            # 周期の再計算で捨てる動きには、髪・布・腕の補正を掛けない。
            r = move.solve(rig, base.chains, [dict(name=n, seconds=F / fps, motion=m)], fps, k, base=base, speed_probe=False, do_sway=False)
            if n != "idle":     # 靴を含めて測り直した体の寸法と、力の上限に収めるために選ばれた歩幅・接地で、1周の長さが決まる
                m = m | (r.report["shots"][0].get("used") or {}); true = act.cycle(rig, k, m["speed"], n, m.get("stride"), m.get("duty")).T
                if abs(true - sec) > 1e-6:
                    sec = T[n] = true; lead = sec * max(1, math.ceil(1.6 / sec)); N = max(8, int(round(sec * FPS))); fps = N / sec; F = int(round(lead * fps)) + N + 1
                    r = move.solve(rig, base.chains, [dict(name=n, seconds=F / fps, motion=m)], fps, k, base=base, speed_probe=False, do_sway=False)
            a = F - N - (N // 4 if n == "idle" else 1)
            if base.chains:
                # 揺れと腕の接触には助走全体が必要。最後の布の補正だけ範囲を絞る。
                G = r.G.copy()
                move.sway(rig, base.chains, G, r.pel, fps, r.cuts, k, r.winds, base, r.props, drape_from=a)
                D, P = rig.fk({b:q[a:] for b,q in G.items()}, r.pel[a:])
            else:
                D, P = r.D[:, a:].copy(), r.P[:, a:].copy()
            if n != "idle": v = WALK if n == "walk" else RUN; P[..., 0] -= v / k * (a + np.arange(P.shape[1])) / fps
            w = N // 4 if n == "idle" else 1   # 終わりを始まりの少し前へ溶かして、継ぎ目を消す
            for i in range(w):
                t = (i + 1) / (w + 1); D[:, i] = upright(D[:, N + i] * (1 - t) + D[:, i] * t); P[:, i] = P[:, N + i] * (1 - t) + P[:, i] * t
            s.kind[n] = D[:, :N], P[:, :N] - ([[*P[rig.i["Pelvis"], :N, :1].mean(0), 0, 0]] - np.array([rig.H[rig.i["Pelvis"]][0], 0, 0])) * [1, 0, 0]
        j = move.solve(rig, base.chains, [dict(name="jump", seconds=1.5, motion={"type": "jump", "height": .32})], FPS, k, base=base); s.kind["jump"] = j.D, j.P; z = np.min([j.P[rig.i[f"{n}.{d}"], :, 2] - rig.H[rig.i[f"{n}.{d}"]][2] for n in ("Toes", "Foot") for d in "LR"], 0) * k; low = int(j.P[hip, :, 2].argmin()); off = low + int(np.argmax(z[low:] > z[0] + .02)); s.lift = max(0., (off - READY * FPS) / (j.D.shape[1] - 1)); s.off = off / (j.D.shape[1] - 1)   # 押してから READY 秒で足が離れる所から始める（深いしゃがみは飛ばす）
        from .bends import arms
        for n, (D, P) in s.kind.items():            # 手を、揺れないスカートの布の外へ（素体の arms）。立つ・歩く・走るは1周の輪としてならす
            s.kind[n] = arms.clear(base, D, P, [(0, D.shape[1])], FPS, loop=n != "jump")[:2]
        s.time = {n: q[0].shape[1] / FPS for n, q in s.kind.items()} | T; s.air = None
        s._key = signature(rig.shape)
        if bank and s._key == key:
            cloth_bank.write(*bank, s)
        s.reset_phase()

    def state(s):
        """解いた結果。書き出しに入れて、次からは baked で渡す"""
        return dict(names=list(s.rig.names), kind=s.kind, time=dict(s.time), lift=s.lift, off=s.off) | ({"acts": s.acts.state()} if s.acts else {})

    acts = None     # 素材の動き（play_act.Acts）。play.actions.json のある作品だけ
    @property
    def busy(s):
        """足もとを立つ・歩く・走るの決まりで直せない間（跳んでいる・素材の動きをしている）"""
        return s.air is not None or s.acts is not None and s.acts.on

    def reset_phase(s):
        """再開前の歩幅・立ち姿の周期を次の接地へ持ち越さない。"""
        s.move = 0.
        s.t = dict(idle=0., walk=0., run=0.)
        s.mix = dict(idle=1., walk=0., run=0.)

    def at(s, n, u):
        """n の、0〜1 の位置 u での姿勢（前後のコマの間も混ぜる）"""
        D, P = s.kind[n]; N = D.shape[1]; x = u * N if n != "jump" else min(u, 1) * (N - 1); i = int(x); f = x - i; j = (i + 1) % N if n != "jump" else min(i + 1, N - 1); i %= N; return D[:, i] * (1 - f) + D[:, j] * f, P[:, i] * (1 - f) + P[:, j] * f

    def step(s, dt, speed):
        """速さ m/秒 に合う割合で混ぜる。足の運びは、歩きと走りで同じ位相を保つ"""
        r = float(np.clip((speed - WALK) / (RUN - WALK), 0, 1)); w = float(np.clip(speed / WALK, 0, 1)); want = dict(idle=1 - w, walk=w * (1 - r), run=w * r); a = 1 - math.exp(-dt * 9)
        for n in want: s.mix[n] += (want[n] - s.mix[n]) * a
        s.t["idle"] = (s.t["idle"] + dt / s.time["idle"]) % 1; g = s.mix["walk"] + s.mix["run"]
        if g > 1e-3: f = s.mix["run"] / g; stride = WALK * s.time["walk"] * (1 - f) + RUN * s.time["run"] * f; s.move = (s.move + dt * max(speed, .35 * WALK) / stride) % 1
        D = P = 0.
        split = getattr(s,"gait_lead",0.) and min(s.mix["walk"],s.mix["run"])>1e-3
        walk = run = None
        for n, m in s.mix.items():
            if m > 1e-3:
                d, p = s.at(n, s.t["idle"] if n == "idle" else s.move)
                D, P = D + m * d, P + m * p
                if split:
                    if n=="walk": walk = d
                    if n=="run": run = d
        if split:
            # 共通の足運びを残し、加速・減速の両方で胸を目標の割合へ近づける。
            if not hasattr(s,"lead_mask"):
                weights = np.zeros(len(s.rig.names))
                for i,name in enumerate(s.rig.names):
                    if name=="Spine": weights[i] = .3
                    elif name=="Chest": weights[i] = .68
                    elif name=="UpperChest": weights[i] = 1.
                    elif s.par[i]>=0: weights[i] = weights[s.par[i]]
                s.lead_mask = weights[:,None,None]
            D += g*s.gait_lead*(r-f)*4*f*(1-f)*s.lead_mask*(run-walk)
        if s.acts: D, P = s.acts.blend(D, P)
        if s.air is not None:
            s.air += dt / s.time["jump"]; m = min(1., (s.air - s.lift) / max(s.off - s.lift, 1e-3), (1 - s.air) / .14); m = m * m * (3 - 2 * m) if m > 0 else 0.
            if s.air >= 1: s.air = None
            else: d, p = s.at("jump", s.air); m = max(m, 0); D, P = D * (1 - m) + d * m, P * (1 - m) + p * m
        D = upright(D); return D, s.place(D, np.array(P))

    def place(s, D, P):
        """骨の長さを保って、位置を付け直す"""
        if live_pose.place(s,D,P):return P
        if not hasattr(s,"offsets"):
            s.offsets=[(q,s.par[q],s.rig.H[q]-s.rig.H[s.par[q]]) for q in s.levels if len(q)]
        for q,a,offset in s.offsets:
            P[q] = P[a] + np.einsum("bij,bj->bi", D[a], offset)
        return P


_FLOOR_X=np.array([0,.35,-.35,0,0,.55,-.55,0,0])
_FLOOR_Y=np.array([0,0,0,.35,-.35,0,0,.55,-.55])


class Game:
    dress = None                                    # 着替え（halo/dressing/live.py）
    """場面と操作の状態。step() が1コマ進め、draw() が描く"""
    def __init__(s, project, size=(1280, 720), display=None, *, control="legacy", save=None, local_physics=True):
        s._allow_local = local_physics
        if control not in ("legacy", "quest"):
            raise ValueError("control は legacy または quest です")
        s.control = control
        s.display = display or graphics.Display(size=size)
        dll(game=True).hr_backend(int(s.display.api=="dx12"))
        s.fallback = None
        s.resolution = graphics.Resolution(s.display)
        s.path = Path(project).resolve(); s.path = s.path / "project.json" if s.path.is_dir() else s.path; s.home, s.slot, s.cues = s.path, play_control.Slot(s.path, save), None; s.size = size; s.pos, s.yaw, s.speed, s.time = np.zeros(2), 0., 0., 0.; s.cam = dict(yaw=25., pitch=8., dist=3.4, lens=45.); s.face, s.weights, s.sun, s.preset, s.stamp = None, {}, None, None, 0.; s.blink = 2.; s.bank = None; s._cam_dist = None; s._cam_tree = None; s._last_dt = 1 / FPS; s._phys_acc = 0.; s._arm_deg = {}; s._physics = None; s._floor_rel = .012; s.load()

    def _build_cam_tree(s):
        """カメラ遮蔽用の堅い背景メッシュ木を作る（葉・草・花・水・地面は除外）"""
        scene = (s.st.spec.get("game") or {}).get("scene",{})
        excluded = {q["part"] for q in scene.get("hinges",())}
        s._cam_moving, s._cam_tree = solid_tree(s.st.world, excluded)

    def _resolve_stage(s, target):
        """portal の target から次の設計値パスを探す"""
        if not target: return None
        p = Path(target)
        for cand in ([p] if p.is_absolute() else [s.path.parent / p, s.path.parent / p / "project.json"]):
            if cand.is_file(): return cand.resolve()
            if cand.is_dir() and (cand / "project.json").is_file(): return (cand / "project.json").resolve()
        return None

    def _avoid_camera(s, at, want_e, dt=None):
        """注視点 at から予定位置 want_e までの線分で、堅い障害物と地形を避け手前へ寄せる"""
        v = want_e - at; dist = float(np.linalg.norm(v))
        if dist < 1e-4: return want_e
        d = v / dist; safe = dist; pad = .28; min_d = .55
        # 1. 堅い背景メッシュへの光線判定（斜めの結晶・柱・壁・家・岩など）
        if s._cam_tree is not None:
            hd, _ = s._cam_tree.ray(at, d, dist + pad)
            if math.isfinite(float(hd)): safe = min(safe, max(min_d, float(hd) - pad))
        hinges = getattr(s, "hinges", None)
        if hinges:
            hinges.select(s.rules.variables)
            hd = hinges.ray(at, d, dist+pad)
            if math.isfinite(hd):
                safe = min(safe, max(min_d, hd-pad))
        contacts = s._cam_moving.contacts
        if contacts:
            hd = s._cam_moving.ray(at, d, dist + pad)
            safe = min(safe, max(min_d, hd - pad))
        # 2. solid 円柱の補助ガード（木・アーチ・鳥居はメッシュ光線で処理）
        if len(s.solid):
            who = getattr(getattr(s.st.world, "space", None), "who", ())
            skip_cyl = {"tree", "cherry", "pine", "arch", "torii"}
            dx, dy = float(d[0]), float(d[1]); a2 = dx * dx + dy * dy
            if a2 > 1e-8:
                # 視線の線分を含む矩形の外側の円は、交差式に入る前に除く。
                tip=at[:2]+d[:2]*safe
                lo=np.minimum(at[:2],tip)-.161
                hi=np.maximum(at[:2],tip)+.161
                x,y,r=s.solid.T
                nearby=np.flatnonzero((x+r>=lo[0])&(x-r<=hi[0])&(y+r>=lo[1])&(y-r<=hi[1]))
                for idx in nearby:
                    cx,cy,cr=s.solid[idx]
                    if idx < len(who) and who[idx] in skip_cyl: continue
                    # 可動物は現在の三角形で既に判定した。低い物や上空を円柱でふさがない。
                    if (contacts and contacts.moving[idx]) or (hinges and idx in hinges.skip): continue
                    ox, oy = float(at[0] - cx), float(at[1] - cy); R = float(cr) + .16
                    b = ox * dx + oy * dy; c = ox * ox + oy * oy - R * R
                    if c < 0.:
                        if b < 0.: safe = min(safe, min_d)
                        continue
                    disc = b * b - a2 * c
                    if disc >= 0.:
                        t = (-b - math.sqrt(disc)) / a2
                        if 0. <= t < safe:
                            hz = at[2] + d[2] * t; gz = s.st.height(cx, cy)
                            if hz <= gz + 2.2: safe = min(safe, max(min_d, t))
        # 3. 地形の高さチェック（線分途中の丘遮蔽は手前へ引き寄せ）
        u = np.linspace(.15, 1., 14)
        pts = at[None] + v[None] * u[:, None]
        if s.st.world is not None:
            heights=s.st.world.height(pts[:,0],pts[:,1])
        else:
            heights=np.zeros(len(u))
        blocked=np.flatnonzero(pts[:-1,2]<heights[:-1]+.14)
        if len(blocked):safe=min(safe,max(min_d,float(u[blocked[0]])*dist-.08))
        # 引き寄せは即時（めり込み0）、離れる時は滑らかに復帰
        if s._cam_dist is None or safe <= s._cam_dist: s._cam_dist = safe
        else:
            step_dt = s._last_dt if dt is None else dt
            s._cam_dist += (safe - s._cam_dist) * (1 - math.exp(-max(step_dt, 0.) * 8.))
        e = at + d * min(s._cam_dist, safe)
        floor=heights[-1] if s._cam_dist==dist and safe==dist else s.st.height(float(e[0]),float(e[1]))
        e[2]=max(e[2],floor+.18)
        return e

    def load(s, spawn=None):
        s.local_physics = None
        s.stamp = s.path.stat().st_mtime
        source = s.path.read_text("utf8")
        s.raw = json.loads(source); q = S.normalize(s.raw)
        if not q["character"]: raise S.SpecError("play には character が必要です")
        from .acoustics import load as audio_design
        audio_design(s.path.parent)
        rows = play_fx.load(s.path.parent)
        s.sakuga = play_fx.Overlay(rows, s.size[1]) if rows else None
        s._airborne = False
        from .core import sim_policy
        from .vfx.scene import Timeline
        s.sim_plan = sim_policy.runtime("game")
        s.sim_budget = sim_policy.GameBudget(s.sim_plan)
        effects = Timeline(q.get("vfx", []), s.path.parent, live=True, plan=s.sim_plan) if q.get("vfx") else None
        s._physics = q.get("physics") or s.raw.get("physics")
        paint = (q.get("game") or {}).get("scene",{}).get("paint")
        if paint:
            q["world"]["_game_paint"] = paint
        s.st = Stage(q, s.path.parent, texture_max=s.display.texture_max, split_scenery=bool(s.display.distance), model_target="game")
        if effects and s.st.world: effects.on(s.st.world.height)
        if s.sakuga: s.sakuga.prepare(s)
        s.blockers = graphics.blockers(s.st.world) if s.display.occlusion else None
        baked_all = BAKED(s.path) if BAKED else None
        s.clips = Clips(s.st, getattr(s, "clips", None) if s.slot.busy else None, _baked_part(baked_all, "clips"))
        if rows := play_act.load(s.path.parent): s.clips.acts = play_act.Acts(s.st, rows, FPS, (_baked_part(baked_all, "clips") or {}).get("acts"))
        from .swing import live
        rows, s.soft = live(s.st.base)              # 揺れの列を登録していない取り込み素体（エリース）は、骨の列から揺らす
        s.hang = Live(s.st.rig, rows, s.st.scale, s.st.base, physics=s._physics, baked=_baked_part(baked_all, "sway") if s.soft is None else None) if rows else None; s.wind = q["world"].get("wind"); s.look, s.sky = dict(s.st.look), dict(s.st.sky); s.solid = s.st.world.space.c if hasattr(s.st.world, "space") else np.zeros((0, 3)); s._phys_acc = 0.
        s.ipc_guard = None
        # 通信時の骨列とセーブの構造は端末に依存させない。
        if s._physics and s._physics.get("ipc") and (s.sim_plan["cloth"]["ipc_enabled"] or not s._allow_local):
            from .move.contact import ContactGuard
            s.ipc_guard = ContactGuard(s.st.base,s.st.scale,live=True,gap_mm=s._physics["ipc_gap_mm"])
            if s.ipc_guard.fabric and s._allow_local:
                s.ipc_guard.fabric.limit_visits(s.sim_plan["cloth"]["ipc_node_budget"])
        from .dressing import live as dressing
        s.dress = dressing.prepare(s)               # 着替え（play.dress.json）。下の on_load が裾の形を直す前に、撮り置きと照合する
        from .identity import REQUIRED
        if REQUIRED.issubset(s.st.base.parts):
            from .shade.cloth_live import on_load
            on_load(s)
        s.action_cloth = None
        if s.clips.acts and not s.dress and s._allow_local:
            from .overlap.action import load
            s.action_cloth = load(s)
        s.contacts = s.st.world.contacts
        if s.contacts:
            if spawn is not None: s.time = 0.
            s.contacts.seek(s.time)
        s._build_cam_tree(); s._cam_dist = None; s._has_actor_pos = "actor_pos" in inspect.signature(s.st.R.frame).parameters
        r = s.st.rig; s.foot = {k: [r.i[f"{n}.{k}"] for n in ("Toes", "Foot")] for k in "LR"}; s.low = {k: s.clips.kind["idle"][1][v, 0, 2].copy() for k, v in s.foot.items()}; s.up = dict(L=False, R=False); s.flown = False; live = bool(s.bank and s.bank.d); mute = bool(s.bank and s.bank.mute); s.bank and s.bank.close(); s.bank = Bank(s.path.parent, live, baked=_baked_part(baked_all, "bank"), stage=s.st); s.bank.quiet(mute)
        from .acoustics.live import LiveAudio
        s.audio = LiveAudio(s) if s.bank.design else None
        s.hinges = s.wing_pose = None
        s._choice = s.interactions = None
        s.rules = s.quest = None
        s.cues = play_control.attach(s)
        s.design = play_control.stamp(s.path.parent, s.path.name)
        s.rider = platforms.create(s.st.world, s.pos, s.time)
        s.sole_fit = Fit(s.st)
        s.damage = None
        if effects and any("crater" in item or "demolition" in item for item in effects.items):
            from .vfx.terrain import bind
            s.damage = bind(s.st, effects.items, s.time)
        s.footsteps = footsteps.Steps(s.st, live=True) if footsteps.enabled(s.st) else None
        s.trail = footsteps.Trail(s.st, live=True) if footsteps.snowy(s.st) else None
        s._rain_actor = None
        if s.dress: s.dress.start()
        s.effects = effects
        s.effect_start = s.time
        if getattr(s.st.R, "dynamic_shade", None): s.st.R.dynamic_shade.ahead = True    # 葉の集計は進む先を裏で用意する
        if q["game"]:
            s.game=q["game"]
            s.restart(spawn=spawn)
            shade=getattr(s.st.R,"dynamic_shade",None)
            if shade and "reach" in s.game["goal"]:
                shade.route=np.array([s.pos,s.game["goal"]["reach"]],float)
        elif spawn is not None:
            s.pos = np.array(spawn, float)
            if s.rider: s.rider.reset(s.pos, s.time)
        play_shape.ready(s.st.R, s.st.base)              # 顔だけの変化を軽くする写しを、始まる前に作る
        if not q["game"]: s.happen("start")
        if s.sun: s.sky |= s.sun
        if s.preset: s.look["preset"] = s.preset
        shade = getattr(s.st.R, "dynamic_shade", None)
        if shade and s.look["preset"] == "real":            # 写実だけが使う。始めの1コマで止まらないよう、ここで用意する
            a, b = math.radians(s.cam["yaw"]), math.radians(s.cam["pitch"])
            focus = np.array([*s.pos, s.floor_height()+1.4])
            shade.warm(focus, focus+s.cam["dist"]*np.array([math.sin(a)*math.cos(b), -math.cos(a)*math.cos(b), math.sin(b)]))

        if (s._allow_local and s.sim_budget.mode in ("hybrid", "live")
                and s.path.name=="project.json" and not getattr(s,"network",None)
                and s.path.with_name("play.physics.json").is_file()):
            try:
                from .softbody.runtime import prepare
                s.local_physics = prepare(s.path.parent,s.raw,s.st)
                if s.local_physics is not None and s.sim_budget.auto and s.local_physics.budget <= 3.:
                    s.local_physics.budget = min(s.local_physics.budget, s.sim_budget.budget_ms)
            except (OSError,ValueError,KeyError,IndexError,TypeError,OverflowError,RecursionError,ImportError) as exc:
                print("人物物理を無効化しました",exc,file=sys.stderr)
        if s.sim_budget.mode in ("hybrid", "live") and getattr(s.st, "_lida_fold", False) and not s.time and not s.rider and not s.speed:
            from .shade.cloth_live import warm_start
            warm_start(s, FIXED_DT)
        s._loaded_project = (s.path, source)

    def restart(s, spawn=None):
        if s.local_physics is not None:
            s.local_physics.reset()
        s.st.R.reset_history()
        if s.dress: s.dress.reset()
        """遊びを始めからにする"""
        if s.footsteps is not None: s.footsteps = footsteps.Steps(s.st, live=True)
        if s.trail is not None: s.trail.clear()
        s._rain_actor = None
        s.sole_fit.reset()
        if s.contacts:
            s.time = 0.
            s.contacts.seek(0.)
        if s.audio: s.audio.reset(s.time)
        s.effect_start = s.time
        if s.sakuga: s.sakuga.clear()
        if s.cues: s.cues.clear()
        if getattr(s,"damage",None): s.damage.restart(s.time)
        if s.control == "quest":
            from .control import QuestSession
            s.quest = QuestSession(s.raw["game"], world=s.st.world)
            s.rules = s.quest.rules
        else:
            s.quest = None
            s.rules = game.Rules(s.game, s.st.world)
        s.cast = game.Cast(s.rules, s.st)
        s._choice = s.interactions = None
        if s.game.get("scene"):
            from .ga.scene import Interaction
            s.interactions = Interaction(s.game["scene"], s.st.world.parts)
            if s.game["scene"].get("hinges"):
                from .ga.hinge import Hinges
                if s.hinges is None:
                    s.hinges = Hinges(s.st.world, s.interactions)
                s.hinges.select(s.rules.variables)
                s.contacts = s.rules.contacts = s.hinges.contacts
            span = s.game["scene"].get("span", .22)
            if span > .22 and getattr(s.st.base,"deco",None) and s.wing_pose is None:
                from .ga.wings import WingPose
                s.wing_pose = WingPose(s.st.rig, s.st.base.deco[0], span)
        start = s.game["start"] if spawn is None else spawn
        s.pos, s.speed, s.clips.air, s.mood, s.seen = np.array(start, float), 0., None, (None, 0.), None
        if s.quest is not None and spawn is not None:
            s.quest.pos = s.pos.copy()
            s.quest.scene.set_transform("player", pos=(*s.pos,0.))
        if s.clips.acts: s.clips.acts.clear()
        s._cam_dist = None; s._phys_acc = 0.
        if hasattr(s, "sim_budget"):
            s.sim_budget.reset()
        if s.rider:
            s.rider.reset(s.pos, s.time)
            s.clips.reset_phase()
            s.up = dict(L=False,R=False)
            s.yaw = 0.
            s.flown = False
        if s.hang:
            s.hang.last = None
            if getattr(s.hang, "arm_guard", None): s.hang.arm_guard.reset()
        if getattr(s,"ipc_guard",None): s.ipc_guard.reset()
        s.happen("start")

    def happen(s, name):
        """起きたことを、作画と合図へ伝える"""
        if s.slot.busy: return
        if s.sakuga: s.sakuga.hit(name, s.time)
        if s.cues: s.cues.hit(s, name)

    def play(s, dt, interact=False, choice=None):
        """遊びを1コマ進め、起きたことに音と表情を付ける"""
        r, c = s.rules, s.clips; fall = c.air is not None and c.air > c.off + .4 * (1 - c.off) * .5
        moods = {"get": "smile", "stomp": "joy", "hurt": "sad", "win": "joy", "lose": "sad", "talk": "smile"}
        sfx = {"get", "stomp", "hurt", "win", "lose"}
        if getattr(s, "network", None):
            if choice is None:
                events = s.network.step(s.pos, fall, interact)
            else:
                tid = r.active_talk["id"]
                events = s.network.step(s.pos, fall, interact, (tid, r.visits[tid], choice))
        elif s.quest is None:
            events = r.step(s.pos, dt, fall, interact=interact, choice=choice)
        else:
            # 表示・音は確定して届いた分だけに限定。画面のトレースは最新の刻みだけ残す。
            events = []
            s.quest.trace.clear()
            from . import play_portal
            result = s.quest.step(s.pos, falling=fall, interact=interact, choice=choice,
                                  prepare_stage=lambda info: play_portal.prepare(s, info),
                                  sink=lambda event: events.append("talk" if event.kind == "talk_advance" else event.kind))
            if result["transition_failed"]:
                failed = result["failed_portal"]
                for p in r.portals:
                    if p["target"] == failed["target"] and list(p["at"]) == failed["at"]:
                        p["retry_outside"] = True
                r.show_notice("移動できません。門から離れて再度お試しください")
                return
        for e in events:
            if e in sfx: s.bank.play(e, .9, t=s.time)
            s.happen(e)
            if e in moods: s.mood = (moods[e], s.time + (9e9 if e in ("win", "lose") else 1.1))
            if e == "stomp": c.air = c.off   # 踏んだら、もう1度はねる
            if e == "win": c.air = c.lift
            if e == "portal" and r.next_stage:
                if s.quest is not None and "prepared" in result:
                    play_portal.enter(s, result["prepared"])
                    return
                nxt = s._resolve_stage(r.next_stage.get("target"))
                if nxt is not None:
                    sp = r.next_stage.get("spawn"); s.path = nxt; s.load(spawn=sp); return
        s.pos = s.walkable(s.pos + r.push * dt)

    def _floor_samples(s,px,py):
        # 足・布・音が同じ固定刻みの同じ地点を見る。変形地形では再利用しない。
        ground=s.st.world.ground
        key=(id(ground),s.time,px,py)
        if getattr(ground,"deformation",None) is not None or getattr(s,"damage",None):
            return s.st.world.height(px+_FLOOR_X,py+_FLOOR_Y)
        if getattr(s,"_floor_key",None)!=key:
            s._floor_values=s.st.world.height(px+_FLOOR_X,py+_FLOOR_Y)
            s._floor_key=key
        return s._floor_values

    def floor_height(s):
        if s.st.world is None or not s.hang:return s.st.height(*s.pos)
        return float(s._floor_samples(*s.pos)[0])

    def _floor_z(s):
        """足元と周囲（坂・段差の布先）の地面高さから、骨格座標の動的床高さ floor_z を求める"""
        px, py = float(s.pos[0]), float(s.pos[1])
        if s.st.world is None:return .012
        z=s._floor_samples(px,py)
        gz=s.rider.z if s.rider else z[0]
        top=max(gz,np.max(z[1:]))
        s._floor_rel = max(.012, (top - gz) / s.st.scale + .012)
        return s._floor_rel

    def step(s, i, dt):
        """入力 i で dt 秒進める（内部物理は FIXED_DT=1/120s 固定ステップ積算）。戻り値：続けるなら True"""
        key = lambda c: i.down[ord(c)]; hit = lambda c: i.hit[ord(c)]; ctrl, shift = i.down[17], i.down[16]
        if i.closed or i.hit[27]: return False
        if s.dress: s.dress.press(i)
        network = getattr(s, "network", None)
        if network and not network.poll(s, retry=bool(hit("R"))):
            if network.failure is not None:
                return True
            dt = 0.
        if ctrl and hit("S"):
            try:
                s.save()
                s.save_note = "見た目とカメラを保存"
            except (OSError, ValueError) as e:
                s.save_note = f"見た目とカメラを保存できません（{e}）"
        if i.left: s.cam["yaw"] = (s.cam["yaw"] - i.dx * .3 + 180) % 360 - 180; s.cam["pitch"] = float(np.clip(s.cam["pitch"] + i.dy * .25, -89 if getattr(s,"interactions",None) and key("I") else -25, 80))
        if i.right: s.sun = dict(sun_yaw=(s.sky["sun_yaw"] + i.dx * .4 + 180) % 360 - 180, sun_pitch=float(np.clip(s.sky["sun_pitch"] - i.dy * .25, 2, 88))); s.sky |= s.sun
        interaction = getattr(s, "interactions", None)
        observe = interaction and key("I")
        if interaction and not observe:
            s.cam["pitch"] = max(-25, s.cam["pitch"])
        if i.wheel and observe:
            interaction.zoom = float(np.clip(interaction.zoom * .88 ** i.wheel, .25, 4))
        elif i.wheel:
            s.cam["dist"] = float(np.clip(s.cam["dist"] * .88 ** i.wheel, .6, 14))
        if i.down[219] or i.down[221]: s.cam["lens"] = float(np.clip(s.cam["lens"] * math.exp(dt * (.8 if i.down[221] else -.8)), 18, 135))
        if hit("M"): s.bank.quiet(not s.bank.mute)
        if hit("V"):
            s.effect_start = s.time
            if getattr(s,"damage",None): s.damage.restart(s.time)
        if hit("T"): s.preset = s.look["preset"] = "real" if s.look["preset"] == "toon" else "toon"
        for c, n in FACES.items():
            if hit(c):
                s.face = n
                s.happen(n)
        if hit("0"): s.face = None
        if not network and s.rules and i.hit[13] and s.rules.state != "play": s.restart()
        if s.rules and s.rules.state != "play": i.down[:] = [0] * 256; i.hit[32] = 0; key = lambda c: 0
        f = 0. if ctrl else float(key("W") - key("S") + i.down[38] - i.down[40]); r = 0. if ctrl else float(key("D") - key("A") + i.down[39] - i.down[37]); go = math.hypot(f, r) > 0; want = (RUN if shift else WALK) if go else 0.
        acts = s.clips.acts
        if acts and not network and not ctrl and not s.clips.busy and not (s.rider and s.rider.airborne) and not (s.rules and s.rules.state != "play"):
            for a in acts.rows:
                if hit(a["key"]): acts.start(a["motion"]); s.sole_fit.work.clear(); s.happen(a["motion"]); break
        elif acts and any(i.hit[k] for k in (*b"WASD", 37, 38, 39, 40)): acts.stop()
        if i.hit[32] and not s.clips.busy and not (s.rider and s.rider.airborne):
            s.clips.air = s.clips.lift; s.flown = False
            if s.bank.wearing is None and (not s.audio or s.audio.cfg["actor"] and not (s.audio.cfg["cloth_motion"] or s.audio.cfg["contacts"])): s.bank.play("cloth", .8, t=s.time)
        want_interact = bool(hit("E"))
        if s.rules and hit("B") != hit("N") and s.rules.options():
            tid = s.rules.active_talk["id"]
            s._choice = (tid, s.rules.visits[tid], int(bool(hit("N"))))
        clamped_dt = min(max(float(dt), 0.), .05)
        s._phys_acc += clamped_dt; s._last_dt = clamped_dt
        steps = 0; max_steps = 8
        guard = getattr(s,"ipc_guard",None)
        if guard and guard.fabric:
            due = min(max_steps,int((s._phys_acc+1e-9)/FIXED_DT))
            guard.fabric.defer = max(0,due-2)
        while s._phys_acc + 1e-9 >= FIXED_DT and steps < max_steps:
            sub = FIXED_DT
            d = 0.
            if go:   # カメラの前の向きと右の向き。yaw は 0 が −Y 向きで、+X へ回るほど正
                y = math.radians(s.cam["yaw"]); v = np.array([-math.sin(y), math.cos(y)]) * f + np.array([math.cos(y), math.sin(y)]) * r; t = math.degrees(math.atan2(v[0], -v[1])); d = (t - s.yaw + 180) % 360 - 180
            target = None if acts and acts.on else s.sole_fit.work.drive(s,d,sub)
            if acts and acts.on:
                # 腰の道筋を、いまの向きで場所へ足す。物に当たれば walkable が止める
                s.speed *= math.exp(-sub * 9); origin = s.pos
                if s.rider: origin, turn = s.rider.carry(s.pos, s.time, s.time+sub); s.yaw += turn
                a = math.radians(s.yaw); v, turn = acts.advance(sub)
                target = origin + np.array([math.sin(a) * v[0] + math.cos(a) * v[1], math.sin(a) * v[1] - math.cos(a) * v[0]]); s.yaw += turn
            elif target is not None:
                s.speed = 0.
            else:
                s.yaw += d * (1 - math.exp(-sub * 9))
                w_cur = want * (max(0., math.cos(math.radians(min(abs(d), 90)))) * .75 + .25)
                s.speed += (w_cur - s.speed) * (1 - math.exp(-sub * (6 if go else 9)))
                origin = s.pos
                if s.rider:
                    origin, turn = s.rider.carry(s.pos, s.time, s.time+sub)
                    s.yaw += turn
                a = math.radians(s.yaw)
                target = origin + np.array([math.sin(a), -math.cos(a)]) * s.speed * sub
            if getattr(s,"damage",None): s.damage.seek(s.time+sub)
            if getattr(s, "interactions", None):
                s.interactions.step(s, sub, key("L"), key("I"))
            s.pos = s.walkable(target, end=s.time + sub)
            s.time += sub
            if s.cues: s.cues.tick(s)
            if s.rules:
                pending = getattr(s, "_choice", None)
                choice = None
                if pending and s.rules.options():
                    tid = s.rules.active_talk["id"]
                    if pending[:2] == (tid, s.rules.visits[tid]):
                        choice = pending[2]
                s._choice = None
                s.play(sub, interact=want_interact and steps == 0, choice=choice)
            phase = s.clips.air
            D, P = s.clips.step(sub, s.speed)
            if s.rider:
                # 踏み切りの瞬間までは足場に追従する。
                launch = phase is not None and phase <= s.clips.off and s.clips.air is not None and s.clips.air > s.clips.off
                previous,was_air,old_deck = s.rider.z,s.rider.airborne,s.rider.deck
                s.rider.advance(s.pos, s.time, sub, launch)
                if not launch: s.sole_fit.bridge(s,P,previous,was_air,old_deck)
                if s.clips.air is not None:
                    # 物理側で跳躍高を解くので、姿勢に入っている足の浮きを二重に加えない。
                    rise = min(float((P[v, 2]-s.low[n]).min()) for n, v in s.foot.items())
                    P[:, 2] -= max(0., rise)
            # 足音は坂そのものの高低差を足の振り上げと数えない。
            gait = P.copy()
            s.swing(D, P, sub)
            if s.dress: D, P = s.dress.step(D, P, sub)
            s.D, s.P = D[:, None], P[:, None]
            if acts: acts.tick(s, sub)
            if s.footsteps is not None: s.footsteps.advance(s, D, P)
            if s.trail is not None: s.trail.advance(s, D, P)
            s._rain_pose(D,P)
            # 音の粒子計算から同じ刻みの衣装と足跡を参照する。
            s.noise(gait, sub)
            s._phys_acc = max(0., s._phys_acc - FIXED_DT); steps += 1
        if steps == 0 and not hasattr(s, "D"):
            D, P = s.clips.step(0., s.speed); s.swing(D, P, FIXED_DT); s.D, s.P = D[:, None], P[:, None]
            s._rain_pose(D,P)
        if steps >= max_steps: s._phys_acc = 0.
        if s.sakuga or s.cues:
            up = s.clips.air is not None and s.clips.air > s.clips.off or bool(s.rider and s.rider.airborne)
            if up != s._airborne: s.happen("jump" if up else "land")
            s._airborne = up
        s.emote(clamped_dt)
        if network:
            network.submit(s)
        return True

    def _rain_pose(s,D,P):
        if getattr(s.st.world,"fluid",None) is not None and s.st.world.fluid.rain:
            if s._rain_actor is None:
                from .world.rain_contact import Live as RainActor
                s._rain_actor = RainActor(s.st)
            s._rain_actor.record(s,D,P)

    def swing(s, D, P, dt):
        """髪とスカート等を、場所と向き・動的床高さ・腕回避も含めて1固定ステップ進める。D・P を書き換える"""
        s.sole_fit.apply(s,D,P,dt)
        if getattr(s, "wing_pose", None) is not None:
            s.wing_pose.apply(D, P, s.interactions.radius)
        guard = getattr(s,"ipc_guard",None)
        baked = getattr(s, "action_cloth", None)
        use = baked and s.clips.acts and s.clips.acts.on and not getattr(s, "network", None)
        budget = getattr(s, "sim_budget", None)
        if budget and (s.hang or guard or s.local_physics) and getattr(s, "network", None) is None and s._allow_local:
            if not budget.live(s._cam_dist or s.cam["dist"]):
                # Clips.step が既に合成した髪・服・腕を維持する。再開時に古い速度を使わない。
                if s.hang and s.hang.last is not None:
                    s.hang.last = None
                    if s.hang.arm_guard:
                        s.hang.arm_guard.reset()
                if guard and guard.prev is not None:
                    guard.reset()
                s.was = s.pos.copy()
                s._arm_deg = {}
                if use:
                    baked.apply(s.clips, D, P)
                return
            started = time.perf_counter()
        else:
            budget = None
        if guard and guard.prev is not None and np.hypot(*(s.pos-s.was))>.5:
            guard.reset()
        if s.hang:
            s._swing_chains(D,P,dt)
        if use:
            baked.apply(s.clips, D, P)
        if guard:
            s.was = s.pos.copy()
            guard.apply(D,P,dt)
        if budget:
            budget.account((time.perf_counter()-started)*1000)

    def _swing_chains(s,D,P,dt, *, warm=False):
        if not s.hang: return
        if s.hang.last is not None and np.hypot(*(s.pos - s.was)) > .5: s.hang.last = None   # 急に場所が変わったら、落ち着いた形からやり直す
        s.was = s.pos.copy(); a = math.radians(s.yaw); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])
        fz = s._floor_z()
        rotation = R @ D
        position = P @ R.T + np.array([-s.pos[1], s.pos[0], 0]) / s.st.scale
        if warm:
            s.hang.prime(rotation, position, dt, s.wind, s.time, fz)
            return
        o = R.T @ s.hang.step(rotation, position, dt, s.wind, s.time, floor_z=fz)
        q = s.hang.q; i = q.K[q.ok]
        if s.soft is not None:
            # 取り込んだ列は縫い目が分からないので、途中まで寄せる。体と腕は動かさない
            D[i] = slerp(D[i], o[q.ok], s.soft[q.ok])
            s.clips.place(D, P)
            s._arm_deg = {}
            return
        D[i] = o[q.ok]; s.clips.place(D, P)
        # 軽量リアルタイム腕-布クリアランス（握り拘束がある時はスキップ）
        if getattr(s.hang,"arm_guard",None) and not s.clips.busy:
            from .move.passive_hand import transition
            transition(s.hang.arm_guard,s.clips.mix,D,P)
        _, _, s._arm_deg = s.hang.clear_arms(D, P, dt)
        s.clips.place(D, P)

    def noise(s, P, dt):
        """足が床に着いた時に足音、跳んだ後は着地の音。風の音は、髪に吹く風と同じ強さで変える"""
        foot, pan = None, 0.
        b = s.bank; k = s.st.scale; c = math.radians(s.cam["yaw"]); far = 3.4 / max(3.4, s.cam["dist"] * s.cam["lens"] / 45); g = None; a = math.radians(s.yaw)
        if s.rider and s.rider.airborne:
            s.up = dict(L=True, R=True)
            s.flown = True
        elif s.clips.air is not None and all((P[v, 2] - s.low[n]).min() * k > .05 for n, v in s.foot.items()): s.flown = True
        for n, v in s.foot.items():
            if s.rider and s.rider.airborne: break
            h = float((P[v, 2] - s.low[n]).min()) * k
            if h > .030: s.up[n] = True
            elif h < .012 and s.up[n]:
                s.up[n] = False; g = g or ("snow" if getattr(s.st, "climate", None) and s.st.climate.snowy and s.st.climate.at(s.time)["snow_cm"] > 1.5 else s.st.world.underfoot(*s.pos)); x = P[v[0]] * k; w = np.array([math.cos(a) * x[1] + math.sin(a) * x[0], math.sin(a) * x[1] - math.cos(a) * x[0]]); pan = float(np.clip((math.cos(c) * w[0] + math.sin(c) * w[1]) * 1.2, -.5, .5))
                if s.flown:
                    if s.audio: foot = ("land",g,1.)
                    else: b.play(f"land_{g}",far,0.,t=s.time)
                    s.flown = False; s.up = dict(L=False,R=False); break
                if s.clips.air is None and s.speed > .25:
                    gain = float(np.interp(s.speed,[.3,WALK,RUN],[.35,.6,1.]))
                    if s.audio: foot = ("step",g,gain)
                    else: b.play(f"step_{g}",far*gain,pan,1+.05*math.sin(s.time*37.),s.time)
        sample=getattr(s.hang,"wind_sample",None)
        if not s.wind or not s.wind["speed"]:w=0.
        elif sample and sample[0]==s.time and sample[1] is s.wind:w=sample[2]
        else:w=float(np.linalg.norm(wind_at(s.wind,np.array([s.time]))[0]))
        q = min(w / 12, 1.)
        if s.audio: return s.audio.tick(s,foot,pan,q,dt)
        if not b.around(s.time, w, getattr(s, "cam_eye", None), b.loop):
            b.loop("wind", .9 * q ** .8); b.loop("leaves", .55 * q if s.st.world.ground.type == "grass" else 0.)
        if b.wearing: b.rustle(s.time, s.D[:, 0], s.P[:, 0], s.actor_transform() @ s.st.root, b.loop, far)
        b.loop("bgm", .5)
        if getattr(s.st, "climate", None):
            for name, level in s.st.climate.levels(s.time).items(): b.loop(name, level)

    def walkable(s, p, r=.22, end=None):
        """置いてある物の円から押し出す"""
        if getattr(s, "interactions", None):
            r = max(r, s.interactions.radius)
        if getattr(s,"hinges",None):
            s.hinges.select(s.rules.variables)
        if hasattr(getattr(s,"damage",None),"push"):
            p = s.damage.push(p,r)
        if s.contacts:
            height = s.st.spec["character"]["body"]["height"]
            lift = 0.
            if s.rider:
                lift = s.rider.z - s.st.height(*s.pos)
            elif s.clips.air is not None and hasattr(s, "P"):
                lift = max(0., min(float((s.P[v, 0, 2]-s.low[n]).min()) for n, v in s.foot.items()) * s.st.scale)
            if end is None: return s.contacts.push(p, r, height, lift)
            return s.contacts.move(s.pos, p, r, height, s.time, end, lift)
        for _ in range(2):
            d = p - s.solid[:, :2]; q = np.hypot(*d.T) if len(d) else np.zeros(0); h = np.flatnonzero(q < s.solid[:, 2] + r) if len(d) else ()
            for k in h: p = s.solid[k, :2] + (d[k] / max(q[k], 1e-6) if q[k] > 1e-6 else np.array([1., 0])) * (s.solid[k, 2] + r)
            if not len(h): break
        return p

    def emote(s, dt):
        s.blink -= dt; b = max(0., 1 - abs(s.blink + .09) / .09) if s.blink < 0 else 0.
        if s.blink < -.18: s.blink = 1.5 + (s.time * 7.13) % 3.
        face = s.mood[0] if s.rules and s.time < s.mood[1] else s.face
        mix = (s.cues.face() if s.cues else None) or ({face: 1.} if face else {})
        want = {k: float(np.ravel(v)[0]) for k, v in film.solve({**mix, "blink": max(b, mix.get("blink", 0.))}, marks=s.st.marks).items()}; a = 1 - math.exp(-dt * 10)
        for k in set(want) | set(s.weights): s.weights[k] = want.get(k, 0.) if "Blink" in k else s.weights.get(k, 0.) + (want.get(k, 0.) - s.weights.get(k, 0.)) * a
        s.weights = {k: v for k, v in s.weights.items() if abs(v) > 1e-4}

    def actor_transform(s):
        """接地と描画で共有する人物の向きと位置。"""
        a = math.radians(s.yaw)
        T = np.eye(4)
        T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
        T[:3, 3] = [*s.pos, s.rider.z if s.rider else s.floor_height()]
        return T

    def actor_weights(s):
        """操作画面と同期先で同じ表情・衣装・膝の補正を使う。"""
        st = s.st
        w = dict(s.weights)
        if getattr(s,"ipc_guard",None):
            w.update(s.ipc_guard.belt.weights)
        if s.dress and s.dress.off: w |= s.dress.tuck
        for k, v in move.knee_keys(move.knee_angles(st.rig, s.D)).items():
            if k in st.base.face.keys: w[k] = max(w.get(k, 0.), float(v[0]))
        return w

    def seen_face(s, D, P, root, eye, w):
        """カメラの向きに合わせた顔の補正（斜め・見上げ・見下ろし）と鼻の印を足した重み。静止画・動画と同じ計算。自分にも、通信の相手にも使う。actor_weights に入れると、相手の画面へ自分のカメラの補正が届いてしまう"""
        st = s.st; h = st.rig.i["Head"]
        far = max(float(np.linalg.norm(np.asarray(eye) - root[:3, :3] @ P[h, 0] - root[:3, 3])), .1)
        px = s.size[1] / (2 * film.camera.tan_half(s.cam["lens"]) * far) / 1000 * st.scale
        for k, v in film.seen(st.rig, D, P, root, eye, w, _angle_fix(s.look), st.marks, st.base.parts.get("鼻の印"), px).items(): w[k] = w.get(k, 0.) + v
        return w

    def draw(s, read=False):
        if s.local_physics is not None:
            budget = getattr(s, "sim_budget", None)
            if budget and (budget.far or budget.rest):
                s.local_physics.suspend()
                return s._draw(read)
            return s.local_physics.render(s,s._draw,read)
        return s._draw(read)

    def _draw(s, read=False, deform=None):
        st, R = s.st, s.st.R
        T = s.actor_transform()
        root = T @ st.root
        if getattr(s,"damage",None): s.damage.upload(R)
        climate = getattr(st, "climate", None)
        # プレイ中の濡れと積雪は下の cover で更新する。背景を毎コマ再登録すると古い描画データが残る。
        if climate: climate.surface(R, s.time, s.footsteps is not None)
        if s.footsteps is not None: s.footsteps.draw(R,s.time)
        lods = getattr(st.world,"model_lods",{})
        for n,V in st.world.update(s.time).items():
            if n in lods: continue
            st._part(n)
            R.add(st.moving[n], V=V, recalc_normals=not st._flat_moving[n], skip_weld=st._flat_moving[n])
        if s.rules: s.cast.draw(R, s.time)
        w = s.actor_weights()
        # 遠い姿勢補正だけ最大0.3mmまで保留。顔・近接・映像出力は全精度。
        pixel=max(0.,min(s.cam["dist"],s._cam_dist or s.cam["dist"])-1.)*.027/(.001*s.cam["lens"]*s.size[1])
        tolerance=min(.0003,.16*pixel)/st.scale
        # 顔の補正はカメラの位置で決まるので、頭の位置だけ先に出してカメラを決め、そのあとで形を送る
        h = st.rig.i["Head"]; head = root[:3, :3] @ (s.D[h, 0] @ (st.base.landmarks["head_center"] - st.rig.H[h]) + s.P[h, 0]) + root[:3, 3]; foot = T[:3, 3]; k = np.clip((s.cam["dist"] - 1.) / 2.2, 0, 1); at = head * (1 - k) + (foot + (head - foot) * .62) * k; want_e = at + s.cam["dist"] * s.cam["lens"] / 45 * direction(s.cam["yaw"], s.cam["pitch"]); e = s._avoid_camera(at, want_e); eff_d = float(np.linalg.norm(e - at)); k2 = np.clip((eff_d - 1.) / 2.2, 0, 1); at = head * (1 - k2) + (foot + (head - foot) * .62) * k2; s.cam_eye = e
        w = s.seen_face(s.D, s.P, root, e, w)
        M = play_shape.pose(R, st.base, s.D, s.P, root, w, tolerance)
        if s.clips.acts: s.clips.acts.draw(R, s.D, s.P, root)
        if s.dress: s.dress.draw(root, w, tolerance)
        from .core.render import fov_of, look_at
        interaction = getattr(s, "interactions", None)
        if interaction and interaction.target:
            at = np.asarray(interaction.target["at"])
            e = at + interaction.zoom * interaction.target["distance"] * direction(s.cam["yaw"],s.cam["pitch"])
            s.cam_eye = e
        view=look_at(e,at)
        s.cam_right=view[0,:3].copy()
        if getattr(s, "network", None):
            s.network.draw(s, M)
        elif deform is not None:
            deform(M)
        for lod in lods.values(): lod.draw(R,e,s.time)
        extra = dict(actor_pos=(float(s.pos[0]), float(s.pos[1]), float(foot[2]), .38, 1.)) if getattr(s, "_has_actor_pos", False) else {}
        sky, source, lights = s.sky, s.look, st.world.lights
        if climate:
            sky = climate.sky(s.time, sky, source)
            if "held" in sky: sky["held"] += (lambda t: st.world.drift(R, t, st),)
            climate.cover(R, st.world, s.time, s.trail)
            climate.flakes(R, st.world, s.time, e, -view[2, :3])
            if s.sun: sky.update(s.sun); sky.pop("held", None)
        if st.lighting:
            from .lighting import resolve
            sky, source, lights, st.light_report = resolve(st.lighting, sky, source, lights, float(s.time))
            if s.sun: sky.update(s.sun)
        look, ss = s.display.render(source)
        if s.display.target: look["scale"] = s.resolution.percent
        if s.display.occlusion: look["blockers"] = s.blockers
        if getattr(s, "effects", None):
            points = film.anchors(st.rig, s.D, s.P, root, st.spec["character"]["body"]["height"],
                                  marks=st.marks) if s.effects.tracked else {}
            extra["vfx"] = s.effects.layers(s.time-s.effect_start, points, 0, sky)
        if s.cues and s.cues.effects:
            points = film.anchors(st.rig, s.D, s.P, root, st.spec["character"]["body"]["height"], marks=st.marks)
            extra["vfx"] = play_control.merge([*([extra["vfx"]] if "vfx" in extra else []), *s.cues.layers(s, points, sky)])
        inked, trail = s.sakuga.inked(s.time) if s.sakuga else ((), False)
        if inked or trail: s.sakuga.ink.range(s, view, perspective(fov_of(s.cam["lens"]), s.size[0] / s.size[1]), root, w, tolerance, head, foot + [0, 0, .8])
        def render(look,ss):
            if not interaction:
                return frame(look,ss)
            names = interaction.draw(s)
            restore = [n for n in names if n in R.mesh and not R._mesh_cache[n].get("hidden")]
            try:
                for n in restore:
                    R.show(n,False)
                return frame(look,ss)
            finally:
                for n in restore:
                    R.show(n,True)

        def frame(look,ss):
            return R.frame(view, perspective(fov_of(s.cam["lens"]), s.size[0] / s.size[1]), sky, look, s.size, ss=ss, head=head, focus=foot + [0, 0, .8], time=s.time, lamps=lights, dim=getattr(st, "dim", (1, 1, 1)), world_dim=st.world.tint, ground=st.ground, focal=(float(np.linalg.norm(e - head)), s.cam["lens"]), wind=st.spec["world"].get("wind"), read=read, **extra)
        try:
            o=render(look,ss)
        except RuntimeError as error:
            if s.display.upscale=="native" and s.display.temporal=="off": raise
            R.reset_history()
            fallback=graphics.native(s.display)
            opts,ss=fallback.render(source)
            if fallback.occlusion: opts["blockers"]=s.blockers
            o=render(opts,ss)
            s.fallback=f"{s.display.upscale} / {s.display.temporal} を解除して従来描画に復帰（{error}）"
            print(s.fallback,file=sys.stderr)
            s.display=fallback
            s.resolution=graphics.Resolution(fallback)
        if inked or trail:
            seen, ink = play_fx.View(s, view, root), s.sakuga.ink
            if trail: ink.keep(s.time, seen)
            if inked and ink.draw(inked, s.time, seen) and read: o = ink.look(s.size)
        return s.overlay(o, lambda: play_fx.View(s, view, root))

    def overlay(s, o, view=None):
        """体力や時間を重ねる。変わった時だけ描き直す。o: 読み戻した絵（無ければ画面側で重ねる）。view: 作画演出のカメラ"""
        d = s.st.R.d
        if getattr(s, "sakuga", None) and view:
            hud = None
            if s.rules:
                k = (s.size, game.hud_key(s.rules))
                if k != getattr(s, "_fx_key", None): s._fx_key, s._fx_hud = k, np.ascontiguousarray(game.hud(s.rules, s.size))
                hud = s._fx_hud
            over = s.sakuga.draw(s.time, view, hud)
            if over is not None:
                s.shown = s._drawn = True
                d.hd_set.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                d.hd_set(*s.size, over.ctypes.data)
                return None if o is None else play_fx.blend(o, over)
            if getattr(s, "_drawn", False):                 # 作画が終わったら、文字だけの表示へ戻す
                s._drawn = False
                s.seen = None
        if not s.rules:
            if getattr(s, "shown", False): d.hd_set(0, 0, None); s.shown = False
            return o
        k = (s.size, game.hud_key(s.rules))
        if k != s.seen:
            s.seen,s.hud=k,np.ascontiguousarray(game.hud(s.rules,s.size))
            s.shown=True
            s._hud_pixels=None
            d.hd_set.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
            d.hd_set(*s.size,s.hud.ctypes.data)
        if o is not None:
            # 読み戻した絵だけに重ねる。透明画素を除き、半透明の縁も8ビットで同じ丸めにする。
            if s._hud_pixels is None:
                rgba=s.hud.reshape(-1,4)
                ids=np.flatnonzero(rgba[:,3])
                src=rgba[ids].astype(np.uint16)
                s._hud_pixels=ids,255-src[:,3:],src[:,:3]*src[:,3:]+127
            ids,weight,add=s._hud_pixels
            image=o[...,:3].copy()
            dst=image.reshape(-1,3)
            dst[ids]=(dst[ids]*weight+add)//255
            return image

    def save(s):
        """太陽・見た目・カメラを、元の設計値へ書き戻す（ほかの項目には触れない）"""
        before = graphics.save_state(s.path)
        if before is None:
            raise ValueError(f"作品が移動されました（{s.path}）")
        source = s.path.read_text("utf8")
        if (s.path, source) != s._loaded_project:
            raise ValueError("別の場所で作品が変更されました。Rで再読込してください")
        q = graphics.read_for_save(source)
        q["look"] = dict(q.get("look") or {}, preset=s.look["preset"])
        if s.sun:
            # normalize と同じく world: null は未指定。光を動かしたときだけ書き足す。
            if q.get("world") is None:
                q["world"] = {}
            world = q["world"]
            world["sky"] = (world.get("sky") or {}) | {k: round(v, 1) for k, v in s.sun.items()}
        c = s.cam; one = dict(name="play", t=1., size=list(s.size), place=[round(float(x), 2) for x in s.pos], turn=round((s.yaw + 180) % 360 - 180, 1), motion={"type": "idle"}, camera=dict(target="body" if c["dist"] > 2 else "face", yaw=round((c["yaw"] - s.yaw + 180) % 360 - 180, 1), pitch=round(c["pitch"], 1), lens=round(c["lens"], 1), distance=round(c["dist"] * c["lens"] / 45, 2)))
        if s.face: one["expression"] = [{"t": 0, s.face: 1.}]
        q["stills"] = [x for x in q.get("stills", []) if x.get("name") != "play"] + [one]
        S.normalize(q)
        saved = graphics.save_json(s.path, q, before, indent=1)
        s._loaded_project = (s.path, saved)
        s.stamp = s.path.stat().st_mtime


def _display_keys(g, win, i):
    cfg = g.display
    look = win.filled if hasattr(type(win), "filled") else lambda: None
    filled, before = look(), getattr(g, "_filled", None)
    g._filled = filled
    if before is not None and filled != before:     # Mac の緑のボタンなど、外から変わった時だけ従う（隠した窓は、全画面にしても印が付かない）。全画面の大きさを窓の大きさとして覚えない
        cfg = replace(cfg, fullscreen=filled)
    if not cfg.fullscreen:
        cfg = replace(cfg, size=(max(64,i.w), max(64,i.h)))
    if i.hit[116]:
        levels = graphics.LEVELS
        cfg = replace(cfg, quality=levels[(levels.index(cfg.quality)+1)%len(levels)])
        # FSR 1と縦横2倍は併用できない。F5で「高」を選んだ間だけ拡大を休む。
        if cfg.quality == "high" and cfg.upscale == "fsr1":
            g._before_high = dict(upscale=cfg.upscale, scale=cfg.scale, target=cfg.target, temporal=cfg.temporal)
            cfg = graphics.native(cfg)
            g.resolution = graphics.Resolution(cfg)
        elif cfg.quality == "custom" and getattr(g, "_before_high", None):
            cfg = replace(cfg, **g._before_high)
            g._before_high = None
            g.resolution = graphics.Resolution(cfg)
    if i.hit[117]:
        cfg = replace(cfg, vsync=not cfg.vsync)
    if i.hit[118]:
        cfg = replace(cfg, limit=next((x for x in (30,60,120,144) if x>cfg.limit), 0))
    if i.hit[122]:
        cfg = replace(cfg, fullscreen=not cfg.fullscreen)
    if i.hit[120]:
        g._before_high = None
        cfg = graphics.default()
        g.resolution = graphics.Resolution(cfg)
    if i.hit[122] or i.hit[120]:
        if not win.mode(cfg.fullscreen, *cfg.size):
            raise RuntimeError("表示モードを変更できません")
        g._filled = look()
    g.display = cfg
    g.size = (max(i.w,64), max(i.h,64))


def _player_keys(i):
    """遊ぶ人には、制作用の操作（太陽・レンズ・材質の切り替え・設計値への保存と作り直し・制御の切り替え）を渡さない"""
    for k in (*b"RTV", 112, 219, 221):
        i.hit[k] = i.down[k] = 0
    if i.down[17]: i.hit[ord("S")] = 0
    i.right = 0


def settle():
    """場面を読み込んだ後に呼ぶ。不要な物を片づけ、残った場面の部品を自動の片づけの対象から外す。
    外さないと、遊んでいる間に部品を全部調べ直して、約45ミリ秒止まる。前の場面は、ここで片づく。"""
    gc.unfreeze()
    gc.collect()
    gc.freeze()


def run(project, size=(1280, 720), show=True, script=None, *, display=None,
        settings_path=None, save_display=False, stats=False, control="legacy", resume=False, window="native",
        network=None, player=None):
    """window：native は従来の窓、sdl はSDL3の窓（halo/window.py）。scriptでは固定刻み。画面設定やfps上限はゲーム時刻に持ち込まない。
    player：単体のアプリ（halo/package）で遊ぶ時の dict(title, save, opened)。opened(g) は窓を開いた直後に呼ぶ。題名を変え、制作用のキーと設計値の見張りを切る。"""
    from collections import deque
    cfg = display or graphics.Display(size=size, vsync=script is None)
    g = Game(project, cfg.size, display=cfg, control=control, save=player and player.get("save"),
             local_physics=not network)
    name = player["title"] if player else "LidaHaloEngine"
    path = settings_path or g.path.with_name("play.display.json")
    d = g.st.R.d
    from .window import choose
    win = choose(window, d)
    i = Input()
    n = frames = 0
    spent = deque(maxlen=600)
    note = ""
    display_error = None
    initial_effects = dict(toon=cfg.toon.copy(), real=cfg.real.copy())
    if network and resume:
        raise ValueError("複数人の再参加にはホストの進行を使います。--resume は外してください")
    if resume: g.slot.load(g)
    meter = None
    queue = graphics.DisplayQueue(d)
    reflex = graphics.Reflex(d)
    try:
        if network:
            from .play_network import Session
            Session(g, **network)
        if not win.open(*cfg.size, name, int(show)):
            raise RuntimeError("窓を開けません")
        if cfg.fullscreen and not win.mode(1, *cfg.size):
            raise RuntimeError("全画面にできません")
        if player and player.get("opened"): player["opened"](g)
        if script is None:
            from .acoustics.device_state import attach_registered
            g.bank.connect()
            attach_registered(g.bank)
            if g.audio: g.audio.attach(g.bank)
            for x in g.bank.notes:
                print(x)
        if stats or cfg.target:
            meter = graphics.FrameStats(d)
        last = said = time.perf_counter()
        settled = None
        while True:
            if g.st is not settled:                         # 始まり・作り直し・別の場面へ移った後
                settled = g.st                              # 先に前の場面を手放してから片づける
                settle()
                last = time.perf_counter()
            paced = graphics.pace(last, g.display.limit if script is None else 0)
            visible = show and not win.minimized()
            if visible and g.display.vsync and g.display.queue_limit:
                queue.wait()
            ready = time.perf_counter()
            reflex.begin(visible and g.display.reflex and win.kind == "native")
            # 入力を取る直前の時計を使い、表示待ちも実時間の進行に含める。
            now = time.perf_counter()
            win.poll(i)
            if player: _player_keys(i)
            if i.closed or i.hit[27]: break
            if win.minimized():
                reflex.close()
                g.st.R.reset_history()
                time.sleep(.03)
                last = said = time.perf_counter()
                n = 0
                if meter: meter.previous = meter.refresh = None
                continue
            dt = min(now-last,.05) if script is None else 1/FPS
            last = now
            if script is not None and script(frames, i, g) is False: break
            invalid_display = False
            try:
                _display_keys(g, win, i)
            except ValueError as exc:
                # 窓サイズ更新で、起動後に変わった効果が不正と分かった場合だけ復帰する。
                try:
                    replace(g.display)
                except ValueError:
                    g.display = replace(g.display, **{k: v.copy() for k, v in initial_effects.items()})
                else:
                    raise
                display_error = f"画面設定を保存できません（{exc}）。画面効果を起動時の値に戻しました"
                note = "　" + display_error
                win.title(name+note)
                save_display = False
                invalid_display = True
            # Macでは固定解像度で起動しても、F9で動的解像度に戻る。
            if meter is None and g.display.target:
                meter = graphics.FrameStats(d)
            said_now = play_control.keys(g, i) if not network else None
            if network and any(i.hit[k] for k in (112, 113, 114)):
                said_now = "複数人の進行はホストと同期中です"
            if said_now:
                note = "　"+said_now
                win.title(name+note)
                if player:
                    said = now  # 直前の通知からの経過時間で、新しい通知をすぐ消さない
            start = time.perf_counter()
            if not g.step(i, dt): break
            t = time.perf_counter()
            reflex.render()
            shown, submit = win.present(g.draw, g.display.vsync)
            spent.append(submit-t)
            if not shown:
                raise RuntimeError("ゲーム画面を表示できません")
            if meter:
                meter.data["queue_wait_ms"].append((ready-paced)*1000)
                meter.data["reflex_wait_ms"].append((now-ready)*1000)
                meter.data["scale_pct"].append(g.resolution.percent)
                meter.record(start, t, submit, time.perf_counter(),g.resolution)
            n += 1
            frames += 1
            if g.dress and (text := g.dress.text()) != g.dress.note:
                g.dress.note, note = text, "　"+text if text else ""
                win.title(name+note)
            if getattr(g, "save_note", None):
                note, g.save_note = "　" + g.save_note, None
                win.title(name+note)
            if not invalid_display and (save_display or i.hit[119]):
                try:
                    dest = Path(path).resolve()
                    if any(dest == source.resolve() or (dest.exists() and source.exists() and dest.samefile(source))
                           for source in (g.home, g.path, g.slot.path)):
                        raise ValueError("作品または進行の保存先と重なっています")
                    g.display.write(path)
                    display_error = None
                    note = "　画面設定を保存"
                except (OSError, ValueError) as e:
                    display_error = f"画面設定を保存できません（{e}）"
                    note = "　" + display_error
                win.title(name+note)
                if player:
                    said = now
                save_display = False
            if player and now-said > 3:
                win.title(name)                                     # 設定や保存の知らせを消す
                said, note = now, ""
            elif not player and now-said > 1 and script is None:
                if not network:
                    try:
                        stamp = g.path.stat().st_mtime
                        if stamp != g.stamp or i.hit[ord("R")]:
                            win.title("LidaHaloEngine — 作り直しています")
                            try: g.load(); note = ""
                            except ValueError as e: note = f" — 設計値の誤り: {e}"; g.stamp = stamp
                            last = time.perf_counter()
                    except OSError as e:
                        note = f" — 作品を読み込めません。再読込は R（{e}）"
                cfg = g.display
                mode = ""
                if network:
                    link = g.network
                    status = "参加待ち" if not link.tick else ("応答待ち" if link.sent-link.tick > 16 else "同期中")
                    if link.failure is not None:
                        status = "再参加中" if link.rejoining else "場面移動を保留（Rで再参加）"
                    mode = f"  {link.client.peer} {status}"
                win.title(f"LidaHaloEngine{mode}  毎秒 {n/(now-said):.0f} コマ  {g.size[0]}×{g.size[1]} "
                           f"{cfg.quality} {cfg.upscale} {g.resolution.percent}% {cfg.temporal} 同期{'有' if cfg.vsync else '無'} 上限{cfg.limit or 'なし'} "
                           f"レンズ {g.cam['lens']:.0f}mm  太陽 {g.sky['sun_yaw']:.0f}°/{g.sky['sun_pitch']:.0f}°{note}")
                n, said, note = 0, now, ""
        if meter: latency = dict(queue=queue.report(),reflex=reflex.report())
    finally:
        if getattr(g, "network", None):
            g.network.close()
        reflex.close()
        if meter: d.hr_play_time(0, None)
        g.bank.close()
        win.close()
        g.slot.wait()
        gc.unfreeze()
    result = dict(frames=frames, draw_ms=round(float(np.median(spent))*1e3, 2) if spent else None)
    if display_error:
        result["display_error"] = display_error
    if meter:
        result["stats"] = meter.report()
        result["latency"] = latency
        d.hr_fsr_version.restype=ctypes.c_char_p
        result["display"] = dict(**graphics.adapter(d),upscale=g.display.upscale,temporal=g.display.temporal,
                                 scale=g.resolution.percent,fallback=g.fallback,fsr_version=d.hr_fsr_version().decode())
    return result
