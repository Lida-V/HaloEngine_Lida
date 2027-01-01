"""街のカットの時刻と粒子。設計は描画用の写しに限り、作品には書き戻さない。"""
from bisect import bisect_left
from copy import deepcopy
import json
from pathlib import Path

from .. import spec
from ..world import SKIES


TIMES = {"morning":"morning","sunset":"evening","night":"night"}
PARTICLES = {"sakura":"花びら","snow":"雪","embers":"火の粉"}
SPEEDS = {"walk":1.3,"run":2.8,"idle":0.,"jump":0.,"turn":0.}
RELATIVE = "particles.json"
FPS = 24
WARMUP = 1.


def interval_frames(interval,seconds):
    """出力コマの表示時刻 f/24 が開始以上、終了未満。途中のコマを丸めて早出ししない。"""
    if (type(interval) is not list or len(interval)!=2
            or any(type(v) not in (int,float) for v in interval)
            or not 0<=interval[0]<interval[1]<=seconds):
        raise ValueError("interval は映像の尺内で [開始秒,終了秒] の順に指定してください")
    frames = range(round(seconds*FPS))
    first,end = (bisect_left(frames,t,key=lambda f:f/FPS) for t in interval)
    if first>=end:
        raise ValueError("interval に表示できるコマがありません")
    return range(first,end)


def display_spans(row,seconds):
    """単一または複数の区間を出力コマに換算する。見えないコマを挟めない場合は連続指定を促す。"""
    if "intervals" not in row:
        return [interval_frames(row.get("interval",[0,seconds]),seconds)]
    periods = row["intervals"]
    if "interval" in row or type(periods) is not list or len(periods)<2:
        raise ValueError("1区間なら interval、複数の区間なら intervals にまとめて指定してください")
    spans = [interval_frames(period,seconds) for period in periods]
    if any(a.stop>=b.start for a,b in zip(spans,spans[1:])):
        raise ValueError("intervals は開始時刻の順に並べ、区間の間を少なくとも1コマ空けてください")
    return spans


def _layers(vfx,amount,layers,interval=None,intervals=None):
    if (interval is not None or intervals is not None) and (vfx is None or layers is not None):
        raise ValueError("表示区間は対象の vfx と同じ階層に指定してください")
    if type(amount) not in (int,float) or (vfx is None and amount!=1):
        raise ValueError("量はそれぞれの効果に指定してください")
    if layers is None:
        if vfx is None:
            return []
        layers = [dict(vfx=vfx,amount=amount)]
        if interval is not None:
            layers[0]["interval"] = interval
        if intervals is not None:
            layers[0]["intervals"] = intervals
    elif vfx is not None or not isinstance(layers,list) or not 1<=len(layers)<=len(PARTICLES):
        raise ValueError("効果は1〜3種類を層ごとに指定し、単一指定と併用しないでください")
    rows = []
    for item in layers:
        if not isinstance(item,dict) or set(item)-{"vfx","amount","interval","intervals"}:
            raise ValueError("粒子層に指定できるのは vfx・amount・interval・intervals です")
        name,n = item.get("vfx"),item.get("amount",1.)
        if not isinstance(name,str) or name not in PARTICLES:
            raise ValueError("対応する粒子は桜の花びら、雪、火の粉です")
        if any(row["vfx"]==name for row in rows):
            raise ValueError("同じ粒子の指定が重複しています")
        if type(n) not in (int,float) or not .25<=n<=3:
            raise ValueError("粒子の量は0.25〜3倍で指定してください")
        rows.append(dict(vfx=name,amount=n))
        for key in ("interval","intervals"):
            if key in item:
                rows[-1][key] = deepcopy(item[key])
    return rows


def _particles(rows,seconds,speed):
    from ..vfx import recipes,validate
    from ..vfx.stack import insert
    # 1秒ぶん先に解いてから撮影する。短い試写の先頭でも粒子が既に舞っている。
    duration = seconds+WARMUP
    design = recipes.new([(PARTICLES[r["vfx"]],dict(amount=r["amount"])) for r in rows],fps=12)
    extra = []
    for layer in design["layers"]:
        # 進む方向（世界の−Y）へ発生源を動かす。放出済みの粒子の位置は動かさない。
        emit = min(30.,duration)
        layer["keys"] = [[0.,0.,0.,0.],[emit,0.,-speed*emit,0.]]
        count = layer["count"]
        # 発光の土台など開始時に一度だけ出す層は、尺に合わせて増やさない。
        if layer.get("emit",0)>0:
            count = max(1,round(count*emit/layer["emit"]))
            layer["emit"] = emit
        if layer["group"]==PARTICLES["sakura"]:
            layer["shape"]["radius"] = 1.6
        if layer["group"]==PARTICLES["embers"]:
            layer["origin"][0] = -.65
        # 長い降雪を1層の上限で切り捨てない。余りは独立した乱数の層として足す。
        layer["count"] = min(4096,count)
        while count>4096:
            count -= 4096
            piece = dict(layer,count=min(4096,count))
            # insert は同じ seed の複数層を一組にする。分割片には新しい番号が必要。
            piece.pop("seed",None)
            extra.append(piece)
    if extra:
        design,_ = insert(design,extra)
    design = recipes.fit(design)
    design["clock"] = [[0.,WARMUP],[seconds,duration]]
    return validate(design)


def _cues(rows,seconds,lead_frames):
    cues = []
    frames = round(seconds*FPS)-lead_frames
    for r in rows:
        spans = display_spans(r,frames/FPS)
        for i,span in enumerate(spans):
            # 同じパスの配置は Timeline が時計を共用する。区間ごとに別の開始位置を持たせる。
            source = RELATIVE if len(rows)==1 else "particles_"+r["vfx"]+".json"
            if len(spans)>1:
                source = f'particles_{r["vfx"]}_{i+1}.json'
            cues.append(dict(vfx=r["vfx"],source=source,t=(span.start+lead_frames)/FPS,seconds=len(span)/FPS))
    return cues


def _clip(design,cue):
    # 立体の花びらは透明度曲線を使えない。各効果の表示をカットの時刻で切り、
    # 効果内の時計は通しのまま進める。後半だけでも、乱数と発生源が先頭へ戻らない。
    layers = [q for q in design["layers"] if q["group"]==PARTICLES[cue["vfx"]]]
    start = design["clock"][0][1]+cue["t"]
    end = cue["seconds"]
    return dict(design,layers=layers,clock=[[0.,start],[end,start+end]])


def plan(project,raw,*,lighting=None,vfx=None,amount=1.,seconds=2.,layers=None,motion="walk",speed=None,
         interval=None,intervals=None,lead_frames=0):
    """照明と効果の指定を検査する。既存の太陽や天候の制御には割り込まない。"""
    if lighting is not None and (not isinstance(lighting,str) or lighting not in TIMES):
        raise ValueError("対応する時刻は朝、夕方、夜です")
    rows = _layers(vfx,amount,layers,interval,intervals)
    if not isinstance(motion,str) or motion not in SPEEDS:
        raise ValueError("時刻・粒子を指定できない動作です")
    if speed is None:
        speed = SPEEDS[motion]
    from ..move.act import SPEED
    lo,hi = SPEED.get(motion,(0.,0.))
    if type(speed) not in (int,float) or not lo<=speed<=hi:
        raise ValueError("動作と粒子の移動速度が一致しません")
    if type(seconds) not in (int,float) or not .25<=seconds<=30:
        raise ValueError("演出の尺は0.25〜30秒です")
    project = Path(project)
    folder = project if project.is_dir() else project.parent
    cfg = spec.normalize(raw)
    fx = dict(lighting=lighting,vfx=vfx,amount=amount,seconds=seconds,operations=[],
              requires=["render"] if lighting or rows else [],artifacts=[])
    if motion!="walk" or speed!=SPEEDS["walk"]:
        fx.update(motion=motion,speed=speed)
    if layers is not None:
        fx["layers"] = rows
    if lighting:
        if cfg["look"]["preset"]=="clay" or (folder/"climate.json").exists():
            raise ValueError("無地の描画または既存の気象制御と時刻指定が重なります")
        if (folder/"lighting.json").exists():
            lights = spec.read_design(folder,"lighting")
            if any(light["id"]=="sun" for light in lights.get("lights",[])):
                raise ValueError("既存の太陽の設定と時刻指定が重なります")
        fx["sky"] = dict(SKIES[TIMES[lighting]])
        fx["operations"].append("world.sky")
    if rows:
        if raw.get("vfx") or any(s.get("vfx") for s in (raw.get("movie") or {}).get("shots",[])):
            raise ValueError("既存の効果を保持するため、新しい粒子との重ね方を確認してください")
        fx["design"] = _particles(rows,seconds,speed)
        fx["artifacts"].append(RELATIVE)
        if any("interval" in r or "intervals" in r for r in rows):
            if type(lead_frames) is not int or not 0<=lead_frames<round(seconds*FPS):
                raise ValueError("先頭から取り除くコマ数を確認してください")
            fx["timed"] = _cues(rows,seconds,lead_frames)
            fx["lead_frames"] = lead_frames
            if layers is None:
                for key in ("interval","intervals"):
                    if key in rows[0]:
                        fx[key] = rows[0][key]
            if len(fx["timed"])==1:
                fx["design"] = _clip(fx["design"],fx["timed"][0])
            else:
                fx["artifacts"].extend(c["source"] for c in fx["timed"])
        fx["operations"].append("vfx.particles")
    return fx


def apply(raw,shot,fx,out):
    """Stage用の設計とカットを返す。VFX素材は別版の出力先だけに作る。"""
    scene,take = deepcopy(raw),deepcopy(shot)
    if fx["lighting"]:
        world = scene.setdefault("world",{})
        world["sky"] = (world.get("sky") or {}) | fx["sky"]
        # place の空は、spec の既定値と同じ値（たとえば朝の星0）を上書きしない。
        for item in world.get("items",[]):
            if item["type"]=="place":
                item["time"] = TIMES[fx["lighting"]]
    if fx["vfx"] or fx.get("layers"):
        from ..vfx import cues
        motion = take.get("motion",{})
        kind = fx.get("motion","walk")
        speed = motion.get("speed",0. if kind not in ("walk","run") else None)
        if (take.get("vfx") or take.get("seconds")!=fx["seconds"] or motion.get("type")!=kind
                or type(speed) not in (int,float) or speed!=fx.get("speed",SPEEDS["walk"])):
            raise ValueError("カットの既存の効果、動作、速度、または尺を確認してください")
        base = Path(out).resolve()
        designs = {RELATIVE:fx["design"]}
        if fx.get("timed"):
            # 計画から渡されたパスをそのまま出力先として使わない。
            rows = _layers(fx["vfx"],fx["amount"],fx.get("layers"),fx.get("interval"),fx.get("intervals"))
            timed = _cues(rows,fx["seconds"],fx["lead_frames"])
            if timed!=fx["timed"]:
                raise ValueError("粒子の設計と再生時刻を確認してください")
            settings = []
            for cue in timed:
                name = cue["source"]
                if name!=RELATIVE:
                    designs[name] = _clip(fx["design"],cue)
                settings.append(dict(source=str(base/name),backdrop="auto",t=cue["t"],seconds=cue["seconds"]))
        else:
            settings = [dict(source=str(base/RELATIVE),backdrop="auto")]
        take["vfx"] = cues(settings)
        for name,design in designs.items():
            with (base/name).open("x",encoding="utf8") as fp:
                json.dump(design,fp,ensure_ascii=False,indent=2,allow_nan=False)
    return scene,take


def _drawn(clip,design,t,tick,counts):
    if clip.sim.tick!=tick or clip.sim.design!=design:
        raise ValueError("粒子の設計または再生位置が一致しません")
    drawn = dict.fromkeys(range(len(design["layers"])),0)
    if clip.settings.keys()!=drawn.keys() or clip.sim.clouds.keys()!=drawn.keys():
        raise ValueError("描画した粒子の層が指定と一致しません")
    for i,_,data in clip.parts(t,[0.,0.,0.],1.):
        drawn[i] += len(data)
    for i,q in enumerate(design["layers"]):
        cloud = clip.sim.clouds[i]
        # 桜の花と花びらは別の層。寿命が尽きた粒を描画漏れと数えない。
        alive = (cloud.birth<=tick)&(tick<cloud.birth+cloud.lifetime)
        # 材質付きの粒は先端に加え、軌跡の各区間にも描画用の行がある。
        trail = min(tick,q.get("trail",0)) if "material" in q and "model" not in q else 0
        expected = int(alive.sum())*(1+trail)
        if cloud.q!=q or len(cloud.birth)!=q["count"] or drawn[i]!=expected:
            raise ValueError("粒子の発生数または描画層が一致しません "+q["name"])
        counts[q["group"]] += drawn[i]


def measure(motion,fx,frame):
    """表示直後に、区間内は生存数と描画行、範囲外はシミュレーションが止まっていることを照合。"""
    from ..vfx.sim import HZ,play_time
    timeline = getattr(motion,"_vfx",None)
    cues = fx.get("timed",[None])
    if not timeline or len(timeline.instances)!=len(cues):
        raise ValueError("描画時の粒子の記録がありません")
    t = frame/motion.fps
    tick = round((WARMUP+t)*HZ)
    counts = {q["group"]:0 for q in fx["design"]["layers"]}
    for cue,clip,actual in zip(cues,timeline.instances,timeline.items,strict=True):
        design = fx["design"]
        local = t
        if cue:
            if any(cue[k]!=actual.get(k) for k in ("t","seconds")) or Path(actual["source"]).name!=cue["source"]:
                raise ValueError("粒子の再生指定が一致しません")
            first = round(cue["t"]*FPS)
            end = first+round(cue["seconds"]*FPS)
            if not first<=frame<end:
                if clip.sim.tick!=(0 if frame<first else round((WARMUP+(end-1)/FPS)*HZ)):
                    raise ValueError("粒子が指定区間外で進んでいます")
                continue
            if cue["source"]!=RELATIVE:
                design = _clip(design,cue)
            local -= cue["t"]
        if round(play_time(design,local)*HZ)!=tick:
            raise ValueError("粒子の時計が映像と一致しません")
        _drawn(clip,design,local,tick,counts)
    if not fx.get("timed") and not all(counts.values()):
        raise ValueError("最終コマで指定された全効果の描画データを確認できません")
    return dict(tick=tick,frame=frame,counts=counts)


def verify(stage,motion,fx,samples=None):
    """通常は最終コマ、区間を指定した効果は出力全コマの記録も照合する。"""
    result = dict(lighting=fx["lighting"],vfx=fx["vfx"])
    if fx["lighting"]:
        actual = {k:stage.sky.get(k) for k in fx["sky"]}
        if actual!=fx["sky"]:
            raise ValueError("描画に使った空・太陽の設定が時刻指定と一致しません")
        result["sky"] = actual
    if fx["vfx"] or fx.get("layers"):
        rows = _layers(fx["vfx"],fx["amount"],fx.get("layers"),fx.get("interval"),fx.get("intervals"))
        lead = fx.get("lead_frames",0)
        expected = _particles(rows,fx["seconds"],fx.get("speed",SPEEDS["walk"]))
        timed = any("interval" in r or "intervals" in r for r in rows)
        if timed:
            cues = _cues(rows,fx["seconds"],lead)
            if cues!=fx.get("timed"):
                raise ValueError("粒子の指定区間と再生時刻が一致しません")
            if len(cues)==1:
                expected = _clip(expected,cues[0])
        if fx["design"]!=expected or abs(motion.F/motion.fps-fx["seconds"])>1e-8:
            raise ValueError("粒子の設計または再生位置が一致しません")
        if timed:
            if (not samples or motion.fps!=FPS or
                    [s["frame"] for s in samples]!=list(range(lead,motion.F))):
                raise ValueError("粒子の表示区間を全コマで確認できません")
            last = samples[-1]
        else:
            last = measure(motion,fx,motion.F-1)
        groups = {PARTICLES[r["vfx"]]:dict(r,draw_rows=last["counts"][PARTICLES[r["vfx"]]],
                                           emitted_limit=0) for r in rows}
        for q in expected["layers"]:
            groups[q["group"]]["emitted_limit"] += q["count"]
        if timed:
            for key,group in groups.items():
                counts = [s["counts"][key] for s in samples]
                spans = display_spans(group,len(counts)/FPS)
                if [i for i,n in enumerate(counts) if n>0]!=[f for span in spans for f in span]:
                    raise ValueError("粒子の指定区間外への表示または欠落があります "+key)
                group.update(first_frame=spans[0].start,last_frame=spans[-1].stop-1,rows_by_frame=counts)
                if len(spans)>1:
                    group["frame_ranges"] = [[span.start,span.stop] for span in spans]
        result.update(tick=last["tick"],frame=last["frame"],
                      draw_rows=sum(g["draw_rows"] for g in groups.values()),
                      emitted_limit=sum(g["emitted_limit"] for g in groups.values()))
        if fx.get("layers"):
            result["layers"] = list(groups.values())
        else:
            result.update(next(iter(groups.values())))
    return result
