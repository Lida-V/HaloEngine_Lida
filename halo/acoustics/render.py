"""時刻順で音源を並べ、バスを書き出す。録音装置を開かない。"""
import json
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from . import BUSES
from .scene import atmosphere,footsteps,group,listener
from .contact import Capture
from .synth import Synth, modes
from .space import Space
from ..sound import SR,Bank


def peak(x): return float(np.max(np.abs(x),initial=0))


def inspect(x):
    if not np.isfinite(x).all(): raise ValueError("音声に非有限値があります")
    return dict(peak=peak(x),rms=float(np.sqrt(np.mean(x*x,dtype=float))),over=int(np.count_nonzero(np.abs(x)>1)),
                dc=np.mean(x,axis=0,dtype=float).tolist())


def _outputs(out,protect):
    """音響の出力だけを調べ、素材やリンク先を上書きしない。"""
    from ..portable import _output_state
    if out.is_symlink() or (hasattr(out,"is_junction") and out.is_junction()):
        raise ValueError(f"音響の出力先にリンクは使えません: {out}")
    states={}
    for name in [f"{bus}.wav" for bus in (*BUSES,"mix")]+["audio.json"]:
        path=out/name
        states[path]=_output_state(path)
        if states[path] is not None and any(source.exists() and source.samefile(path) for source in protect):
            raise ValueError(f"動画または音声素材と音響の出力先が同じファイルです: {path}")
    return states


def render(st,P,cfg,out,*,protect=()):
    """全系統と検査結果が揃ってから差し替える。生成途中の失敗で前の音を消さない。"""
    from ..portable import _clean_staging,_publish
    out=Path(out)
    protect=tuple(map(Path,protect))
    before=_outputs(out,protect)
    out.mkdir(exist_ok=True,parents=True)
    staging=Path(tempfile.mkdtemp(dir=out,prefix=".halo-audio-"))
    generated={}
    def clean():
        if hasattr(staging,"is_junction") and staging.is_junction():
            return False
        return _clean_staging(staging,generated)

    try:
        result=_render(st,P,cfg,staging,generated)
        if _outputs(out,protect)!=before:
            raise RuntimeError(f"音響の書き出し中に出力先が変更されたため、保存を中止しました（{out}）")
        # 一括出力と同じく、最後の1本で失敗したときも先に置いたファイルを戻す。
        _publish(staging,before,{},generated)
    except BaseException as e:
        if not clean():
            raise OSError(f"音響の書き出しを中断しました。作業先に残したファイルを確認してください（{staging}）。{e}") from e
        raise
    if not clean():
        raise OSError(f"音響の書き出しは完了しましたが、作業先にファイルが残っています（{staging}）")
    return dict(result,wav=str(out/"mix.wav"),report=str(out/"audio.json"))


class _WavWriter:
    """SciPyがヘッダへ戻ってサイズを書き直す前の終端も記録する。"""
    def __init__(self):
        self.stream=None
        self.end=0
        self.parts=[]

    def __getattr__(self,name):
        return getattr(self.stream,name)

    def write(self,data):
        view=memoryview(data).cast("B")
        size=len(view)
        start=self.stream.tell()
        self.end=max(self.end,start+size)
        self.parts.append((start,view))
        written=self.stream.write(data)
        if written!=size:
            raise OSError(f"音声の書き込みが不完全です（{self.stream.name}）")
        return written

    def expected(self,start,end):
        # 波形は参照だけを保持し、ヘッダのサイズ欄の上書きも書いた順に反映する。
        block=bytearray(end-start)
        for pos,data in self.parts:
            left,right=max(start,pos),min(end,pos+len(data))
            if left<right:
                block[left-start:right-start]=data[left-pos:right-pos]
        return block


def _save_wav(path,samples):
    from ..portable import _write_new
    writer=_WavWriter()
    def write(stream):
        writer.stream=stream
        wavfile.write(writer,SR,samples)
        # scipy は先頭に巻き戻す。保存した長さを共通処理で照合できるよう末尾へ。
        if stream.seek(0,2)!=writer.end or writer.end<=samples.nbytes:
            raise OSError(f"音声の書き込みが不完全です（{path}）")
    return _write_new(path,write,compare=writer.expected)


def _render(st,P,cfg,out,generated):
    from ..portable import _write_new

    start=time.perf_counter()
    length=P.F/P.fps
    n=round(length*SR)
    bank=Bank(st.folder)
    synth=Synth(cfg,st.folder,bank)
    room=Space(cfg,st.world)
    events=cfg["events"].copy()
    water={}
    bed=None
    air=None
    if cfg["environment"]:
        # 風と木々は、場面の風の列と木の場所から計算する。自分の音を置いた作品・天候を変える作品・川の作品は、これまでどおり
        from .river import spatial as riverside
        if not {"wind","leaves"}&set(bank.own) and not getattr(st,"climate",None) and not riverside(st.world):
            from ..sfx import ambience
            place=None
            if "hearing" in cfg:
                from .hearing import resolve as where
                place=where(cfg["hearing"])["place"]
            air,breeze=ambience.scene(st.world,st.spec["world"],place,P,length,cfg["seed"])
            if air is not None: air=ambience.level(air)[:n].astype(np.float32)
        bed=atmosphere(st,P,bank,n,cfg["water_detail"],events,water,air is not None)
    if "rigid" in cfg: events+=Capture(cfg).until(length)
    if st.base and cfg["actor"]:
        steps=list(footsteps(st,P,cfg))
        if not cfg["cloth_motion"] and not cfg["contacts"] and not cfg.get("fabric") and "cloth" not in bank.own:
            # 1歩ごとの決まった衣ずれの代わりに、服の動きから計算する
            from ..sfx import feet,garment
            style=feet.settings(st.folder)["style"]
            worn,_=garment.voices(garment.measured(st.base,st.scale,P,garment.settings(st.folder)),length,style,cfg["seed"]+7)
            synth.worn=[r["wave"] for r in worn]
            steps=[e for e in steps if e["kind"]!="cloth"]+[dict(t=r["t"],kind="cloth",pos=r["pos"],gain=1.,worn=i) for i,r in enumerate(worn)]
        events.extend(steps)
        if cfg["cloth_motion"] or cfg["contacts"]:
            from .wardrobe import Wardrobe
            events.extend(Wardrobe(st,cfg).events(P))
    events=sorted((e for e in events if e["t"]<length),key=lambda e:e["t"])
    if water: water["rendered"]=sum(e["kind"] in ("bubble","drop") for e in events)
    planned=time.perf_counter()
    mix=cfg["mix"]
    master=np.zeros((n,2),np.float32)
    stats={}
    tracks=None
    if "hearing" in cfg:
        from .hearing import resolve,prepare
        from .hearing.offline import ears_at,mixdown,master as finish,report as heard
        from .river import riverbed,spatial
        bgm=None if "bgm" not in bank.set else np.resize(bank.set["bgm"][0],n)[:,None]*np.full(2,.353553,np.float32)
        river=riverbed(st,P,cfg["seed"],n) if bed is not None and spatial(st.world) else None
        probes=prepare(cfg,st.folder,st.world,st.spec,P.cams)
        tracks=mixdown(cfg,events,synth.render,group,n,lambda t:ears_at(P.cams,t),room,bed,bgm,river,probes=probes)
    for name in BUSES:
        if tracks is not None:
            x=tracks.pop(name)
            if name=="environment" and air is not None: x=x+air
            x=x*np.float32(mix.get(name,1.))
            stats[name]=inspect(x)
            path=out/(name+".wav")
            generated[path]=_save_wav(path,x)
            master+=x
            continue
        x=np.zeros_like(master)
        if name=="environment" and bed is not None:
            x+=bed[:,None]*.707107
            from .river import riverbed,spatial
            if spatial(st.world):
                x+=riverbed(st,P,cfg["seed"],n)
        if name=="environment" and air is not None: x+=air
        if name=="bgm" and "bgm" in bank.set:
            x+=np.resize(bank.set["bgm"][0],n)[:,None]*.353553
        for e in events:
            if group(e)!=name: continue
            dry=synth.render(e)
            i=round(e["t"]*SR)
            if cfg["space"]["tracking"]:
                from .tracking import follow
                y=follow(room,dry,e,P.cams,n-i)
            else:
                y=room.direct(dry,e,listener(P.cams,e["t"],room.measured))
            count=min(n-i,len(y))
            x[i:i+count]+=y[:count]
        if name not in ("bgm","game"): x=room.room(x)
        x*=mix.get(name,1.)
        stats[name]=inspect(x)
        path=out/(name+".wav")
        generated[path]=_save_wav(path,x)
        master+=x
    master*=mix.get("master",1.)
    info=inspect(master)
    if tracks is not None:
        listening=resolve(cfg["hearing"])
        master,levels=finish(master,listening)
        gain=10**(levels["gain_db"]/20)
    else:
        gain=min(1.,.96/max(info["peak"],1.e-10))
        master*=gain
    path=out/"mix.wav"
    generated[path]=_save_wav(path,master)
    analysis={}
    for e in events:
        if e["kind"] not in ("hit","gear"): continue
        name=e.get("material","metal")
        if name in cfg.get("resonators",{}):
            e["resonator"]=name
            continue
        if e.get("other") in cfg["measured"]: e["other_measured"]=True
        if e.get("other") in synth.models:
            from .elastic import excitation
            j,_,a=excitation(cfg["elastic"][e["other"]],np.asarray(e["other_local"]),np.asarray(e["other_axis"]))
            e.update(other_node=j,other_excitation=a.tolist())
        if name in synth.models:
            from .elastic import excitation
            j,_,a=excitation(cfg["elastic"][name],np.asarray(e.get("local",[0,0,0])),np.asarray(e.get("axis",[0,0,1])))
            e.update(node=j,excitation=a.tolist())
            continue
        if name in cfg["measured"]:
            e["measured"]=True
            continue
        size=.045 if e["kind"]=="gear" else round(e.get("size",.2),4)
        analysis[f"{name}@{size}m"]=[dict(hz=f,decay_s=d,amplitude=a)
                                     for f,d,a in modes(cfg["materials"][name],size)]
    report=dict(sample_rate=SR,frames=n,seconds=length,device=synth.device,events=events,modal_model=analysis,elastic=synth.models,
                buses=stats,water=water,pre_limit=info,limiter_gain=gain,mix=inspect(master),notes=bank.notes,
                plan_ms=round((planned-start)*1000,2),total_ms=round((time.perf_counter()-start)*1000,2))
    if cfg.get("resonators"): report["resonators"]=cfg["resonators"]
    if cfg["measured"]:
        report["measured"]={k:dict(size=m["size"],modes=m["modes"],hits=m["hits"]) for k,m in cfg["measured"].items()}
    if tracks is not None: report["hearing"]=heard(listening,levels,probes)
    if room.measured or (tracks is not None and listening["output"]=="headphones"):
        from .kemar import CREDIT
        report["hrtf_credit"]=CREDIT
    path=out/"audio.json"
    data=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False).encode("utf8")
    generated[path]=_write_new(path,lambda stream:stream.write(data),compare=data)
    return dict(events=len(events),peak=report["mix"]["peak"],
                time_ms=report["total_ms"],device=synth.device)
