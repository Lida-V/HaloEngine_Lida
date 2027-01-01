"""halo audio。外部生成はエージェントが依頼票を読み、原本を保存してから登録する。"""
from pathlib import Path
import shutil
import numpy as np
from . import load, request
from ..sound import read, SR


def _import_wav(source,target,trim):
    """検査した写しだけを登録。途中の失敗で未完成の素材を残さない。"""
    from .recording import new_file
    with new_file(target) as staged:
        with source.open("rb") as src, staged.open("xb") as out:
            shutil.copyfileobj(src,out)
        x=read(staged)
        if len(x)<=trim or len(x)>SR*180 or not np.isfinite(x).all() or not np.any(x[trim:]):
            raise ValueError("WAVの長さ・無音・trim を確認してください")
    return len(x)/SR


def command(a):
    from .. import cli
    folder,spec=cli.load(a.project)
    # 場面には各種の報告と同じ名前の JSON も使える。
    project=Path(a.project)
    scene=folder/"project.json" if project.is_dir() else project
    metal=getattr(a,"metal_bands",False)
    spatial=getattr(a,"metal_array",False)
    decay=getattr(a,"metal_decay",False)
    calibrate=getattr(a,"metal_calibrate",False)
    checks=getattr(a,"metal_check",None)
    if checks and not calibrate: raise ValueError("--metal-check は --metal-calibrate と併用してください")
    if calibrate and not a.fit_array:
        raise ValueError("--metal-calibrate は --fit-array と併用してください")
    if decay and not (a.fit_material or a.fit_array):
        raise ValueError("--metal-decay は --fit-material または --fit-array と併用してください")
    if spatial and not a.fit_array:
        raise ValueError("--metal-array は --fit-array と併用してください")
    if metal and not (a.fit_material or a.fit_array):
        raise ValueError("--metal-bands は --fit-material または --fit-array と併用してください")
    if getattr(a,"match_mic",None):
        from .microphones import match
        return match(*a.match_mic,a.out)
    if getattr(a,"transfer_room",None):
        from .recording import transfer
        return transfer(*a.transfer_room,a.out)
    ir,noise=getattr(a,"recorded_ir",None),getattr(a,"noise_sample",None)
    if (ir or noise) and not getattr(a,"fit_material",None):
        raise ValueError("収録補正は --fit-material と併用してください")
    if getattr(a,"cluster_hits",None):
        from .resonator import clusters
        return dict(groups=clusters(read(Path(a.cluster_hits)),a.hits,a.seconds))
    if getattr(a,"audition",None):
        from .listening import from_wavs
        return from_wavs(a.audition,a.out)
    if getattr(a,"ratings",None):
        from .listening import results
        return results(*a.ratings)
    if getattr(a,"fit_array",None):
        from .microphones import save_array
        return save_array(folder,a.fit_array[0],a.fit_array[1:],a.size_m,metal=metal,spatial=spatial,decay=decay,calibrate=calibrate,checks=checks)
    if getattr(a,"fit_material",None):
        from .measured import save
        return save(folder,*a.fit_material,a.hits,a.seconds,a.size_m,ir,noise,metal=metal,decay=decay)
    if getattr(a,"compare_wav",None):
        from .compare import compare
        return compare(a.compare_wav,a.start,a.seconds,Path(a.out) if a.out else folder/"audio",scene=scene)
    cfg=load(folder,plan=a.requests or bool(a.import_wav))
    if cfg is None: raise ValueError("作品フォルダに sound.json が必要です。既定値なら {}")
    if a.requests:
        return dict(requests=[dict(name=k,**request(c)) for k,c in cfg["clips"].items()
                              if "prompt" in c and not (folder/"sounds"/"cues"/(k+".wav")).exists()])
    if a.import_wav:
        key,src=a.import_wav
        if key not in cfg["clips"]: raise ValueError("sound.clips に未登録です")
        target=folder/"sounds"/"cues"/(key+".wav")
        trim=round(cfg["clips"][key]["trim"]*SR)
        seconds=_import_wav(Path(src),target,trim)
        return dict(clip=key,path=str(target),seconds=seconds)
    from ..stage import Stage
    from .render import render
    m=spec.get("movie")
    if not m: raise ValueError("movie.shots で時間とカメラを指定してください")
    out=Path(a.out) if a.out else folder/"audio"
    protect=[scene]
    # ここに出すと、次回の読込で生成した bgm.wav や各系統が作品の素材になってしまう。
    for bank in (folder/"sounds",folder/"sounds/cues"):
        if out.resolve()==bank.resolve() or (out.is_dir() and bank.is_dir() and out.samefile(bank)):
            raise ValueError(f"音声素材のフォルダには出力できません。--out で別の場所を指定してください: {out}")
        protect.extend(p for p in bank.glob("*.wav") if p.is_symlink())
    # 動画にだけ使う音は、未収録でも音響単独の書き出しを許す。
    tracks=m.get("audio")
    for track in tracks if isinstance(tracks,list) else [tracks]:
        name=track.get("path") if isinstance(track,dict) else track
        if isinstance(name,str) and name:
            protect.append(folder/name)
    if a.device: cfg["device"]=a.device
    st=Stage(spec,folder,plan_only=True)
    P=st.plan(m["shots"],m["fps"],tuple(m["size"]))
    return render(st,P,cfg,out,protect=protect)


def register(add):
    from ..sfx.command import register as register_sfx
    register_sfx(add)
    x=add("audio",command,"音響をWAVに書き出す・効果音を登録する")
    group=x.add_mutually_exclusive_group()
    group.add_argument("--cluster-hits",metavar="WAV",help="--hits の打撃を主ピークで分類")
    group.add_argument("--audition",action="append",nargs=3,metavar=("REFERENCE","FIRST","SECOND"),
                       help="録音と候補2音の匿名試聴を --out に作成。複数指定可")
    group.add_argument("--ratings",nargs=2,metavar=("KEY","ANSWERS"),help="匿名試聴の対応表と回答を集計")
    x.add_argument("--metal-bands",action="store_true",help="金属の打撃と余韻を5 msごとの帯域で補正")
    x.add_argument("--metal-check",metavar="WAV",nargs="+",help="別位置で帯域・音量・主成分を比較し、悪化時は校正前を保存")
    x.add_argument("--metal-calibrate",action="store_true",help="3本以上のマイクで金属の合成後の帯域・減衰を校正")
    x.add_argument("--metal-array",action="store_true",help="複数マイクで金属の時間変化と位置による帯域差を補正")
    x.add_argument("--metal-decay",action="store_true",help="複数打撃または複数マイクで金属の帯域と減衰のばらつきを補正")
    group.add_argument("--fit-material",nargs=2,metavar=("NAME","WAV"),help="録音の打撃から測定材質を作る")
    group.add_argument("--fit-array",nargs="+",metavar="NAME_OR_WAV",help="名前と複数マイクの単発音WAVから材質を推定")
    group.add_argument("--match-mic",nargs=3,metavar=("TAKE","SOURCE_CAL","TARGET_CAL"),help="共通の校正音でマイクの特性差を補正し --out へ保存")
    x.add_argument("--noise-sample",type=float,nargs=2,metavar=("START","DURATION"),help="同じ録音の雑音だけの区間（秒）")
    x.add_argument("--recorded-ir",metavar="WAV",help="材質推定前に収録時の室内応答を補正")
    group.add_argument("--transfer-room",nargs=3,metavar=("WAV","SOURCE_IR","TARGET_IR"),help="収録空間を補正し別の部屋の音を --out に保存")
    x.add_argument("--hits",nargs="+",type=float,default=[0.],help="各単発音を含む区間の開始秒")
    x.add_argument("--size-m",type=float,default=.2,help="録音対象の基準寸法（m）")
    group.add_argument("--compare-wav",nargs=2,metavar=("REFERENCE","TAKE"),help="指定した各区間の単発音を比較する")
    x.add_argument("--start",nargs=2,type=float,default=(0.,0.),metavar=("REF_SEC","TAKE_SEC"))
    x.add_argument("--seconds",type=float,default=.5,help="単発音の比較範囲（秒）")
    group.add_argument("--requests",action="store_true",help="未登録の生成依頼をJSONで返す")
    group.add_argument("--import-wav",nargs=2,metavar=("NAME","WAV"),help="原本を残し音源を登録する")
    x.add_argument("--device",choices=("cpu","cuda"))
    x.add_argument("--out")
