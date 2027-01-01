"""EI15 統合見本専用のローカル検証パッケージ。ネットワークを使用しない。"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from halo.integration.runtime import PAIRS, host, linux_build

OUT=ROOT/'work/EI15/release'
NATIVE=ROOT/'work/EI03/native/target'
DIRS={'windows-x64':'release','linux-x64':'x86_64-unknown-linux-gnu/release','macos-arm64':'release'}
if host()=='linux-x64' and (NATIVE/'release'/PAIRS['linux-x64'][0]).is_file():
    DIRS['linux-x64']='release'
CPU={
    '':'__init__ sound game spec',
    'acoustics':'__init__ compare elastic measured production realtime resonator rooms synth',
    'control':'__init__ events quest runtime scene_graph sync',
    'core':'__init__ geom coords',
    'integration':'__init__ __main__ clouds events rubble runtime storm shards instant box_view',
    'physics':'__init__ rapier shapes solver world',
    'vfx':'__init__ drift emit fracture maps material sim',
}
DISPLAY={
    '':'arch graphics paint pipeline uv window',
    'core':'calc gpu ice_geometry render roles',
    'integration':'wall_view',
    'shade':'__init__ edit graph measure nose proxy',
    'vfx':'geometry light model native refract scene setting',
    'lighting':'__init__ advanced gpu rays diffusion',
}
SCENE=['projects/ei_storm/'+name+'.json' for name in ('storm','fire')]
WINDOWS=['engine/'+name+'.hlsl' for name in
         ('shaders','wave_surface','lighting_post','moving_bounce','temporal','vfx')]
WINDOWS+=['bin/halo_core.dll','halo/vfx/presets/art/bolt.json']


def source_files(groups):
    return [(Path('halo')/directory/(name+'.py')).as_posix()
            for directory,names in groups.items() for name in names.split()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def default_targets():
    current=host()
    if current not in DIRS:
        raise ValueError(f"EI15の未対応環境 {current}")
    return ('windows-x64','linux-x64') if current=='windows-x64' else (current,)


def inputs(target,parallel=False):
    """Resolve the exact packaging inputs without building or loading a native library."""
    if target not in DIRS:raise ValueError(f"EI15の未対応環境 {target}")
    location=ROOT/'work/EI16/parallel' if parallel else NATIVE
    if target=='linux-x64' and DIRS[target]!='release' and linux_build(parallel).is_dir():
        location=linux_build(parallel)
    names=source_files(CPU)+SCENE+['halo/integration/sources.json','LICENSES/Apache-2.0-rapier.txt']
    if target=='windows-x64':
        names+=source_files(DISPLAY)+WINDOWS
    return location,names,{file:DIRS[target]+'/'+file for file in PAIRS[target]}


def plan(target,parallel=False):
    location,names,libs=inputs(target,parallel)
    missing=[name for name in names if not (ROOT/name).is_file()]
    return dict(target=target,parallel=parallel,source_count=len(names),missing_sources=missing,
                native={k:dict(source=v,present=(location/v).is_file()) for k,v in libs.items()},
                cpu_only=target!='windows-x64',built=False,runtime_checked=False)


def pack(target,parallel=False,wall=False):
    location,names,libs=inputs(target,parallel)
    if target=='macos-arm64' and (host()!=target or wall):
        raise ValueError("Mac版はApple SiliconでCPU用に作成してください。構成だけの検査は --plan")
    index='parallel-inventory.json' if parallel else 'inventory.json'
    inventory=json.loads((ROOT/'work/EI15'/index).read_bytes())
    if inventory.get('parallel')!=parallel or inventory.get('extension')!=sha((ROOT/'engine/ei_contacts.rs').read_bytes()):
        raise ValueError("接触処理または並列ビルドを再確認してください")
    if inventory['lock_sha256']!=sha((ROOT/'engine/rapier.Cargo.lock').read_bytes()):
        raise ValueError("依存版が変わりました。eng_ei15_package.py で再確認してください")
    # 古い物理計算が同梱一覧ごと再登録されても、ソース更新後は出荷しない。
    bridge=location/libs[PAIRS[target][0]]
    sources=('halo_rapier.cpp','ei_boxes.h','ei_frame.h','ei_box_preview.h','halo_rubble_core.h')
    if bridge.stat().st_mtime_ns < max((ROOT/'engine'/name).stat().st_mtime_ns for name in sources):
        raise RuntimeError(f'{target} のRapierブリッジを再ビルドしてから同梱一覧を更新してください')
    payload={name:(ROOT/name).read_bytes() for name in names}
    if target=='windows-x64':
        if wall:
            path=ROOT/'work/EI16/wall/halo_core.dll'
            if not path.exists() or path.stat().st_mtime_ns<max((ROOT/'engine'/name).stat().st_mtime_ns for name in ('ei_wall.cpp','halo_core.cpp')):
                raise RuntimeError('先に engine/build_ei_wall.cmd を実行してください')
            payload['bin/halo_core.dll']=path.read_bytes()
        from io import BytesIO
        import numpy as np
        from halo.vfx import maps
        data=BytesIO()
        np.save(data,maps.build(),allow_pickle=False)
        payload['halo/vfx/patterns.npy']=data.getvalue()
    for file,source in libs.items():
        data=(location/source).read_bytes()
        if inventory['binaries'].get(source)!=sha(data):
            raise ValueError(f"確認済みのファイルと異なります {source}")
        payload['bin/rapier/'+file]=data
    # 参照先と取得済みの許諾文をそのまま保存。依存関係の監査済みとは扱わない。
    payload['LICENSES/inventory.json']=json.dumps(inventory,indent=2).encode()
    for item in inventory["packages"]:
        if not item.get('docs'):
            continue
        folder,=(ROOT/'work/EI03/cargo-home/registry/src').glob('*/'+item['id'])
        for file,h in item['docs'].items():
            data=(folder/file).read_bytes()
            if sha(data)!=h:
                raise ValueError(f"許諾文の版違い {item['id']}")
            payload[f"LICENSES/crates/{item['id']}/{file}"]=data
    readme="""LidaHaloEngine 落雷見本のローカル試験用。外部配布の確認は未完了です。
Python、NumPy、SciPyを用意し、このフォルダで実行してください。
python -m halo.integration
python -m halo.integration.storm --portable --out result
result に姿勢、接触記録と6秒の音声を生成します。--portable は初速の小数部を12桁にそろえます。
新しい版は別のフォルダに展開してください。システム側へのインストールはありません。
"""
    if target=='windows-x64':
        readme+="""Windows x64、Python 3.13。画像はPillowとDirect3D 11、動画はさらにFFmpegが必要です。
python -m halo.integration --gpu
python -m halo.integration.storm --reuse --out result --look real --stills
python -m halo.integration.storm --reuse --out result --look toon
"""
    elif target=='macos-arm64':
        readme+="macOS Apple Silicon向けのCPU仮実装。簡易表示は --preview を使用。写実描画と機器出力は含みません。実機での動作と配布は未確認です。\n"
    else:
        readme+="Linux x86_64、WSL UbuntuのPython 3.12で検査。描画器は含みません。\n"
    if parallel:
        readme+="並列版。通常の剛体は4スレッド。大量の破片は python -m halo.integration.shards --count 512 --workers 8 で測定。\n"
    else:
        readme+="直列版。python -m halo.integration.shards --count 512 で測定。\n"
    readme+="--scene wall で壁。--save 保存先.npz で姿勢と接触を保存。--replay 保存先.npz で時刻順に取り出す。映像と音は含みません。\n"
    readme+="120 Hz。--lead は先に計算する刻み数。強い打撃は保存後の再生を推奨。準備時間は preload_ms、受け渡しの超過数は delivery の over。\n"
    readme+="先読みなしの箱専用計算は python -m halo.integration.shards --scene wall --count 1024 --impulse 38 --lead 0 --solver boxes 。Rapierとは異なる軌道です。\n"
    readme+="--preview で960×540・60 fpsのCPU描画まで測定します。各コマの前半を描画し、後半の物理計算も終えてから次の入力を受けます。動画圧縮と画面表示は含みません。\n"
    readme+="箱専用の --rest で床や休止中の破片に支えられた低速の破片を休止できます。打撃や衝突、支えの移動で再開します。軌道と接触は変わります。\n"
    if target=='windows-x64':
        readme+="先読みなしの写実表示を計測するには、次を実行します。画面表示と圧縮は含みません。\n"
        readme+="python -m halo.integration.shards --scene wall --lead 0 --solver boxes --count 1024 --impulse 38 --rest --real --foreground --steps 600\n"
        readme+="--preview か --real に --foreground を足すと、表示中のみ物理と描画のスレッド優先度を通常より1段上げます。\n"
        if wall:
            readme+="--real に --transfer を足すと、画像の転送中に同じコマの後半を計算します。先読みは0です。\n"
            readme+="--real --transfer に --notify を足すと転送の完了通知を使います。通知を使えないときは通常の読戻しに戻ります。\n"
            readme+="--window に --present vsync を足すと垂直同期を使います。adaptive は送信期限を過ぎたときだけ即時送信に戻ります。省略時は即時送信です。\n"
            readme+="窓へ直接送る場合は次を実行します。Spaceで追加打撃、Escで終了。計測は窓への送信までです。途中終了時は保存しません。\n"
            readme+="python -m halo.integration.shards --scene wall --lead 0 --solver boxes --count 1024 --impulse 38 --rest --window --foreground --steps 1200\n"
    payload['LICENSES/ei-contacts.txt']=(
        "LidaHaloEngine EI16. Rapier "+inventory['lock_sha256']+" (Cargo.lock SHA-256).\n"
        "Modified C binding: included halo_contact_rows_v1 for batched extraction. Solver unchanged.\n"
        "Enhanced determinism enabled. Parallel: "+str(parallel)+"\n").encode()
    payload['README.txt']=readme.encode('utf-8-sig')
    manifest=dict(format=1,target=target,distribution_reviewed=False,
                  files={name:dict(sha256=sha(data),size=len(data)) for name,data in payload.items()})
    payload['ei-manifest.json']=json.dumps(manifest,indent=2,sort_keys=True).encode()
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/f'ei-{target}.zip'
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)/dest.name
        with zipfile.ZipFile(path,'w') as z:
            for name in sorted(payload):
                z.writestr(zipfile.ZipInfo(name),payload[name],compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                raise RuntimeError("ZIPの照合に失敗")
        path.replace(dest)
    print(dest.name,len(payload),sha(dest.read_bytes()))
    return dest


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('--plan',action='store_true',help='対象の構成だけを検査し、ZIPは作成しない')
    cmd.add_argument('--target',choices=DIRS)
    cmd.add_argument('--wall',action='store_true')
    cmd.add_argument('--parallel',action='store_true')
    args=cmd.parse_args()
    for name in ([args.target] if args.target else default_targets()):
        if args.plan:
            print(json.dumps(plan(name,args.parallel),ensure_ascii=False,indent=2))
        else:
            pack(name,parallel=args.parallel,wall=args.wall)
