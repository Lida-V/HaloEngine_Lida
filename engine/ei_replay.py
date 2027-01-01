"""EI15 確定済みの姿勢・接触列から音とフレームごとの姿勢を再生する。展開版の入口。"""
import argparse,hashlib,json,platform,sys
from pathlib import Path

base=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def replay(out,fps):
    info=json.loads((base/'replay.json').read_bytes())
    if info['format']!=1 or info['mode']!='recorded':
        raise ValueError('再生記録の版が違います')
    files=info['files']
    keys=['poses.npy','events.json','projects/ei_storm/storm.json','halo/integration/storm.py']
    if not set(keys)<=files.keys():raise ValueError('記録に必須ファイルがありません')
    for name,h in files.items():
        path=(base/name).resolve()
        if not path.is_relative_to(base) or not path.is_file() or sha(path)!=h:
            raise ValueError(f'記録の破損または欠落 {name}')
    import numpy as np
    from halo.integration import storm
    if storm.ROOT.resolve()!=base:raise ValueError('展開先以外のエンジンを検出しました')
    poses=np.load(base/'poses.npy',allow_pickle=False)
    data=json.loads((base/'events.json').read_bytes())
    d=json.loads(storm.DEFAULT.read_bytes())
    if (poses.shape!=(481,62,12) or not np.isfinite(poses).all() or data['start']!=240
        or data['poses_sha256']!=files['poses.npy'] or data['wall']!=d['wall'] or data['hit']!=d['hit']):
        raise ValueError('姿勢、接触列、壁、打撃のいずれかが一致しません')
    events=storm.transport(data,fps)
    for offset in (239,240):
        if events!=storm.transport(data,fps,offset):raise ValueError('再開後の接触順が異なります')
    frames=poses[np.maximum(0,np.arange(6*fps)*(120//fps)-240)]
    out.mkdir(parents=True,exist_ok=False)
    np.save(out/'frames.npy',frames,allow_pickle=False)
    sync=storm.audio(d,out,events)
    sync.update(first=events[0]['tick'],count=len(events))
    (out/'sync.json').write_text(json.dumps(sync,indent=2),'utf8')
    ok=sync==info['sync'] and sha(out/'audio.wav')==info['wav_sha256']
    report=dict(ok=ok,mode='recorded',native_physics_checked=False,device_checked=False,
                platform=sys.platform,arch=platform.machine(),python=platform.python_version(),
                wsl='microsoft' in platform.release().lower(),fps=fps,frames=len(frames),
                contacts=len(events),wav_sha256=sha(out/'audio.wav'),frames_sha256=sha(out/'frames.npy'))
    (out/'report.json').write_text(json.dumps(report,indent=2),'utf8')
    print(json.dumps(report))
    if not ok:raise ValueError('元の記録と同期またはWAVが違います')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fps',type=int,choices=(24,30,60),default=24)
    p.add_argument('--out',type=Path,default=Path('result'))
    args=p.parse_args()
    try:replay(args.out,args.fps)
    except (OSError,ValueError,KeyError,ImportError) as e:p.error(str(e))
