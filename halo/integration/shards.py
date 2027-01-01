"""EI16 破片の先行計算。120 Hzの出力を取り出し、必要なら姿勢と接触をまとめて保存する。"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from .runtime import verify,host
from .rubble import Collapse,ShardStream,ShardWorld

def wall_design(count,impulse):
    return (dict(blocks=[dict(at=[(i%32-15.5)*.30,0,(i//32+.5)*.22],size=[.30,.18,.22])
                         for i in range(count)],density=950,strength=1,friction=.6,bounce=.06,seed=21),
            dict(t=0,at=[0,-.45,.82],radius=15,impulse=impulse))

def create(scene,count,workers,impulse):
    if scene=='wall':
        return Collapse(*wall_design(count,impulse),streaming=True,portable=True,workers=workers).world
    world=ShardWorld(workers=workers)
    try:
        for i in range(count):
            world.add_box([.09]*3,pos=[(i%16)*.21,(i//16%8)*.21,.24+.205*(i//128)],restitution=0)
        world.add_plane()
        return world
    except BaseException:
        world.close()
        raise

def consume(iterator,steps,save,preview=None,*,window_step=None):
    gaps=[]
    counts=np.zeros(4,np.int64)
    starts=[0]
    frames=[]
    events=[]
    pictures=[]
    t0=time.perf_counter()
    for i in range(steps):
        due=t0+i/120
        delay=due-time.perf_counter()
        if delay>0 and not (preview and i%2):time.sleep(delay)
        if preview:
            if not i%2:
                first,last,_=next(iterator) if window_step is None else window_step(i,due+1/60)
            tick,pose,contacts,cost=last if i%2 else first
        else:
            tick,pose,contacts,cost=next(iterator)
        end=time.perf_counter()
        if preview and i%2:
            pictures.append(1000*(end-(t0+(i-1)/120)))
        if tick!=i or not np.isfinite(pose).all() or not np.isfinite(contacts).all():
            raise ValueError("受け渡した刻みか座標に異常があります")
        gaps.append([cost,max(0.,(end-due)*1000)])
        counts+=np.bincount(contacts[:,11].astype(int),minlength=4)
        if save:
            frames.append(pose)
            events.append(contacts)
            starts.append(starts[-1]+len(contacts))
    if save:
        with save.open('xb') as f:
            np.savez(f,poses=np.stack(frames),contacts=np.concatenate(events),starts=starts,hz=120)
    def stats(values):
        return dict(median_p95_max_ms=np.percentile(values,[50,95,100]).tolist(),
                    over=int((values>1000/120).sum()))
    compute,arrival=np.asarray(gaps).T
    report=dict(steps=steps,begin_stay_end=counts[1:].tolist(),compute=stats(compute),delivery=stats(arrival))
    if preview:
        # Both ticks are delivered at the 60 Hz boundary, not at separate deadlines.
        del report['delivery']
        report['frames60']=dict(count=len(pictures),size=list(preview.size),pose_tick='first',
            over=int((np.array(pictures)>1000/60).sum()),
            median_p95_max_ms=np.percentile(pictures,[50,95,100]).tolist())
    return report

def play(path):
    with np.load(path,allow_pickle=False) as f:
        p,c,s=f['poses'],f['contacts'],f['starts']
        if (f['hz'].shape!=() or f['hz']!=120 or p.ndim!=3 or p.shape[-1]!=12 or not len(p)
                or p.shape[1] not in (512,768,1024) or c.ndim!=2 or c.shape[1]!=12
                or p.dtype.kind!='f' or c.dtype.kind!='f' or not np.isfinite(p).all() or not np.isfinite(c).all()
                or (c[:,:2]<0).any() or (c[:,:2]>p.shape[1]).any() or (np.floor(c[:,:2])!=c[:,:2]).any()
                or s.dtype.kind not in 'iu' or s.shape!=(len(p)+1,) or s[0]!=0 or s[-1]!=len(c)
                or np.any(s[1:]<s[:-1]) or not np.isin(c[:,11],[1.,2.,3.]).all()):
            raise ValueError("姿勢・接触の記録形式が異なります")
    seq=((i,x,c[s[i]:s[i+1]],0.) for i,x in enumerate(p))
    report=consume(seq,len(p),None)
    report.update(mode='replay',count=p.shape[1],compute=None)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',choices=['stack','wall'],default='stack')
    parser.add_argument('--count',type=int,choices=[512,768,1024],default=512)
    parser.add_argument('--workers',type=int,choices=[0,1,2,4,8],default=0)
    parser.add_argument('--lead',type=int,default=8)
    parser.add_argument('--solver',choices=['rapier','boxes'],default='rapier')
    parser.add_argument('--rest',action='store_true',help='箱専用。床や他の休止片に支えられて静かになった破片を休止する')
    parser.add_argument('--steps',type=int,default=180)
    parser.add_argument('--impulse',type=float,default=10.)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--save',type=Path)
    group.add_argument('--replay',type=Path)
    parser.add_argument('--foreground',action='store_true',help='Windowsの表示中だけ物理・描画スレッドを通常より1段上げる')
    parser.add_argument('--transfer',action='store_true',help='専用DLLで画像転送中に同じコマの後半を計算')
    parser.add_argument('--notify',action='store_true',help='画像転送の完了通知を待ってから読み戻す')
    parser.add_argument('--present',choices=['immediate','vsync','adaptive'],
                        help='窓の表示方法。即時送信、垂直同期、期限を過ぎたら即時送信')
    display=parser.add_mutually_exclusive_group()
    display.add_argument('--window',action='store_true',help='Windowsの専用窓へ写実画像を直接送る。Spaceで再打撃、Escで終了')
    display.add_argument('--real',action='store_true',help='Windowsの固定カメラで960×540の写実描画とRGBの読戻しまで測定')
    display.add_argument('--preview',action='store_true',help='CPUで960×540の画像を60 fpsで描き、期限超過を測定')
    a=parser.parse_args()
    if a.rest and (a.solver!='boxes' or a.replay):
        parser.error('--rest は箱専用の再計算で指定してください')
    if a.present is not None and not a.window:parser.error('--present は --window と指定してください')
    if a.notify and not a.transfer:parser.error('--notify は --real --transfer と指定してください')
    if a.transfer and not a.real:
        parser.error('--transfer は --real と一緒に指定してください')
    if (a.real or a.window) and (sys.platform!='win32' or a.solver!='boxes'):
        parser.error('--real と --window はWindowsで --solver boxes と指定してください')
    show=a.preview or a.real or a.window
    if a.foreground and (not show or sys.platform!='win32'):
        parser.error('--foreground はWindowsの --preview、--real、--window のいずれかで指定してください')
    if show and (a.replay or a.scene!='wall' or a.lead or a.steps%2):
        parser.error('--preview、--real、--window は --scene wall --lead 0 で偶数の刻み数を指定してください')
    if a.save and a.save.exists():parser.error("別の保存先を指定してください")
    if not 0<=a.lead<=120 or a.steps<1:parser.error("先読みは0〜120、刻み数は正の整数です")
    if a.solver=='boxes' and (a.lead or a.scene!='wall' or a.workers>1):
        parser.error("箱専用は --scene wall --lead 0、1スレッドで試してください")
    if a.replay:report=play(a.replay)
    elif a.scene=='wall' and a.lead==0:
        from .instant import ImpactWall,Frame60
        verify()
        design,hit=wall_design(a.count,a.impulse)
        hit.pop('t')
        start=time.perf_counter()
        with ImpactWall(design,solver=a.solver,workers=a.workers,rest=a.rest) as wall:
            preview=None
            if a.real or a.window:
                from .wall_view import WallView,WallScreen,WindowClosed
                preview=WallView(wall,notify=a.notify)
            elif a.preview:
                from .box_view import BoxView
                preview=BoxView(wall)
                preview.draw(wall.poses())
            if preview:
                draw=preview.stream() if a.real else preview.draw
                if a.real:draw(wall.poses())
                if a.window:
                    runner=WallScreen(preview,foreground=a.foreground,present_mode=a.present or 'immediate')
                elif a.transfer:
                    from .wall_view import WallFrames
                    if not preview.overlap:parser.error('--transfer には専用の壁表示DLLが必要です')
                    runner=WallFrames(preview,foreground=a.foreground)
                else:
                    runner=Frame60(wall,foreground=a.foreground)
                with runner as clock:
                    ready=time.perf_counter()
                    if a.window:
                        def window_step(i,deadline):
                            return clock.step(hit if i==0 else None,deadline=deadline)
                        try:report=consume(None,a.steps,a.save,preview,window_step=window_step)
                        except WindowClosed:
                            print(json.dumps(dict(closed=True,presented=clock.presented,steps=wall.tick,saved=False)))
                            return
                    else:
                        run=clock.step if a.transfer else lambda event:clock.step(draw,event)
                        frames=(run(hit if i==0 else None) for i in range(a.steps//2))
                        report=consume(frames,a.steps,a.save,preview)
                    report['frames60']['display']=('native' if preview.native else 'standard') if a.real else 'cpu'
                    report['frames60']['transfer']=a.transfer
                    if a.window:
                        report['frames60'].update(display='window',presented=clock.presented,hits=clock.hits,
                                                  readback=False,deadline='present_return',present_mode=clock.present_mode,
                                                  synchronized=clock.synchronized,immediate=clock.presented-clock.synchronized)
                    if a.notify:
                        report['frames60']['notifications']=dict(zip(('ready','timeout','unavailable'),preview.notifications))
            else:
                ready=time.perf_counter()
                frames=(wall.step(hit if i==0 else None) for i in range(a.steps))
                report=consume(frames,a.steps,a.save)
            report.update(mode='instant',workers=wall.world.workers if wall.world else 1,
                          solver=a.solver,scene=a.scene,count=a.count,lead=0,waits=0,
                          rest=a.rest,foreground=a.foreground,sleeping=int(wall.asleep.sum()),
                          build_ms=(ready-start)*1000,preload_ms=0.,peak_depth_m=wall.peak_depth)
    else:
        verify()
        start=time.perf_counter()
        with create(a.scene,a.count,a.workers,a.impulse) as world:
            prepared=time.perf_counter()
            with ShardStream(world,lead=a.lead,count=a.count,steps=a.steps) as stream:
                ready=time.perf_counter()
                report=consume(stream,a.steps,a.save)
            report.update(mode='live',workers=world.workers,scene=a.scene,count=a.count,lead=a.lead,
                          waits=stream.waits,build_ms=(prepared-start)*1000,preload_ms=(ready-prepared)*1000)
    print(json.dumps(dict(report,target=host()),indent=2))

if __name__=='__main__':main()
