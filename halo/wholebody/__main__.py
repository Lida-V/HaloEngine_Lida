# Copyright (c) 2027 Lida
"""python -m halo.wholebody balance --out work/balance"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import simulate, diagnose, transfer
from .sample import sample, SPANS
from ..core.base import Base


def strikes(rig, scale, action, fps, D, P):
    from ..effort.people import of_rig
    kind = "突き" if action in ("punch","step") else "蹴り"
    return [dict(seconds=float(m["seconds"]),side=m["side"],speed_m_s=float(m["speed"]),
                 peak=m["peak"],share=m["share"])
            for m,_ in of_rig(rig,scale,D,P,fps,kind)]


def save(folder, x, action, fps, seed=None, source=None):
    """骨と接地の時系列・内部の節・力を一緒に残す。入力は変更しない。"""
    b = x.body.b
    D,P = b.rig.fk(x.G,x.pelvis)
    carry,own = transfer(x)
    report = dict(action=action,fps=fps,dt=x.h,scale=b.k,mass_kg=b.mass,summary=x.report(),**diagnose(x))
    if seed is not None:
        report["initial_30fps"] = dict(summary=seed.report(),review=diagnose(seed)["review"])
    if action in ("punch","step","kick","front") and fps>=48:
        report["observations"] = strikes(b.rig,b.k,action,fps,D,P)
        if not report["observations"]:
            report["review"].append("no_strike_detected")
        if source is not None:
            report["input_peaks"] = strikes(b.rig,b.k,action,fps,*source)
            if report["observations"] and len(report["observations"]) < len(report["input_peaks"]):
                report["review"].append("fewer_strikes")
    text = json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False,default=lambda n:n.item())
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/"motion.npz",names=b.rig.names,D=D,P=P,pelvis=x.pelvis,
                        frame_s=np.arange(len(x.pelvis))*x.dt,time_s=np.arange(len(x.p))*x.h,
                        segments=b.names,R=x.R,points_m=x.fine["st"].x,reference=x.ref,
                        muscles=x.body.m.names,activation=x.act,contact=x.contact,
                        muscle_N=x.act*x.fine['able'],muscle_torque_Nm=x.fine['muscle'],
                        pelvis_target_m=x.ref_p,joint_rad=x.fine['angle'],
                        target_m=x.targets,spots_m=x.spots,floor_N=x.floor,
                        force_N=x.fine["force"],torque_Nm=x.fine["tau"],
                        transfer_W=carry,joint_W=own,aid=x.aid,deficit_Nm_kg=x.miss,
                        deficit_axes=x.body.rows)
    (folder/"report.json").write_text(text+"\n",encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description="全身の筋骨格計算。既存の演技と作品は変更しません。")
    parser.add_argument("action",choices=sorted(set(SPANS)|{"walk","run","spin"}))
    parser.add_argument("--out",required=True,type=Path,help="新規フォルダ")
    parser.add_argument("--base",default="lida_face")
    parser.add_argument("--height",type=float,help="身長 m")
    parser.add_argument("--fps",type=int,choices=(24,30,48,60,120))
    parser.add_argument("--rounds",type=int,default=150)
    parser.add_argument("--direct",action="store_true",help="高速の演武でも30fpsの予備計算を使わない")
    parser.add_argument("--trace",action="store_true")
    args=parser.parse_args()
    if args.out.exists():
        parser.error("保存先は新しいフォルダを指定してください")
    if args.rounds<1 or args.height is not None and not 0 < args.height < np.inf:
        parser.error("回数と身長は正の値です")
    martial = args.action in ("punch","step","kick","front")
    fps = args.fps or (60 if martial else 30)
    base = Base(args.base)
    scale = (args.height or (1.58 if args.base=="lida_face" else base.height))/base.height
    D,P,on = sample(base,scale,args.action,fps)
    free = () if martial or args.action in ("walk","turn") else ("L","R")
    seed = None
    if martial and fps >= 48 and not args.direct:
        seed = simulate(base.rig,scale,*sample(base,scale,args.action,30),30,
                        rounds=args.rounds,tell=args.trace)
    x = simulate(base.rig,scale,D,P,on,fps,rounds=args.rounds,free_hands=free,
                 initial=seed,tell=args.trace)
    d = save(args.out,x,args.action,fps,seed,(D,P))
    print(json.dumps(dict(output=str(args.out),summary=d["summary"],review=d["review"]),ensure_ascii=False))
    print("要確認" if d["review"] else "数値の注意なし。見た目は別途確認")


if __name__=="__main__":
    main()
