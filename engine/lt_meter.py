"""LT01 基準面で1灯の強度を合わせる。基準光の照度は利用側から与える。"""
from pathlib import Path
import sys, argparse, json, math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from halo import lighting,spec
from halo.core.geom import Part,Material
from halo.core.render import Renderer,look_at,perspective
from halo.lighting.output import read

def source(kind,intensity):
    if kind=="directional":
        return dict(id="sun",type=kind,yaw=0,pitch=2,intensity=intensity,color="#ffffff")
    p=dict(id="key",type=kind,position=[0,-1,0],intensity=intensity,color="#ffffff",range=6,shadow=False)
    if kind in ("spot","area"):p["aim"]=[0,0,0]
    if kind=="area":p["size"]=[1.,1.]
    return p

class Meter:
    def __init__(self,reference_lux):
        if not math.isfinite(reference_lux) or reference_lux<=0:raise ValueError("基準照度は正の有限値です")
        self.reference_lux=reference_lux
        self.r=Renderer()
        self.r.add(Part('card',[[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]],
                   [[0,1,2],[0,2,3]],[Material('card',(.18,)*3,'cloth',rough=1,metal=0,ink=0,double=True,world=True)]))
        s=spec.normalize({})
        self.sky=dict(s["world"]["sky"],top="#404040",horizon="#404040",sun_power=0.,clouds=0.,haze=0.)
        self.look=dict(s["look"],preset="real",contact=0.,bounce=0.,reflect=0.,bloom=0.,outline_mm=0.,aperture=0.)
        self.zero=self.sample(None)
        self.dark={kind:self.sample(source(kind,0)) for kind in lighting.LIGHTS}
        self.reference=self.sample(source('point',1))-self.dark['point']
        if not self.reference>0:raise RuntimeError('基準面が照らされていません')
    def sample(self,light):
        d=lighting.validate(dict(version=1,lights=[] if light is None else [light]))
        sky,look,lamps,_=lighting.resolve(d,self.sky,self.look,(),0.)
        r=self.r
        r._bind()
        if not r.d.hr_capture_linear(1):raise RuntimeError('HDRを取得できません')
        try:
            r.frame(look_at([0,-3,0],[0,0,0]),perspective(40,1),sky,look,(128,128),ss=1,
                    focus=(0,0,0),lamps=lamps,vignette=0.)
            rgb=read(r,(128,128))[60:68,60:68,:3].mean((0,1),dtype=float)
            return float(rgb@[.2126,.7152,.0722])
        finally:r.d.hr_capture_linear(0)
    def equivalent(self,light):
        return (self.sample(light)-self.dark[light['type']])*self.reference_lux/self.reference
    def solve(self,kind,lux):
        if not math.isfinite(lux) or lux<=0:raise ValueError("目標照度は正の有限値です")
        if kind not in lighting.LIGHTS:raise ValueError("光源種別が不正です")
        lo,hi=0.,12. if kind=='directional' else 100.
        best=None
        for _ in range(20):
            x=(lo+hi)/2
            lamp=source(kind,x)
            value=self.equivalent(lamp)
            err=abs(value-lux)/lux
            if best is None or err<best['relative_error']:
                best=dict(reference_lux=self.reference_lux,target_lux=lux,equivalent_lux=value,
                          relative_error=err,light=lamp)
            if value<lux:lo=x
            else:hi=x
            if err<.0005:break
        if best['relative_error']>.01:raise ValueError("基準面で再現できない照度です。光源の範囲または測定精度を確認してください")
        return best

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=tuple(lighting.LIGHTS))
    parser.add_argument("--reference-lux",type=float,required=True,help="白い点光源、強度1、距離1m、範囲6mでの基準値")
    parser.add_argument("--lux",type=float,required=True)
    args=parser.parse_args()
    print(json.dumps(Meter(args.reference_lux).solve(args.kind,args.lux),indent=2))
