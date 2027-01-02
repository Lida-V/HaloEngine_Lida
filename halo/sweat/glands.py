# Copyright (c) 2027 Lida
"""17部位の分泌流量を、静止時の皮膚に結び付いた汗腺に配分する。"""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class Detail:
    density: float = 1.
    free: int = 4
    resolution: int = 3
    wick: float = 1.
    diffusion: float = 1.
    stain: float = .65
    adhesion: float = 1.
    clump: float = 1.
    drying: float = 1.
    pulse: float = 0.
    lumen: float = 1.3
    catchment: float = 0.
    sweep: int = 0
    thickness_mm: float = .6
    ratio: float = 3.
    diameter_um: float = 0.
    wet_gpa: float = 1.89
    dry_gpa: float = 3.95
    accel_ms: float = 0.
    wet_hair: int = 1
    wet_cloth: int = 1

    def __post_init__(self):
        if self.resolution not in (3,4,5,6): raise ValueError("resolution は3、4、5、6のいずれか")
        if self.sweep not in (0,1): raise ValueError("sweep は0か1")
        if self.wet_hair not in (0,1) or self.wet_cloth not in (0,1):
            raise ValueError("wet_hair と wet_cloth は0か1")
        limits = dict(wet_hair=1,wet_cloth=1,density=2,free=12,resolution=6,wick=5,diffusion=5,stain=1,adhesion=4,
                      clump=4,drying=5,pulse=60,lumen=10,catchment=40,sweep=1,thickness_mm=6,
                      ratio=12,diameter_um=200,dry_gpa=15,wet_gpa=15,accel_ms=50)
        for k,x in asdict(self).items():
            limit = limits[k]
            if type(x) not in (float,int) or not 0<=x<=limit or (k=="free" and x!=int(x)):
                raise ValueError(f"{k} は0〜{limit}（free は整数）")
        if self.thickness_mm<.05 or self.ratio<.1:
            raise ValueError("厚さは0.05〜6 mm、布の縦横比は0.1〜12")
        if min(self.dry_gpa,self.wet_gpa)<.1 or 0<self.diameter_um<10:
            raise ValueError("毛の直径は0または10〜200 µm、弾性率は0.1〜15 GPa")
        if self.pulse and (self.pulse<.5 or not self.density):
            raise ValueError("間欠分泌は汗腺密度を正にし、周期を0.5〜60秒で指定してください")


# 個/cm²。掌・甲などをまとめた部位用の作画既定値。
DENSITY = np.array([170,125,95,105,90,100,115,250,100,115,250,80,95,210,80,95,210])


class Glands:
    def __init__(self,area,regions,seed,density):
        rng = np.random.default_rng(seed)
        self.regions = regions
        self.area = np.bincount(regions,area,17)
        face = []
        for j in np.flatnonzero(self.area):
            ix = np.flatnonzero(regions==j)
            count = max(1,round(self.area[j]*1e4*DENSITY[j]*density))
            if count>6000000: raise ValueError("肌の面積と汗腺密度を確認してください")
            u = (np.arange(count)+rng.random())*(self.area[j]/count)
            face.append(ix[np.searchsorted(np.cumsum(area[ix]),u).clip(max=len(ix)-1)])
        self.face = np.concatenate(face).astype(np.int32)
        self.group = regions[self.face].astype(np.uint8)
        n = len(self.face)
        uv = rng.random((n,2),dtype=np.float32)
        flip = uv.sum(1)>1
        uv[flip] = 1-uv[flip]
        self.uv = uv
        self.threshold = rng.random(n,dtype=np.float32)
        # 全腺を動員した状態で、独立な脈動と固有の分泌能の積の変動係数を 0.49 にする。
        spread = np.sqrt(np.log((1+.49**2)/(1+.28**2/2)))
        self.capacity = rng.lognormal(-.5*spread**2,spread,n).astype(np.float32)
        self.phase = rng.random(n,dtype=np.float32)*np.float32(2*np.pi)
        # 最先の動員腺を部位ごとに１つ確保。
        _,first = np.unique(self.group,return_index=True)
        self.threshold[first] = 0
        self.first = np.full(len(area),-1,int)
        self.first[self.face] = np.arange(n)

    def secrete(self,flux,seconds):
        """flux は g/m²/s。出力は面ごとの割当比と各腺の g/s。"""
        drive = np.maximum(flux,0)
        active = self.threshold < (-np.expm1(-drive*24))[self.group]
        weight = self.capacity*(1+.28*np.sin(self.phase+np.float32(seconds*1.7)))*active
        raw = np.bincount(self.face,weight,len(self.regions))
        sums = np.bincount(self.regions,raw,17)
        scale = np.divide(1.,sums,out=np.zeros(17),where=sums>0)
        self.rate = weight*(drive*self.area*scale)[self.group]
        # 画面上だけで水を加えたときは分泌能で配る。生理流量はゼロのまま。
        if np.any((sums==0)&(self.area>0)):
            raw += np.bincount(self.face,self.capacity,len(raw))*(sums[self.regions]==0)
        return raw/np.maximum(1.e-30,np.bincount(self.regions,raw,17)[self.regions])

    def discharge(self,seconds,dt,detail):
        # 時間は映像秒。初期の肌にある水を管内の累積に重ねない。
        if not hasattr(self,"stored"):
            self.stored = np.zeros_like(self.rate)
            self.gross = np.zeros_like(self.rate)
            self.released = np.zeros_like(self.rate)
            self.last = np.zeros_like(self.rate)
            self.offset = .22*(self.phase/(2*np.pi)-.5)
        if seconds==0:
            self.last.fill(0.)
            return np.zeros(17),None
        self.last = self.rate*dt
        self.gross += self.last
        if detail.pulse and detail.lumen:
            # 水換算 1 nL ≈ 1 µg。共通の周期に個別位相のずれを加える。
            cycle = (seconds/detail.pulse)%1
            gate = np.remainder(cycle+self.offset,1.)<.18
            hold = self.stored+self.last
            # 開放区間の減衰時間は1周期の4%。容量超過分は直ちに表面へ。
            self.stored = np.minimum(hold*np.where(gate,np.exp(-25*dt/detail.pulse),1.),
                                     detail.lumen*1.e-6)
            self.last = hold-self.stored
        self.released += self.last
        by_face = np.bincount(self.face,self.last,len(self.regions))
        budget = np.bincount(self.regions,by_face,17)
        share = by_face/np.maximum(1.e-30,budget[self.regions])
        return .001*budget,share

    def ledger(self):
        residual = np.max(abs(self.gross-self.stored-self.released))
        if not np.isfinite(residual) or residual>1.e-12:
            raise ArithmeticError("汗腺ごとの分泌と放出の収支を確認してください")
        return dict(duct_in_g=self.gross.sum(),duct_g=self.stored.sum(),
                    duct_out_g=self.released.sum(),duct_error_g=residual)

    def anchor(self,drops):
        ids = self.first[drops.face]
        ok = ids>=0
        uv = self.uv[ids[ok]]
        drops.weights[ok] = np.column_stack((uv,1-uv.sum(1)))
        drops.home = drops.weights.copy()
