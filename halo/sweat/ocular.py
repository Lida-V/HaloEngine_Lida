# Copyright (c) 2027 Lida
"""角膜・眼瞼・涙道の左右別水収支。量は mg。"""
import numpy as np
from .cornea import Cornea
from .lacrimal import Lacrimal


class Ocular:
    def __init__(self,opt,quality):
        self.film = Cornea(quality,opt.evaporation,opt.lipid_nm,opt.osmolarity,opt.permeability)
        self.ducts = Lacrimal((opt.patency_left,opt.patency_right),opt.pump,flow=opt.drain/.08,
                              reflux=opt.reflux,pressure=opt.pressure)
        self.reverse = np.zeros(2)
        self.reserve = np.full(2,.25)  # 涙点と角膜に使える基礎分。全結膜嚢の量とは異なる。
        self.initial = self.reserve+self.film.mass+self.ducts.mass
        self.rate = opt.basal*.997/60
        self.basal = np.zeros(2)
        self.transfer = np.zeros(2)
        self.withheld = np.zeros(2)
        self.close = np.zeros(2)

    def step(self,dt,blink,volume,incoming,active_dt):
        # 演出開始をまたぐ区間は最後の active_dt だけ追加供給。
        # 開眼度の端で 1e-16 程度の補間残差を「閉じ始め」と誤認すると、
        # 涙点への受動流が映像の1コマ分だけ止まる。
        blink = np.where(blink<1.e-12,0.,np.where(blink>1.-1.e-12,1.,blink))
        n = max(1, int(np.ceil(120*dt-1e-9)))
        h = dt/n
        for i in range(1,n+1):
            if active_dt:
                volume += incoming*(np.clip(active_dt-(n-i)*h,0.,h)/active_dt)
            lid = self.close+(blink-self.close)*(i/n)
            self.basal += h*self.rate
            self.reserve += h*self.rate
            total = self.reserve+volume
            exchange = self.film.step(h,lid,total)
            uptake = self.ducts.step(h,lid,np.maximum(0.,total-exchange))
            # 角膜からの戻りは基礎分へ。正味の取り出しは混合した比率で分担。
            # 戻りのうち見える溜まりに返す分は取り出し量と相殺せず、最後に一度だけ戻す。
            # 演出側の過去の移動分を超す分は基礎分へ。倍率0の眼から滴は出ない。
            back = np.minimum(self.transfer,np.maximum(0.,-uptake))
            self.reverse += back
            draw = np.maximum(0.,exchange+uptake+back)
            share = np.divide(volume,total,out=np.zeros(2),where=total>0)
            take = np.minimum(volume,draw*share)-back
            self.transfer += take
            volume -= take
            self.reserve = np.maximum(0.,self.reserve+take-exchange-uptake)
        self.close = blink.copy()
        return volume

    def report(self,pool):
        f,d = self.film,self.ducts
        err = (self.initial+self.basal+pool.supplied+f.osmotic_mg-self.reserve-f.mass-d.mass
               -f.evaporated-d.outflow-pool.volume-pool.passed-self.withheld)
        if not np.isfinite(err).all() or abs(err).max()>1.e-7:
            raise ArithmeticError("角膜・眼瞼・涙道の水収支")
        info = {"ocular_error_mg":float(abs(err).max())}
        fields = dict(initial_mg=self.initial,basal_mg=self.basal,reserve_mg=self.reserve,
                      transfer_mg=self.transfer,withheld_mg=self.withheld,cornea_mg=f.mass,
                      evaporated_mg=f.evaporated,canaliculi_mg=d.canaliculi,sac_mg=d.sac,
                      duct_mg=d.duct,nose_mg=d.outflow,min_um=f.height[:,f.mask].min(axis=1),
                      mean_um=f.mass/(f.area.sum()*f.density),osmotic_mg=f.osmotic_mg,
                      returned_mg=d.returned,visible_return_mg=self.reverse,
                      lipid_nl=f.lipid_nl,solute_nosm=f.solute_nosm,solute_lid_nosm=f.solute_lid_nosm,
                      lipid_nm=(f.lipid_nm*f.area).sum((1,2))/f.area.sum(),
                      osmolarity=np.divide((f.osmolarity*f.height*f.area).sum((1,2))*f.density,
                                           f.mass,out=np.zeros(2),where=f.mass>0.))
        for i,side in enumerate(("left","right")):
            info.update({"ocular_"+side+"_"+k:float(v[i]) for k,v in fields.items()})
        return info

    def save(self,out,frames,fps):
        f = self.film
        np.savez(out/"ocular.npz",mask=f.mask,area_m2=f.area,xyz_m=f.xyz,
                 fps=fps,eyes=["left","right"],density=f.density)
        return {key:np.lib.format.open_memmap(out/(name+".npy"),mode="w+",dtype="float32",
                                              shape=(frames,*f.height.shape))
                for key,name in (("height","cornea_um"),("lipid_nm","lipid_nm"),
                                 ("osmolarity","osmolarity_mOsm_L"))}
