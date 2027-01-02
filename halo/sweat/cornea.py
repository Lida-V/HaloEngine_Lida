# Copyright (c) 2027 Lida
"""角膜球冠上の薄膜。涙の受け渡しは片眼ずつ mg、計算式と出典は docs/角膜涙液膜.md。"""
import numpy as np


class Cornea:
    """height[左右,上→下,鑑賞者の左→右] は μm、area は m²。球冠外は 0。"""
    radius = .00787
    aperture = .0057
    coating = 4.
    density = 997.   # kg/m³、頬の滴と共通
    viscosity = .0013
    tension = .045
    thinning = 3.22/60  # μm/s
    isotonic = 300.     # 組織側と再塗布液の mOsm/L
    salt_diffusion = 1.6e-9  # m²/s
    tissue_speed = 12.       # μm/s
    water_molar = 1.8e-5     # m³/mol
    lipid_spread = 1.5e-7    # m²/s、脂質の面内緩和の有効係数
    rise_time = .20          # s
    rise_length = .00145     # m、全開瞼時の上向き移動の目安
    sweep = .15
    gravity = (0., -1., 0.)  # 鑑賞者から見た右、上、手前の順、1 g 単位

    def __init__(self, quality="live", evaporation=1., lipid_nm=60., osmolarity=300., permeability=1.):
        if quality not in ("live", "bake"):
            raise ValueError("角膜の精度は live または bake")
        if not np.isfinite(evaporation) or evaporation < 0:
            raise ValueError("涙の蒸発倍率は有限の非負値")
        self.evaporation = evaporation
        if not np.isfinite([lipid_nm,osmolarity,permeability]).all() or min(lipid_nm,osmolarity,permeability)<0:
            raise ValueError("脂質層の nm、涙の mOsm/L、角膜の透過倍率は有限の非負値")
        self.permeability = permeability
        n = 23 if quality == "live" else 45
        # ステレオ投影の逆写像。等角なので辺の長さと隣接点間隔の比が 1 になる。
        u = np.arange(-(n//2), n//2+1)/(n//2)
        x, y = np.meshgrid(u, -u)
        self.mask = x*x+y*y <= 1.+1e-14
        cos = np.sqrt(1.-(self.aperture/self.radius)**2)
        a = self.aperture/self.radius/(1.+cos)
        scale = 2*self.radius*a/(1.+a*a*(x*x+y*y))
        self.area = (scale*2/(n-1))**2*self.mask
        self.area *= 2*np.pi*self.radius**2*(1.-cos)/self.area.sum()
        self.xyz = np.stack([scale*x, scale*y, scale/a-self.radius], axis=-1)
        self._mg = self.area*self.density  # 1 μm 分の質量
        # 各列の上端から下端へ進む上眼瞼。1 セル幅で通過割合を測る。
        self._rows = self.mask.sum(axis=0)
        self._row = self.mask.cumsum(axis=0)
        self._blink = np.zeros(2)
        self.exposure = np.broadcast_to(self.mask, (2,n,n)).astype(float)
        self._painted = np.zeros_like(self.exposure)
        self.height = self.coating*self.exposure
        self.evaporated = np.zeros(2)
        self.lipid_nm = lipid_nm*self.exposure
        self.osmolarity = osmolarity*self.exposure
        self.osmotic_mg = np.zeros(2)
        self.solute_lid_nosm = np.zeros(2)
        self._dry = np.zeros_like(self.height)
        self._rise = np.zeros(2)
        self._last_close = np.zeros(2)
        # 左右・上下の共有辺を一度ずつ作る。眼間と円周を越えた流出はない。
        ids = np.arange(n*n).reshape(n,n)
        i = np.r_[ids[:,:-1].ravel(), ids[:-1,:].ravel()]
        j = np.r_[ids[:,1:].ravel(), ids[1:,:].ravel()]
        keep = (self.mask.flat[i] & self.mask.flat[j])
        self._i = np.r_[i[keep], i[keep]+n*n]
        self._j = np.r_[j[keep], j[keep]+n*n]
        self._inv = np.divide(1., self.area, out=np.zeros_like(self.area), where=self.mask)
        self._min_area = self.area[self.mask].min()
        self._eye = self._i//(n*n)
        self._dy = np.tile(self.xyz[:,:,1].ravel(), 2)
        self._dy = self._dy[self._j]-self._dy[self._i]

    @property
    def mass(self):
        return (self.height*self._mg).sum(axis=(1,2))

    @property
    def solute_nosm(self):
        return ((self.height*self.osmolarity+self._dry)*self.area).sum(axis=(1,2))*1.e3

    @property
    def lipid_nl(self):
        return (self.lipid_nm*self.area).sum(axis=(1,2))*1.e3

    def _concentration(self, solute):
        # 蒸発し切った点でのゼロ割を避ける。乾いた分も次の再塗布まで保持。
        wet = self.height>0.
        self._dry = np.where(wet, 0., solute)
        self.osmolarity = np.divide(solute, self.height, out=np.zeros_like(solute), where=wet)

    def _net(self, flux):
        """体積流量の流入から流出を引く。"""
        n = self.height.size
        return (np.bincount(self._j, flux, n)-np.bincount(self._i, flux, n)).reshape(self.height.shape)

    def _limited(self, flux, amount):
        """同じセルから出る全辺に同じ係数を掛け、送り手の保有量を超えないようにする。"""
        donor = np.where(flux>0, self._i, self._j)
        sent = np.bincount(donor, np.abs(flux), amount.size)
        limit = np.divide((amount*self.area).ravel(), sent, out=np.ones_like(sent), where=sent>0)
        return flux*np.minimum(1., limit[donor])

    def _transport(self, dt, dv, hi, hj, open_edge):
        i, j = self._i, self._j
        # 不揮発性溶質を体積流の上流濃度で移流。薄い側の厚さが拡散断面を制限する。
        ci, cj = self.osmolarity.ravel()[i], self.osmolarity.ravel()[j]
        salt = self.height*self.osmolarity
        diff = self.salt_diffusion*open_edge*dt*np.minimum(hi,hj)*(ci-cj)
        flux = (dv*np.where(dv>0., ci, cj)+diff)*1.e6
        salt += self._net(self._limited(flux, salt))*self._inv
        # 脂質は表面の独立した保存量。水の流れによる弱い牽引と開瞼後の上昇を合成する。
        decay = np.exp(-dt/self.rise_time)
        pulse = self.rise_length*(1.-decay)*self._rise
        self._rise *= decay
        drift = np.divide(.4*dv, hi+hj, out=np.zeros_like(dv), where=hi+hj>0.)
        # 閉瞼時には覆われた部分も瞼に引かれる。開瞼時の上昇は露出域のみ。
        drift += self._dy*(open_edge*pulse[self._eye]-dt*self._fall_speed[self._eye])
        li, lj = self.lipid_nm.ravel()[i], self.lipid_nm.ravel()[j]
        carried = drift*np.where(drift>0., li, lj)
        spread = dt*self.lipid_spread*open_edge*(li-lj)
        self.lipid_nm += self._net(self._limited(carried+spread, self.lipid_nm))*self._inv
        np.maximum(self.lipid_nm, 0., out=self.lipid_nm)
        return np.maximum(salt, 0.)+self._dry

    def _exchange(self, dt, salt):
        # 厚い層で蒸発抑制が際限なく増えないよう、薄い領域だけを補正。
        weak = np.maximum(0., 1.-self.lipid_nm/24.)
        loss = np.minimum(self.height, self.thinning*self.evaporation*dt*self.exposure*(1.+.35*weak**2))
        self.height -= loss
        self.evaporated += (loss*self._mg).sum(axis=(1,2))
        if self.permeability:
            # h' = h + k (S/h' − C0) の非負解。薄い点での過大な流入を避ける。
            k = self.permeability*self.tissue_speed*self.water_molar*dt
            h = self.height
            root = np.sqrt((h-k*self.isotonic)**2+4*k*salt)
            change = 2*k*(salt-h*self.isotonic)/(h+k*self.isotonic+root)
            np.maximum(change, -h, out=change)
            self.height += change
            self.osmotic_mg += (change*self._mg).sum(axis=(1,2))
        self._concentration(salt)

    def _flow(self, dt, potential):
        # 角膜に沿う毛管圧と重力。球面の線形化した曲率に 2h/R² を含める。
        i, j = self._i, self._j
        h = self.height*1.e-6
        hi, hj = h.ravel()[i], h.ravel()[j]
        lap = self._net(hi-hj)*self._inv
        pressure = (potential-self.tension*(lap+2*h/self.radius**2)).ravel()
        open_edge = np.minimum(self.exposure.ravel()[i], self.exposure.ravel()[j])
        flow = ((hi+hj)*.5)**3/(12*self.viscosity)*(pressure[i]-pressure[j])*open_edge
        # 4階項の陽解法の上限。濃集した縁では時間を刻み直す。
        mobility = h.max()**3/(12*self.viscosity)
        if mobility:
            dt = min(dt, self._min_area**2/(40*self.tension*mobility))
        dv = self._limited(flow*dt, h)
        salt = self._transport(dt, dv, hi, hj, open_edge)
        self.height += self._net(dv)*self._inv*1.e6
        np.maximum(self.height, 0., out=self.height)
        self._exchange(dt, salt)
        return dt

    def _sweep(self, close, budget):
        opened = self._last_close-close
        self._rise = np.where(opened<0., 0., self._rise+opened)
        self._last_close = close
        new = np.clip(self._row-close[:,None,None]*self._rows, 0., 1.)*self.mask
        # 各セルの未通過部分を分母にして、分割した掃引で二重に回収しない。
        diff = new-self.exposure
        back = self.height*np.maximum(-diff, 0.)*self.sweep/(1.-self.sweep*(1.-self.exposure))
        # 半瞬きで端だけ覆われたセルを丸ごと塗り直さない。
        front = np.maximum(diff, 0.)
        fraction = np.minimum(1., front/np.maximum(1.-self._painted, 1.e-15))
        paint = (self.coating-self.height)*fraction
        self._painted = np.where(diff<0., 0., self._painted+front)
        back += np.maximum(-paint, 0.)
        need = np.maximum(paint, 0.)
        want = (need*self._mg).sum(axis=(1,2))
        returned = (back*self._mg).sum(axis=(1,2))
        ratio = np.divide(budget+returned, want, out=np.zeros(2), where=want>0)
        incoming = need*np.minimum(1., ratio[:,None,None])
        exchanged = incoming*self.isotonic-back*self.osmolarity
        self.solute_lid_nosm += (exchanged*self.area).sum(axis=(1,2))*1.e3
        salt = (self.height-back)*self.osmolarity+incoming*self.isotonic+self._dry
        self.height += incoming-back
        self._concentration(salt)
        self.exposure = new
        return np.minimum(want, budget+returned)-returned

    def step(self, dt, blink, available):
        """dt 秒後の閉眼度と使用可能な左右の mg を受け、瞼からの正味取得 mg を返す。"""
        close = np.asarray(blink, float)
        budget = np.asarray(available, float)
        if (not np.isfinite(dt) or dt<0 or close.shape!=(2,) or budget.shape!=(2,)
                or not np.isfinite([close,budget]).all() or (budget<0).any()):
            raise ValueError("角膜には非負の秒数と左右の閉眼度・使用可能な非負の mg が必要です")
        close = close.clip(0., 1.)
        net = np.zeros(2)
        if not dt:
            self._blink = close
            self._last_close = close
            self._rise.fill(0.)
            self._painted.fill(0.)
            self.exposure = np.clip(self._row-close[:,None,None]*self._rows, 0., 1.)*self.mask
            return net
        potential = -self.density*9.81*(self.xyz @ self.gravity)
        moving = (close!=self._blink).any()
        self._fall_speed = .85*self.rise_length*np.maximum(close-self._blink, 0.)/dt
        # 閉眼度の間を線形補間。半ステップずつ掃引して中央時刻の露出で進める。
        hz = 120 if moving or self._rise.max()>.02 else 60
        steps = max(1, int(np.ceil(dt*hz-1.e-9)), int(np.ceil(abs(close-self._blink).max()*10-1.e-9)))
        for k in range(steps):
            if moving:
                middle = self._blink+(close-self._blink)*((k+.5)/steps)
                net += self._sweep(middle, np.maximum(0., budget-net))
            left = dt/steps
            while left>0.:
                left -= self._flow(left, potential)
        if moving:
            net += self._sweep(close, np.maximum(0., budget-net))
        self._blink = close
        return net
