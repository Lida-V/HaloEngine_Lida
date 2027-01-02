# Copyright (c) 2027 Lida
"""水の濡れを材質と表面処理ごとに推定する。CSVの単位は列名、内部はSI。"""
import csv
from dataclasses import asdict,dataclass,replace
from pathlib import Path
import numpy as np
from .contact import Law,cap

DATA = Path(__file__).with_name("measurements.csv")
TEXT = {"material","label","source","note","split"}
BOUNDS = dict(advancing=(2,160),receding=(2,160),retention=(0,10),beta=(1.e-9,1.e7),
              volume_ul=(1.e-9,1.e6),onset_deg=(0,90),tilt_deg=(0,90),speed_mm_s=(0,1.e5),
              width_mm=(1.e-8,1000),rho=(1,2.e4),sigma_mnm=(.01,1.e4),
              mu_mpas=(1.e-5,1.e6),f0_mnm=(0,1.e5))
COEFF = ("advancing","receding","retention","drag")


@dataclass(frozen=True)
class Report:
    material: str
    law: Law
    identified: tuple
    observations: list
    errors: dict

    def as_dict(self):
        return dict(material=self.material,law=asdict(self.law),identified=self.identified,
                    inherited=[k for k in COEFF if k not in self.identified],
                    observations=self.observations,errors=self.errors)


def _rows(path):
    with Path(path or DATA).open("r",encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        keys = reader.fieldnames or []
        if ("material" not in keys or len(keys)!=len(set(keys)) or set(keys)-TEXT-set(BOUNDS)):
            raise ValueError("CSVの列名を確認してください（material 必須、未知の列や重複は不可）")
        for i,row in enumerate(reader,2):
            if None in row or None in row.values():
                raise ValueError(f"CSV {i}行の列数")
            item = {k:v.strip() for k,v in row.items() if v.strip()}
            if not item.get("material") or item.setdefault("split","fit") not in ("fit","test"):
                raise ValueError(f"CSV {i}行 material または split")
            for k in item.keys()-TEXT:
                lo,hi = BOUNDS[k]
                x = float(item[k])
                if not lo<=x<=hi: raise ValueError(f"CSV {i}行 {k} の範囲")
                item[k] = x
            if item.get("receding",2)>item.get("advancing",160):
                raise ValueError(f"CSV {i}行 後退角が前進角を超えます")
            if ("tilt_deg" in item)!=("speed_mm_s" in item):
                raise ValueError(f"CSV {i}行 傾斜と速度は対で指定してください")
            if ("onset_deg" in item or "tilt_deg" in item) and "volume_ul" not in item:
                raise ValueError(f"CSV {i}行 滑走試験には体積が必要です")
            if not item.keys() & {"advancing","receding","retention","beta","tilt_deg","onset_deg","f0_mnm"}:
                raise ValueError(f"CSV {i}行 観測値がありません")
            yield item


def names(path=None):
    return {r["material"]:r.get("label",r["material"]) for r in _rows(path)}


def _forces(row,model):
    # w は滑り方向に直交した接触幅。なければ体積と中間角から円形の底面を仮定。
    v = row["volume_ul"]*1.e-9
    w = (row["width_mm"]*.001 if "width_mm" in row else
         2*cap(v,.5*(model.advancing+model.receding))[0])
    gravity = row.get("rho",997.)*9.81*v/w
    return gravity,_strength(row,model),.5*row.get("mu_mpas",.89)*1.e-3


def _strength(row,model):
    a,r = np.radians([model.advancing,model.receding])
    return row.get("sigma_mnm",72.)*.001*(np.cos(r)-np.cos(a))


def _errors(rows,model):
    result = {}
    def add(key,x):
        result.setdefault(key,[]).append(float(x))
    for r in rows:
        for key in ("advancing","receding","retention"):
            if key in r: add(key,getattr(model,key)-r[key])
        if "beta" in r: add("beta",model.drag*.5-r["beta"])
        if "f0_mnm" in r:
            # 動摩擦の外挿値と静止限界は物理的に異なる。差を残し、学習には用いない。
            add("static_minus_f0_mnm",model.retention*_strength(r,model)*1000-r["f0_mnm"])
        if "volume_ul" not in r: continue
        G,H,D = _forces(r,model)
        static = model.retention*H
        if "onset_deg" in r:
            if static>G: result["no_onset"] = result.get("no_onset",0)+1
            else: add("onset_deg",np.degrees(np.arcsin(static/G))-r["onset_deg"])
        if "tilt_deg" in r:
            v = np.clip((G*np.sin(np.radians(r["tilt_deg"]))-static)/(model.drag*D),0,model.limit)
            add("speed_mm_s",v*1000-r["speed_mm_s"])
    return {k:dict(n=len(x),bias=float(np.mean(x)),rmse=float(np.sqrt(np.mean(np.square(x)))))
            if isinstance(x,list) else x for k,x in result.items()}


def fit(material,path=None,base=None):
    """fit 行で推定、test 行は評価専用。未観測の係数は base から継承。"""
    rows = [r for r in _rows(path) if r["material"]==material]
    train = [r for r in rows if r["split"]=="fit"]
    if not train: raise ValueError(f"材質 {material} の校正用データがありません")
    if base is None: base = Law()
    if not isinstance(base,Law):
        base = Law(**{k:getattr(base,k) for k in COEFF})
    measured = {}
    for name,col in zip(COEFF,("advancing","receding","retention","beta")):
        values = [r[col] for r in train if col in r]
        if values: measured[name] = float(np.mean(values))*(2 if name=="drag" else 1)
    candidate = replace(base,**measured)
    # 準静的な滑落限界と等速滑走の力収支。動き出していない観測は評価専用。
    equations = []
    for r in train:
        if "volume_ul" not in r: continue
        G,H,D = _forces(r,candidate)
        if "onset_deg" in r:
            equations.append((H,0.,G*np.sin(np.radians(r["onset_deg"]))))
        if r.get("speed_mm_s",0.)>0:
            if r["speed_mm_s"]>=1000*candidate.limit:
                raise ValueError("実測速度が計算上限以上です。Law.limit を確認してください")
            equations.append((H,D*r["speed_mm_s"]*.001,G*np.sin(np.radians(r["tilt_deg"]))))
    if equations:
        data = np.array(equations)
        X,y = data[:,:2],data[:,2].copy()
        free = []
        for j,key in enumerate(("retention","drag")):
            if key in measured: y -= X[:,j]*measured[key]
            elif np.any(X[:,j]): free.append(j)
        if free:
            A = X[:,free]
            scale = np.linalg.norm(A,axis=0)
            sol,_,rank,_ = np.linalg.lstsq(A/scale,y,rcond=1.e-8)
            if rank<len(free):
                raise ValueError("保持と抵抗を分離できません。滑落角または異なる速度の測定が必要です")
            for j,x in zip(free,sol/scale):
                measured[("retention","drag")[j]] = float(x)
    if not measured: raise ValueError("同定できる観測がありません")
    model = replace(base,**measured)
    errors = {k:_errors([r for r in rows if r["split"]==k],model) for k in ("fit","test")}
    return Report(material,model,tuple(measured),rows,errors)


def law(material,path=None,base=None):
    return fit(material,path,base).law


if __name__=="__main__":
    import argparse
    import json
    import sys
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("material",nargs="?")
    p.add_argument("--csv",type=Path)
    args = p.parse_args()
    data = fit(args.material,args.csv).as_dict() if args.material else names(args.csv)
    print(json.dumps(data,ensure_ascii=sys.stdout.encoding!="utf-8",indent=2,allow_nan=False))
