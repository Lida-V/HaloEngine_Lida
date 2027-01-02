# Copyright (c) 2027 Lida
"""指と頬の濡れ性の補正と、定速接触の測定表による係数同定。"""
import argparse
import csv
from dataclasses import asdict,dataclass,fields
import json
from pathlib import Path
import numpy as np


FORMAT = "halo.wipe.v1"
# Elkhyat et al., ISBS poster 15. Moonen et al., Lab Chip 2023, Table S1.
# 頬と洗浄前の指先で測った水の見かけの接触角。涙の後退角とは区別する。
CHEEK_DEG,FINGER_DEG = 68.,48.25076
LIMITS = np.array([[.01,500.],[.001,20.],[.0001,.9999],[.0001,.9999],[.001,10.]])


@dataclass(frozen=True)
class Profile:
    per_second: float = 24.
    per_mm: float = 1./1.8
    rest: float = .08
    sliding: float = .24
    film: float = .68
    affinity: float = 1.

    def __post_init__(self):
        for field,(lo,hi) in zip(fields(self),[*LIMITS,(.01,100.)],strict=True):
            value = getattr(self,field.name)
            if type(value) not in (float,int) or not lo<=value<=hi:
                raise ValueError(f"拭き取りの {field.name} は {lo}〜{hi}")

    def dose(self,seconds,mm):
        return self.per_second*seconds+self.per_mm*mm

    def retained(self,seconds,mm):
        # 頬に塗り残す割合。組込み実測版のみ、両側の付着仕事の比を目安に補正。
        q = self.rest+(self.sliding-self.rest)*mm/(mm+70.*seconds)
        if self.affinity==1.: return q
        return q/(q+(1.-q)*self.affinity)

    def film_fraction(self,dose):
        return -np.expm1(-self.film*dose)


def load_profile(profile="standard"):
    if isinstance(profile,Profile): return profile
    if profile=="standard": return Profile()
    if profile=="measured":
        finger,cheek = 1.+np.cos(np.radians([FINGER_DEG,CHEEK_DEG]))
        return Profile(affinity=float(finger/cheek))
    if not isinstance(profile,(str,Path)): raise ValueError("拭き取りの校正JSONを指定してください")
    try:
        data = json.loads(Path(profile).read_text(encoding="utf-8-sig"))
    except (OSError,UnicodeError,json.JSONDecodeError) as exc:
        raise ValueError(f"拭き取りの校正JSONを読めません {profile}") from exc
    if (not isinstance(data,dict) or data.get("format")!=FORMAT or
        not isinstance(data.get("parameters"),dict) or data["parameters"].keys()!=asdict(Profile()).keys()):
        raise ValueError("拭き取りの校正JSONの形式または係数を確認してください")
    return Profile(**data["parameters"])


_COLUMNS = "duration_ms slide_mm contact area_mm2 initial_mg drop_mg hand_mg".split()


def _observations(source):
    rows = []
    with Path(source).open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f,strict=True)
        header = reader.fieldnames or []
        if (not set(_COLUMNS).issubset(header) or len(set(header))!=len(header)
                or set(header)-set(_COLUMNS)-{"kind","split"}):
            raise ValueError("校正CSVの列名を確認してください " + ",".join(_COLUMNS))
        for row in reader:
            try:
                if None in row: raise ValueError
                t,s,c,a,m,d,h = (float(row[k]) for k in _COLUMNS)
                kind,split = row.get("kind","drop"),row.get("split","fit")
                if (not (.001<=t<=10000 and 0<=s<=500 and 0<c<=1 and 0<a<=1.e5
                         and .001<=m<=1000 and 0<=d<=m and 0<=h<=m and d+h<=m+1.e-10)
                        or kind not in ("drop","film") or split not in ("fit","check")
                        or (kind=="film" and d!=0)):
                    raise ValueError
            except (TypeError,ValueError) as exc:
                raise ValueError(f"校正CSVの {reader.line_num} 行目の値または水分収支を確認してください") from exc
            rows.append((t*.001,s,c,a,m,d,h,kind=="film",split=="check"))
    if not rows: raise ValueError("校正CSVに測定行がありません")
    return np.array(rows,float).T


def _predict(profile,rows):
    """一定速度・一定接触率の単一区画で、塗り残した膜の再回収を含めて積分。mg。"""
    seconds,mm,contact,area,mass,_,_,film_only,_ = rows
    steps = np.ceil(np.maximum(120*seconds-1.e-9,mm/.65)).astype(int).clip(1)
    dose = contact*profile.dose(seconds,mm)/steps
    take = -np.expm1(-dose)
    pickup = profile.film_fraction(dose)
    share = profile.retained(seconds,mm)
    reserve = .001994*area   # 水密度 997 kg/m³、2 µm、面積 mm² → mg
    film = mass*film_only
    drop = mass-film
    for i in range(steps.max()):
        active = i<steps
        moved = drop*take*active
        film += moved*share-(film-reserve).clip(0)*pickup*active
        drop -= moved
    hand = mass-film-drop
    return np.stack((np.where(drop<.001,0.,drop),hand))


def fit(source):
    """測定表の fit 行のみで係数同定。check は独立した比較に使う。"""
    from scipy.optimize import least_squares
    rows = _observations(source)
    check = rows[8].astype(bool)
    train = rows[:,~check]
    drops = train[7]==0
    if drops.sum()<4 or np.linalg.matrix_rank(train[:2,drops])<2:
        raise ValueError("時間と滑りの寄与を分離できる4件以上の滴の記録が必要です")
    # 膜だけの実験を含めたときに限り膜の回収係数も調整する。
    n = 5 if (~drops).any() else 4
    def residual(params):
        profile = Profile(*params.tolist())
        return ((_predict(profile,train)-train[5:7])/train[4]).ravel()
    start = list(asdict(Profile()).values())[:n]
    sol = least_squares(residual,start,bounds=LIMITS[:n].T,x_scale="jac",
                        ftol=1.e-12,gtol=1.e-12,xtol=1.e-12)
    condition = float(np.linalg.cond(sol.jac*sol.x))
    if not sol.success or not condition<1.e6 or sol.active_mask.any():
        raise ValueError("拭き取り係数の推定が不安定です。速度や接触時間の異なる記録を確認してください")
    profile = Profile(*sol.x.tolist())
    delta = _predict(profile,rows)-rows[5:7]
    def scores(mask):
        if not mask.any(): return None
        drop_err = delta[0,mask&(rows[7]==0)]
        return dict(count=int(mask.sum()),
                    drop_rmse_mg=float(np.sqrt(np.mean(drop_err**2))) if len(drop_err) else None,
                    hand_rmse_mg=float(np.sqrt(np.mean(delta[1,mask]**2))))
    inputs = train[:5].copy()
    inputs[0] *= 1000
    return dict(format=FORMAT,parameters=asdict(profile),fitted=list(asdict(profile))[:n],
                condition=condition,fit=scores(~check),check=scores(check),
                limits={name:[float(v.min()),float(v.max())] for name,v in zip(_COLUMNS[:5],inputs)})


def calibrate(source,out):
    """同定結果を新しいファイルに保存する。既存の測定表と校正結果は上書きしない。"""
    result = fit(source)
    text = json.dumps(result,indent=2,allow_nan=False)
    with Path(out).open("x",encoding="utf-8") as f:
        f.write(text+"\n")
    return result


def main():
    p = argparse.ArgumentParser(description="定速接触の測定表から拭き取りを校正")
    p.add_argument("csv",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    try:
        result = calibrate(args.csv,args.out)
    except (OSError,ValueError,csv.Error) as exc:
        p.error(str(exc))
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__": main()
