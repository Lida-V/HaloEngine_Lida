# Copyright (c) 2026 Lida
"""解き終えた踊りの髪と裾。揺れの列が登録されていない取り込み素体でも、骨の列から揺らし、体に入る分を外へ出す。"""
from copy import copy,deepcopy
import numpy as np
from .. import film
from ..core.coords import m_to_mm
from ..move.tools import Z,exp,mv,slerp,smooth,ss,ss5,unit

GAIN = dict(hair=.75,skirt=.55)     # 作った形から、揺れの計算へどれだけ寄せるか。取り込んだ列は縫い目が分からないので 1 にしない


ROOT = (.45,.75,1.)                 # 付け根から順の割合。縫い付けてある所は控えめにして、折れ目を作らない


def dancing(plan):
    return any(q["motion"].get("type")=="dance" if isinstance(q.get("motion"),dict) else joined(q.get("motion")) for q in plan.shots)


def joined(name):
    """踊りを含む、つないだ素材か（halo join。素材に swing の印がある）"""
    if not isinstance(name,str):
        return False
    from ..move import clips
    return clips.path(name).is_file() and bool(clips.load(name).get("swing"))


def rows(base):
    """揺らす列。登録済みの列があれば stage が解いているので空"""
    if base.chains:
        return []
    from ..move import contact,retake
    try:
        return [dict(kind=c["kind"],bones=list(c["bones"]),**({"inferred":True} if c.get("inferred") else {})) for c in contact.bindings(base)[0]]
    except ValueError:
        return retake.chains(base)


def bindings(base):
    from ..move import contact
    try:
        contact.bindings(base)
    except ValueError:
        return False
    return not base.chains


LAPS = 3                            # くり返す踊りは、同じ1周をこの回数だけ続けて解き、最後の1周を使う
CLOSE_S = 1.2                       # 1周の終わりを、次の周の頭へつながる動きへ寄せる秒


def laps(stage,plan):
    """くり返す踊りは、1周ぶんの体を何周か並べて揺らす → (並べた Plan, カットごとの [元の頭, 元の長さ, 1周のコマ数か 0, 並べた後の頭, 長さ])"""
    from ..move.shape import of
    from .build import Score
    ids,go,cuts,at = [],[],[],0
    for q,(a,n) in zip(plan.shots,film.shot_frames(plan.shots,plan.fps)):
        L,m,move = 0,q.get("motion"),np.zeros(3)
        if isinstance(m,dict) and m.get("type")=="dance" and m.get("loop"):
            s = Score(m,of(stage.rig))
            x = s.L*plan.fps
            if abs(x-round(x))<.01 and n>=round(x):
                L,move = int(round(x)),np.array([*s.move[:2],0.])
        f = np.tile(np.arange(a,a+L),LAPS) if L else np.arange(a,a+n)
        ids.append(f)
        go.append(np.repeat(np.arange(LAPS),L)[:,None]*move if L else np.zeros((n,3)))      # 進み続ける踊りは、周ごとに進んだ分をずらす
        cuts.append((a,n,L,at,len(f)))
        at += len(f)
    if not any(c[2] for c in cuts):
        return plan,cuts
    ids,go = np.concatenate(ids),np.concatenate(go)
    q = copy(plan)
    q.D,q.P,q.root,q.F = plan.D[:,ids],plan.P[:,ids]+go,plan.root[ids],len(ids)
    q.w = dict(plan.w)
    return q,cuts


def unroll(stage,whole,out,cuts,R):
    """並べて解いた揺れを、元の長さへ戻す。1周の終わりを次の周の頭へなめらかに閉じるので、どの継ぎ目でも髪と裾が跳ばない"""
    r = stage.rig
    done = copy(whole)
    done.D,done.P,done.report = whole.D.copy(),whole.P.copy(),out.report
    done.w = dict(whole.w)
    extra = {k:np.zeros(whole.F) for k in out.w if out.w[k] is not whole.w.get(k)}
    for a,n,L,at,_ in cuts:
        sl = slice(a,a+n)
        if L:
            last,back = at+(LAPS-1)*L,at+(LAPS-2)*L
            w = min(max(2,round(CLOSE_S*whole.fps)),L//2)
            u = np.zeros(L)
            u[L-w:] = ss5(L-w-1,L-1,np.arange(L-w,L))
            f = np.arange(n)%L
        for c in R:
            for b in c["bones"]:
                i = r.i[b]
                j = r.p[i]
                own = np.swapaxes(out.D[j],1,2)@out.D[i]            # 親から見た向き。体が同じなら、周が違っても同じ値になる
                own = slerp(own[last:last+L],own[back:back+L],u)[f] if L else own[at:at+n]
                done.D[i,sl] = done.D[j,sl]@own
                done.P[i,sl] = done.P[j,sl]+mv(done.D[j,sl],r.H[i]-r.H[j])
        for k,v in extra.items():
            x = np.asarray(out.w[k])
            v[sl] = (x[last:last+L]*(1-u)+x[back:back+L]*u)[f] if L else x[at:at+n]
    done.w.update(extra)
    return done


LIE = (.50,.65,.85,1.)              # 床に着く裾を寝かせる角度の分け方。付け根から順。最後の骨で残りを全部受ける
FLOOR_MM = 5.                       # 床から離しておく高さ


def _hem(base,rig,row):
    """列の骨ごとの、重みが主に乗る面の点（骨の付け根から見た位置）。床との高さを決める端の点だけを残す"""
    at = {b:[] for b in row["bones"]}
    for p in base.parts.values():
        if not p.W or not len(p.T):
            continue
        used = np.zeros(len(p.V),bool)
        used[np.unique(p.T)] = True
        for b in row["bones"]:
            w = p.W.get(b)
            if w is not None and ((w>.35)&used).any():
                at[b].append(p.V[(w>.35)&used]-rig.H[rig.i[b]])
    n = 26
    k = np.arange(n)+.5
    phi,the = np.arccos(1-2*k/n),np.pi*(1+5**.5)*k
    ways = np.stack([np.cos(the)*np.sin(phi),np.sin(the)*np.sin(phi),np.cos(phi)],1)
    return {b:np.concatenate(v)[np.unique((np.concatenate(v)@ways.T).argmax(0))] if v else np.zeros((0,3)) for b,v in at.items()}


def lie(stage,plan,R):
    """しゃがんで床より下へ入る裾を、腰から離れる向きへ寝かせて床の上へ出す → {列の先: 寝かせた最大の角度}"""
    r,k = stage.rig,stage.scale
    floor = np.zeros(plan.F)+FLOOR_MM/1000/k            # 骨格の座標では、床はいつも 0
    hip = r.i["Pelvis"]
    out = {}
    for c in R:
        if c["kind"]!="skirt":
            continue
        pts = _hem(stage.base,r,c)
        ids = [r.i[b] for b in c["bones"]]
        away = r.H[ids[-1]]-r.H[hip]
        h = mv(plan.D[hip],np.array([away[0],away[1],0.]))
        h[:,2] = 0
        axis = np.cross(-Z,unit(h))
        most = 0.
        for e,i in enumerate(ids):
            # この骨と、その先の点。先の骨は今の向きのまま付いてくる
            tail = [plan.P[j][:,None]+np.einsum("fij,nj->fni",plan.D[j],pts[r.names[j]]) for j in ids[e:] if len(pts[r.names[j]])]
            if not tail:
                continue
            own = np.concatenate(tail,1)-plan.P[i][:,None]
            low = own[...,2].min(1)+plan.P[i][:,2]
            f = np.flatnonzero(low<floor)
            if not len(f):
                continue
            deg = np.arange(0,121,6.)
            z = []
            for a in np.radians(deg):
                T = exp(axis[f]*a)
                z.append(np.einsum("fj,fnj->fn",T[:,2],own[f]).min(1)+plan.P[i][f,2])
            z = np.stack(z)                             # (角度, コマ)
            ok = z>=floor[f]
            hit = np.where(ok.any(0),ok.argmax(0),z.argmax(0))
            lo = np.maximum(hit-1,0)
            col = np.arange(len(f))
            a0,a1 = z[lo,col],z[hit,col]
            u = np.where(ok.any(0)&(hit>0),(floor[f]-a0)/np.maximum(a1-a0,1e-9),1.)
            turn = np.zeros(plan.F)
            turn[f] = (deg[lo]+(deg[hit]-deg[lo])*np.clip(u,0,1))*LIE[min(e+len(LIE)-len(ids),len(LIE)-1)]
            T = exp(axis*np.radians(turn)[:,None])
            c0 = plan.P[i].copy()
            for j in ids[e:]:
                plan.P[j] = c0+mv(T,plan.P[j]-c0)
                plan.D[j] = T@plan.D[j]
            most = max(most,float(turn.max()))
        if most:
            out[c["bones"][-1]] = round(most,1)
    return out


CALM_S = .085                       # 跳んだ区間をならす幅（秒）
JUMP = 2.2,4.5                      # 先の速さの変わり方が、その列のふだんの何倍からならし始め、何倍で全部ならすか
LONE = 1.45,1.75                    # 髪は着地のたびに大きく動くので、同じカットで6番目に大きいコマと比べ、1回だけ飛び出した所をならす


def calm(rig,plan,row,cuts):
    """1コマで跳ぶ区間だけ、親から見た骨の向きを前後のコマへならす → ならしたコマ数。脚をよける向きが急に入れ替わる時に使う"""
    from scipy.ndimage import maximum_filter1d
    many = 0
    ids = [rig.i[b] for b in row["bones"]]
    for a,n in cuts:
        if n<8:
            continue
        sl = slice(a,a+n)
        own = [np.swapaxes(plan.D[rig.p[i],sl],1,2)@plan.D[i,sl] for i in ids]
        root = plan.D[rig.p[ids[0]],sl]
        x = np.einsum("fji,fj->fi",root,plan.P[ids[-1],sl]-plan.P[ids[0],sl])
        acc = np.zeros(n)
        acc[1:-1] = np.linalg.norm(np.diff(x,2,axis=0),axis=1)
        w = ss(*LONE,acc/max(np.sort(acc)[-6],1e-9)) if row["kind"]=="hair" else ss(*JUMP,acc/max(np.median(acc[1:-1]),1e-9))
        if w.max()<=0:
            continue
        s = CALM_S*plan.fps
        w = smooth(maximum_filter1d(w,2*int(np.ceil(2*s))+1),s)
        many += int((w>.05).sum())
        for i,R in zip(ids,own):
            u,_,v = np.linalg.svd(smooth(R.reshape(n,9),s).reshape(n,3,3))      # 近い向きどうしなので、平均して回転へ戻す
            j = rig.p[i]
            plan.D[i,sl] = plan.D[j,sl]@slerp(R,u@v,w)
            plan.P[i,sl] = plan.P[j,sl]+mv(plan.D[j,sl],rig.H[i]-rig.H[j])
    return many


def apply(stage,plan,gain=None,still=False):
    """→ (新しい Plan, 記録)。体の骨は1つも変えない。still: 髪と裾が1コマで跳ぶ所をならす（歩き・走り）"""
    R = rows(stage.base)
    if not R:
        return plan,dict(rows=0,reason="揺れは場面の計算で解いています" if stage.base.chains else "揺れる骨の列がない人物です")
    from ..move.sway import sway
    r,g = stage.rig,dict(GAIN,**(gain or {}))
    whole,(plan,parts) = plan,laps(stage,plan)
    cuts = [(at,at+m) for *_,at,m in parts]
    names = {b for c in R for b in c["bones"]}
    G = {k:plan.D[i].copy() for i,k in enumerate(r.names) if k not in names}
    # 振り上げた腕に当たると、髪がはね上がるかどうかがわずかな差で変わる。揺れは腕を横へ開いた体で解き、腕との重なりは後の接触補正に任せる
    arms = [n for n in G if n.split(".")[0] in ("Shoulder","UpperArm","Forearm","Hand")]
    G.update({n:G["UpperChest"].copy() for n in arms})
    hip = r.i["Pelvis"]
    solver = sway(r,R,G,plan.P[hip]-r.H[hip],plan.fps,cuts,stage.scale,
                  [q.get("wind",stage.spec["world"].get("wind")) for q in plan.shots],stage.base,[True]*len(cuts),
                  physics={k:v for k,v in (stage.spec.get("physics") or {}).items() if k not in ("ipc","ipc_gap_mm")} or None,
                  floor_z=plan.root[:,2,3])
    out = copy(plan)
    out.D,out.P,out.w,out.report = plan.D.copy(),plan.P.copy(),dict(plan.w),deepcopy(plan.report)
    tips = []
    for c in R:
        k = g.get(c["kind"],.5)
        for e,n in enumerate(c["bones"]):
            i = r.i[n]
            j = r.p[i]
            out.D[i] = slerp(plan.D[i],G[n],k*ROOT[min(e,len(ROOT)-1)])
            out.P[i] = out.P[j]+mv(out.D[j],r.H[i]-r.H[j])
        calmed = calm(r,out,c,[(a,b-a) for a,b in cuts]) if still else 0
        move = np.linalg.norm(out.P[i]-plan.P[i],axis=1)*stage.scale
        tips.append(dict(bone=n,kind=c["kind"],gain=k,peak_mm=round(float(m_to_mm(move.max())),1),peak_frame=int(move.argmax()),**({"calmed_frames":calmed} if calmed else {})))
    info = dict(rows=len(R),tips=tips,loop_frames=[c[2] for c in parts])
    if bindings(stage.base):
        from ..move.contact import config,movie
        gap = (stage.spec.get("physics") or {}).get("ipc_gap_mm",3.)
        try:
            rep,keys = movie(stage.base,stage.scale,out,[(a,b-a) for a,b in cuts],dict(ipc_gap_mm=gap))
        except ValueError as e:                         # 専用の設定が無い人物は、計算できなくても動きは返す
            if not (config(stage.base) or {}).get("inferred"):
                raise
            info["contact_skipped"] = str(e)
        else:
            out.w.update(keys)
            out.report["ipc"] = rep
            info["contact"] = [dict(corrected=q["corrected"],peak_mm=round(q["peak_mm"],1),remaining_mm=round(q["remaining_mm"],1)) for q in rep]
    done = unroll(stage,whole,out,parts,R)
    laid = lie(stage,done,R)
    if laid:                                            # 寝かせた後も床より下に残る深さ（主に腰へ直接付いている飾り）
        low = min(float((done.P[r.i[b]][:,None]+np.einsum("fij,nj->fni",done.D[r.i[b]],v))[...,2].min()) for c in R if c["kind"]=="skirt" for b,v in _hem(stage.base,r,c).items() if len(v))
        info.update(laid_deg=laid,under_floor_mm=round(max(0.,-float(m_to_mm(low*stage.scale))),1))
    for t in tips:
        t["peak_frame"] = int(np.linalg.norm(done.P[r.i[t["bone"]]]-whole.P[r.i[t["bone"]]],axis=1).argmax())
    done.report["dance_swing"] = info
    from ..motion_studio import aftercare
    info.update(aftercare.redo(stage,whole,done))       # 髪と裾の骨が動いたので、足跡・布の重みと補正も合わせる
    return done,info
