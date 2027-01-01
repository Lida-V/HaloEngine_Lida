# Copyright (c) 2026 Lida
"""MP25・26 を Motion Studio の試算へつなぐ。設計の pierce（体の中の交差）と touch（道具・人・地面との接触）を順にかけ、
記録と注意を結果へ書く。どちらも選ばない設計では呼ばれない。"""
from ..move import audit
from . import checks

MOST = 12       # 報告の本文に出す、残りの件数の上限


def span(q):
    return f"{q['first']}コマ" if q["first"]==q["last"] else f"{q['first']}〜{q['last']}コマ"


def lines(name,q):
    """直せなかった所を、報告の本文に出す文。残った交差と、保留した補正の理由"""
    label = "貫通" if name=="pierce" else "接触"
    out = []
    left = remaining(name,q)
    for e in left[:MOST]:
        text = f"残る{label}　{e['text']}　{span(e)}"
        if name=="pierce":
            text += f"　深さ最大 {e['depth_mm']:g} mm"
            if "camera_mm" in e:
                text += f"・本番カメラから見える交線 最大 {e['camera_mm']:g} mm（{e['camera_frames']}コマ）" if e["camera_frames"] else "・本番カメラからは見えない"
        out.append(text)
    if len(left)>MOST:
        out.append(f"残る{label}　ほか {len(left)-MOST} 件")
    if name=="pierce" and q.get("visible") and q["visible"][-1]:
        out.append("本番カメラから見える交線の1コマ平均　"+"・".join(f"{k} {v['camera_mm']:g} mm" for k,v in q["visible"][-1].items()))
    return out+[f"{label}の補正を保留　{b['part']}　{span(b)}　{'／'.join(b['reasons'])}" for b in q["blocked"]]


def remaining(name,q):
    if name=="pierce":
        return [e for e in q["after"] if e["relation"] in ("手足と体","まぶたと目") and e["depth_mm"]>=1]
    return [e for e in q["events"] if e["grade"]==checks.BAD]


def run(s,plans,main,d,report,progress=lambda m:None):
    """戻り値 (直した plans, {"pierce":記録, "touch":記録})"""
    from . import unpierce,untouch
    info,first,ready = {},plans[main],[]
    if d["pierce"]:
        progress("顔・体・服の貫通を追跡して補正")
        if d.get("daily"):
            plans,info["pierce"] = daily(s,plans,main,d["protect"],progress)
        else:
            p,info["pierce"] = unpierce.apply(s,plans[main],d["protect"],lambda m:progress("貫通　"+m),ready)
            plans = dict(plans,**{main:p})
    if d["touch"]:
        progress("道具・人・地面との接触を検査して補正")
        before = plans
        plans,info["touch"] = untouch.apply(s,plans,main,d["contacts"],d["protect"],lambda m:progress("接触　"+m),ready=(main,tuple(ready)) if ready else None)
        if d.get("daily") and any(plans[k] is not before[k] for k in plans):
            fresh = sorted(failed(s,plans)-failed(s,before))
            if fresh:
                q = info["touch"]
                q["blocked"].append(whole("全員の接触の補正",plans[main],fresh))
                q.update(applied=False,steps=[],events=q.get("before",q["events"]))
                plans = before
        if d.get("daily"):
            s.plans,s.current = plans,plans[main]
    if report is not None and plans[main] is not first:
        checked = audit.audit(s,plans[main],protect=d["protect"])[0]
        report.update(after=checked["after"],ok=checked["ok"])
    return plans,info


def failed(s,plans):
    """日常動作の検査の不合格 {(人物, 項目, 部位)}"""
    from ..daily import check
    return {(n,q["項目"],q["理由"].split("が ")[0].split("（")[0]) for n,v in check.everyone(s,plans)["人物"].items() for q in v["不合格"]}


def whole(part,p,fresh):
    return dict(part=part,first=0,last=p.F-1,frame=p.F//2,
                reasons=["日常動作の検査で新しい不合格が出るので、全部戻した　"+"・".join(f"{a}の{b}（{c}）" for a,b,c in fresh)])


def daily(s,plans,main,protect,progress=lambda m:None):
    """MP29 の日常動作。場面の全員を直し、日常動作の検査（握り・座面・家具・支え）で新しい不合格が出た人は、元の動きへ戻す。
    → (plans, 主役の記録。ほかの人は others に入る)"""
    from . import pierce_hold,unpierce
    old = failed(s,plans)
    out,info = dict(plans),{}
    for who in plans:
        p,info[who] = unpierce.apply(s,plans[who],protect if who==main else (),lambda m,who=who:progress(f"貫通　{who}　{m}"),watch=pierce_hold.Room(s,plans[who]))
        if p is plans[who]:
            continue
        progress(f"貫通　{who}　日常動作の検査")
        fresh = sorted(failed(s,dict(out,**{who:p}))-old)
        if fresh:
            q = info[who]
            q["blocked"].append(whole(f"{who}の全身",p,fresh))
            q.update(applied=False,steps=[],after=q["before"],length_mm=[q["length_mm"][0]]*2,visible=q["visible"][:1])
            continue
        out[who] = p
    if s.plans is plans or set(s.plans)==set(out):
        s.plans = out
        s.current = out[main]
    first = info.pop(main)
    first["others"] = info
    return out,first


def note(r,info):
    """結果の時系列・指標・注意へ書く"""
    rows,m,warn = r["timeline"],r["metrics"],r["warnings"]
    for name,label in (("pierce","貫通"),("touch","接触")):
        q = info.get(name)
        if q is None:
            continue
        r[name] = q
        if q.get("state")==checks.NONE:
            warn.append(f"{label}の検査は未測定　{q['reason']}")
            continue
        m["repaired"] = m.get("repaired",0)+len(q["steps"])
        left = remaining(name,q)
        m[name+"_left"] = len(left)
        if q["steps"] or q["blocked"] or left:
            warn.append(f"{label}の補正　採用 {len(q['steps'])} 件・保留 {len(q['blocked'])} 件・残り {len(left)} 件")
        warn += lines(name,q)
        for who,x in (q.get("others") or {}).items():
            warn += [f"{who}　{t}" for t in lines(name,x)]
        for e in left:
            for f in range(e["first"],e["last"]+1):
                rows[f]["alerts"].append(e["text"])
        for b in q["blocked"]:
            rows[b["frame"]]["alerts"].append(f"{label}の補正を保留　{b['part']}　{b['reasons'][0]}")
