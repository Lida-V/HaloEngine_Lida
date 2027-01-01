# Copyright (c) 2026 Lida
"""MP16。元イベントの番号を保存し、カット・種類・部位ごとの連続区間を作る。"""
from collections import defaultdict,deque


def severity(event):
    if event["kind"]=="collapse":
        return 1-event["ratio"]
    return event.get("ratio",event.get("mm",event.get("degrees",0)))


def group(events,rows):
    latest = {}
    result = []
    for i in sorted(range(len(events)),key=lambda k:events[k]["frame"]):
        e = events[i]
        f = e["frame"]
        shot = rows[f]["shot"]
        target = e.get("part",e.get("bone",""))
        key = (shot,e["kind"],target)
        seq = latest.get(key)
        if seq is None or f>seq["last"]+1:
            seq = dict(shot=shot,kind=e["kind"],target=target,first=f,last=f,
                       worst=f,peak=i,indices=[])
            latest[key] = seq
            result.append(seq)
        seq["last"] = f
        seq["indices"].append(i)
        if severity(e)>severity(events[seq["peak"]]):
            seq.update(peak=i,worst=f)
    return result


def difference(before,after):
    """面・頂点の番号が替われば別候補。番号は各イベント配列への添字。"""
    def identity(e):
        return tuple(e.get(k) for k in ("frame","kind","part","bone","face","vertex"))
    buckets = defaultdict(deque)
    for i,e in enumerate(before):
        buckets[identity(e)].append(i)
    new,kept = [],[]
    for j,e in enumerate(after):
        previous = buckets[identity(e)]
        if previous:
            kept.append([previous.popleft(),j])
        else:
            new.append(j)
    return dict(resolved=sorted(i for q in buckets.values() for i in q),new=new,kept=kept)


def index(report,rows):
    before,after = report["before"],report["after"]
    report.update(episodes=group(after,rows),changes=difference(before,after))


def navigation(r):
    """破綻だけ区間でまとめる。接地や筋の注意と旧版の記録は各コマを残す。"""
    report = r.get("audit",{})
    grouped = "episodes" in report
    entries = []
    for seq in report.get("episodes",[]):
        first,last = seq["first"],seq["last"]
        entries.append((seq["worst"],f"{seq['kind']} {seq['target']}   [{first}〜{last}]"))
    for row in r["timeline"]:
        alerts = row["alerts"][row.get("audit_alerts",0):] if grouped else row["alerts"]
        entries.extend((row["frame"],label) for label in alerts)
    return sorted(entries,key=lambda item:item[0])
