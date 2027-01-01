"""映像指定を2部品の連続検査へ渡す。"""
import numpy as np
from ..core.coords import mm_to_m
from ..geo.sweep import Sweep


def sweep(q, root, out):
    from .. import pick, spec as design
    from ..stage import Stage
    from .common import number, read
    names = q.get("pair")
    if (not isinstance(names,list) or len(names)!=2 or
            not all(isinstance(n,str) and n for n in names) or names[0]==names[1]):
        raise ValueError("pair には異なる部品名を2つ指定してください")
    gap = q.get("gap_mm", 0)
    if type(gap) not in (int,float) or not 0 <= gap <= 100:
        raise ValueError("gap_mm は0〜100です")
    if not isinstance(q.get("project"),str) or not q["project"].strip():
        raise ValueError("project に作品フォルダを指定してください")
    if not isinstance(q.get("shot"),str) or not q["shot"].strip():
        raise ValueError("shot にカット名または rest を指定してください")
    project = pick._resolve_project_path(root / q["project"])
    path = project / "project.json" if project.is_dir() else project
    folder = path.parent
    spec = design.normalize(read(path))
    if not spec["character"]:
        raise ValueError("人物のある作品を指定してください")
    st = Stage(spec,folder,world=False,plan_only=True)
    st.ground = None
    shot = pick._find_shot_spec(spec, q["shot"])
    fps = number(q, "fps", spec["movie"]["fps"], 1, 1000)
    size = tuple(spec["movie"]["size"])
    shot.setdefault("seconds", 2.4)
    plan = st.plan([shot], fps, size)
    start = number(q, "start", 0, 0, plan.F-2)
    end = number(q, "end", plan.F-1, start+1, plan.F-1)
    rows = []
    for f in range(start,end+1):
        pf = pick.build_frame_from_stage(st, plan, f, only=names, shot_spec=shot, cache_tag=str(folder))
        if any(pf.part_names.count(n)!=1 for n in names):
            raise ValueError(f"部品名を確認してください {names}")
        a,b = [pf.T[pf.tri_part==pf.part_names.index(n)] for n in names]
        v = pf.world_V
        if not len(a) or not len(b) or not np.isfinite(v).all():
            raise ValueError("部品の面・頂点を確認してください")
        if f==start:
            tool = Sweep(v,a,b)
        elif not np.array_equal(tool.a,a) or not np.array_equal(tool.b,b):
            raise ValueError(f"{f} コマ目で面の対応が変わりました")
        hits = tool.static(v)
        if f>start:
            rows.append(dict(start=f-1,end=f,**tool.interval(prev,v,old,hits,mm_to_m(gap))))
        prev,old = v.copy(),hits
    return dict(checked=True,ok=all(r["ok"] for r in rows), intervals=rows,
                summary=dict(intervals=len(rows), flagged=sum(not r["ok"] for r in rows),
                             between_only=sum(not r["ok"] and r["start_pairs"]==r["end_pairs"]==0 for r in rows)))
