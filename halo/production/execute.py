"""AP05〜07. 実行IDごとに別版を作り、採用前に保存した形状を測り直す。"""
import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .. import portable
from ..core.coords import mm_to_m, m_to_mm, glb_to_skel
from ..core.glb import Glb
from . import box_restore, recovery, tools
from .intent import AXES, normalize

TOL_MM = .1


def save(path, obj):
    recovery.save(path,obj)


def _new(files):
    """今回の新しい版に限って確定する。既に同じ名前があれば組ごと保存しない。"""
    portable.save_documents(files,dict.fromkeys(files),{})


def _glb(part,path,before=None):
    # 再検査で外れたGLBだけは、検査時の版を照合してから入れ替える。
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)/path.name
        portable.save_glb([part],staged)
        portable.save_documents({path:staged.read_bytes()},{path:before},{})


def bounds(vertices):
    return np.ptp(vertices,axis=0), (vertices.min(0)+vertices.max(0))*.5


def dimensions(size):
    return dict(zip(AXES, m_to_mm(size).tolist()))


def outward(vertices, tri):
    a,b,c = vertices[tri].transpose(1,0,2)
    # 対象は凸な箱。重心から見た各三角形の向きを保存後も検査する。
    return bool(np.all(np.sum((a-vertices.mean(0))*np.cross(b-a,c-a),axis=1)>0))


def audit(original, candidate, spec, changed, glb, wanted):
    checks = portable.check_glb([candidate], glb)
    g = Glb(glb)
    prim = g.j["meshes"][0]["primitives"][0]
    v = glb_to_skel(g.acc(prim["attributes"]["POSITION"]).astype(float))
    return dict(measure(original,candidate,spec,changed,v,wanted),glb=checks)


def _checked_audit(original, candidate, spec, changed, glb, wanted):
    """検査した設計・GLBの組だけに合否を付ける。別の保存は作り直しの対象にしない。"""
    model = glb.with_name("model.json")
    versions = {p: portable._output_state(p) for p in (model, glb)}
    try:
        if not recovery._same_record(recovery._record(model), changed):
            raise OSError(f"検査前に箱の設計が変わりました: {model}")
        return audit(original, candidate, spec, changed, glb, wanted)
    finally:
        for path, before in versions.items():
            if before is None or portable._output_state(path) != before:
                raise OSError(f"検査中に箱の出力が変わりました: {path}")


def measure(original,candidate,spec,changed,v,wanted):
    size, center = bounds(v)
    old_size, old_center = bounds(original.V)
    actual = dimensions(size)
    if not np.isfinite(v).all():
        raise ValueError("保存した座標に非有限値があります")
    delta = {k:wanted[k]-actual[k] for k in AXES}
    material = lambda s: {k:v for k,v in s["parts"][0].items() if k != "steps"}
    tests = dict(material=material(spec)==material(changed),
                 center=bool(np.max(abs(m_to_mm(center-old_center)))<=TOL_MM),
                 topology=len(original.V)==len(v) and np.array_equal(original.T,candidate.T),
                 outward=outward(v,candidate.T))
    errors = [k for k, passed in tests.items() if not passed]
    return dict(checked=True, passed=not errors and max(map(abs,delta.values()))<=TOL_MM,
                before_mm=dimensions(old_size), actual_mm=actual, residual_mm=delta,
                checks=tests, errors=errors)


def plan(source, request):
    data = Path(source).read_bytes()
    from . import _unique
    spec = json.loads(data,object_pairs_hook=_unique)
    if type(spec) is not dict:
        raise ValueError("箱の設計JSONを確認してください")
    direct = None
    if isinstance(request,dict) and "operation" in request:
        from .direct import box_options
        direct = request
        request = box_options(request)
    intent = normalize(request)
    route = tools.choose(spec, intent)
    original = portable.build(spec)[0]
    if not outward(original.V, original.T):
        raise ValueError("原本の面に反転またはつぶれがあります")
    before = dimensions(bounds(original.V)[0])
    job = dict(version=tools.VERSION, source_sha256=hashlib.sha256(data).hexdigest(),
                request=request, intent=intent, before_mm=before, goal_mm=before|intent["target_mm"],
                tolerance_mm=TOL_MM, **route)
    if direct is not None:
        job["direct"] = direct
    return job,data,spec,original


def render(folder, original, part, views):
    from ..diagnostic import png_bytes
    images = {}
    # 比較用の画角は2版の全頂点から一度だけ決める。
    frame = np.concatenate([original.V,part.V])
    for name, model in (("before",original),("after",part)):
        sheet = portable.views([model],size=300,frame=frame)
        images[folder/(name+".png")] = png_bytes(sheet)
        for view, panel in box_restore.panels(sheet):
            if name=="after" and view in views:
                images[folder/(view+".png")] = png_bytes(panel)
    _new(images)


def _finish(folder,job,original,row,part,info,marker,files=None):
    dest = folder/row["path"]
    marker = box_restore.checkpoint(folder,job,row,part,"glb",marker)
    if files and "after.png" in files:
        _new({dest/name:data for name,data in files.items() if name.endswith(".png")})
        info["reused"].append("views")
    else:
        info["recomputed"].append("views")
        render(dest,original,part,job["intent"]["views"])
    box_restore.checkpoint(folder,job,row,part,"views",marker)
    return row


def _restore(folder,spec,original,job,report,old):
    record,files,changed,part = old
    info = report["recovery"]
    dest = folder/"trial-001"
    dest.mkdir()
    row = dict(method=record["method"],path=dest.name,input_m=record["input_m"],checked=False)
    report["attempts"].append(row)
    _new({dest/"model.json":files["model.json"]})
    info["reused"].append("model")
    marker = box_restore.checkpoint(folder,job,row,part,"model")
    glb = dest/"model.glb"
    # 前回のaudit.jsonや合否は採用しない。今回のGLBを寸法・材質・面ごとに測り直す。
    before = None
    if "model.glb" in files:
        _new({glb:files["model.glb"]})
        before = portable._output_state(glb)
        if before is None or glb.read_bytes()!=files["model.glb"]:
            raise ValueError("再検査前に箱のGLBが変更されました")
        try:
            result = _checked_audit(original,part,spec,changed,glb,job["goal_mm"])
            info["reused"].append("glb")
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            # 保存記録とGLBがそろっていても、別の箱のGLBなら出力し直す。
            info["glb_reason"] = str(exc)
    if "glb" not in info["reused"]:
        info["recomputed"].append("glb")
        _glb(part,glb,before)
        result = _checked_audit(original,part,spec,changed,glb,job["goal_mm"])
    if not result or not result.get("checked") or not result.get("passed"):
        raise ValueError("復元した箱の再検査が完了しないか、合格しませんでした")
    recovery.save(dest/"audit.json",result,new=True)
    row.update(result)
    return _finish(folder,job,original,row,part,info,marker,files)


def trials(folder, spec, original, job, report, prior=None):
    info = report["recovery"]
    old = box_restore.load(prior,job,spec,original,info)
    if old:
        return _restore(folder,spec,original,job,report,old)
    info["recomputed"].append("model")
    intent = job["intent"]
    size, center = bounds(original.V)
    target = {k:mm_to_m(v) for k,v in intent["target_mm"].items()}
    notes = report["attempts"]
    marker = None
    for method in job["methods"]:
        params = target.copy()
        previous = float("inf")
        while True:
            dest = folder/f"trial-{len(notes)+1:03d}"
            dest.mkdir()
            row = dict(method=method, path=dest.name, input_m=params.copy(), checked=False)
            notes.append(row)
            try:
                changed = tools.edit(spec,method,params,size,center)
                recovery.save(dest/"model.json",changed,new=True)
                if not recovery._same_record(recovery._record(dest/"model.json"), changed):
                    raise OSError("保存した箱の設計が変わりました: model.json")
                part = portable.build(changed)[0]
                if measure(original,part,spec,changed,part.V,job["goal_mm"])["passed"]:
                    marker = box_restore.checkpoint(folder,job,row,part,"model",marker)
                if "glb" not in info["recomputed"]:
                    info["recomputed"].append("glb")
                _glb(part,dest/"model.glb")
            except (ValueError, ArithmeticError) as e:
                row["rejected"] = str(e)
                break
            # 検査そのものの失敗で形状を再編集しない。
            result = _checked_audit(original,part,spec,changed,dest/"model.glb",job["goal_mm"])
            if not result or not result.get("checked"):
                raise ValueError("検査が完了していません")
            recovery.save(dest/"audit.json",result,new=True)
            row.update(result)
            if result["passed"]:
                return _finish(folder,job,original,row,part,info,marker)
            delta = result["residual_mm"]
            if result["errors"] or any(abs(delta[k])>TOL_MM for k in intent["lock"] if k in AXES):
                row["rejected"] = "固定条件または面の検査に違反"
                break
            # 最大誤差が0.01mm単位で減少する限り継続。停滞時は別方式を試す。
            error = round(max(abs(delta[k]) for k in params),2)
            if error >= previous:
                row["rejected"] = "寸法の改善が停滞"
                break
            previous = error
            params = {k:x+mm_to_m(delta[k]) for k,x in params.items()}
    return None


def run(source, request, out=None, *, plan_only=False, resume=None):
    source = Path(source)
    previous = None
    if resume:
        path = Path(resume)
        if request is not None or path.is_symlink():
            raise ValueError("再開時は新規依頼を併用せず、保存した計画を直接指定してください")
        previous = path.resolve().parent
        from . import _unique
        stored = json.loads(path.read_bytes(),object_pairs_hook=_unique)
        if not isinstance(stored,dict) or "request" not in stored:
            raise ValueError("保存したplan.jsonを指定してください")
        request = stored.get("direct",stored["request"])
    start = perf_counter()
    job,data,spec,original = plan(source,request)
    if resume and box_restore.plan_key(job)!=box_restore.plan_key(stored):
        raise ValueError("原本、機能の版または工程が変わりました。新しく計画してください")
    if out is None:
        if plan_only:
            return dict(ok=True, executed=False, checked=False, scope="plan", plan=job)
        raise ValueError("新しい出力先 --out を指定してください")
    folder = Path(out)
    if previous and folder.resolve().is_relative_to(previous):
        raise ValueError("再開先は前回の出力先の外に指定してください")
    folder.mkdir(parents=True,exist_ok=False)
    recovery.save(folder/"plan.json",job,new=True)
    _new({folder/"original.json":data})
    report = dict(ok=False, executed=False, checked=False, scope="plan", quality="未確認",
                  folder=str(folder), system=platform.system(), attempts=[])
    try:
        if plan_only:
            report.update(ok=True, plan=job)
        else:
            report.update(executed=True, scope="dimensions, material, geometry, GLB",
                          recovery=dict(reused=[],recomputed=[]))
            best = trials(folder,spec,original,job,report,previous)
            if best is None:
                report.update(checked=all(x["checked"] for x in report["attempts"]),
                              error="使用可能な方式で目標を満たせません。原本を保持しました")
            elif source.read_bytes()!=data:
                report.update(error="原本が更新されました。旧版の結果を採用できません")
            else:
                from .review import publish
                # 以前のHTMLは実行可能な内容を含むため、今回の検査値から発行する。
                report["recovery"]["recomputed"].append("review")
                publish(folder,job,best,report["attempts"])
                if source.read_bytes()!=data:
                    raise ValueError("比較画面の作成中に原本が更新されました")
                report.update(ok=True, checked=True, method=best["method"], candidate=best["path"],
                              model=str(folder/best["path"]/"model.json"), review=str(folder/"review.html"),
                              views=str(folder/best["path"]/"after.png"), quality="目視未確認")
    except (OSError,ValueError,RuntimeError,ArithmeticError,ImportError) as e:
        report.update(error=str(e))
    report["seconds"] = round(perf_counter()-start,4)
    recovery.save(folder/"result.json",report,new=True)
    return report
