"""検査済みの採用版にひも付けて再試行。明示指定と撤回を常に優先する。"""
from pathlib import Path
import json
import hashlib
import os
import stat
from ..production import recovery

REPORTS = ("arcs.json","proposals.json","verified.json","wing-changes.json",
           "result.json","retry.json","loop.json","inside.json")


def _reports(folder,result_bytes=None):
    versions = {}
    for name in REPORTS:
        if name=="result.json" and result_bytes is not None:
            versions[name] = hashlib.sha256(result_bytes).hexdigest()
            continue
        path = folder/name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"採否の判定記録を確認できません（{path}）")
        versions[name] = digest(path)
    return versions


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def exclusions(folder):
    """リダでは髪と左右の羽の組だけが判定対象外。肌や羽同士は対象に残す。"""
    project = Path(folder)/"original/project.json"
    from ..identity import is_lida
    if is_lida(project):
        return [["Halo_Hair","背中の羽."+side] for side in ("L","R")]
    return []


def included(parts,ignored):
    return not any(set(parts)==set(pair) for pair in ignored)


def pending_count(arcs,ignored):
    return arcs["summary"]["unresolved"]-sum(pair["unresolved"]
        for row in arcs["intervals"] for pair in row["pairs"]
        if not included(pair["parts"],ignored))


def _rules(data,frames):
    """保護コマに真偽値、除外部品に文字列1本が混ざると集合にした時に意味が変わる。"""
    keys = ("protect","exclude","withdraw")
    if (not isinstance(data,dict) or type(frames) is not int or frames<1
            or any(not isinstance(data.get(k),(list,tuple,set,frozenset)) for k in keys)
            or any(type(f) is not int or not 0<=f<frames for f in data["protect"])
            or any(not isinstance(part,str) or not part.strip() for part in data["exclude"])
            or any(k not in ("surface","wing","inside") for k in data["withdraw"])):
        raise ValueError("保護するコマ、除外する部品、撤回する補正を確認してください")
    return {k:set(data[k]) for k in keys}


def _check_rules(result,data):
    rules = _rules(data,result.get("frames"))
    if result.get("reconsider") is not None:
        if (_rules(result["reconsider"],result["frames"])!=rules
                or result.get("source")!=data.get("source")):
            raise ValueError("制作元または保護・撤回の設定が変更されています")
    return rules


def plan(folder,protect=(),exclude=(),withdraw=()):
    from ..graphics import read_saved_json
    folder = Path(folder).resolve()
    source = folder/"motion.glb"
    prior = read_saved_json(folder/"result.json",label="採用版の判定")
    if (prior.get("engine_step")!="sweep" or prior.get("checked") is not True or
            Path(prior["glb_file"]).resolve()!=source or prior["selected_sha256"]!=digest(source)):
        raise ValueError("採用版と検査済みの動作が一致しません")
    base = Path(prior["actor_folder"]).resolve()
    record = read_saved_json(base/"studio/result.json",label="制作元の計測")
    rules = _rules(dict(protect=protect,exclude=exclude,withdraw=withdraw),record["frames"])
    arcs = read(folder/"arcs.json")
    if (record["frames"]!=prior["frames"] or arcs["summary"]!=prior["arcs"] or
            [x["frame"] for x in arcs["intervals"]]!=[f for a,n in record["cuts"] for f in range(a,a+n-1)]):
        raise ValueError("再生区間の記録が不一致です")
    pending = []
    history = folder/"history.json"
    if history.is_symlink() or (history.exists() and not history.is_file()):
        raise ValueError("採否の履歴は通常のファイルを指定してください")
    if prior.get("reconsider") is not None and not history.is_file():
        raise ValueError("採否の履歴が不足しています")
    if history.is_file():
        bound = read_saved_json(history,label="採否の履歴")
        if (bound.get("selected")!=prior["selected_sha256"] or bound.get("project")!=str(base)
            or bound.get("reports")!=_reports(folder)
            or bound.get("studio")!=digest(base/"studio/result.json")):
            raise ValueError("別作品または変更された判定記録です")
        for key,values in _check_rules(prior,bound).items():
            rules[key].update(values)
        pending = [(x["frame"],x["part"]) for x in read(folder/"retry.json") if x.get("blocked") or x.get("curve_rejected")]
    original = _rules(dict(protect=record["plan"].get("protect",[]),exclude=[],withdraw=[]),record["frames"])
    protected = original["protect"]|rules["protect"]
    record["plan"]["protect"] = sorted(protected)
    reject = rules["exclude"]
    def permitted(k,f):
        return k not in reject and f not in protected
    verified = {(x["part"],x["frame"]):x["after"] for x in read(folder/"verified.json")}
    proposed = read(folder/"proposals.json")
    retry = sorted({(x["frame"],x["part"]) for x in proposed
                    if x["after"]<verified.get((x["part"],x["frame"]),0)
                    and permitted(x["part"],x["frame"])})
    retry = sorted(set(retry)|{(f,k) for f,k in pending if permitted(k,f) and verified.get((k,f),0)})
    from ..production.feathers import HAIR,WINGS
    ignored = exclusions(base)
    wings = []
    for row in read(folder/"wing-changes.json"):
        if included(row["parts"],ignored) and row["delta"]>0 and HAIR in row["parts"]:
            for k in WINGS:
                if k in row["parts"] and 1<=row["frame"]<record["frames"]-2 and permitted(k,row["frame"]) and permitted(k,row["frame"]+1):
                    wings.append((row["frame"],k))
    witnesses = []
    for row in arcs["intervals"]:
        for p in row["pairs"]:
            a,b = p["parts"]
            if a==b and p["inner"] and a not in reject and (a,row["frame"]) in verified and not (
                    row["frame"] in protected and row["frame"]+1 in protected):
                witnesses.append((a,p["witness"]))
    if arcs["summary"]["divisions"]!=16 or "touch_only" not in arcs["summary"].get("self_pairs",{}):
        raise ValueError("縫い目を区別した16分割の検査結果が必要です")
    data = dict(ignored=ignored,project=str(base),source=str(source),input=prior["selected_sha256"],
                studio=digest(base/"studio/result.json"),protect=sorted(protected),exclude=sorted(reject),
                withdraw=sorted(rules["withdraw"]),surface=retry,wing=wings,inside=witnesses)
    for k in data["withdraw"]:
        data[k] = []
    return data,record,arcs


def _version(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"採用版の記録が通常ファイルではありません（{path}）")
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns


def _encode(data):
    return json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False).replace("\n",os.linesep).encode()


def commit(out,plan,*,publication=None):
    """新しい判定は結果・履歴・確認ページを一緒に保存。既存の判定には履歴だけを追加する。"""
    from ..graphics import read_saved_bytes,read_saved_json
    out = out.resolve()
    selected = out/"motion.glb"
    source = Path(plan["source"])
    studio = Path(plan["project"])/"studio/result.json"
    inputs = {selected,source,studio,*(out/name for name in REPORTS)}
    if publication is not None:
        inputs.remove(out/"result.json")
    before = {p:_version(p) for p in inputs}
    if publication is None:
        result = read_saved_json(out/"result.json",label="採用版の判定")
        result_bytes = None
    else:
        result,page = publication
        result_bytes = _encode(result)
    selected_version = digest(selected)
    if (result.get("engine_step")!="sweep" or result.get("checked") is not True
            or result.get("actor_folder")!=plan["project"] or result.get("glb_file")!=str(selected)
            or result.get("selected_sha256")!=selected_version or plan["studio"]!=digest(studio)
            or plan["input"]!=(selected_version if source==selected else digest(source))):
        raise ValueError("採用版または制作元が判定記録と一致しません")
    _check_rules(result,plan)
    reports = _reports(out,result_bytes)
    def check():
        for path,version in before.items():
            if _version(path)!=version:
                raise ValueError(f"採否の履歴を保存中に記録が変わりました（{path}）")
    check()
    path = out/"history.json"
    data = dict(**plan,selected=result["selected_sha256"],reports=reports)
    raw = _encode(data)
    if publication is None:
        recovery.save(path,data,new=True)
    else:
        from ..production.execute import _new
        _new({out/"result.json":result_bytes,path:raw,out/"review.html":page.encode("utf8")})
    if path.is_symlink() or read_saved_bytes(path,label="採否の履歴")!=raw:
        raise ValueError(f"保存した採否の履歴が変わりました（{path}）")
    check()
