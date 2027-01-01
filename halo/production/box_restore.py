"""AP11。箱の編集・GLB・比較図を段階ごとに記録し、確認済みの出力だけを別版へ渡す。"""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
import re

from PIL import Image

from .. import portable
from . import _unique, recovery, tools
from .intent import AXES, VIEWS


def _hash(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def plan_key(job):
    return _hash({k:v for k,v in job.items() if k!="environment"})


def _shape(part):
    # 同じ設計でも組み立て方が変われば、GLBや図を前回のまま使えない。
    return _hash([a.tolist() for a in (part.V,part.N,part.T,part.mat)])


def _images(job):
    return ["before.png","after.png",*(v+".png" for v in job["intent"]["views"])]


def _files(job, step):
    if step not in ("model", "glb", "views"):
        raise ValueError("箱の保存段階が不正です")
    names = ["model.json"]
    if step!="model":
        names += ["model.glb","audit.json"]
    if step=="views":
        names += _images(job)
    return names


def checkpoint(folder,job,row,part,step,before=None):
    names = _files(job, step)
    trial = folder / row["path"]
    child = portable.child_directory(trial)
    outputs = {trial / name: portable._output_state(trial / name) for name in names}
    hashes = recovery.files(trial, names)
    if step == "views":
        # 画素を保存した後に壊れた画像を、次回の復旧対象に含めない。
        base = trial.resolve()
        _views({name: _read(base, name, hashes[name]) for name in _images(job)}, job)
    path = folder / "box.json"
    if before is not None:
        version, saved = portable.snapshot_output(path)
        if version != before:
            raise ValueError("前の段階の復旧記録が変わりました")
        previous = json.loads(saved, object_pairs_hook=_unique)
        if previous["path"] == row["path"]:
            for name, digest in previous["files"].items():
                if hashes.get(name) != digest:
                    raise ValueError(f"検査後に箱の出力が変わりました: {name}")
    marker = dict(version=1,plan=plan_key(job),path=row["path"],method=row["method"],
                  input_m=row["input_m"],shape=_shape(part),step=step,
                  files=hashes)
    raw = json.dumps(dict(marker,checksum=_hash(marker)),ensure_ascii=False,indent=2,allow_nan=False).encode()
    # 記録だけを差し替え、参照する全ファイルは配置前後で照合する。
    portable.save_documents({path: raw}, {path: before, **outputs}, {}, keep=outputs, child=child)
    version = portable._output_state(path)
    if version is None or path.read_bytes()!=raw:
        raise ValueError("保存した箱の復旧記録が変更されました")
    return version


def review_inputs(folder, job, row):
    """比較画面に載せる検査値と出力が同じ段階のものかを確かめる。"""
    path = folder / "box.json"
    version, raw = portable.snapshot_output(path)
    if version is None:
        raise ValueError("比較画面の作成前に箱の復旧記録がなくなりました")
    record = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(record, dict):
        raise ValueError("箱の復旧記録の形式が不正です")
    checksum = record.pop("checksum", None)
    if (checksum != _hash(record) or type(record.get("version")) is not int or record["version"] != 1
            or record.get("step") != "views" or record.get("path") != row["path"]
            or record.get("plan") != plan_key(job)):
        raise ValueError("比較画面の作成前に箱の復旧記録が変わりました")
    trial = folder / row["path"]
    child = portable.child_directory(trial)
    names = _files(job, "views")
    keep = {trial / name: portable._output_state(trial / name) for name in names}
    if recovery.files(trial, names) != record.get("files"):
        raise ValueError("比較画面の作成前に箱の出力が変わりました")
    keep[path] = version
    source = folder / "original.json"
    keep[source], original = portable.snapshot_output(source)
    if original is None or sha256(original).hexdigest() != job["source_sha256"]:
        raise ValueError("比較画面の作成前に原本の控えが変わりました")
    return keep, child


def _read(base,name,digest=None):
    from ..graphics import read_saved_bytes
    path = base/name
    if (path.is_symlink() or path.resolve()!=path or not path.is_relative_to(base)
            or not path.is_file() or path.stat().st_nlink!=1):
        raise ValueError(f"{name} がないか、リンクを参照しています")
    data = read_saved_bytes(path, label="箱の復旧ファイル")
    if not data or digest is not None and sha256(data).hexdigest()!=digest:
        raise ValueError(f"{name} が記録と一致しません")
    return data


def _model(spec,changed,job,record,original):
    from .execute import bounds, measure
    # 以前のJSONをそのまま組み立てず、対象の軸と選択した操作だけが変わったかを照合。
    method,params = record["method"],record["input_m"]
    if (method not in job["methods"] or not isinstance(params,dict)
            or set(params)!=set(job["intent"]["target_mm"])
            or not all(type(x) in (int,float) and 0<x<=1000 for x in params.values())):
        raise ValueError("保存した箱の編集方法または変更軸が異なります")
    expected = deepcopy(spec)
    steps = expected["parts"][0]["steps"]
    if method=="design":
        for key,value in params.items():
            steps[0][1]["size"][AXES.index(key)] = value
    else:
        size,center = bounds(original.V)
        scale = [float(params[k]/size[i]) if k in params else 1. for i,k in enumerate(AXES)]
        steps.append(["move",dict(scale=scale,at=center.tolist())])
    if _hash(changed)!=_hash(expected):
        raise ValueError("編集後の箱の操作が工程と一致しません")
    tools.check_source(changed)
    part = portable.build(changed)[0]
    if (_shape(part)!=record["shape"]
            or not measure(original,part,spec,changed,part.V,job["goal_mm"])["passed"]):
        raise ValueError("箱の頂点・法線・面または材質区分が変わりました")
    return part


def panels(sheet):
    """保存時と再開時に、色付き・無地の両段で全方向の部品を確認する。"""
    if sheet.size != (300 * len(VIEWS), 600) or sheet.mode != "RGB":
        raise ValueError("比較図の大きさまたは形式が異なります")
    for i, view in enumerate(VIEWS):
        color = sheet.crop((300*i, 0, 300*(i+1), 300))
        plain = sheet.crop((300*i, 300, 300*(i+1), 600))
        for kind, panel in (("色付き", color), ("無地", plain)):
            if panel.getcolors(1) is not None:
                raise ValueError(f"{view}の比較図（{kind}）に部品がありません")
        yield view, color


def _png(images, name):
    raw = images[name]
    if not raw.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
        raise ValueError(f"{name} のPNG終端が不正です")
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            if image.is_animated:
                raise ValueError("静止画を指定してください")
            image.verify()
        return Image.open(BytesIO(raw), formats=["PNG"])
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{name} のPNGを確認できません（{exc}）") from exc


def _views(images,job):
    for name in ("before","after"):
        with _png(images, name + ".png") as sheet:
            for view, panel in panels(sheet):
                if name=="after" and view in job["intent"]["views"]:
                    with _png(images, view + ".png") as image:
                        if image.size!=panel.size or image.mode!="RGB" or image.tobytes()!=panel.tobytes():
                            raise ValueError("比較図と指定方向の図が一致しません")


def load(base,job,spec,original,info):
    """画像の欠損は形状に影響しない。GLBは復元後に再読込・再計測する。"""
    if base is None:
        return None
    try:
        if os.environ.get("HALO_FRESH")=="1":
            raise ValueError("再計算指定")
        _read(base,"original.json",job["source_sha256"])
        receipt = _read(base, "box.json")
        record = json.loads(receipt, object_pairs_hook=_unique)
        checksum = record.pop("checksum")
        if (checksum != _hash(record) or type(record["version"]) is not int or record["version"] != 1
                or record["plan"] != plan_key(job)
                or not re.fullmatch(r"trial-[0-9]{3,}",record["path"])):
            raise ValueError("前回の試行、工程または保存記録が不正です")
        names = _files(job, record["step"])
        if (not isinstance(record["files"],dict) or set(record["files"])!=set(names)
                or any(not re.fullmatch("[a-f0-9]{64}",h) for h in record["files"].values())):
            raise ValueError("復元対象のファイル一覧が不正です")
        def read(name):
            return _read(base,record["path"]+"/"+name,record["files"][name])
        model = read("model.json")
        changed = json.loads(model,object_pairs_hook=_unique)
        part = _model(spec,changed,job,record,original)
        files = {"model.json":model}
        if "model.glb" in names:
            try:
                read("audit.json")
            except (ValueError,OSError,RuntimeError) as exc:
                info["audit_reason"] = str(exc)
            try:
                files["model.glb"] = read("model.glb")
            except (ValueError,OSError,RuntimeError) as exc:
                info["glb_reason"] = str(exc)
        if record["step"]=="views":
            try:
                images = {name:read(name) for name in _images(job)}
                _views(images,job)
                files.update(images)
            except (ValueError,OSError,RuntimeError,Image.DecompressionBombError) as exc:
                info["views_reason"] = str(exc)
        # 形と比較図の照合中に原本が変わったり、記録が撤回されたら新規に作り直す。
        _read(base, "original.json", job["source_sha256"])
        if _read(base, "box.json") != receipt:
            raise ValueError("照合中に箱の復旧記録が変わりました")
        info["previous_trial"] = record["path"]
        return record,files,changed,part
    except (ValueError,TypeError,KeyError,AttributeError,OSError,RuntimeError,ArithmeticError) as exc:
        info["reason"] = str(exc)
        return None
