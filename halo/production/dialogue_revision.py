"""照合済みの対話制作を起点に、原本から別版を作る。旧版の成果物は読み取り専用。"""
from hashlib import sha256
from pathlib import Path
import json
import re

from . import _unique,recovery
from .compound import Hold
from .dialogue_update import _change,verify,same_inputs


def _read(path):
    return json.loads(path.read_bytes(),object_pairs_hook=_unique)


def evidence(folder,plan,result):
    """保存済みの工程表と成果物を対応付ける。回答内の任意のパスは開かない。"""
    names = ["plan.json","result.json"]
    if plan.get("kind")=="world.film":
        from . import world_film
        folder = folder.resolve()
        names.extend(["environment/plan.json","environment/result.json","environment/audit.json",
                      "scene/plan.json","scene/result.json","scene/film.json"])
        proof = recovery.files(folder,names)
        environment = _read(folder/"environment/result.json")
        world = world_film._verify_world(folder,plan,environment)
        scene = _read(folder/"scene/plan.json")
        movie = _read(folder/"scene/result.json")
        if (result["completed"]!=["world.edit","scene.run"] or result["audit"]!=environment["audit"]
                or _read(folder/"environment/plan.json")!=plan["world"]
                or _read(folder/"environment/audit.json")!=result["audit"]
                or scene["kind"]!="scene" or not movie["ok"] or not movie["checked"]
                or Path(scene["project"])!=world/"project.json" or world_film._jobs(scene)!=plan["jobs"]
                or scene["request"]!=world_film._scene(plan["request"]).text):
            raise ValueError("編集後の環境と撮影記録が一致しません。")
        evidence(folder/"scene",scene,movie)
        return proof
    if plan.get("kind")=="scene":
        if len(result["steps"])!=len(plan["jobs"]):
            raise ValueError("映像またはゲーム検査の記録が足りません。")
        film = None
        for job,step in zip(plan["jobs"],result["steps"],strict=True):
            if job["kind"]=="sound":
                if not film:
                    raise ValueError("音を付ける直前の映像がありません。")
                job = dict(job,film_hashes=film["hashes"])
            film = step if job["kind"]=="film" else None
            checked = recovery.load_step(folder,job)
            if not checked or step!=checked[1]:
                raise ValueError("前の工程の出力が欠けているか、変更されています。")
            names.append(job["kind"]+".json")
    elif plan.get("kind")=="actor":
        names.extend(["studio/result.json","studio/motion.glb"])
        for k,name in (("video","preview.mp4"),("views","views.png")):
            if plan["studio"].get(k):
                names.append("studio/"+name)
    elif plan.get("source_sha256") and "goal_mm" in plan:
        trial = result["candidate"]
        if not re.fullmatch("trial-[0-9]+",trial):
            raise ValueError("箱の採用版が分かりません。")
        names += ["original.json",*(trial+"/"+p for p in ("model.json","model.glb","audit.json","after.png"))]
    else:
        raise ValueError("この種類の計画から変更版を作る機能は未対応です。")
    return recovery.files(folder,names)


def remember(folder,record,result):
    if result.get("checked") and record["request"]["operation"] in (
            "scene.run","world.film","motion.edit","actor.motion","box.edit"):
        try:
            record["evidence"] = evidence(folder,_read(folder/"plan.json"),result)
        except (ValueError,KeyError,OSError,TypeError,RuntimeError) as exc:
            # 元の成果物の検査と、変更版の起点として利用できるかは別々に記録。
            record["revision_unavailable"] = str(exc)


class Previous:
    def __init__(self,path,out,version):
        self.folder = Path(path).resolve()
        if out is not None and Path(out).resolve().is_relative_to(self.folder):
            raise Hold("conflict","前の版の外に新しい出力先を指定してください。")
        self.version = version
        self.trace,self.plan,self.proof = self._load()

    def _load(self):
        try:
            folder = self.folder
            for name in ("dialogue.json","result.json","plan.json"):
                if (folder/name).is_symlink() or (folder/name).resolve().parent!=folder:
                    raise ValueError("版の記録が別の場所を参照しています。")
            trace = _read(folder/"dialogue.json")
            result = _read(folder/"result.json")
            plan = _read(folder/"plan.json")
            if (type(trace["request"]) is not dict or type(trace["instruction"]) is not str
                    or any(type(row) is not dict or row.get("accepted") is not True
                           or type(row.get("text")) is not str for row in trace.get("updates",[]))
                    or trace["status"]!="executed" or trace["source_sha256"]!=self.version
                    or result["executed"] is not True or result["checked"] is not True
                    or "interrupted" in plan or "interrupted" in result):
                raise ValueError("同じ原本から作った検査済みの別版を指定してください。")
            proof = evidence(folder,plan,result)
            # 旧形式の街の制作も工程ごとの保存済みハッシュと比較できる。
            if trace.get("evidence")!=proof and not (
                    plan.get("kind")=="scene" and "evidence" not in trace and result["ok"] is True):
                raise ValueError("前の版の検査記録または成果物が変わりました。")
            return trace,plan,dict(proof,dialogue=recovery.digest(folder/"dialogue.json"))
        except (OSError,ValueError,KeyError,TypeError,AttributeError,RuntimeError) as exc:
            raise Hold("revision_changed","採用元を照合できません。"+str(exc)) from exc

    def confirm(self):
        if self._load()[2]!=self.proof:
            raise Hold("revision_changed","照合中に前の版が更新されました。")

    def propose(self,source,text,record,info,select,extract=None):
        from .dialogue import _plan
        previous = self.trace["request"]
        if previous.get("operation") not in ("box.edit","motion.edit","actor.motion","scene.run","world.film"):
            raise Hold("unsupported","この操作からの別版制作には対応していません。")
        # 表示用の依頼文だけを信用せず、現在の対象データから前回の全工程を再現。
        _,base = _plan(source,self.trace["instruction"],previous,info,expected=previous)
        try:
            verify(self.plan,base["plan"])
        except Hold as exc:
            raise Hold("revision_changed","原本、前の引数、工程表、制作環境のいずれかが変わりました。") from exc
        self.confirm()
        record["based_on"] = dict(folder=str(self.folder),hashes=self.proof,previous=previous)
        prior = [r["text"] for r in self.trace.get("updates",[]) if r["accepted"]]
        intent = dict(original=self.trace["instruction"],updates=prior+[text],previous=previous,completed=[])
        def reference():
            from . import scene_scale
            folder = self.folder/"scene" if self.plan.get("kind")=="world.film" else self.folder
            job = next(j for j in _read(folder/"plan.json")["jobs"] if j["kind"]=="film")
            checked = recovery.load_step(folder,job)
            if not checked or "measurement.json" not in checked[1]["hashes"]:
                raise Hold("revision_changed","前の撮影の全身検査を照合できません。")
            try:
                data = (checked[0]/"measurement.json").read_bytes()
                if sha256(data).hexdigest()!=checked[1]["hashes"]["measurement.json"]:
                    raise ValueError
                ratios = scene_scale.reference(json.loads(data,object_pairs_hook=_unique))
                if len(ratios)!=job["frames"]:
                    raise ValueError
            except (ValueError,KeyError,TypeError,OSError) as exc:
                raise Hold("revision_changed","前の版の全身の大きさを全コマ照合できません。") from exc
            intent["size_reference"] = dict(frames=len(ratios),tolerance_px=scene_scale.TOLERANCE_PX)
            return ratios

        expected = _change(previous,text,(),reference=reference,extract=extract)
        choice,preview = select(intent,expected)
        same_inputs(self.plan,preview["plan"])
        record["request"] = choice.text
        return choice,preview
