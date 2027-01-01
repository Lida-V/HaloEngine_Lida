"""試写の作り直しをせず、未計測だった演技の画像だけをもう一度評価する。"""
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
from . import direct,contacts,performance
from ..production import critique,recovery
from ..reconsider.history import digest
from .stage_page import candidates,read


def _check_cuts(perf,record):
    """採点画像のコマ番号が、制作元のカットと同じ配置か再評価の前に確認する。"""
    cuts,scores = perf.get("cuts"),perf.get("scores")
    if not isinstance(cuts,list) or not cuts or not isinstance(scores,list) or len(cuts)!=len(scores):
        raise ValueError("カットと演技の採点件数が一致しません")
    layout = []
    start = 0
    for i,(cut,score) in enumerate(zip(cuts,scores)):
        if (not isinstance(cut,dict) or type(cut.get("start")) is not int or cut["start"]!=start
                or type(cut.get("frames")) is not int or cut["frames"]<1
                or not isinstance(score,dict) or type(score.get("cut")) is not int or score["cut"]!=i):
            raise ValueError("演技のカット番号または区間が不正です")
        count = cut["frames"]
        layout.append([start,count])
        if "sheet" in score:
            frames = score.get("frames")
            # critique.sheet は両端を含め、最大8コマを順に並べる。
            if (not isinstance(frames,list) or any(type(f) is not int for f in frames)
                    or frames!=np.linspace(start,start+count-1,min(count,8)).round().astype(int).tolist()):
                raise ValueError("演技の比較画像とカットのコマ番号が一致しません")
        elif "error" not in score or count>=5:
            raise ValueError("演技の比較画像がありません")
        start += count
    if (type(record.get("frames")) is not int or start!=record["frames"]
            or record.get("cuts",layout)!=layout):
        raise ValueError("再評価するカットが制作元の計測と一致しません")


def retry(folder,out):
    from ..portable import _check_folder,_output_state,child_directory
    folder,out = Path(folder).resolve(),Path(out).resolve()
    records = {p:digest(p) for p in (folder/"result.json",folder/"media.json")}
    result = read(folder/"result.json")
    if result.get("scope")!="actor.direction" or result.get("state") not in ("hold","unmeasured"):
        raise ValueError("画像評価を保留した確認ページを指定してください")
    items,_ = candidates(result,resume=True)
    media = read(folder/"media.json")
    expected = set()
    intent = items[0]["performance"]["intent"]
    for step in result["trials"]:
        if step.get("method")!="revision":
            continue
        if "keep_smile" not in step:
            # 旧版は修正指示を初回の計画だけに残していた。次回は結果から再開できるようにする。
            path = folder/"revision.json"
            if not path.is_file():
                raise ValueError("再制作の固定条件を確認できません。元の演出確認フォルダを指定してください")
            records[path] = digest(path)
            plan = read(path)
            if (not isinstance(plan,dict) or not isinstance(plan.get("actions"),dict)
                    or plan.get("glb")!=items[0]["performance"]["glb"]):
                raise ValueError("再制作の計画と初稿が一致しません")
            step["keep_smile"] = plan["actions"].get("keep_smile",False)
        if type(step["keep_smile"]) is not bool:
            raise ValueError("笑顔の固定条件を確認できません")
    pending = []
    exclusions = []
    for index,item in enumerate(items):
        studio,record,report,_ = direct.checked_source(item,resume=True)
        perf = item["performance"]
        _check_cuts(perf,record)
        table = Path(item["directory"])/"contacts.json"
        movie = folder/f"preview-{index}.mp4"
        expected.add(movie.name)
        actor = report.get("actor_folder",item["folder"])
        ignored = item.get("ignored",[])
        if (digest(table)!=item["contacts_sha256"] or perf["model"]!=critique.MODEL or
                perf["intent"]!=intent or digest(studio/"motion.glb")!=perf["glb"] or
                digest(studio/"preview.mp4")!=perf["video"] or
                media.get(movie.name)!=perf["video"] or digest(movie)!=perf["video"] or
                contacts.exclusions(actor)!=ignored):
            raise ValueError("元の動作、映像、検査設定が変わりました")
        # finish が照合する制作元の映像と転記後の接触記録に加え、元の確認ページも保護する。
        records[table] = item["contacts_sha256"]
        records[movie] = perf["video"]
        exclusions.append((actor,ignored))
        for i,score in enumerate(perf["scores"]):
            if "sheet" not in score:
                continue
            name = f"cut-{index}-{i}.png"
            image = folder/name
            expected.add(name)
            if (name not in media or score.get("sheet_sha256",media[name])!=media[name]
                    or digest(image)!=media[name] or digest(Path(score["sheet"]))!=media[name]):
                raise ValueError("元の比較画像が変わりました")
            records[image] = records[Path(score["sheet"])] = media[name]
            if "error" in score:
                pending.append((index,i))
    if media.keys()!=expected:
        raise ValueError("試写の素材一覧が初稿と別案に一致しません")
    if not pending:
        raise ValueError("再開対象の単独評価がありません")
    out.mkdir(parents=True,exist_ok=False)
    directories = {out:child_directory(out)}
    written = {}

    def save_record(path,data):
        # 保存の戻り際に他の記録へ替わっても、その内容を照合の基準にしない。
        _check_folder(directories[path.parent])
        text = json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)
        expected = sha256(text.replace("\n",os.linesep).encode()).hexdigest()
        recovery.save(path,data,new=True)
        written[path] = _output_state(path)
        if written[path] is None or digest(path)!=expected:
            raise ValueError(f"保存した再評価の記録が変わりました（{path}）")
        records[path] = expected

    save_record(out/"resume.json",dict(source=str(folder),pending=pending,
                source_sha256=records[folder/"result.json"]))
    for index,item in enumerate(items):
        _check_folder(directories[out])
        dest = out/("initial" if index==0 else f"check-{index:03}")
        dest.mkdir()
        directories[dest] = child_directory(dest)
        table = dest/"contacts.json"
        written[table] = direct.copy_checked(Path(item["directory"])/"contacts.json",table,item["contacts_sha256"])
        records[table] = item["contacts_sha256"]
        item["directory"] = str(dest)
        perf = item["performance"]
        for i,score in enumerate(perf["scores"]):
            if "sheet" not in score:
                continue
            path = dest/f"acting-{i}.png"
            name = f"cut-{index}-{i}.png"
            _check_folder(directories[dest])
            written[path] = direct.copy_checked(folder/name,path,media[name])
            records[path] = media[name]
            score["sheet"] = str(path)
            # 旧版の採点にも、元の確認ページと照合した画像の版を残す。
            score["sheet_sha256"] = media[name]
            if (index,i) in pending:
                rated = performance.rate_sheet(path,score["frames"].copy(),i,intent)
                if (not isinstance(rated,dict) or rated.get("sheet")!=str(path) or rated.get("sheet_sha256")!=media[name]
                        or type(rated.get("cut")) is not int or rated["cut"]!=i
                        or rated.get("frames")!=score["frames"] or any(type(f) is not int for f in rated["frames"])):
                    raise ValueError("再評価の結果が指定した比較画像と一致しません")
                perf["scores"][i] = rated
        save_record(dest/"performance.json",perf)
    trials = result["trials"]
    for index,step in enumerate(trials,1):
        fixed = True
        if step.get("keep_smile"):
            from .revise import check_smile
            fixed = check_smile(items[0],items[index])
        if any(k in (0,index) for k,_ in pending):
            step.update(direct.compare(items[0],items[index],intent))
        if not fixed:
            step["preferred"] = False
    if any(not path.is_file() or digest(path)!=expected for path,expected in records.items()):
        raise ValueError("再評価中に判定記録、比較画像、試写または接触記録が変わりました")
    if any(contacts.exclusions(actor)!=ignored for actor,ignored in exclusions):
        raise ValueError("再評価中に接触の除外設定が変わりました")
    for directory in directories.values():
        _check_folder(directory)
    for path,version in written.items():
        if _output_state(path)!=version:
            raise ValueError(f"再評価中に保存先のファイルが差し替わりました（{path}）")
    state = "candidate" if trials and trials[-1]["preferred"] else "hold" if trials else "review"
    if any("error" in s for s in items[0]["performance"]["scores"]):
        state = "unmeasured"
    return direct.finish(out,items[0],state,trials)
