# Copyright (c) 2026 Lida
"""短編の指示を読み、場面ごとの作品のフォルダと設計にする。

  {"題": "…", "人物": "lida", "fps": 24, "大きさ": [1280, 720],
   "場面": [
     {"名前": "席につく", "作品": "cafe",                       指示のファイルから見た、場面の作品のフォルダ（小物・床・空・カット）
      "人物": "elyse_body63",                                  この場面だけの人物（省くと全体の人物）。作品名、または {"base": …}
      "設計": {"daily": {…}, "shots": […], "edits": […], "pierce": true},   Motion Studio の設計。書いた項目だけを作品の初期値へ重ねる。JSON の名前でもよい
      "手直し": {"base:elyse_body63": {"edits": […], "コマ数": 115}},   その人物で作るときだけ重ねる直接編集。コマ数は、編集を作った時の動きの長さ（戦闘は体型で変わる）
      "目的": "体重が椅子へ移って見える",                        報告に残す、この場面で見せたいこと
      "つなぎ": "cross",                                       前の場面からのつなぎ（cut・cross・black・white、または {"type", "seconds"}）
      "使う秒": [0, 8.5],                                      動画に使う範囲。省くと全部。計算と検査は全体に行う
      "字幕": [{"text": "…", "t": 0.5, "seconds": 2}]},
     {"名前": "返事", "続き": "席につく", "使う秒": [9.6, 13]}],    前に作った場面の、別の範囲を使う（切り返し用。計算はし直さない）
   "終わり": "black", "音": [{"path": "…", "t": 0, "gain": 0.8}]}

人物の名前は projects の中のフォルダ名。無ければ assets/base の素体の名前として扱う（髪と服は素体に付いている物だけ）。
"""
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path

from ..core.geom import ROOT

TOP = ("題", "人物", "fps", "大きさ", "場面", "終わり", "音", "説明")
SCENE = ("名前", "作品", "人物", "設計", "手直し", "目的", "つなぎ", "字幕", "使う秒", "続き")


class Wrong(ValueError):
    pass


def only(q, keys, where):
    if not isinstance(q, dict):
        raise Wrong(f"{where}　{{…}} で書いてください")
    odd = sorted(set(q)-set(keys))
    if odd:
        raise Wrong(f"{where}　知らない項目 {'・'.join(odd)}（使えるのは {'・'.join(keys)}）")


def actor(who, where="人物"):
    """人物の書き方 → project.json の character"""
    if isinstance(who, dict):
        return deepcopy(who)
    if not isinstance(who, str) or not who.strip():
        raise Wrong(f"{where}　作品の名前か、{{\"base\": …}} を書いてください")
    name = who.removeprefix("base:")
    from ..core import projects as _projects
    if name == who and (Path(who).is_absolute() or (_projects.find_named_project(who, root=ROOT) / "project.json").is_file()):
        return {"from": who}
    if (ROOT/"assets/base"/name/"base.json").is_file():
        return {"base": name, "hair": {"style": "none"}, "outfit": {"type": "none"}}
    raise Wrong(f"{where}　{who!r} がいません。projects の中の作品名か、assets/base の素体の名前を書いてください")


def load(path, swap=None):
    """→ 短編の指示（既定を入れた物）。swap は、全場面の人物を替える名前"""
    path = Path(path).resolve()
    if not path.is_file():
        raise Wrong(f"短編の指示 {path} がありません")
    q = json.loads(path.read_text("utf-8-sig"))
    only(q, TOP, "全体")
    if not isinstance(q.get("場面"), list) or not q["場面"]:
        raise Wrong("場面　1つ以上の配列で書いてください")
    size = q.setdefault("大きさ", [1280, 720])
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 64 or v % 2 for v in size):
        raise Wrong("大きさ　[横, 縦] を64以上の偶数で書いてください")
    fps = q.setdefault("fps", 24)
    if type(fps) is not int or not 8 <= fps <= 60:
        raise Wrong("fps　8〜60の整数で書いてください")
    seen, rows = set(), []
    for i, s in enumerate(q["場面"], 1):
        where = f"場面 {i}"
        only(s, SCENE, where)
        name = s.get("名前")
        if not isinstance(name, str) or not re.fullmatch(r'[^\\/:*?"<>|.\s][^\\/:*?"<>|]{0,39}', name) or name in seen:
            raise Wrong(f"{where}　名前は、重ならない40字までの文字（ファイル名に使える字）です")
        cut = s.get("使う秒")
        if cut is not None and (not isinstance(cut, list) or len(cut) != 2 or any(type(v) not in (int, float) for v in cut) or not 0 <= cut[0] < cut[1]):
            raise Wrong(f"{where} {name}　使う秒は [始まり, 終わり] です")
        common = dict(番号=i, 名前=name, 目的=s.get("目的", ""), つなぎ=s.get("つなぎ", "cut"), 字幕=s.get("字幕") or [], 使う秒=cut)
        if "続き" in s:
            if set(s)-{"名前", "続き", "使う秒", "目的", "つなぎ", "字幕"}:
                raise Wrong(f"{where} {name}　続きの場面に書けるのは 使う秒・目的・つなぎ・字幕 です")
            first = next((r for r in rows if r["名前"] == s["続き"]), None)
            if first is None or "続き" in first or cut is None:
                raise Wrong(f"{where} {name}　続きには、前に書いた場面の名前と、使う秒が要ります")
            seen.add(name)
            rows.append(common | dict(続き=s["続き"], 人物=first["人物"]))
            continue
        seen.add(name)
        folder = (path.parent/str(s.get("作品", ""))).resolve()
        if not s.get("作品") or not (folder/"project.json").is_file():
            raise Wrong(f"{where} {name}　作品のフォルダ {folder} に project.json がありません")
        work = json.loads((folder/"project.json").read_text("utf-8-sig"))
        who = swap or s.get("人物") or q.get("人物")
        if who:
            work["character"] = actor(who, f"{where} {name} 人物")
        if not isinstance(work.get("character"), dict):
            raise Wrong(f"{where} {name}　人物を書いてください")
        design = s.get("設計", {})
        if isinstance(design, str):
            f = path.parent/design
            if not f.is_file():
                raise Wrong(f"{where} {name}　設計 {f} がありません")
            design = json.loads(f.read_text("utf-8-sig"))
        if not isinstance(design, dict):
            raise Wrong(f"{where} {name}　設計は {{…}} か JSON の名前です")
        for n, v in (s.get("手直し") or {}).items():
            only(v, ("edits", "コマ数"), f"{where} {name}　手直し {n}")
            if not isinstance(v.get("edits"), list) or type(v.get("コマ数", 1)) is not int or v.get("コマ数", 1) < 1:
                raise Wrong(f"{where} {name}　手直し {n}　edits は配列、コマ数は1以上の整数です")
        touch = (s.get("手直し") or {}).get(who if isinstance(who, str) else "") or {}
        work.setdefault("movie", {}).update(fps=fps, size=size)
        rows.append(common | dict(元=str(folder), 作品=work, 設計=deepcopy(design), 手直し=deepcopy(touch), 人物=who if isinstance(who, str) else "作品の人物"))
    from ..film.video import transitions
    try:
        transitions([dict(seconds=4., transition=r["つなぎ"], out=q.get("終わり")) for r in rows], fps)
    except (ValueError, TypeError, AttributeError) as e:
        raise Wrong(f"つなぎ　{e}") from None
    for a in q.get("音") or []:
        if not isinstance(a, dict) or not (path.parent/str(a.get("path", ""))).is_file():
            raise Wrong(f"音　ファイルがありません {a}")
        a["path"] = str((path.parent/a["path"]).resolve())
    q["場面"], q["指示"] = rows, str(path)
    return q


def place(row, out):
    """場面のフォルダを作る → その場所。作品の写しと、作品の初期値へ重ねた設計を書く（元の作品は変えない）"""
    from ..motion_studio import design
    at = Path(out)/"場面"/f"{row['番号']:02}_{row['名前']}"
    work = at/"作品"
    work.mkdir(parents=True, exist_ok=True)
    for f in Path(row["元"]).iterdir():                 # 小物・環境・台本など。結果や動画の置き場は写さない
        if f.is_file() and f.suffix.lower() in (".json", ".png", ".jpg", ".wav", ".trace") and f.name != "project.json":
            (work/f.name).write_bytes(f.read_bytes())
    write(work/"project.json", row["作品"])
    d = design.initial(work, pace="source")
    d.update(row["設計"])
    if row["設計"].get("shots") is None and row["作品"]["movie"].get("shots"):
        d["shots"] = deepcopy(row["作品"]["movie"]["shots"])
    if row["手直し"]:
        d["edits"] = (d.get("edits") or [])+row["手直し"]["edits"]
        total = row["手直し"].get("コマ数")
        if total and d.get("shots"):                    # 編集は動きの長さに結びつく。最後のカットで合わせる
            fps = row["作品"]["movie"]["fps"]
            rest = total-sum(int(round(q["seconds"]*fps)) for q in d["shots"][:-1])
            if rest < 1:
                raise Wrong(f"場面 {row['名前']}　手直しのコマ数 {total} が、カットの長さより短いです")
            d["shots"][-1]["seconds"] = rest/fps
    write(at/"設計.json", d)
    return at


def write(p, q):
    """途中で止まっても、書きかけのファイルを残さない"""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name+".part")
    t.write_text(json.dumps(q, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)), "utf8")
    t.replace(p)


def signature(at):
    """場面の入力の印。作品の写し・設計・呼んだ人物の作品のファイルが変わると変わる"""
    h = hashlib.sha256()
    for f in sorted((Path(at)/"作品").iterdir())+[Path(at)/"設計.json"]:
        h.update(f.name.encode()+b"\0"+f.read_bytes()+b"\0")
    c = json.loads((Path(at)/"作品/project.json").read_text("utf8"))["character"]
    if "from" in c:
        from ..core import projects as _projects
        home = Path(c["from"]) if Path(c["from"]).is_absolute() else _projects.find_named_project(c["from"], root=ROOT)
        for f in sorted(p for p in [*home.glob("*.json"), *home.glob("models/*.json"), *home.glob("face/*.json")] if not p.name.startswith(("notes", "hair_undo"))):
            h.update(f.name.encode()+b"\0"+f.read_bytes()+b"\0")
    return h.hexdigest()


def code():
    """計算と描画のコードの印。使い回した場面が、前のコードで作られたことを報告に書くため"""
    h = hashlib.sha256()
    for f in sorted([*(ROOT/"halo").rglob("*.py"), *(ROOT/"engine").glob("*.hlsl")]):
        h.update(f.name.encode()+f.read_bytes())
    return h.hexdigest()
