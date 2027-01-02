# Copyright (c) 2026 Lida
"""作る道具と、確かめる計算のつながり。どのファイルを変えたら、どれを確かめ直すか。見つけた崩れは、どのファイルのどこを、どの道具で直すか。"""
import hashlib
import json
from pathlib import Path

# 体の動きが決まる前に服を直すと、体が変わるたびに服もやり直しになる。だから検査を2段に分け、体の「OK」が出るまで服へ進まない
STAGES = {"体": ("構造", "体", "限界", "角", "曲げ", "力", "肌の揺れ"), "服": ("布", "付け根", "服の曲げ", "髪", "服の裂け")}
ALL = tuple(c for L in STAGES.values() for c in L)
BODY = ("form.json", "outline.json", "loops.json", "edits.json", "body.json", "faces.json", "mesh.json", "measure.json")
# (名前の先頭, 確かめ直す検査)。上から見て、当たった物を全部足す
LINKS = [("project.json", ALL), *((f, ("構造", "体", "限界", "角", "曲げ", "力", "肌の揺れ", "布", "付け根", "服の曲げ", "服の裂け")) for f in BODY), ("bends.json", ("体", "限界", "角", "曲げ", "服の曲げ")), ("shoes.json", ("付け根", "力", "服の曲げ")), ("models/", ("布", "付け根", "服の曲げ", "髪")), ("models/04_下ばき.json", ("曲げ",)), ("sew.json", ("布", "付け根", "服の曲げ")), ("hair.json", ("髪",)), ("deco.json", ("構造", "付け根", "髪")), ("softbody.json", ("肌の揺れ", "服の裂け")), ("morph.json", ALL)]
# 計算の側のファイル → 確かめ直す検査。設定を変えていなくても、揺れや動きの計算が変われば結果は変わる
CODE = [("halo/move/", ("体", "限界", "角", "布", "髪", "力", "付け根")), ("bin/halo_core.dll", ("布", "髪")), ("halo/hair/moves.py", ("髪",)), ("halo/hair/sway.py", ("髪",)), ("halo/sew/moves.py", ("布",)), ("halo/sew/sway.py", ("布",)), ("halo/bends/", ("曲げ", "服の曲げ")), ("halo/body/joint.py", ("体", "限界", "角", "曲げ", "服の曲げ")), ("halo/softbody/", ("肌の揺れ", "服の裂け")), ("halo/body/anatomy.py", ("構造",)), ("halo/rehearse/probes.py", ("体", "限界", "布", "髪", "付け根", "力")), ("halo/rehearse/takes.py", ("体", "限界", "布", "髪", "付け根", "力")), ("halo/rehearse/frame.py", ("構造",))]
# 検査ごとに、流す動き。変えた所だけのときも、この組は必ず全部流す
_q = json.loads(Path(__file__).with_name("limits.json").read_text("utf8")); LIMITS = {**_q["姿勢"], **_q["動き"]}      # 限界の姿勢と、全身の大きい動き
MOTIONS = {"限界": tuple(LIMITS), "角": ("しゃがむ", "脚上げ", "蹴る", "おじぎ", *LIMITS), "体": ("立つ", "歩く", "走る", "振り向く", "しゃがむ", "脚上げ", "蹴る", "腕上げ", "おじぎ", "首振り"), "布": ("立つ", "歩く", "走る", "しゃがむ", "脚上げ", "蹴る"), "髪": ("立つ", "歩く", "首振り", "おじぎ", "腕上げ"), "付け根": ("歩く", "しゃがむ", "腕上げ", "おじぎ", "脚上げ"), "力": (*(n for n, q in LIMITS.items() if q.get("足場")), "立つ", "歩く", "走る", "振り向く", "しゃがむ", "蹴る")}


CODE += [(f"halo/rehearse/{f}", ("限界", "角", "力", "布", "髪", "付け根"))
         for f in ("limits.json", "limits.py", "whole.py", "link.py", "run.py")]


def stamps(folder):
    """作品の設定ファイル → 中身の印"""
    out = {}
    for f in sorted(Path(folder).rglob("*.json")):
        r = f.relative_to(folder).as_posix()
        if any(r == k or k.endswith("/") and r.startswith(k) for k, _ in LINKS): out[r] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    return out


def code(root):
    """計算の側 → 中身の印"""
    out = {}
    for k, _ in CODE:
        p = Path(root) / k; h = hashlib.sha256()
        for f in sorted(p.rglob("*.py")) if k.endswith("/") else [p] if p.is_file() else []: h.update(f.read_bytes().replace(b"\r\n", b"\n") if f.suffix == ".py" else f.read_bytes())
        out[k] = h.hexdigest()[:16]
    return out


def needed_code(now, before):
    diff = [k for k in now if now[k] != (before or {}).get(k)]; todo = {c for k, C in CODE if k in diff for c in C}; return [c for c in ALL if c in todo], diff


def needed(now, before):
    """変わったファイル → (確かめ直す検査, 変わったファイル)"""
    diff = [f for f in sorted({*now, *before}) if now.get(f) != before.get(f)]; todo = {c for f in diff for k, C in LINKS if f == k or k.endswith("/") and f.startswith(k) for c in C}; return [c for c in ALL if c in todo], diff


def cloths(folder):
    """服の検査だけが見る部品の名前。下ばきのように体の検査でも見る布は、入れない"""
    body = set(STAGES["体"]); return {n for n, f in homes(folder).items() if n and not body & {c for k, C in LINKS if f == k or k.endswith("/") and f.startswith(k) for c in C}}


def _on_body(q, cloth):
    """直しの1つが、体に掛かるか。相手を書いていない物・知らない部品は、体に掛かるとみなす"""
    n = q.get("parts", q.get("part")) if isinstance(q, dict) else None; n = [n] if isinstance(n, str) else n; return not n or any(k not in cloth for k in n)


def body_marks(folder):
    """体の動きを決める設定の印。これが変わったら、体の「OK」は無くなる。直しを並べたファイルは、体に掛かる直しだけを見る（服だけを直しても、体の「OK」は残る）"""
    out = {k: v for k, v in stamps(folder).items() if k in (*BODY, "bends.json", "softbody.json", "morph.json")}; cloth = cloths(folder)
    for k in [k for k in ("edits.json", "mesh.json", "bends.json") if k in out]:
        try: L = json.loads((Path(folder) / k).read_text("utf8"))
        except json.JSONDecodeError: continue
        if isinstance(L, list): out[k] = "体 " + hashlib.sha256(json.dumps([q for q in L if _on_body(q, cloth)], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    return out


def body_ok(folder):
    """体の動きの確認の状態 → ("まだ" | "OK" | "変わった", 変わった設定)"""
    p = Path(folder) / "rehearse.json"; q = json.loads(p.read_text("utf8")).get("体の動き") if p.is_file() else None
    if not q: return "まだ", []
    now = body_marks(folder); diff = [f for f in sorted({*now, *q["印"]}) if now.get(f) != q["印"].get(f)]; return ("変わった", diff) if diff else ("OK", [])


def approve(folder, words, when):
    """見た人の「OK」を残す。words はその人の言葉。道具が自分で付けない"""
    p = Path(folder) / "rehearse.json"; q = json.loads(p.read_text("utf8")) if p.is_file() else {}; q["体の動き"] = {"OK": when, "言葉": words, "印": body_marks(folder)}; t = p.with_suffix(".new"); t.write_text(json.dumps(q, ensure_ascii=False, indent=1) + "\n", "utf8"); t.replace(p)


def motions(checks): return [m for m in dict.fromkeys(m for c in checks for m in MOTIONS.get(c, ()))]


def homes(folder):
    """部品の名前 → 作っているファイル"""
    out = {}; folder = Path(folder)
    for f in sorted((folder / "models").glob("*.json")) if (folder / "models").is_dir() else []:
        try: q = json.loads(f.read_text("utf8"))
        except (OSError, json.JSONDecodeError): continue
        for p in q.get("parts", []) if isinstance(q, dict) else []: out.setdefault(p.get("name"), f"models/{f.name}")
    return out


HOW = {"体の角": "曲げたときの形の補正（outline.json の hip・knee・elbow、form.json の poses）で、面を引き伸ばすだけでなく肉の丸みを作る。図で、丸い弧になっているかを見る", "布を抜けた肌": "揺れの列（sway）の press を上げるか、columns を足す。確かめ：halo sew <作品> --sway", "布の伸び": "sway の columns を足して隣との差を減らすか、feel の link を上げる", "立ち姿のずれ": "sway の press を下げるか、布の gap を広げて当たりから離す",
       "髪が入った割合": "hair.json の sway で、その束の stay を上げるか列を足す。束が最初から近いなら halo hair の pull で離す", "髪の折れ": "hair.json の sway の cols を減らすか、feel の link を上げる", "付け根の離れ": "部品に follow（体に沿う布）か ride（相手に載せる飾り）を書く", "付け根の沈み": "部品に ride を書くか、gap を広げる",
       "関節の力": "動きの秒数を延ばすか、halo motion-studio で重心を足へ寄せる", "足の滑り": "動きの speed を下げる", "床への沈み": "shoes.json の底の高さを見る", "重心の外れ": "halo motion-studio で上体の傾きを戻す",
       "骨の左右差": "form.json・outline.json で、片側だけを書いた段を探す", "骨の数": "sway の列か joints を減らす", "重みの合計": "その部品の weights・bones の指定を見直す", "断面の平たさ": "form.json の limb に round を足す", "浮いた部品": "部品の位置か、付ける相手（on・ride）を直す",
       "つぶれた肌": "python -m halo joints <作品> --sheet で場所を見て、joints --mend か bends --mend", "伸びた肌": "python -m halo bends <作品> --part Face.Skin --mend。重みの境なら form.json の armpit・thigh", "裏返った肌": "python -m halo bends <作品> --part Face.Skin --mend",
       "食い込み": "python -m halo bends <作品> --mend で、直す案を試す", "伸び": "python -m halo bends <作品> --mend", "裏返り": "python -m halo bends <作品> --mend", "痩せ": "python -m halo joints <作品>", "揺れの大きさ": "softbody.json の gain・damping", "服の裂け": "softbody.json の gain を下げるか、follow を書く"}


def advise(x, where):
    """見つけた物に、直す所を足す"""
    if x.fix or x.state == "合格": return x
    f = where.get(x.part) or where.get(x.other)
    if x.what in ("布を抜けた肌", "布の伸び", "立ち姿のずれ"): f = next((v for v in where.values() if "揺れ" in v), None) or "models/（sway のあるファイル）"
    elif x.check == "髪": f = "hair.json"
    elif x.check in ("体", "限界", "角"): f = "form.json・bends.json"
    elif x.what == "服の裂け": f = "softbody.json"
    elif x.check == "肌の揺れ": f = "softbody.json"
    elif x.check in ("力", "足もと"): f = "project.json（movie の動き）"
    x.fix = [dict(file=f or "form.json・outline.json", how=HOW.get(x.what, ""))]; return x
