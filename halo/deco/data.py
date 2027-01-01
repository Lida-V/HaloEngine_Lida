# Copyright (c) 2026 Lida
"""deco.json の読み書きと検査。誤りは組み立ての前に止める"""
import json
import os
from pathlib import Path
from .wing import LAYER
KIND = {"翼": {"骨組み", "見本", "層", "直し", "腕", "色", "材質", "関節", "開閉", "動き"},
        "金具": {"絵", "枠", "基準", "位置", "倍率", "巻き", "使う", "除く", "厚み", "丸み", "高さ", "溝", "帯", "帯の石", "鎖", "色", "材質", "前後", "石の高さ", "最小", "最小の石"},
        "花": {"位置", "外", "上", "基準", "倍率", "花びら", "長さ", "幅", "向き", "反り", "芯", "色"},
        "羽飾り": {"位置", "外", "上", "基準", "倍率", "羽根", "ふくらみ", "色"}}
BOTH = {"名", "種類", "鏡", "付ける", "隠す", "メモ", "照合"}
FIX = {"羽根", "先", "曲げ", "長さ", "幅", "ねじり", "浮き", "裂け目", "とがり", "抜く", "側"}


def _need(ok, at, why):
    if not ok: raise ValueError(f"deco.json {at}: {why}")


def _nums(v, n): return isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(x, (int, float)) for x in v)
def _known(d, keys, at): bad = set(d) - set(keys); _need(not bad, at, f"知らない項目 {'、'.join(sorted(bad))}（使えるのは {'、'.join(sorted(keys))}）")


def _wing(q, at):
    _need(len(q.get("骨組み", ())) >= 3 and all(_nums(a, 4) for a in q["骨組み"]), at, "骨組み は [[所, 前後, 左右, 高さ], …] を3つ以上")
    _need(len(q.get("見本", ())) >= 2, at, "見本 の羽根を2つ以上書いてください")
    for i, m in enumerate(q["見本"]): _known(m, {"所", "先", "表", "ふくらみ", "曲げ"}, f"{at} 見本 {i + 1}"); _need("所" in m and _nums(m.get("先"), 3) and _nums(m.get("表"), 3) and any(m["表"]), f"{at} 見本 {i + 1}", "所・先 [前後, 左右, 高さ]・表 [x, y, z] が要ります")
    _need(q.get("層"), at, "層 が1つも無い"); names = [l.get("名") for l in q["層"]]; _need(len(set(names)) == len(names) and all(names), at, "層の 名 は、全部ちがう名前にしてください")
    for l in q["層"]: _known(l, LAYER, f"{at} 層「{l['名']}」"); _need(len(l.get("所", [0, 1])) >= 2 and sorted(l.get("所", [0, 1])) == list(l.get("所", [0, 1])), f"{at} 層「{l['名']}」", "所 は [始め, 終わり] か、小さい順の並び"); _need(int(l.get("枚数", 10)) >= 1, f"{at} 層「{l['名']}」", "枚数 は1以上"); _need(l.get("面", "表") in ("表", "裏"), f"{at} 層「{l['名']}」", "面 は 表 か 裏")
    for i, z in enumerate(q.get("開閉", ())):
        w = f"{at} 開閉 {z.get('名', i + 1)}"; _known(z, {"値", "名", "腕", "羽根"}, w); _need(isinstance(z.get("値"), (int, float)) and z["値"] != 0, w, "値 は 0 以外の数（0 は作った形。1 が開く、-1 が閉じる）"); m = len(q.get("関節", [0, 26, 55])); _need(len(z.get("腕", ())) == m and all(len(a) == 2 and _nums(a[0], 3) and _nums(a[1], 3) for a in z["腕"]), w, "腕 は [[向き], [表]] を、関節 の数（" + str(m) + "）だけ"); _need(len(z.get("羽根", ())) >= 2 and all(len(a) == 3 and _nums(a[1], 3) and _nums(a[2], 3) for a in z["羽根"]), w, "羽根 は [[所, [向き], [表]], …] を2つ以上")
    for i, x in enumerate(q.get("直し", ())): _known(x, FIX, f"{at} 直し {i + 1}"); _need("羽根" in x, f"{at} 直し {i + 1}", "羽根 の名前が要ります（例 風切羽 3）"); _need(x.get("側", "左") in ("左", "右"), f"{at} 直し {i + 1}", "側 は 左 か 右"); [_need(_nums(x[k], 3), f"{at} 直し {i + 1}", f"{k} は [前後, 左右, 高さ] mm") for k in ("先", "曲げ") if k in x]


def _has(*keys):
    def f(q, at): lost = [k for k in keys if k not in q]; _need(not lost, at, f"{'、'.join(lost)} が要ります"); _need(_nums(q["位置"], 3), at, "位置 は [前後, 左右, 高さ] mm"); [_need(len(z) in (5, 6) and all(_nums(x, 2) for x in z[:3]), at, f"羽根 {i + 1} は [[付け根], [途中], [先], 幅, 段, 先を外へ出す mm（省略可）]") for i, z in enumerate(q.get("羽根", ()))]
    return f


CHECK = {"翼": _wing, "金具": _has("絵", "枠", "基準", "位置", "倍率"), "花": _has("位置", "倍率", "長さ", "幅"), "羽飾り": _has("位置", "基準", "倍率", "羽根")}


def validate(q):
    _need(isinstance(q, dict) and q.get("format") == "halo-deco", "", 'format は "halo-deco"'); _known(q, {"format", "version", "飾り", "メモ"}, ""); seen = set()
    for i, d in enumerate(q.get("飾り", ())):
        at = f"{d.get('名') or i + 1}"; _need(d.get("名") and d["名"] not in seen, at, "名 が無いか、同じ名前があります"); seen.add(d["名"]); _need(d.get("種類") in KIND, at, f"種類 は {'・'.join(KIND)} のどれか"); _known(d, KIND[d["種類"]] | BOTH, at); CHECK[d["種類"]](d, at); _place(d, at)
    return q


def _place(q, at):
    c = q.get('照合'); _need(c is None or isinstance(c, dict) and set(c) == {'シート', '色'} and str(c['色']).startswith('#') and len(c['色']) == 7, f'{at} 照合', 'シート（色分けの絵のあるシート）と 色（#808080 の形）を書いてください')
    z = q.get('付ける', {}); _known(z, {'相手', '骨', '合わせる', '肌へ', '離す', '組'}, f'{at} 付ける'); g = z.get('離す'); _need(g is None or type(g) in (int, float) and 0 <= g <= 30, f'{at} 付ける', '離す は 0〜30 mm の数'); _need(g is None or q['種類'] != '翼', f'{at} 付ける', '離す は頭の飾りだけに使えます（翼は肌へ自動でつながります）')


def path(folder): p = Path(folder); return (p if p.is_dir() else p.parent) / "deco.json"


def _empty():
    return {"format": "halo-deco", "version": 1, "飾り": []}


def _design(q, path):
    if not isinstance(q.get("飾り"), list):
        raise ValueError(f"{path.name} の飾りの一覧がありません")
    try:
        return validate(q)
    except (AttributeError, TypeError, KeyError, IndexError, OverflowError) as error:
        raise ValueError(f"{path.name} の飾りの項目を確認してください") from error


def load(folder):
    from ..graphics import read_saved_json
    p = path(folder)
    if not p.exists() and not p.is_symlink(): return _empty()
    try: q = read_saved_json(p, label="人物の飾り")
    except json.JSONDecodeError as e: raise ValueError(f"deco.json {e.lineno}行目: JSON として読めません（{e.msg}）") from e
    return _design(q, p)


def text(v, d=0):
    """読みやすい JSON：短い並びは1行に"""
    s = json.dumps(v, ensure_ascii=False)
    if len(s) < 150 or not isinstance(v, (dict, list)): return s
    p = " " * (d + 1)
    if isinstance(v, dict): return "{\n" + ",\n".join(f"{p}{json.dumps(k, ensure_ascii=False)}: {text(x, d + 1)}" for k, x in v.items()) + "\n" + " " * d + "}"
    return "[\n" + ",\n".join(p + text(x, d + 1) for x in v) + "\n" + " " * d + "]"


class Edit:
    """取消と直しを先に計算する。両方が成功するまでは履歴も変更しない。"""
    def __init__(self, path, n, check=None, *, log=True):
        from .. import graphics, portable
        if type(n) is not int or n < 0:
            raise ValueError("戻す回数は0以上の整数で指定してください")
        if path.suffix.lower() != ".json":
            raise ValueError("彫り飾りのモデルのJSONを指定してください")
        self.check = check or _design
        self.record = log
        self.path, self.log = path, path.with_suffix(".log")
        self.before = {}
        self.before[path], raw = portable.snapshot_output(path)
        self.count = 0
        if raw is None:
            if check is not None or self.log.exists() or self.log.is_symlink():
                raise FileNotFoundError(path)
            self.doc = _empty()
            self.record = False
            return
        self.doc = self.check(graphics.read_for_save(raw.decode("utf-8-sig")), path)
        if not self.record:
            return
        self.before[self.log], raw = portable.snapshot_output(self.log)
        # U+2028 などはJSONの文字列に含まれる。履歴の区切りは改行だけ。
        lines = (raw or b"").decode("utf-8-sig").split("\n")
        if lines[-1] == "":
            lines.pop()
        self.lines = [line.removesuffix("\r") for line in lines]
        self.count = min(n, len(lines))
        for i, line in enumerate(self.lines):
            try:
                old = self.check(graphics.read_for_save(line), self.log)
            except ValueError as error:
                raise ValueError(f"{self.log.name} {i+1}行目の履歴を確認してください（{error}）") from error
            if self.count and i == len(lines) - self.count:
                self.doc = old
        if self.count:
            del self.lines[-self.count:]

    def commit(self, edited=None):
        from .. import graphics, portable
        if edited is None and not self.count:
            return
        body = text(self.doc if edited is None else edited) + "\n"
        self.check(graphics.read_for_save(body), self.path)
        files = {self.path: body.replace("\n", os.linesep).encode("utf8")}
        if not self.record:
            portable.save_documents(files, self.before, {})
            return
        lines = self.lines
        if edited is not None:
            lines = [*lines[-199:], json.dumps(self.doc, ensure_ascii=False, allow_nan=False)]
        history = "".join(line + "\n" for line in lines)
        files[self.log] = history.replace("\n", os.linesep).encode("utf8")
        portable.save_documents(files, self.before, {}, empty_log=None if history else self.log)


def edit_path(folder):
    p = Path(folder)
    if not p.is_dir() and (not p.parent.is_dir() or p.name not in ("deco.json", "project.json")):
        raise ValueError(f"作品フォルダを確認してください（{p}）")
    return path(p)


def save(folder, q, log=True):
    p = edit_path(folder)
    validate(q)
    Edit(p, 0, log=log).commit(q)
    return p


def undo(folder, n=1):
    edit = Edit(edit_path(folder), n)
    edit.commit()
    return edit.count
