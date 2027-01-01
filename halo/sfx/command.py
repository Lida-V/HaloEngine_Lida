# Copyright (c) 2026 Lida
"""halo sfx。効果音をシミュレーションで作る。

  halo sfx --list
  halo sfx 剣の打ち合い --style 0.8 --set speed=12 a.length=1.1 --takes 3 --out 新規フォルダ
  halo sfx 設計.json --out 新規フォルダ              {"名前": {"kind": "落雷", "style": 1}, …}
  halo sfx --vfx bolt --out 新規フォルダ            VFX の設計から、時刻の合った音を作る
  halo sfx 設計.json --into 作品フォルダ             作品の sounds/cues へ入れ、sound.json の clips に登録する
"""
import json
from pathlib import Path
import re
import numpy as np
from ..sound import SR


def save(path, x):
    """24ビットの WAV。同じ名前があれば書かずに止まる"""
    import wave
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError("波形に有限でない値があります")
    v = np.round(np.clip(x, -1, 1)*8388607).astype("<i4")
    raw = v.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f, wave.open(f, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(raw)


def listing():
    from . import LOOK, MORE, PHYSICS, PRESETS
    return dict(kinds={n: dict(note=p["note"], tags=p["tags"], simulation=p["kind"]) for n, p in PRESETS.items()},
                values={k: {n: "材料・長さ・幅・厚み・当たる所" if r is None else "材料名" if len(r) == 1 else dict(default=r[0], low=r[1], high=r[2]) for n, r in rows.items()} for k, (_, rows) in PHYSICS.items()},
                style="0＝リアル（計算した音そのまま）〜 1＝演出（アニメ・ゲーム調）", look=[*LOOK, *MORE])


def value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def designs(a):
    from . import find
    p = Path(a.sound)
    if p.suffix.lower() == ".json":
        rows = json.loads(p.read_text("utf-8-sig"))
        if not isinstance(rows, dict) or not rows:
            raise ValueError("設計は {名前: {kind, …}} の形で書いてください")
        rows = {"音": rows} if isinstance(rows.get("kind"), str) else rows
    else:
        rows = {find(a.sound): dict(kind=a.sound)}
    out = {}
    for name, q in rows.items():
        if not re.fullmatch(r"[\w-]{1,64}", name):
            raise ValueError(f"名前 {name!r} は、文字・数字・_・- だけにしてください")
        if not isinstance(q, dict):
            raise ValueError(f"{name}: 設計は {{kind, …}} の形で書いてください")
        q = json.loads(json.dumps(q))
        if a.style is not None:
            q["style"] = a.style
        if a.seed is not None:
            q["seed"] = a.seed
        for row in a.set or ():
            key, eq, text = row.partition("=")
            if not eq:
                raise ValueError(f"--set は 項目=値 の形です（{row}）")
            at = q
            *way, last = key.split(".")
            for k in way:
                at = at.setdefault(k, {})
            at[last] = value(text)
        out[name] = q
    return out


def command(a):
    if a.list:
        return listing()
    if a.vfx:
        if not a.out or a.sound or a.into:
            raise ValueError("--vfx は、VFX の登録名か設計の JSON と --out（書き出すフォルダ）だけを指定してください")
        from ..vfx import sound
        design, name = sound.read(a.vfx)
        x, rows = sound.render(design, name, sound.STYLE if a.style is None else a.style)
        if not rows:
            raise ValueError("この効果には、音の決まりがある部品がありません")
        path = Path(a.out)/(Path(a.vfx).stem+".wav")
        save(path, x)
        return dict(wav=str(path), seconds=round(len(x)/SR, 3), sounds=rows)
    if not a.sound:
        raise ValueError("音の名前か設計の JSON を指定してください。一覧は halo sfx --list")
    if bool(a.out) == bool(a.into):
        raise ValueError("--out（書き出すフォルダ）か --into（作品フォルダ）のどちらかを指定してください")
    if not 1 <= a.takes <= 16:
        raise ValueError("--takes は1〜16です")
    from . import settle, takes
    rows = designs(a)
    for q in rows.values():                       # 全部の書き間違いを、作る前に見つける
        settle(q)
    folder = Path(a.into)/"sounds/cues" if a.into else Path(a.out)
    names = {n: [n if a.takes == 1 else f"{n}_{i+1}" for i in range(a.takes)] for n in rows}
    old = [str(folder/(k+".wav")) for v in names.values() for k in v if (folder/(k+".wav")).exists()]
    if old:
        raise ValueError("同じ名前の音があります。別の名前か保存先にしてください："+"、".join(old))
    if a.into:
        book = Path(a.into)/"sound.json"
        if not (Path(a.into)/"project.json").is_file():
            raise ValueError(f"{a.into} に project.json がありません")
        before = book.read_bytes() if book.is_file() else None
        cfg = json.loads(before.decode("utf-8-sig")) if before else {}
        same = [k for v in names.values() for k in v if k in cfg.get("clips", {})]
        if same:
            raise ValueError("sound.json の clips に同じ名前があります："+"、".join(same))
    report = {}
    for n, q in rows.items():
        for k, s in zip(names[n], takes(q, a.takes)):
            save(folder/(k+".wav"), s.x)
            report[k] = dict(s.info, wav=str(folder/(k+".wav")), design=dict(q, seed=s.info.get("seed", q.get("seed", 1))))
    if a.into:
        cfg.setdefault("clips", {}).update({k: {} for k in report})
        if (book.read_bytes() if book.is_file() else None) != before:
            raise ValueError("音を作っている間に sound.json が変わりました。clips への登録はしていません")
        tmp = book.with_name("sound.json.new")
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), "utf8")
        tmp.replace(book)
    return dict(sounds=report, note="音は聴いて選んでください。数値は大きさと時刻の確認だけです")


def register(add):
    x = add("sfx", command, "効果音を、動きと寸法からシミュレーションで作る（リアル〜アニメ・ゲーム調）", False)
    x.add_argument("sound", nargs="?", help="音の名前（剣の打ち合い・落雷 など）か、設計の JSON")
    x.add_argument("--vfx", metavar="名前かJSON", help="VFX の設計を読み、その形と時刻から音を作る")
    x.add_argument("--list", action="store_true", help="作れる音と、変えられる値の一覧")
    x.add_argument("--style", type=float, help="0＝リアル 〜 1＝演出。既定0.5")
    x.add_argument("--set", action="extend", nargs="+", metavar="項目=値", help="物理の値や look.weight=1 など")
    x.add_argument("--takes", type=int, default=1, help="少しずつ違う音を何個作るか")
    x.add_argument("--seed", type=int)
    x.add_argument("--out", help="WAV を書き出すフォルダ")
    x.add_argument("--into", help="作品フォルダ。sounds/cues へ入れて sound.json に登録する")
