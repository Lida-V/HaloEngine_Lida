# Copyright (c) 2026 Lida
"""python -m halo guide　入れたばかりの環境で、何を読み、何が使えるかを出す。

  python -m halo guide                                      ガイドの一覧
  python -m halo guide 演技                                 この環境で使える素材・体・性格・感情と、ガイドの場所
  python -m halo guide 演技 --example 名前 --out plan.json   ガイドの例を設計ファイルにする

一覧は、文書からでなく今のコードと素材から作る。ガイドは目安で、検査や自動処理はここを読まない。
"""
import json
import re
from pathlib import Path

from .core.geom import ROOT

ACTING = "docs/動きと演技のガイド.md"
TOPICS = {
    "機能一覧": ("docs/CAPABILITIES.md", "エンジン全13領域の機能・9スタジオ・CLI早見表"),
    "演技": (ACTING, "人物を動かす・演技させる・手と指"),
    "人物": ("docs/キャラクターモデリングガイド/README.md", "設定画から人物を作る・直す"),
    "動きの確認": ("docs/動きと構造の検証.md", "曲げた姿・動かした姿の崩れを見つける"),
    "VFX": ("docs/演出ガイド.md", "技・魔法・爆発などの効果"),
}
ALIAS = {"機能": "機能一覧", "capabilities": "機能一覧", "features": "機能一覧", "catalog": "機能一覧", "動き": "演技", "モーション": "演技", "手": "演技", "acting": "演技", "motion": "演技", "character": "人物", "vfx": "VFX"}


def examples(text):
    """「### 例：名前」のすぐ後の JSON → {名前: 設計}"""
    out = {}
    for part in re.split(r"^#+ ", text, flags=re.M)[1:]:          # 見出しごと。JSON の中に「# 」で始まる行は無い
        head, _, body = part.partition("\n")
        if head.startswith("例：") and "```json\n" in body:
            out[head[2:].strip()] = json.loads(body.split("```json\n", 1)[1].split("```", 1)[0])
    return out


def motions():
    """→ [(名前, 日本語名, 秒, 注意)]。読めない素材は出さない"""
    from .move import clips
    out = []
    for n in [*clips.names(), *clips.made()]:
        try:
            c = clips.load(n)
        except (OSError, ValueError, KeyError):
            continue
        note = "非商用" if c["non_commercial"] else "出典の表示が要る" if c.get("credit") else ""
        out.append((n, c["name"], round(c["frames"]/c["fps"], 1), note))
    return out


def acting():
    from .acting import fatigue, ground, roles
    from .move.tools import CURL
    from .ai import store
    bases = sorted(p.parent.name for p in (ROOT/"assets/base").glob("*/base.json"))
    L = ["■ 素材　カットに \"motion\": \"名前\" と書く"]
    L += [f"  {n:<16}{t}　{s}秒{'　【'+w+'】' if w else ''}" for n, t, s, w in motions()]
    L += ["", "■ 計算で作る動き　\"motion\": {\"type\": …}", "  idle 立つ・walk 歩く・run 走る・turn 向きを変える・jump 跳ぶ・spin 回る・dance 踊る", "",
          "■ 演技　設計の \"acting\" に書く（1人なら人物の名前は「主役」）",
          "  性格の呼び名　"+"・".join(roles.ROLES), "  性格の軸　　　"+"・".join(roles.TRAITS)+"（−1〜1）",
          "  感情　　　　　"+"・".join(roles.EMOTION)+"（強さ 0〜1.5）",
          "  感情の土台　　"+"　".join(f"{k}：{'・'.join(ground.names(k))}" for k in ground.BASES)+"（\"土台\": \"自動\" で選ぶ。立つ動きのカットだけ）",
          "  癖　　　　　　"+"・".join(k+("（秒を指定できる）" if v[0] else "") for k, v in roles.HABIT.items()),
          "  疲労の部位　　"+"・".join(fatigue.BODY)+"（\"経過\": [{\"回数\": 40}] が無いと出ない）",
          "  影響の倍率　　"+"・".join(roles.CHANNELS)+"（0〜1.5、0で消える）",
          "  手の形　　　　"+"・".join([*CURL, "peace"]), "", "■ 使える体　"+"・".join(bases), ""]
    have = [n for n in ("kimodo", "motionbricks") if (store.home()/n).is_dir()]
    L.append("■ 追加のAIモデル　"+("・".join(have)+" が入っている" if have else "入っていない（無くても動く。文章から動きを作る act だけが使えない）"))
    return "\n".join(L)


def run(topic=None, example=None, out=None):
    if topic is None:
        print("最初に全機能を確認：python -m halo capabilities（--json / --lang en|ja|zh）\n")
        print("人物制作は原則1部位1セッション。必須検査は python -m halo guide 人物 で確認します。演技のガイドは目安です。\n")
        for k, (f, t) in TOPICS.items():
            if (ROOT/f).is_file():
                print(f"  python -m halo guide {k:<6}　{t}\n      {f}")
        print("\n機能ごとに使えるか：python -m halo doctor　設計値の一覧：python -m halo params　全体の説明：README.md")
        return None
    key = {k.lower(): k for k in TOPICS}.get(topic.lower(), ALIAS.get(topic.lower()))
    have = [k for k, (f, _) in TOPICS.items() if (ROOT/f).is_file()]
    if key not in have:
        raise ValueError(f"{topic} のガイドはありません。あるのは {'・'.join(have)}")
    path = ROOT/TOPICS[key][0]
    if example is not None:
        found = examples(path.read_text("utf8"))
        if example not in found:
            raise ValueError(f"例 {example} はありません。" + (f"あるのは {'・'.join(found)}" if found else f"{key} のガイドには、書き出せる例がありません"))
        if not out:
            raise ValueError("書き出す先を --out plan.json のように指定してください")
        with Path(out).open("x", encoding="utf8") as f:          # あるファイルは書き換えない
            json.dump(found[example], f, ensure_ascii=False, indent=1)
        print(f"{out} に書きました。次：python -m halo motion-studio projects/sample --plan {out} --out work/新しい名前")
        return None
    if key == "人物":
        print(f"ガイド：{path}")
        print("""原則1部位1セッション。前回の引継.mdを読み、変更前の図と数値を残します。
形状変更後は組み直し、次の命令とガイドの部位別検査を実行します。
  python -m halo check <作品>
  python -m halo mesh <作品>
  python -m halo notes <作品> --spin
  python -m halo rehearse <作品> --all --build --sheet <新しい出力先> --movie
ポーズ検証の再開時は状態を確認します。手順は docs/キャラクターモデリングガイド/ポーズ検証.md
  python -m halo rehearse <作品> --stage 体 --pose status
  python -m halo rehearse <作品> --stage 体 --pose focus --focus 肩
  python -m halo rehearse <作品> --stage 体 --pose full
重点検査だけで完了にはしません。全件の図と動画を確認し、review で所見を記録します。
回転図と全身の動画を目視します。体の動きは利用者の実際の承認だけを --ok-body に記録し、服の動作確認へ進みます。
数値と目視結果、図・動画の場所、残件、次の部位を引継.mdに記録します。未検査・不合格・承認待ちは未完了です。
保存済みの動作検査から下書きを作る例（段は体または服、部位は部品名の一部）
  python -m halo.rehearse.handoff <作品> --stage 服 --part 段4 --out <新規ファイル.md>
省略時は画面表示。必要なら --report <last.json> で記録を指定し、図と承認は実際に確認して追記します。""")
        return None
    print(f"ガイド：{path}\n（目安です。従わなくてかまいません）\n")
    if key == "演技":
        print(acting())
        print("\n■ 例　python -m halo guide 演技 --example 名前 --out plan.json\n  "+"・".join(examples(path.read_text("utf8"))))
    return None
