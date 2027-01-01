"""共通CLIでできることと、登録済みの引数を読む。制作・診断・引数の変換は実行しない。"""
import argparse
import json
from pathlib import Path

from .requirements import BASE, FACE_COMMANDS


# 入力、使い分け、主な出力、保存や対話などの影響。書き込みの許可を表す表ではない。
# 必須引数や選択肢はここに写さず、呼び出し側が登録した parser から取得する。
_PROFILES = {
    "test": ("試験名・分野", "実装の回帰を確認", "試験結果", "試験を実行し記録。--list は一覧"),
    "doctor": ("実行環境・機能名", "この環境で使えるか確認", "診断と対処法", "--run は実行試験を伴う"),
    "params": ("人物または世界の設定", "設計値を調べる", "設計値一覧", "一覧表示"),
    "new": ("新規フォルダ", "見本から作品を始める", "project.json", "見本を複製"),
    "produce": ("作品・new-actor・小物JSONと依頼", "人物・小物・自然環境の編集と人物撮影・街の映像と照明・VFX・足音・風音・ゲーム検査を選択して実行・復旧", "計画・成果物・検査記録", "制作結果を別に保存。--ai は端末内、--ai-stdio は接続した対話AIと操作を照合。--catalog と --find は検索のみ。質問には --request 検索結果JSON --answer 回答 --plan で再計画"),
    "prompt": ("テンプレート・変数・作品", "制作指示の下書きを作る・検証する", "指示文・設計案・検証結果", "下位コマンドによりファイル出力や下書きの適用あり"),
    "lighting": ("作品と照明設定", "光源・環境光や露出を確認", "照明情報・環境マップ・画像", "--apply は照明を保存。--bake は作品内に出力"),
    "landscape": ("地形の種類と出力先", "森・川・海岸などの自然環境を生成", "project.json と sound.json", "--out の下に地形別に新規保存"),
    "layout": ("作品の配置物", "場面内で選択・移動・回転・拡縮", "配置と確認図", "--save は作品に反映"),
    "render": ("作品の静止画設定", "指定カメラから一枚絵を描画", "PNG", "作品内の renders に保存"),
    "movie": ("作品のカット設定", "場面を映像として出力", "動画・絵コンテ", "映像を保存"),
    "short": ("短編の指示書", "複数場面をつないで再制作も照合", "場面別の結果・短編動画", "出力先に保存。--resume は既存の制作を再開"),
    "play": ("操作可能な作品", "ゲームを起動して歩き回る", "実時間の操作画面", "窓を開く。設定保存・参加者との通信は指定時"),
    "window": ("実行環境", "SDL3の入力と表示を試す", "入力試験画面", "窓を開く。--shot は画像を保存"),
    "package": ("作品", "単体で起動できる形に配布準備", "アプリ・配布ファイル", "配布用のファイルを生成"),
    "audio": ("作品・音声・音響設定", "効果音を登録・合成・比較", "WAV・音響の検査結果", "音声の書き出しや作品への登録あり"),
    "vfx": ("効果の設計・素材名", "粒子・流体・斬撃を作る・修正する", "効果の設計・確認図・動画", "指定によりファイル保存や編集画面の起動あり"),
    "vision": ("解析タスクと入力JSON", "画像・映像から位置や形状を解析", "タスク別の解析結果", "--out に新規保存"),
    "maps": ("カラーの設定画PNG", "参考シート5種の有無と位置を照合", "欠落・位置の検査結果", "検査結果を表示"),
    "trace": ("正面からの石畳画像", "模様を再利用できる形に変換", ".trace", "--out に保存。生成結果のキャッシュあり"),
    "bake": ("材質名・材質JSON・石畳.trace", "材質をテクスチャに変換", "PBRマップ", "--out に保存。生成結果のキャッシュあり"),
    "estimate": ("設定画と対象範囲", "色や材質の初期値を推定", "材質候補と設定値", "--out 指定時はJSONを保存"),
    "model": ("形状の手順JSON", "小物を手順から組み立てる", "部品一覧・描画", "JSONの隣にPNGを保存"),
    "modifiers": ("作品と部品", "非破壊編集の途中の形を調査", "点・辺・面の識別子と分岐", "調査結果を表示"),
    "flow": ("作品または標準例", "面のつながりを確認", "トポロジー図", "図を保存"),
    "export": ("人物または場面の作品", "形や動作を他の工程へ渡す", "GLB", "作品内の export に保存"),
    "build": ("作品のrecipe.json", "絵から制作工程を順に実行", "組み立て結果・採点", "変更工程の成果物を再生成"),
    "shape": ("作品のbody.json", "寸法から素体を作る", "素体", "素体を生成"),
    "face": ("作品フォルダまたは顔の絵", "絵を元に新しい顔の素体を作る", "素体と照合結果", "名前を付けて素体を保存"),
    "turn": ("頭の素体と出力先", "清書の元になる回転シートを作る", "配置図とカメラJSON", "画像と同名のJSONも保存"),
    "fit": ("素体と清書した画像・カメラJSONの組", "清書に頭部の形と角度補正を合わせる", "補正した素体と誤差", "指定名で素体を作成"),
    "orbit": ("人物の作品", "頭部の角度補正の有無を比較", "角度別の比較図", "図を保存"),
    "hair": ("作品または髪型の見本", "髪型・毛束を調整して確認", "髪型・比較図・検査結果", "編集の保存、待機や停止の操作あり"),
    "deco": ("作品と飾り", "羽や装飾の形を調整", "部品の比較図・検査結果", "直接編集・取り消しあり"),
    "sew": ("作品または衣装の見本", "布・ひだを編集し曲げや揺れを確認", "衣装・比較図・検査結果", "衣装の差し替え・編集・取り消しあり"),
    "dressing": ("作品の服（dressing.json）と、組み立て済みの人物", "ホックを外して服を脱ぐ・床から引き上げて着て留める・長手袋と背中が編み上げの胴着を脱ぎ着する着替えの動きを、体とぶつかる布の本計算で作る", "着替えの動き・全コマの検査・図・動画", "work/dressing に結果を保存。作品への書き込みなし。NVIDIA の GPU と ppf が要り、スカートは約30分、手袋と胴着は約30分かかる"),
    "lining": ("作品の表地と裏地", "裏地の交差を減らす案を作る", "裏地の修正候補", "作品への書き込みなし。結果は別出力"),
    "edit": ("作品と直接編集の指示", "局所的に形をつかむ・ならす", "編集結果と比較図", "通常は編集を保存。--preview は比較のみ"),
    "morph": ("人物の作品と体型値", "衣装と骨を含めて体型を調整", "体型・確認図・GLB", "--set は morph.json を更新。--reset は削除"),
    "sfx": ("音の名前、設計JSON、またはVFXの設計", "効果音を動きと寸法からシミュレーションで作る", "効果音のWAVと設計", "--out の新規フォルダへ保存。--into は作品の sounds/cues と sound.json へ登録する"),
    "film-studio": ("作品（省略可）", "カット・字幕・作画演出・のび縮みを時間軸の画面で編集する", "編集画面と、保存した作品の設計", "画面を開く。保存の操作をすると作品の設計を書き換える"),
    "guide": ("なし、または話題の名前", "何を読めばよいか、この環境で使える素材・体・性格・感情を調べる", "ガイドの場所と一覧、例の設計JSON", "読むだけ。--example と --out を付けたときだけ、例の設計を保存する"),
    "license": ("なし", "商用ライセンスの適用状態と購入先を調べる", "適用状態と購入案内", "読むだけ。保存や購入の手続きはしない"),
    "mesh": ("作品の部品", "立ち姿の網目の重複・穴・裏返り・自己交差を調べて直す", "不具合の記録と補正案", "--mend は改善案を mesh.json へ保存。--dry は適用せず確認。--reset は補正解除"),
    "joints": ("作品のひざ・ひじと、そこを覆う服（長袖・手袋・ジーンズなどのズボン・タイツ）", "曲がり方を骨と肉の動きから作り直し、曲げたときの袖・ズボンの食い込みや突き抜けも直す案を、今と比べる", "角度ごとの数・網目の図", "--write は outline.json へ設定を保存。省くと作品は変えない"),
    "physics": ("作品の胸・お尻・太ももの揺れ、曲げたひざの肉、剛体の記録", "物理が効いているかを絵にする。揺れの量を肌と服に色とmmのグラフで出し、ひざの断面のつぶれ、ぶつかった力を描く", "動画または図・部位ごとのmm・服の伸び", "指定した出力だけを書く。作品は変えない"),
    "loops": ("作品の体（胸・おへそ・肩・わきの網目）", "網目の輪が閉じているか、腕や体を動かしたとき四角がつぶれないかを測り、輪で囲む案・並べ直す案を今と比べる。おへその切れ込みも作り、胸の谷のつながりと、胸の下の折れ目の線のV字を直す。--under で胸の下の折れ目の高さを決める", "場所ごとの数・網目の図", "--write は loops.json へ設定を保存。省くと作品は変えない"),
    "hips": ("作品の体（股・脚の付け根・お尻）", "立ち姿・脚を左右へ開いた姿・片脚を上げた姿で、股のVの線・お尻の輪・内ももの垂れ・腰の縁の段・お尻の陰影・左右の差を測り、目安から外れた所だけに値の案を作って今と比べる", "項目ごとの数・骨の目印つきの断面図・姿の図", "--write は outline.json へ設定を保存。省くと作品は変えない"),
    "bends": ("作品の姿勢と部品", "曲げたときに起きる崩れを調べて直す", "変形・交差の記録と補正案", "--mend は改善案を保存。--dry は適用せず確認。--reset は補正解除"),
    "check": ("人物の作品", "メッシュ・骨の重み・貫通を検査", "検査結果と確認図", "画像の出力あり。--fast は動かす前だけ"),
    "crossings": ("作品と部品の組", "全コマの面の交差と休止時との差を調べる", "交差の記録・補正案", "--repair-mm は案を返し、作品への書き込みなし"),
    "part": ("作品と部品名", "部品単位でシートとのずれを採点", "数値と比較図", "比較画像を生成"),
    "likeness": ("作品の顔と設定画", "目・鼻・口・あごの位置を照合", "部位ごとのずれと判定", "照合結果を表示"),
    "review": ("人物の作品", "多方向・無地・表情・姿勢を見る", "確認図と部位の照合結果", "確認図を保存"),
    "compare": ("作品と原画", "指定方向でシルエットを比較", "原画との差と重ね図", "作品内の compare に画像を保存"),
    "see": ("作品と設定画", "原画とモデルを重ねて観察", "重ね図・ガイド", "窓や常駐処理の起動・停止、画像出力あり"),
    "notes": ("作品と確認箇所", "画面上に印を付けて人の指摘を受け取る", "確認図・指摘・回答", "記録変更や確認用サーバーの起動・停止あり"),
    "measure": ("作品または標準例", "人体各部の長さや太さを調べる", "寸法と目安", "標準例では参考図を作成"),
    "figure": ("作品と設定画", "頭・肩・首・腕・脚の比率を照合", "比率表・比較図", "--out 指定時に画像保存"),
    "bodyline": ("作品と体の線が見える絵", "衣装の下の厚みと幅を照合", "高さ別の比較", "--out 指定時に画像保存"),
    "bodyfit": ("作品と体の線が見える資料", "胴と脚を資料の輪郭に合わせる", "輪郭の調整案", "--write は outline.json を更新"),
    "contour": ("作品と設定画シート", "体の外形のずれを測定", "部位・高さごとの差", "測定結果を表示"),
    "hand": ("作品と手の設定画", "指・爪・付け根を照合。--move で手と指を動かして、握る・つまむ・持つ途中の崩れを検査", "手の寸法と比較図、崩れの一覧", "確認図・動画の保存あり"),
    "skin": ("作品と参照画像・動画", "肌の色を見本に合わせる", "色の比較と調整値", "--write は face/look.json を更新"),
    "zebra": ("作品と検査範囲", "縞の映り込みで面の荒れを確認", "縞模様の図と数値", "--out に図を保存"),
    "slope": ("作品と法線シート", "面の傾きと丸みを照合", "高さ別の比較表", "--out 指定時に画像保存"),
    "relief": ("標準例", "顔や体の起伏の読み方を確認", "法線・深度・断面の参考図", "参考図を作成"),
    "humanoid": ("素体名・骨格JSON・GLB", "人型の骨対応と動作の移し替えを確認", "対応表・動作素材", "--motion と --bake で新規NPZを保存"),
    "creature": ("身体定義JSONまたは見本名", "四足・翼・尾などの姿勢や歩行を検査", "荷重・関節・筋腱と修正案", "--save で動作素材と差し替え用の作品を生成"),
    "motion": ("人物の作品と動作名", "関節角度・接地・力を確認", "動作の図・動画", "作品内の motion に保存"),
    "motion-studio": ("作品と動作設計または比較対象", "動作を組み、接地や表面を補正・比較", "設計・検査結果・動画・GLB", "指定により新規保存または編集画面を起動"),
    "motion-bodies": ("試験セット・体型・動作", "複数の体型で動作を比較", "体型別の検査結果", "結果の保存や確認画面の起動あり"),
    "motion-audit": ("作品の動作と保護コマ", "動作中の面や手首の破綻を特定", "全コマの検査結果・補正案", "修正指定時に候補を出力"),
    "output-match": ("作品と出力対象", "出力の再生と元の動作を照合", "差と判定結果", "検査用ファイルや比較図を生成"),
    "watch": ("作品のカットと参照動画", "表情や動作を見本動画と見比べる", "同時刻の比較図・動画", "比較ファイルを保存"),
    "pick": ("対象と画面上の位置", "画素から部品・面・骨の重みを特定", "位置ごとの判定", "検査結果を表示"),
    "flicker": ("watch のカメラJSON", "一時的な明暗の変化を検出", "ちらつき候補", "--out 指定時に画像保存"),
    "models": ("AIモデルの操作名とID", "補助AIモデルの管理", "一覧・取得・照合結果", "get は取得、link は登録、remove は削除"),
    "act": ("英語の動作指示を含むJSON", "Kimodoで動作素材を作成", "動作候補", "モデルの実行や素材の保存あり"),
    "join": ("動作素材の接続指示JSON", "MotionBricksで複数の動作をつなぐ", "接続した動作素材", "モデルの実行や素材の保存あり"),
}



_FACE = {
    "faces": ("人物作品・表情と向き", "設定画・以前の表情と比較", "顔や口の一覧図・輪郭", "--out で図を保存、--outline は輪郭を確認"),
    "tongue": ("人物作品・表示範囲", "舌の形状と動作を確認", "一覧図・動画", "--out または --video に保存"),
    "trial": ("人物作品・比較する設計値", "写しで変更を試して元の人物と比較", "変更前後の比較図", "作業用の写しを作成、--keep で保持"),
}
_PROFILES.update({name:_FACE[name] for name in FACE_COMMANDS})
if "world-studio" in BASE:
    _PROFILES["world-studio"] = (
        "作品または新規の地形と日本語・JSONの編集指示",
        "自然環境の地形・川・道・植生・建物・天候を編集。--catalog で操作例を確認",
        "変更結果・確認用PNG・光線追跡の出力",
        "指示は試行、--save で作品に保存。--preview / --trace は新規出力。--ui や引数なしで画面を起動",
    )


def requirements(name):
    """共通の前提を返す。個別オプションの前提は診断結果の conditional に分ける。"""
    from .requirements import keys
    return keys(name)


def _literal(value):
    """未対応の型やローカルの絶対パスを文字列化して渡さない。"""
    if isinstance(value, str):
        return value if value != argparse.SUPPRESS and not Path(value).is_absolute() else None
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        items = [_literal(x) for x in value]
        return items if None not in items else None
    return None


def _argument(action):
    flags = list(action.option_strings)
    kinds = {None: "string", str: "string", int: "integer", float: "number",
             Path: "path", json.loads: "json"}
    if isinstance(action, argparse._SubParsersAction):
        kind = "subcommand"
    elif isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction,
                             argparse.BooleanOptionalAction)):
        kind = "boolean"
    elif action.nargs == 0:
        kind = "flag"
    else:
        kind = kinds.get(action.type, "unknown")
    item = dict(name=action.dest, flags=flags, positional=not flags,
                type=kind, required=action.required, nargs=1 if action.nargs is None else action.nargs,
                help=action.help)
    if action.metavar is not None:
        item["metavar"] = _literal(action.metavar)
    if action.choices is not None:
        item["choices"] = _literal(list(action.choices))
    if isinstance(action, argparse._AppendAction):
        item["repeatable"] = True
    if action.const is not None:
        item["const"] = _literal(action.const)
    default = _literal(action.default)
    if not action.required and default is not None:
        item["default"] = default
    return item


def _arguments(parser):
    """argparseが受け取る形式を列挙。用途ごとの条件は各処理が改めて検査する。"""
    items = []
    result = {"arguments": items}
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction) or action.help == argparse.SUPPRESS:
            continue
        items.append(_argument(action))
        if isinstance(action, argparse._SubParsersAction):
            hints = {x.dest: x.help for x in action._choices_actions}
            result["subcommands"] = {
                k: dict(help=hints.get(k), **_arguments(v)) for k, v in action.choices.items()}
    if parser._mutually_exclusive_groups:
        result["exclusive_groups"] = [
            dict(required=g.required, members=[a.dest for a in g._group_actions])
            for g in parser._mutually_exclusive_groups]
    return result


def profile(name):
    return _PROFILES.get(name, ("未確認",)*4)


def metadata(name, parser):
    """実際に登録された入口の情報を返す。用途が未登録でも引数は参照できる。"""
    source, use, output, effects = profile(name)
    return dict(input=source, use_when=use, output=output, effects=effects, **_arguments(parser))
