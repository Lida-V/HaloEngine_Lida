# Copyright (c) 2026 Lida
"""服を着る・脱ぐ・留める・外す動きを、布の本計算で作る。使い方は docs/着脱.md、命令は python -m halo dressing <作品>。

  spec        作品の dressing.json（段・縫う順・硬い板・開き口・飾りの付き方・手の位置・中に着る服）
  mesh        計算用の1枚布と体の殻を作る網目の道具
  garment     作品の服 → 計算に使う服（縫い目・開き口・ホック・腰の帯）
  person      組み立て済みの人物から、要る物だけを読む。中に着る服も合わせる
  act         体の動き（しゃがむ・つまむ・引き上げる・手仕事）
  off / on    外して脱ぐ / 引き上げて留める
  solver      布の計算の共通の窓口。計算器は BACKENDS に足す
  ppf_worker  ppf（ZOZO's Contact Solver）の受け持ち。別のプロセス・別の Python で動く
  show        計算した布 → 実物の服（厚み・フリル・飾り）と人物の絵
  check       体との交差・布どうし・腰の位置の検査
  cmd         命令の段取り
  take        撮り置き：計算した動きを、動画・ゲーム・GLB で再生できる形で残す
  scene       作品のカット（静止画・動画・GLB）で再生する
  live        ゲームで再生する
  skin        服の下まで面のある体を、作品の写しから組む。着替えの計算に使う体
  glove / bodice / lace   長手袋 / 胴着（布と硬い殻）/ 背中のひも（結ぶ・ほどく）の計算
  record      計算した物を実物の部品へ写し、全身の着替えの場面ごとに残す
  wardrobe    手袋と胴着の段取り（体を組む → 解く → 検査 → 記録）
  full        全身の着替えの再生
  glb         着脱を GLB に入れる

体や服の名前・数値は、作品の設定に書く。ここには書かない"""


def register(x):
    x.add_argument("--act", nargs="+", choices=("外す", "留める", "手袋", "胴着", "全身"), help="外す：ホックを外して床へ脱ぐ。留める：床から引き上げて着て、ホックを留める（外した後の形から続ける）。手袋：長手袋を脱ぐ・はめる。胴着：背中のひもをほどいて外す・着て結ぶ（記録にはスカートの撮り置きが要る）。全身：4つを順に。省くと、使える計算器と残した結果を返す")
    x.add_argument("--inner", help="中に着る服（dressing.json の inner の名前。省くと最初の1つ）。「なし」で、体を1色の殻で描く"); x.add_argument("--sheet", metavar="コマ,…", help="全身の図（前と後ろ）"); x.add_argument("--near", metavar="コマ,…", help="手もとの図（2方向）"); x.add_argument("--film", action="store_true", help="動画（左が全身、右が手もと）。2つの動きを続けて頼むと、1本にもつなぐ")
    x.add_argument("--take", action="store_true", help="作品の動画・ゲームで再生できるように残す（撮り置き）")
    x.add_argument("--backend", default="auto", help="布の計算器（auto か、名前）"); x.add_argument("--cores", type=int, default=4, help="計算器に使わせる CPU の本数"); x.add_argument("--person", metavar="人物.pkl", help="組み立て済みの人物のファイル。省くと作品の物（halo notes --build が作る）"); x.add_argument("--no-check", action="store_true", help="検査を省く")
    x.add_argument("--out", help="結果を置くフォルダ。省くと work/dressing/<作品>")
