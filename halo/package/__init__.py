# Copyright (c) 2026 Lida
"""作品を、エンジンもPythonも要らない単体のアプリにする（GB01、Windows）。

    python -m halo package projects/作品 [--title 題名] [--icon 絵.png] [--out 置き場] [--zip]

出来る物は1つのフォルダ。中の「題名.exe」をダブルクリックすると始まる。入るのは、その作品が使う物だけ。
配れない素材（assets/release_manifest.json）を使う作品は、名前を挙げて止める。自分のPCで試すだけなら --local。

    make.py      全体の流れ                gather.py   作品・素材・コードから、要る物を集める
    rehearse.py  作品を一度動かし、開いたファイルを記録し、重い動きの計算を済ませる
    shell.py     起動用exe・Python・部品     player.py    出来たアプリの中で動く側
"""


def register(p):
    p.add_argument("--title", help="題名。窓・exe・フォルダの名前になる（省略すると game.title か name）")
    p.add_argument("--icon", help="アイコンにする絵（PNG・JPG・ICO）")
    p.add_argument("--version", default="1.0.0", help="作品の版（数字を3つまで . で区切る）")
    p.add_argument("--out", help="置き場。省略すると work/build")
    p.add_argument("--target", choices=("win32-amd64", "linux-amd64", "darwin-arm64"), default=None, help="ビルド対象のOSとCPU（省略時は現在の環境と一致する場合だけ自動選択）")
    p.add_argument("--control", choices=("legacy", "quest"), default="legacy", help="ゲーム進行（halo play と同じ）")
    p.add_argument("--local", action="store_true", help="配れない素材が入っていても作る。自分のPCで試すためだけの物になる")
    p.add_argument("--zip", action="store_true", help="渡すためのZIPも作る")
    return p


def command(a):
    from .make import build
    return build(a.project, title=a.title, icon=a.icon, version=a.version, out=a.out, target=a.target, control=a.control, local=a.local, pack=a.zip)
