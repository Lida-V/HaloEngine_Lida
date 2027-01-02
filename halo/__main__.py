# Copyright (c) 2026 Lida
import sys


def dispatch(argv):
    from . import license as _license
    _license.notify_startup(argv)
    # 依存パッケージ未導入でも初回機能一覧だけは即座に返す
    _bare = []
    _skip_next = False
    for _tok in argv:
        if _skip_next:
            _skip_next = False
            continue
        if _tok == "--lang":
            _skip_next = True
            continue
        if _tok.startswith("--lang="):
            continue
        _bare.append(_tok)
    if _bare[:1] in (["capabilities"], ["features"]):
        from . import capabilities as _cap
        _sub = _bare[0]
        _fwd = list(argv)
        _idx = _fwd.index(_sub)
        _fwd.pop(_idx)
        return _cap.main(_fwd)
    if argv[:1]==["sweat"]:
        from .sweat.__main__ import main
        return main(argv[1:])
    if argv[:1]==["produce"]:
        import re
        i = 3 if argv[2:3]==["--find"] else 2
        text = argv[i] if len(argv)>i else ""
        body_physics = re.fullmatch(
            r"(?:頬|二の腕|太もも|腹部|胸|お尻)(?:と(?:頬|二の腕|太もも|腹部|胸|お尻))*の"
            r"(?:揺れ|接触|弾力|押し込み)(?:だけ|のみ)?(?:[、を ]*(?:弱め|弱く|強め|強く|控えめ|[0-9.]+mm))?[。]?",text)
        if "--physics" in argv[1:] or text.startswith(("物理演算","人物物理","actor.physics")) or body_physics:
            from .production.soft_settings import command
            return command(argv[1:])
        if any(x.split("=",1)[0] in ("--intent","--revise","--feedback") for x in argv[1:]):
            from .film_review.__main__ import main
            try:
                return main(argv[1:])
            except (ValueError,OSError) as exc:
                print(str(exc),file=sys.stderr)
                return 2
        if argv[1:] in (["--help"],["-h"]):
            from . import i18n as _i18n
            if _i18n.is_zh():
                print("人物物理　produce 作品 「物理演算 頬と二の腕の接触だけ、弱め」 [--ai] (--plan | --apply | --out 输出目录)")
                print("演出评估与重制　produce 作品 --request 需求.json --intent 演出 --improve --out 输出目录")
                print("  --cue greeting 比较微笑、点头、右手与重心的问候动作")
                print("  produce 初稿 (--revise 修改指令 | --feedback 反馈.json) (--plan | --out 输出目录)")
            elif _i18n.is_en():
                print("Actor physics: produce <project> <instruction> [--ai] (--plan | --apply | --out <new_dir>)")
                print("Film review & revise: produce <project> --request req.json --intent ... --improve --out <new_dir>")
                print("  --cue greeting compares smile, bow, right hand, and COM greeting")
                print("  produce <draft> (--revise <note> | --feedback feedback.json) (--plan | --out <new_dir>)")
            else:
                print("人物物理　produce 作品 「物理演算 頬と二の腕の接触だけ、弱め」 [--ai] (--plan | --apply | --out 新規先)")
                print("演出評価と再制作　produce 作品 --request 依頼.json --intent 演出 --improve --out 新規先")
                print("  --cue greeting で笑顔・会釈・右手・重心の挨拶を比較")
                print("  produce 初稿 (--revise 修正指示 | --feedback 回答.json) (--plan | --out 新規先)")
    from .cli import main
    return main(argv)


try:
    raise SystemExit(dispatch(sys.argv[1:]))
except ModuleNotFoundError as exc:
    # 新規環境ではコマンド登録時の import で止まり、doctor にも到達できない。
    # エンジン内部や導入済みパッケージ内のエラーは隠さない。
    import importlib.util
    import json
    import shutil

    required = {"numpy": "numpy", "scipy": "scipy", "PIL": "Pillow"}
    if exc.name not in required or importlib.util.find_spec(exc.name) is not None:
        raise
    from . import __version__, doctor

    missing = [dist for mod, dist in required.items() if importlib.util.find_spec(mod) is None]
    packages = " ".join(missing)
    if importlib.util.find_spec("pip") is not None:
        how = doctor.PIP + packages
    elif shutil.which("uv"):
        how = f'uv pip install --python "{sys.executable}" {packages}'
    elif importlib.util.find_spec("ensurepip") is not None:
        how = f'"{sys.executable}" -m ensurepip\n' + doctor.PIP + packages
    else:
        how = "pip 付きの Python 環境を用意して次を実行してください。python -m pip install " + packages
    sys.stdout.reconfigure(encoding="utf8")
    print(json.dumps(dict(ok=False, engine=__version__, executed=False, checked=False,
                          scope="none", quality="未確認", state="missing", missing=missing,
                          error="起動に必要な " + "・".join(missing) + " がありません",
                          how=how), ensure_ascii=False, indent=1))
    raise SystemExit(1) from None
