# Copyright (c) 2026 Lida
"""制作時の画像解析。登録時に cv2 や学習モデルを読まない。"""
from importlib import import_module
from pathlib import Path
import tempfile

TASKS = {"sweep":"sweep", "audit":"reference", "camera":"reference", "locate":"screen",
         "xray":"xray",
         "visibility":"compare", "collisions":"collisions", "reduce":"reduce", "align":"compare",
         "select":"editing", "variants":"editing", "hull":"shape",
         "trace":"shape", "project":"projection", "track":"screen", "regress":"screen"}


def register(add):
    p = add("vision", run, "設定画・編集・動画の制作支援（制作WikiのOpenCV制作支援）", False)
    p.add_argument("task", choices=TASKS)
    p.add_argument("job", type=Path, help="入力JSON。パスはJSON基準")
    p.add_argument("--out", type=Path, required=True, help="新規の出力フォルダ")


def run(args):
    # CPUの深度検査はOpenCVなしでも動く。従来の画像処理は同じ例外を扱う。
    if args.task == "xray":
        import json
        def read(path):
            return json.loads(path.read_text("utf-8-sig"))
        def save(path, data):
            path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
        image_errors = ()
    else:
        from .common import read, save
        import cv2
        image_errors = (cv2.error,)
    job = args.job.resolve()
    q = read(job)
    if not isinstance(q, dict):
        raise ValueError("入力はJSONオブジェクトです")
    dest = args.out.resolve()
    if dest.exists():
        raise ValueError(f"出力先は新規フォルダを指定してください {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        try:
            fn = getattr(import_module("." + TASKS[args.task], __name__), args.task)
            result = fn(q, job.parent, stage)
        except ModuleNotFoundError as e:
            raise ValueError(f"この命令には {e.name} が必要です") from e
        except image_errors + (IndexError, KeyError, TypeError, AttributeError, ZeroDivisionError, OverflowError) as e:
            raise ValueError(f"{args.task} の入力を確認してください {e}") from e
        report = dict(task=args.task, checked=False, quality="未確認", job=str(job), input=q) | result
        save(stage / "report.json", report)
        stage.rename(dest)
    return dict(report=str(dest / "report.json"), **{k:report[k] for k in
                ("checked","ok","summary","hold","quality") if k in report})
