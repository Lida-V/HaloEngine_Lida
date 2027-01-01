# Copyright (c) 2026 Lida
"""人物の組み立てで使うコードの解析済みデータ。再生成は python -m halo.core.anatomy_bank。"""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile
import zlib

from . import anatomy

BANK = Path(__file__).with_name("anatomy.zip")


def _key(text):
    # ASTは改行の違いを無視する。ファイル全体の印は読み出し時に元の改行で付け直す。
    source = text.replace("\r\n","\n").encode("utf8")
    return f"{sys.implementation.cache_tag}/{anatomy.VERSION}/{hashlib.sha256(source).hexdigest()}"


@lru_cache(maxsize=1)
def _archive(path):
    # ファイルを開いたままにしない。未同梱の環境で毎回開き直すのも避ける。
    try:
        return zipfile.ZipFile(io.BytesIO(path.read_bytes()))
    except (OSError,ValueError,zipfile.BadZipFile,zipfile.LargeZipFile):
        return None


def lookup(text):
    """版と中身の両方が一致したときだけ使用。欠落や破損時は通常の解析に戻す。"""
    archive = _archive(BANK)
    if archive is None: return None
    try:
        info = archive.getinfo(_key(text))
        if info.file_size > 2**20: return None
        result = json.loads(archive.read(info))
        if not isinstance(result,dict) or "" not in result: return None
        if any(not isinstance(row,list) or len(row)!=4 or not isinstance(row[0],str)
               or not isinstance(row[1],list) or not isinstance(row[2],list)
               for row in result.values()): return None
        result[anatomy.ALL] = [anatomy._mark(text),[],[],""]
        return result
    except (KeyError,ValueError,OSError,EOFError,RuntimeError,zipfile.BadZipFile,zlib.error):
        return None


def build():
    root = BANK.parents[1]
    files = [root/f"{n}.py" for n in ("person","edit","carry")]
    for sub in ("core","body","make","deco","sew","hair","mesh","bends","quality","shade","modeling","move","face","film","expressions"):
        files.extend(sorted((root/sub).glob("*.py")))
    with tempfile.TemporaryDirectory(dir=BANK.parent) as folder:
        out = Path(folder)/BANK.name
        seen = set()
        with zipfile.ZipFile(out,"w") as archive:
            for path in files:
                text = path.read_bytes().decode("utf8").replace("\r\n","\n")
                key = _key(text)
                if key in seen: continue
                seen.add(key)
                result = anatomy.read(text)
                del result[anatomy.ALL]
                payload = json.dumps(result,ensure_ascii=False,separators=(",",":")).encode()
                info = zipfile.ZipInfo(key)
                info.create_system = 3
                archive.writestr(info,payload,compress_type=zipfile.ZIP_DEFLATED)
        out.replace(BANK)


if __name__=="__main__":
    build()
