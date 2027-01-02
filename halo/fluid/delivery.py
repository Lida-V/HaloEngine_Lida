"""演技の衝突面・計算ライブラリ・中間格子を含めずに再生用データを渡す。"""
from pathlib import Path
import json
import shutil

from . import River
from .bake import digest, inputs


def export(river, out):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"water").mkdir()
    for name in ("scene.json","ground.npz"):
        shutil.copyfile(river.folder/name,out/name)
        if digest(out/name)!=river.info["inputs"][name]:
            raise ValueError(name)
    hashes = {}
    prefix = "j" if river.scene.get("fine") else "w"
    for i in range(river.last+1):
        river.frame(i)
        name = f"{prefix}_{i:04}.npz"
        dst = out/"water"/name
        shutil.copyfile(river.folder/"water"/name,dst)
        hashes[name] = digest(dst)
        if hashes[name]!=river.info["frames"][name]:
            raise ValueError(name)
    manifest = dict(version=1,inputs=inputs(out),frames=hashes,prefix=prefix,
                    seconds=river.info.get("seconds",0),playback=True)
    temp = out/"bake.tmp"
    temp.write_text(json.dumps(manifest,indent=2))
    temp.rename(out/"bake.json")
    return River(out)
