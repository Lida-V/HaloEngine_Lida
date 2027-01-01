"""リダの直進試着GLBを真横から測る。専用出力の前方は世界の−Y。"""

import argparse
import json
from pathlib import Path

import numpy as np
from ..core.glb import Glb
from ..core.replay import Replay
from ..move.stride_stats import summarize


def measure(path):
    replay = Replay(path)
    glb = Glb(path)
    inv = glb.acc(glb.j["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    # スキニング行列から各関節の世界位置へ。GLBのZがこのカットの進行方向。
    world = replay.matrices @ np.linalg.inv(inv)

    def forward(name):
        return world[:, replay.bones.index(name), 2, 3]

    hip = (forward("UpperLeg.L") + forward("UpperLeg.R")) * 0.5
    chest = forward("Chest")
    replay.parts = {"靴": replay.parts["靴"]}
    joints, weights = replay.skin["靴"]
    dominant = joints[np.arange(len(weights)), weights.argmax(1)]
    boots = np.array([replay.vertices(i)["靴"] for i in range(replay.frames)])
    result = {}
    for side in ("L", "R"):
        mask = np.array([k.endswith("." + side) for k in replay.bones])[dominant]
        sole = boots[:, mask, 2].min(1)
        ankle = forward("Foot." + side)
        row = summarize(ankle.tolist(), hip.tolist(), sole.tolist(), chest.tolist())
        row["toe_peak_cm"] = float(100 * (hip * -1 - boots[:, mask, 1].min(1)).max())
        result[side] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="+")
    for path in parser.parse_args().file:
        print(path, json.dumps(measure(path), ensure_ascii=False, allow_nan=False))
