# Copyright (c) 2026 Lida
"""report._split から呼ばれる計算役。自分の番の姿勢と表情だけを計算して返す"""
import pickle, sys


def main(src, k, n, dst):
    from . import pose
    with open(src, "rb") as h: tp, rig, base, poses, jobs, lim = pickle.load(h)
    R = {}; k, n = int(k), int(n)
    if poses:
        skin = pose.Skin({a: t.part for a, t in tp.items()}, rig)
        if skin.A:
            secs = pose.sections(tp, skin, rig, sorted({j for p in poses for j in p.joints}))
            for i in range(k, len(poses), n): R["pose", i] = pose.run_pose(tp, rig, skin, secs, base, poses[i], lim)
    for i, j in list(enumerate(jobs))[n - 1 - k::n]: R["face", i] = pose.run_face(tp, base, lim, *j)
    with open(dst, "wb") as h: pickle.dump(R, h, protocol=5)


if __name__ == "__main__": main(*sys.argv[1:])
