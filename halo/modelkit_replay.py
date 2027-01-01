# Copyright (c) 2026 Lida
"""本体用。MC36の設計・GLBを共通Partで渡す。圧縮と動作補間は制作机と同じ。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .kit.preview import Preview
from .modelkit import open_design, produce


class ModelReplay:
    """timesに全キー時刻を保持。fps指定でコマ列にし、秒指定では補間を直接評価する。"""
    def __init__(self, path, clip=0, fps=None,scene=None,compat=False):
        if compat:
            from .modelkit_uv import convert
        else:
            from .modelkit_direct import convert
        path = Path(path)
        spec, self.notes = open_design(path)
        with TemporaryDirectory() as folder:
            out = Path(folder)/"preview.glb"
            produce(spec,path.parent,out)
            self.preview = view = Preview(out,scene)
        names = list(view.clips)
        if type(clip) is int:
            if not 0<=clip<max(len(names),1):
                raise ValueError("動作番号が範囲外です")
            clip = names[clip] if names else None
        if clip is not None and clip not in names:
            raise ValueError("動作名を確認してください")
        self.clip = clip
        self.times = view.times.get(clip,np.array([0.])).astype(float)
        if fps is not None:
            if not np.isfinite(fps) or fps<=0 or fps*self.times[-1]>1e7:
                raise ValueError("再生速度・コマ数が範囲外です")
            end = self.times[-1]
            times = np.arange(int(np.ceil(end*fps)))/fps
            self.times = np.append(times[times<end-1e-8],end)
        self.frames = len(self.times)
        self.bones = list(spec.get("bones",{}))
        self.parts, self.remap = {}, {}
        j = view.g.j
        rest = view.pose()
        for node,(attrs,_) in view.parts.items():
            mesh = j["meshes"][view.nodes[node]["mesh"]]
            name = mesh.get("name")
            self.parts[name],self.remap[name] = convert(view,mesh,attrs,rest[name],self.notes)

    def at(self, seconds):
        return self.preview.pose(self.clip,seconds)

    def vertices(self, frame):
        if not 0<=frame<self.frames:
            raise IndexError(frame)
        return self.at(self.times[frame])

    def show(self, renderer, frame):
        pose = self.vertices(frame)
        for name, points in pose.items():
            ids = self.remap[name]
            part = self.parts[name]
            if hasattr(part,"model_uv") and name in pose.normals:
                part.model_normals = pose.normals[name][ids]
            renderer.add(part,V=points if ids is None else points[ids])
