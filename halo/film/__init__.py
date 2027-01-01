# Copyright (c) 2026 Lida
"""カメラ・表情・演出・動画。世界の座標（正面 −Y・本人の左 +X・上 +Z・m）。"""
from .camera import Shot, anchors, cameras, framing_lock, project, shot_frames, TYPES
from .dims import Limits, Marks, limits, marks
from .view import angles, correct, seen
from .measure import measure
from .face import apply, face_weights, frame_of, gaze, solve, turn_head
from .effects import (
    apply_deform, auto_stretch, clock, foreshorten, post, sample, smear_bones,
    smear_track, split, stretch, stretch_part, stretch_track, track,
    validate_smear, validate_stretch,
)
from .video import Captions, board, edit, preview, storyboard, write
