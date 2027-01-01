# Copyright (c) 2026 Lida
"""汎用剛体・当たり判定・物理シミュレーション基盤（ENG-30）。"""
from .shapes import (
    Box,
    Capsule,
    Contact,
    HeightField,
    MeshCollider,
    Plane,
    Shape,
    ShapeBounds,
    Sphere,
    collide,
    mat_to_quat,
    part_bounds,
    quat_conj,
    quat_from_axis_angle,
    quat_identity,
    quat_integrate,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_to_mat,
)
from .solver import DistanceJoint, Joint, Solver, SpringJoint
from .world import Body, RigidWorld, apply_to_part

__all__ = [
    "Shape", "Sphere", "Box", "Capsule", "Plane", "HeightField", "MeshCollider",
    "ShapeBounds", "Contact", "part_bounds", "collide",
    "quat_identity", "quat_normalize", "quat_conj", "quat_mul",
    "quat_rotate", "quat_to_mat", "mat_to_quat", "quat_from_axis_angle", "quat_integrate",
    "Joint", "SpringJoint", "DistanceJoint", "Solver",
    "Body", "RigidWorld", "apply_to_part",
]
