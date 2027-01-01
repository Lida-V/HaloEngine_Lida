"""CAD品質監査・独立拡張モジュール（NS09 双方向偏差・薄肉部検出）。"""
from .deviation import (
    LIMITS,
    audit_occt_samples,
    audit_surface_mesh,
    evaluate_limits,
    point_to_mesh_distances,
    point_to_surface_distances,
    sample_mesh_points,
    sample_surface_uv,
)
from .thinwall import analyze_thinwall

__all__ = [
    "LIMITS",
    "audit_occt_samples",
    "audit_surface_mesh",
    "evaluate_limits",
    "point_to_mesh_distances",
    "point_to_surface_distances",
    "sample_mesh_points",
    "sample_surface_uv",
    "analyze_thinwall",
]
