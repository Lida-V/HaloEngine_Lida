"""制作用の網目。表示・作品・DLLには依存しない。座標と長さはm。"""
from .mesh import Mesh
from .history import Surface, History
from .refine import split_edges
from .subdivide import split_quads, pair_triangles
from .weights import skin_weights
from .triangulate import polygon_normal, project_2d, validate_polygon, triangulate_polygon
from .bounds import (
    enclosing_circle_2d,
    mesh_footprint_2d,
    combined_footprint_2d,
    update_object_circle,
)
from .lod import (
    validate_lod_spec,
    select_lod_level,
    blend_factor,
    LODController,
    MultiDistanceLOD,
)
from .rebind import rebind_ids, rebind_steps
from .seam import merge_seam, bevel_seam
from .zones import (
    validate_zones_spec,
    build_zones,
    resolve_zone,
    has_zone_fields,
    validate_zone_steps,
    checked_zone_steps,
    expand_zone_steps,
    check_zone_isolation,
)
from .region_select import (
    validate_region_spec,
    select_region_vertices,
    select_region_faces,
    apply_region_move,
)
from .third_contact import (
    mesh_contacts,
    audit_third_party,
    audit_third_party_frames,
    guard_move_against_third,
)

__all__ = [
    "Mesh",
    "split_edges",
    "skin_weights",
    "Surface",
    "History",
    "polygon_normal",
    "project_2d",
    "validate_polygon",
    "triangulate_polygon",
    "enclosing_circle_2d",
    "mesh_footprint_2d",
    "combined_footprint_2d",
    "update_object_circle",
    "validate_lod_spec",
    "select_lod_level",
    "blend_factor",
    "LODController",
    "MultiDistanceLOD",
    "rebind_ids",
    "rebind_steps",
    "merge_seam",
    "bevel_seam",
    "validate_zones_spec",
    "build_zones",
    "resolve_zone",
    "has_zone_fields",
    "validate_zone_steps",
    "checked_zone_steps",
    "expand_zone_steps",
    "check_zone_isolation",
    "validate_region_spec",
    "select_region_vertices",
    "select_region_faces",
    "apply_region_move",
    "mesh_contacts",
    "audit_third_party",
    "audit_third_party_frames",
    "guard_move_against_third",
]
