# Copyright (c) 2027 Lida
"""Inverse projection of the available perspective image. No extra field of view."""
import math
import numpy as np

TYPES = ("normal", "fisheye", "circular", "stereographic", "cylindrical")


def project(image, kind, lens):
    if kind == "normal":
        return image
    if kind not in TYPES:
        raise ValueError("Unknown projection")
    from scipy.ndimage import map_coordinates
    h, w = image.shape[:2]
    cx, cy = (w-1)/2, (h-1)/2
    focal = h * float(lens) / 27
    x = np.arange(w, dtype=np.float32)[None, :] - cx
    circular = kind == "circular"
    radius = max(.5, min(cx, cy) if circular else math.hypot(cx, cy))
    half = math.atan(radius / focal)
    result = np.empty_like(image)
    # Bound working memory on large exports and animated focal lengths.
    for top in range(0, h, 192):
        dst = result[top:top+192]
        y = np.arange(top, top+len(dst), dtype=np.float32)[:, None] - cy
        if kind == "cylindrical":
            angle = math.atan(cx / focal)
            theta = x * (angle / max(cx, .5))
            u = np.broadcast_to(focal * np.tan(theta), dst.shape[:2])
            v = y * math.cos(angle) / np.cos(theta)
        else:
            r = np.hypot(x, y)
            fraction = np.minimum(r / radius, 1)
            theta = (2 * np.arctan(fraction * math.tan(half/2))
                     if kind == "stereographic" else fraction * half)
            scale = focal * np.tan(theta) / np.maximum(r, 1e-6)
            u, v = x * scale, y * scale
        coords = np.stack([v + cy, u + cx])
        for channel in range(image.shape[2]):
            map_coordinates(image[..., channel], coords, output=dst[..., channel],
                            order=1, mode="nearest", prefilter=False)
        if circular:
            dst[r > radius] = 0
    return result
