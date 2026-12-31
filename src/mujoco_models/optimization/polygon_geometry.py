# SPDX-License-Identifier: MIT
"""2D polygon geometry helpers for balance cost computation.

Provides point-in-polygon tests and point-to-polygon distance
calculations used by the trajectory optimizer's balance cost function.
"""

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 D-sorganization

from __future__ import annotations

import math

import numpy as np

from mujoco_models.exceptions import ValidationError


def point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-casting test for point-in-polygon on the 2D plane.

    Args:
        point: 2D point, shape (2,).
        polygon: Convex polygon vertices, shape (n, 2).

    Returns:
        True if the point is inside the polygon.

    Raises:
        ValidationError: If point is not shape (2,) or polygon has
            fewer than 3 vertices.
    """
    if point.shape != (2,):
        raise ValidationError(f"point must have shape (2,), got {point.shape}")
    if len(polygon) < 3:
        n_vert = len(polygon)
        raise ValidationError(f"polygon must have at least 3 vertices, got {n_vert}")

    return _contains(float(point[0]), float(point[1]), polygon.tolist())


def _contains(px: float, py: float, poly_list: list[list[float]]) -> bool:
    """Ray casting with vertices shared by the boundary-distance calculation."""
    inside = False
    xj, yj = poly_list[-1]
    yj_gt_py = yj > py

    for xi, yi in poly_list:
        yi_gt_py = yi > py
        if yi_gt_py != yj_gt_py:
            x_intersect = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px < x_intersect:
                inside = not inside
        xj, yj = xi, yi
        yj_gt_py = yi_gt_py

    return inside


def squared_distance_to_polygon(
    point: np.ndarray, polygon: np.ndarray, *, zero_inside: bool = False
) -> float:
    """Minimum squared distance from a point to a polygon boundary.

    Args:
        point: 2D point, shape (2,).
        polygon: Polygon vertices, shape (n, 2).
        zero_inside: Treat the polygon interior as part of the target region.

    Returns:
        Squared distance to the nearest edge, or zero for inside points
        when ``zero_inside`` is set.
    """
    min_dist_sq = float("inf")
    px, py = float(point[0]), float(point[1])

    # OPTIMIZATION: Convert 2D NumPy array to nested list to avoid
    # expensive array indexing and C-API dispatch in tight Python loop.
    poly_list = polygon.tolist()
    if zero_inside and _contains(px, py, poly_list):
        return 0.0

    xj, yj = poly_list[-1]
    apx = px - xj
    apy = py - yj
    ap_sq = apx * apx + apy * apy

    for xi, yi in poly_list:
        bpx = px - xi
        bpy = py - yi
        abx = xi - xj
        aby = yi - yj

        bp_sq = bpx * bpx + bpy * bpy
        ab_sq = abx * abx + aby * aby
        dot = apx * abx + apy * aby
        if dot <= 0.0:  # Includes coincident endpoints.
            dist_sq = ap_sq
        elif dot >= ab_sq:
            dist_sq = bp_sq
        else:
            # Area divided by edge length gives perpendicular distance.
            # Subtracting two squared lengths loses small offsets near an edge.
            distance = (apx * aby - apy * abx) / math.sqrt(ab_sq)
            dist_sq = distance * distance

        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
        xj, yj = xi, yi
        apx, apy = bpx, bpy
        ap_sq = bp_sq
    return min_dist_sq
