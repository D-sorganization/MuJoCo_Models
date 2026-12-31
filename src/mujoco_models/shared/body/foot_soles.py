# SPDX-License-Identifier: MIT
# Copyright (c) 2026 D-sorganization
"""Flat-sole geometry checks for the foot-seating equilibrium solve (#529).

Split out of ``foot_seating`` so that module stays within the 300-line
budget; the checks themselves are unchanged.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

# Parity standard tolerance for a segment axis angle (axis_angle_abs_rad);
# a sole whose normal tilts more than this is not flat on the floor (#529).
MAX_SOLE_TILT_RAD = 0.01


def sole_depths(
    model: mujoco.MjModel, data: mujoco.MjData, geom_ids: list[int]
) -> list[float]:
    """Return each foot sole's deepest penetration below z=0, per geom."""
    depths = []
    for gid in geom_ids:
        rot = data.geom_xmat[gid].reshape(3, 3)
        low = data.geom_xpos[gid][2] - np.abs(rot[2]) @ model.geom_size[gid]
        depths.append(-float(low))
    return depths


def sole_depth(
    model: mujoco.MjModel, data: mujoco.MjData, geom_ids: list[int]
) -> float:
    """Return the deepest sole penetration below z=0 (positive = into the floor)."""
    return max(sole_depths(model, data, geom_ids))


def require_flat_soles(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_ids: list[int],
    expected_depth: float | None = None,
) -> None:
    """Enforce the flat-sole contract at the current pose.

    Translating the whole model moves even a tilted sole's deepest point by
    exactly the requested amount, so a depth-only check cannot detect tilt
    (#529).  Each sole normal must therefore be vertical within the parity
    tilt tolerance (yaw about the vertical is flat and passes), and when
    *expected_depth* is given every sole must sit at that depth, not merely
    the deepest one.
    """
    for gid in geom_ids:
        rot = data.geom_xmat[gid].reshape(3, 3)
        tilt = math.acos(min(1.0, max(-1.0, float(rot[2, 2]))))
        if tilt > MAX_SOLE_TILT_RAD:
            raise ValueError(
                "foot contact boxes are not flat at the keyframe: "
                f"sole tilt {tilt:.4f} rad exceeds {MAX_SOLE_TILT_RAD} rad"
            )
    if expected_depth is not None:
        for depth in sole_depths(model, data, geom_ids):
            if abs(depth - expected_depth) > 1e-7:
                raise ValueError("foot contact boxes are not flat at the keyframe")
