# SPDX-License-Identifier: MIT
"""Axial skeleton assembly: pelvis, torso, and head.

Builds the central body segments (pelvis with freejoint, torso with
lumbar joints, and head with neck hinge) that form the axial skeleton
of the musculoskeletal model.

Extracted from body_model.py to keep modules under the 300-line guideline.
"""

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 D-sorganization

from __future__ import annotations

import xml.etree.ElementTree as ET

from mujoco_models.shared.body.axes import joint_axis
from mujoco_models.shared.body.body_anthropometrics import (
    BodyModelSpec,
    _seg,
)
from mujoco_models.shared.body.segment_data import (
    LUMBAR_FLEX_MAX,
    LUMBAR_FLEX_MIN,
    LUMBAR_LATERAL_MAX,
    LUMBAR_LATERAL_MIN,
    LUMBAR_ROTATE_MAX,
    LUMBAR_ROTATE_MIN,
)
from mujoco_models.shared.utils.geometry import (
    rectangular_prism_inertia,
    sphere_inertia,
)
from mujoco_models.shared.utils.mjcf_helpers import (
    add_body,
    add_free_joint,
    add_hinge_joint,
)


def _box_inertia(
    mass: float, half_extents: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Convert MJCF box half-extents to full lengths in body-axis order."""
    x, y, z = half_extents
    return rectangular_prism_inertia(mass, 2 * x, 2 * y, 2 * z)


def _build_pelvis(
    worldbody: ET.Element,
    spec: BodyModelSpec,
    root_joint: str = "free",
) -> tuple[ET.Element, float, float]:
    """Add the pelvis body (with freejoint if root_joint is 'free') to worldbody.

    Returns (pelvis_body, p_len, p_rad) so callers can derive child offsets.
    """
    if root_joint not in ("free", "weld"):
        raise ValueError(
            f"unsupported root_joint: {root_joint!r}, expected 'free' or 'weld'"
        )
    p_mass, p_len, p_rad = _seg(spec, "pelvis")
    size = (p_rad, p_rad, p_len / 2.0)
    pelvis_body = add_body(
        worldbody,
        name="pelvis",
        pos=(0, 0, spec.pelvis_height),
        mass=p_mass,
        inertia_diag=_box_inertia(p_mass, size),
        geom_type="box",
        geom_size=size,
        geom_rgba="0.8 0.6 0.4 1",
    )
    if root_joint == "free":
        add_free_joint(pelvis_body, name="ground_pelvis")
    return pelvis_body, p_len, p_rad


def _build_torso(
    pelvis_body: ET.Element,
    spec: BodyModelSpec,
    p_len: float,
) -> tuple[ET.Element, float, float]:
    """Add torso (with lumbar joints) as child of pelvis.

    Returns (torso_body, t_len, t_rad) so callers can derive child offsets.
    """
    t_mass, t_len, t_rad = _seg(spec, "torso")
    mid_z = t_len / 2.0
    size = (t_rad * 0.8, t_rad, mid_z)
    torso_body = add_body(
        pelvis_body,
        name="torso",
        pos=(0, 0, p_len / 2.0),
        mass=t_mass,
        inertia_diag=_box_inertia(t_mass, size),
        geom_type="box",
        geom_size=size,
        geom_rgba="0.8 0.6 0.4 1",
        inertial_pos=(0.0, 0.0, mid_z),
        geom_pos=(0.0, 0.0, mid_z),
    )
    add_hinge_joint(
        torso_body,
        name="lumbar_flex",
        axis=joint_axis("lumbar_flex"),
        range_min=LUMBAR_FLEX_MIN,
        range_max=LUMBAR_FLEX_MAX,
    )
    add_hinge_joint(
        torso_body,
        name="lumbar_lateral",
        axis=joint_axis("lumbar_lateral"),
        range_min=LUMBAR_LATERAL_MIN,
        range_max=LUMBAR_LATERAL_MAX,
    )
    add_hinge_joint(
        torso_body,
        name="lumbar_rotate",
        axis=joint_axis("lumbar_rotate"),
        range_min=LUMBAR_ROTATE_MIN,
        range_max=LUMBAR_ROTATE_MAX,
    )
    return torso_body, t_len, t_rad


def _build_head(
    torso_body: ET.Element,
    spec: BodyModelSpec,
    t_len: float,
) -> ET.Element:
    """Add head (with neck hinge) as child of torso."""
    h_mass, h_len, h_rad = _seg(spec, "head")
    h_inertia = sphere_inertia(h_mass, h_rad)
    mid_z = h_len / 2.0
    head_body = add_body(
        torso_body,
        name="head",
        pos=(0, 0, t_len),
        mass=h_mass,
        inertia_diag=h_inertia,
        geom_type="sphere",
        geom_size=(h_rad,),
        geom_rgba="0.9 0.75 0.6 1",
        inertial_pos=(0.0, 0.0, mid_z),
        geom_pos=(0.0, 0.0, mid_z),
    )
    add_hinge_joint(
        head_body,
        name="neck_flex",
        axis=joint_axis("neck_flex"),
        range_min=-0.5236,
        range_max=0.5236,
    )
    return head_body


def build_axial_skeleton(
    worldbody: ET.Element,
    spec: BodyModelSpec,
    root_joint: str = "free",
) -> dict[str, ET.Element]:
    """Build pelvis, torso, and head -- the axial skeleton.

    Returns a dict of body-name to ET.Element for the three central
    segments.  The pelvis height is derived from anthropometric data
    via ``spec.pelvis_height``.
    """
    pelvis_body, p_len, _p_rad = _build_pelvis(worldbody, spec, root_joint=root_joint)
    torso_body, t_len, _t_rad = _build_torso(pelvis_body, spec, p_len)
    head_body = _build_head(torso_body, spec, t_len)
    return {"pelvis": pelvis_body, "torso": torso_body, "head": head_body}
