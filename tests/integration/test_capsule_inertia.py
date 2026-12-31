# SPDX-License-Identifier: MIT
"""Capsule limb inertia matches MuJoCo geom-inferred inertia (#517)."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from mujoco_models.shared.body.body_helpers import add_bilateral_limb
from mujoco_models.shared.utils.geometry import capsule_inertia

pytestmark = [pytest.mark.integration, pytest.mark.requires_mujoco]


def test_bilateral_limb_matches_mujoco_capsule() -> None:
    mass, radius, length = 5.0, 0.1, 0.5
    root = ET.Element("mujoco")
    world = ET.SubElement(root, "worldbody")
    parent = ET.SubElement(world, "body", {"name": "pelvis", "pos": "0 0 1"})
    created = add_bilateral_limb(
        {"pelvis": parent},
        mass=mass,
        length=length,
        radius=radius,
        seg_name="shank",
        parent_name="pelvis",
        parent_offset_z=0.0,
        parent_lateral=0.1,
        coord_prefix="knee",
        range_min=-2.0,
        range_max=0.0,
    )
    assert set(created) == {"shank_l", "shank_r"}
    expected = np.array(capsule_inertia(mass, radius, length))
    # MJCF rounds principal moments; MuJoCo reference for this capsule.
    assert expected[0] == pytest.approx(0.1818421053, rel=1e-9)

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    left = model.body("shank_l")
    right = model.body("shank_r")
    np.testing.assert_allclose(left.inertia, right.inertia, atol=5e-7, rtol=0)
    np.testing.assert_allclose(left.inertia, expected, atol=5e-7, rtol=0)
    assert left.mass[0] == pytest.approx(mass)
    assert right.mass[0] == pytest.approx(mass)
