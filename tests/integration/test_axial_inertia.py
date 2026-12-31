# SPDX-License-Identifier: MIT
"""Check the axial skeleton against MuJoCo's independent box inertia calculation."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from mujoco_models.shared.body.axial_skeleton import build_axial_skeleton
from mujoco_models.shared.body.body_anthropometrics import BodyModelSpec
from mujoco_models.shared.body.segment_data import segment_properties

pytestmark = [pytest.mark.integration, pytest.mark.requires_mujoco]


@pytest.mark.parametrize("name, x_scale", [("pelvis", 1.0), ("torso", 0.8)])
@pytest.mark.parametrize("spec", [BodyModelSpec(), BodyModelSpec(65.0, 1.6)])
def test_box_inertia_matches_geometry(
    name: str, x_scale: float, spec: BodyModelSpec
) -> None:
    root = ET.Element("mujoco")
    bodies = build_axial_skeleton(ET.SubElement(root, "worldbody"), spec)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    mass, length, radius = segment_properties(spec.total_mass, spec.height, name)
    geom = model.geom(f"{name}_geom")
    body = model.body(name)
    np.testing.assert_allclose(geom.size, [x_scale * radius, radius, length / 2])
    np.testing.assert_allclose(body.ipos, geom.pos)
    assert body.mass[0] == pytest.approx(mass)

    # Let MuJoCo infer moments from the same box at the specified segment mass.
    segment = bodies[name]
    inertial = segment.find("inertial")
    box = segment.find("geom")
    assert inertial is not None and box is not None
    segment.remove(inertial)
    box.set("mass", str(mass))
    inferred = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # MJCF exports principal moments to six decimals.
    np.testing.assert_allclose(
        body.inertia, inferred.body(name).inertia, atol=5e-7, rtol=0
    )
