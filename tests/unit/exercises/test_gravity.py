# SPDX-License-Identifier: MIT
"""Gravity contracts on both routes to exercise MJCF."""

import math
import xml.etree.ElementTree as ET
from typing import cast

import mujoco
import numpy as np
import pytest

from mujoco_models.exceptions import ValidationError
from mujoco_models.exercises.config import ExerciseConfig
from mujoco_models.exercises.model_scaffold import create_root_element

Vector = tuple[float, float, float]


@pytest.mark.parametrize(
    "value",
    [
        (),
        (1, 2),
        (0, 0, -9.81, 1),
        (math.nan, 0, 0),
        (0, math.inf, 0),
        (0, 0, -math.inf),
        ("0", "0", "-9.81"),
        ((1, 2), 3, 4),
        np.zeros((3, 1)),
    ],
)
@pytest.mark.parametrize("entry", ["config", "scaffold"])
def test_invalid_gravity_raises_domain_error(value: object, entry: str) -> None:
    gravity = cast(Vector, value)
    with pytest.raises(ValidationError, match="gravity"):
        if entry == "config":
            ExerciseConfig(gravity=gravity)
        else:
            create_root_element("example", gravity)


@pytest.mark.integration
@pytest.mark.requires_mujoco
@pytest.mark.parametrize("gravity", [(0, 0, 0), (1.5, -2.75, -3.0), (0.0, 0.0, -1.62)])
def test_compiled_model_uses_all_three_components(gravity: Vector) -> None:
    config = ExerciseConfig(gravity=gravity)
    root = create_root_element("example", config.gravity)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    np.testing.assert_allclose(model.opt.gravity, gravity)


def test_default_gravity_has_stable_mjcf_representation() -> None:
    root = create_root_element("example", ExerciseConfig().gravity)
    option = root.find("option")
    assert option is not None
    assert option.get("gravity") == "0.000000 0.000000 -9.806650"
