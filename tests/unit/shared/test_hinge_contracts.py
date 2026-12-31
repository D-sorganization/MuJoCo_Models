# SPDX-License-Identifier: MIT
"""Hinge contracts at the boundary between numerical inputs and MJCF."""

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
from numpy.typing import ArrayLike

from mujoco_models.exceptions import ValidationError
from mujoco_models.shared.contracts.preconditions import require_unit_vector
from mujoco_models.shared.utils.mjcf_helpers import add_hinge_joint


@pytest.mark.parametrize(
    "axis", [(math.nan, 0, 0), [0, math.inf, 0], np.array([1, 0, math.nan])]
)
def test_nonfinite_components_are_not_unit_vectors(axis: ArrayLike) -> None:
    with pytest.raises(ValidationError, match="axis"):
        require_unit_vector(axis, "axis")


@pytest.mark.parametrize("axis", ["100", (1, 0, 0, 0), [[1, 0, 0]], ["x", 0, 0]])
def test_axis_must_be_a_numeric_three_vector(axis: ArrayLike) -> None:
    with pytest.raises(ValidationError, match="axis"):
        require_unit_vector(axis, "axis")


@pytest.mark.parametrize("tol", [-1.0, math.inf, math.nan])
def test_vector_tolerance_must_be_finite_and_nonnegative(tol: float) -> None:
    with pytest.raises(ValidationError, match="tol"):
        require_unit_vector((1, 0, 0), "axis", tol=tol)


def test_zero_tolerance_requires_exact_unit_length() -> None:
    require_unit_vector((0, 0, -1), "axis", tol=0)
    with pytest.raises(ValidationError, match="axis"):
        require_unit_vector((0, 0, 1.0000001), "axis", tol=0)


@pytest.mark.parametrize("axis", [(0, 0, 0), (0, 2, 0), (0, 0, math.nan)])
def test_invalid_axis_leaves_parent_unchanged(axis: tuple[float, float, float]) -> None:
    body = ET.fromstring('<body><geom name="existing"/></body>')
    before = ET.tostring(body)
    with pytest.raises(ValidationError, match="axis"):
        add_hinge_joint(body, name="joint", axis=axis)
    assert ET.tostring(body) == before


@pytest.mark.parametrize(
    "lower, upper",
    [(0, 0), (1, -1), (-math.inf, 0), (0, math.inf), (math.nan, 1), (-1, math.nan)],
)
def test_invalid_limits_do_not_append_joint(lower: float, upper: float) -> None:
    body = ET.Element("body")
    with pytest.raises(ValidationError, match="range"):
        add_hinge_joint(body, name="joint", range_min=lower, range_max=upper)
    assert len(body) == 0


@pytest.mark.integration
@pytest.mark.requires_mujoco
@pytest.mark.parametrize("limits", [(0.00001, 0.00002), (-0.00001, 0.00001)])
def test_narrow_hinge_limits_survive_mjcf_round_trip(
    limits: tuple[float, float],
) -> None:
    root = ET.fromstring(
        '<mujoco><compiler angle="radian"/><worldbody><body>'
        '<geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    body = root.find("worldbody/body")
    assert body is not None
    add_hinge_joint(body, name="hinge", range_min=limits[0], range_max=limits[1])
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    np.testing.assert_allclose(model.joint("hinge").range, limits)
