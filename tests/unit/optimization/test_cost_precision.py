# SPDX-License-Identifier: MIT
"""Numerical invariants for optimizer penalties."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mujoco_models.exceptions import ValidationError
from mujoco_models.optimization.costs import compute_balance_cost, compute_bar_path_cost
from mujoco_models.optimization.polygon_geometry import squared_distance_to_polygon


@pytest.mark.parametrize("size, delta", [(1.0, 1e-10), (1e-7, 1e-9), (1e100, 1e90)])
@pytest.mark.parametrize("reverse", [False, True])
def test_resolves_small_displacement_outside_edge(
    size: float, delta: float, reverse: bool
) -> None:
    polygon = np.array([[0, 0], [size, 0], [size, size], [0, size]])
    if reverse:
        polygon = polygon[::-1]
    com = np.array([size / 2, -delta, 1.0])
    expected = pytest.approx(delta**2, rel=1e-12, abs=0)
    assert squared_distance_to_polygon(com[:2], polygon) == expected
    assert compute_balance_cost(com, polygon) == expected


def test_rotated_edge_and_repeated_vertex() -> None:
    triangle = np.array([[0, 0], [1, 1], [1, 1], [0, 1]])
    delta = 2.0**-30
    com = np.array([0.5 + delta, 0.5 - delta, 2.0])
    expected = pytest.approx(2 * delta**2, rel=1e-12, abs=0)
    assert squared_distance_to_polygon(com[:2], triangle) == expected
    assert compute_balance_cost(com, triangle) == expected


@given(st.integers(-128, 127), st.integers(-128, 127))
def test_integer_path_cost_matches_unbounded_arithmetic(x: int, y: int) -> None:
    actual = np.array([[x, y, 0], [0, 0, 127]], dtype=np.int8)
    target = np.array([[y, x, 0], [0, 0, -128]], dtype=np.int8)
    # The first sample contributes two squared differences, the second zero.
    assert compute_bar_path_cost(actual, target) == (x - y) ** 2


def test_unsigned_difference_is_promoted_before_subtraction() -> None:
    actual = np.array([[0, 0, 0]], dtype=np.uint8)
    target = np.array([[200, 100, 0]], dtype=np.uint8)
    assert compute_bar_path_cost(actual, target) == 50_000


def test_empty_path_has_no_mean() -> None:
    empty = np.empty((0, 3))
    with pytest.raises(ValidationError, match="at least one"):
        compute_bar_path_cost(empty, empty)


@pytest.mark.parametrize("target", [np.full((1, 3), np.inf), np.full((1, 3), "n/a")])
def test_invalid_target_is_rejected_before_arithmetic(target: np.ndarray) -> None:
    with pytest.raises(ValidationError, match="non-finite"):
        compute_bar_path_cost(np.zeros((1, 3)), target)
