# SPDX-License-Identifier: MIT
"""Cost functions for trajectory optimization in MuJoCo exercise models.

Implements balance and bar path cost evaluations for biomechanical movements.
"""

from __future__ import annotations

import math

import numpy as np

from mujoco_models.exceptions import ValidationError
from mujoco_models.optimization.polygon_geometry import squared_distance_to_polygon


def _validate_balance_inputs(
    com_position: np.ndarray,
    base_of_support: np.ndarray,
) -> None:
    """Validate inputs for balance cost computation.

    Args:
        com_position: Center of mass position, shape (3,).
        base_of_support: Convex polygon vertices, shape (n, 2).

    Raises:
        ValidationError: If inputs have invalid shapes or non-finite
            values.
    """
    # OPTIMIZATION: Inlined np.isfinite checks directly inside the validation guard
    # rather than delegating to a helper function, eliminating function call frame
    # overhead in tight optimization loops.
    try:
        x, y, z = com_position[0], com_position[1], com_position[2]
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValidationError("com_position contains non-finite values")
        if not np.isfinite(base_of_support).all():
            raise ValidationError("base_of_support contains non-finite values")
    except (TypeError, ValueError) as exc:
        raise ValidationError("Inputs contain non-finite values") from exc
    except IndexError:
        # Fallback to general shape validation if we can't unpack 3 elements
        pass

    if com_position.shape != (3,):
        msg = f"com_position must have shape (3,), got {com_position.shape}"
        raise ValidationError(msg)
    if base_of_support.ndim != 2 or base_of_support.shape[1] != 2:
        msg = f"base_of_support must have shape (n, 2), got {base_of_support.shape}"
        raise ValidationError(msg)
    if base_of_support.shape[0] < 3:
        msg = (
            f"base_of_support needs at least 3 vertices, got {base_of_support.shape[0]}"
        )
        raise ValidationError(msg)


def compute_balance_cost(
    com_position: np.ndarray,
    base_of_support: np.ndarray,
) -> float:
    """Penalize CoM projection outside the base of support polygon.

    Projects the center of mass onto the ground plane (x-y) and
    computes the squared distance to the nearest point inside the
    base of support polygon.

    Args:
        com_position: Center of mass position, shape (3,) as
            [x, y, z].
        base_of_support: Convex polygon vertices defining the base
            of support on the ground plane, shape (n_vertices, 2).

    Returns:
        Squared distance from CoM projection to the nearest polygon
        edge if outside, or 0.0 if inside.

    Raises:
        ValidationError: If inputs have invalid shapes or non-finite
            values.
    """
    _validate_balance_inputs(com_position, base_of_support)

    return squared_distance_to_polygon(
        com_position[:2], base_of_support, zero_inside=True
    )


def _validate_bar_path_inputs(
    bar_position: np.ndarray,
    target_path: np.ndarray,
) -> None:
    """Validate inputs for bar path cost computation.

    Args:
        bar_position: Actual bar positions over time,
            shape (n_timesteps, 3).
        target_path: Target bar positions over time,
            shape (n_timesteps, 3).

    Raises:
        ValidationError: If paths are empty, have mismatched shapes or non-finite
            values.
    """
    # OPTIMIZATION: Inlined np.isfinite checks directly inside the validation guard
    # rather than delegating to a helper function, eliminating function call frame
    # overhead in tight optimization loops.
    try:
        if not np.isfinite(bar_position).all():
            raise ValidationError("bar_position contains non-finite values")
        if not np.isfinite(target_path).all():
            raise ValidationError("target_path contains non-finite values")
    except TypeError as exc:
        raise ValidationError("Inputs contain non-finite values") from exc

    if bar_position.shape != target_path.shape:
        msg = (
            f"Shape mismatch: bar_position {bar_position.shape} "
            f"vs target_path {target_path.shape}"
        )
        raise ValidationError(msg)
    if bar_position.ndim != 2 or bar_position.shape[1] != 3:
        msg = f"bar_position must have shape (n, 3), got {bar_position.shape}"
        raise ValidationError(msg)
    if bar_position.shape[0] == 0:
        raise ValidationError("bar_position must contain at least one timestep")


def compute_bar_path_cost(
    bar_position: np.ndarray,
    target_path: np.ndarray,
) -> float:
    """Penalize deviation from optimal bar path.

    Computes the mean squared horizontal deviation between the
    actual bar trajectory and the target (typically vertical over
    mid-foot).

    Args:
        bar_position: Actual bar positions over time,
            shape (n_timesteps, 3).
        target_path: Target bar positions over time,
            shape (n_timesteps, 3).

    Returns:
        Mean squared deviation in the horizontal plane (x-y).

    Raises:
        ValidationError: If paths are empty, have mismatched shapes or non-finite
            values.
    """
    _validate_bar_path_inputs(bar_position, target_path)

    # Promote before subtraction so integer paths cannot wrap, even for
    # unsigned coordinates. Keep the horizontal dot products allocation-light.
    dx = np.subtract(bar_position[:, 0], target_path[:, 0], dtype=np.float64)
    dy = np.subtract(bar_position[:, 1], target_path[:, 1], dtype=np.float64)
    return float((dx @ dx + dy @ dy) / len(dx))
