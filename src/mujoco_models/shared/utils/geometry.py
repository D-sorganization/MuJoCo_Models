# SPDX-License-Identifier: MIT
"""Geometry and inertia computation utilities.

DRY: Inertia formulas for cylinders, rectangular prisms, and composite
bodies are defined once here and reused by barbell + body builders.

MuJoCo convention: Z-up, gravity = (0, 0, -9.80665).
Cylinder axis aligned with Z-axis (MuJoCo default for capsule/cylinder).
"""

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 D-sorganization

from __future__ import annotations

import logging
import math

import numpy as np

from mujoco_models.exceptions import ValidationError
from mujoco_models.shared.contracts.postconditions import (
    ensure_positive_definite_inertia,
)
from mujoco_models.shared.contracts.preconditions import (
    require_positive,
    require_shape,
)

logger = logging.getLogger(__name__)


def cylinder_inertia(
    mass: float, radius: float, length: float
) -> tuple[float, float, float]:
    """Compute principal inertias (Ixx, Iyy, Izz) for a solid cylinder.

    The cylinder axis is aligned with the Z-axis (MuJoCo convention).

    Returns (Ixx, Iyy, Izz) where Izz is the axial moment.
    """
    require_positive(mass, "mass")
    require_positive(radius, "radius")
    require_positive(length, "length")

    # Axial (about Z)
    r2 = radius * radius
    izz = 0.5 * mass * r2
    # Transverse (about X and Y)
    ixx = iyy = (1.0 / 12.0) * mass * (3.0 * r2 + length * length)

    ensure_positive_definite_inertia(ixx, iyy, izz, "cylinder")
    return (ixx, iyy, izz)


def hollow_cylinder_inertia(
    mass: float,
    inner_radius: float,
    outer_radius: float,
    length: float,
) -> tuple[float, float, float]:
    """Inertia tensor for a hollow cylinder with axis along Z.

    Returns (ixx, iyy, izz) where izz is axial moment, ixx=iyy are transverse.

    Args:
        mass: Total mass in kg
        inner_radius: Inner bore radius in metres
        outer_radius: Outer radius in metres
        length: Length in metres
    """
    require_positive(mass, "mass")
    require_positive(inner_radius, "inner_radius")
    require_positive(outer_radius, "outer_radius")
    require_positive(length, "length")
    if inner_radius >= outer_radius:
        raise ValidationError(
            f"inner_radius ({inner_radius:.4f}) must be less than "
            f"outer_radius ({outer_radius:.4f})"
        )
    r_sq_sum = inner_radius * inner_radius + outer_radius * outer_radius
    izz = 0.5 * mass * r_sq_sum  # axial
    ixx = iyy = (1.0 / 12.0) * mass * (3.0 * r_sq_sum + length * length)  # transverse

    ensure_positive_definite_inertia(ixx, iyy, izz, "hollow_cylinder")
    return ixx, iyy, izz


def rectangular_prism_inertia(
    mass: float, width: float, height: float, depth: float
) -> tuple[float, float, float]:
    """Compute principal inertias for a rectangular prism (box).

    width = X, height = Y, depth = Z in the body frame.
    """
    require_positive(mass, "mass")
    require_positive(width, "width")
    require_positive(height, "height")
    require_positive(depth, "depth")

    w2 = width * width
    h2 = height * height
    d2 = depth * depth
    m_12 = mass / 12.0
    ixx = m_12 * (h2 + d2)
    iyy = m_12 * (w2 + d2)
    izz = m_12 * (w2 + h2)

    ensure_positive_definite_inertia(ixx, iyy, izz, "rectangular_prism")
    return (ixx, iyy, izz)


def capsule_inertia(
    mass: float, radius: float, length: float
) -> tuple[float, float, float]:
    """Compute principal inertias (Ixx, Iyy, Izz) for a solid capsule.

    The capsule axis is aligned with the Z-axis (MuJoCo convention).
    length is the length of the cylinder part.
    """
    require_positive(mass, "mass")
    require_positive(radius, "radius")
    require_positive(length, "length")

    r2 = radius * radius
    v_cyl = math.pi * r2 * length
    v_sph = (4.0 / 3.0) * math.pi * r2 * radius
    v_total = v_cyl + v_sph

    m_cyl = mass * (v_cyl / v_total)
    m_sph = mass * (v_sph / v_total)

    izz = r2 * (0.5 * m_cyl + 0.4 * m_sph)
    ixx_cyl = m_cyl * (3.0 * r2 + length * length) / 12.0
    # Each hemisphere's centre of mass sits 3r/8 beyond its base plane
    # (z = +/-length/2 from the capsule centre), so transferring its
    # transverse moment to the capsule centre adds m_h*(L^2/4 + 3rL/8)
    # per hemisphere; combined over both endcaps (mass m_sph) the extra
    # term beyond the base-plane offset is m_sph * 3*r*length/8.
    ixx_sph = m_sph * (0.4 * r2 + (length * 0.5) ** 2 + 3.0 * radius * length / 8.0)

    ixx = iyy = ixx_cyl + ixx_sph
    ensure_positive_definite_inertia(ixx, iyy, izz, "capsule")
    return (ixx, iyy, izz)


def sphere_inertia(mass: float, radius: float) -> tuple[float, float, float]:
    """Compute principal inertias for a solid sphere (uniform in all axes)."""
    require_positive(mass, "mass")
    require_positive(radius, "radius")

    i = 0.4 * mass * (radius * radius)
    ensure_positive_definite_inertia(i, i, i, "sphere")
    return (i, i, i)


def parallel_axis_shift(
    mass: float,
    inertia: tuple[float, float, float],
    displacement: np.ndarray,
) -> tuple[float, float, float]:
    """Shift inertia from center-of-mass to a parallel axis.

    Uses the parallel axis theorem: I' = I + m*(d^2*E - d*d^T)
    where d is the displacement vector and E is identity.

    Parameters
    ----------
    mass : float
        Body mass (kg).
    inertia : tuple
        (Ixx, Iyy, Izz) about the center of mass.
    displacement : ndarray
        3-vector from CoM to new origin (meters).

    Returns
    -------
    tuple of (Ixx', Iyy', Izz') about the new origin.
    """
    require_positive(mass, "mass")

    # ⚡ Bolt Optimization: Fast path to avoid np.asarray overhead for 1D iterables
    if isinstance(displacement, str):
        # Strings are technically iterable, but shouldn't be silently parsed into floats
        raise TypeError("displacement must not be a string")

    try:
        # Strict unpacking to ensure exactly 3 elements
        dx, dy, dz = displacement
        dx, dy, dz = float(dx), float(dy), float(dz)
    except (TypeError, ValueError):
        d = np.asarray(displacement, dtype=float)
        require_shape(d, (3,), "displacement")
        dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
    # OPTIMIZATION: Replaced np.dot with unrolled scalar math for small 3D vectors
    # to avoid function dispatch overhead.
    d_sq = dx * dx + dy * dy + dz * dz

    ixx = inertia[0] + mass * (d_sq - dx * dx)
    iyy = inertia[1] + mass * (d_sq - dy * dy)
    izz = inertia[2] + mass * (d_sq - dz * dz)

    return (ixx, iyy, izz)


def rotation_matrix_x(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix about the X axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rotation_matrix_y(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix about the Y axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rotation_matrix_z(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix about the Z axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
