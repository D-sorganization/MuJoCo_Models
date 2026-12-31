# SPDX-License-Identifier: MIT
"""Configuration classes for MuJoCo exercise model builders."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mujoco_models.exceptions import ValidationError
from mujoco_models.shared.barbell import BarbellSpec
from mujoco_models.shared.body import BodyModelSpec
from mujoco_models.shared.contracts.preconditions import require_finite, require_shape


def validate_gravity(gravity: tuple[float, float, float]) -> None:
    """Require three finite real components, allowing any direction or zero."""
    try:
        vector = np.asarray(gravity)
    except (TypeError, ValueError) as exc:
        raise ValidationError("gravity must be a numeric 3-vector") from exc
    require_shape(vector, (3,), "gravity")
    if vector.dtype.kind not in "iuf":
        raise ValidationError("gravity must have real numeric components")
    require_finite(vector, "gravity")


@dataclass(frozen=True)
class ExerciseConfig:
    """Configuration common to all exercise models."""

    body_spec: BodyModelSpec = field(default_factory=BodyModelSpec)
    barbell_spec: BarbellSpec = field(default_factory=BarbellSpec.mens_olympic)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.80665)

    def __post_init__(self) -> None:
        validate_gravity(self.gravity)
