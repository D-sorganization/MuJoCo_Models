# SPDX-License-Identifier: MIT
"""Compare forward rollouts with direct MuJoCo integration."""

import mujoco
import numpy as np
import pytest

from mujoco_models.controllers import PDGravityController, simulate_rollout
from mujoco_models.exceptions import ValidationError

pytestmark = [pytest.mark.integration, pytest.mark.requires_mujoco]


def _slider(dt: float = 0.002) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        f"""<mujoco>
        <option timestep="{dt}" gravity="0 0 -10"/>
        <worldbody><body name="pelvis" pos="0 0 1">
          <joint name="height" type="slide" axis="0 0 1"/>
          <geom type="sphere" size=".1" mass="1"/>
        </body></worldbody>
        <actuator><position joint="height" kp="20"/></actuator>
        </mujoco>"""
    )


class _ZeroControl(PDGravityController):
    """Record controller inputs while letting gravity move the slider."""

    def __init__(self) -> None:
        super().__init__()
        self.targets: list[float] = []

    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, target_qpos: np.ndarray
    ) -> np.ndarray:
        self.targets.append(float(target_qpos[0]))
        return np.zeros(model.nu)


def test_override_integrates_at_requested_dt_without_changing_model() -> None:
    source = _slider()
    result = simulate_rollout(source, dt=0.01, duration=0.02, controller=_ZeroControl())
    assert source.opt.timestep == 0.002

    reference = _slider(0.01)
    data = mujoco.MjData(reference)
    for index in range(2):
        mujoco.mj_step(reference, data)
        np.testing.assert_allclose(result.qpos[index], data.qpos)
        np.testing.assert_allclose(result.qvel[index], data.qvel)
        assert result.time[index] == pytest.approx(data.time)


def test_last_step_can_cross_collapse_threshold() -> None:
    result = simulate_rollout(
        _slider(0.01),
        duration=0.01,
        controller=_ZeroControl(),
        pelvis_collapse_threshold=0.9995,
    )
    assert result.min_pelvis_height == pytest.approx(1.0 + result.qpos[-1, 0])
    assert result.collapsed


def test_static_hold_keeps_initial_target_when_body_moves() -> None:
    controller = _ZeroControl()
    result = simulate_rollout(
        _slider(0.01), duration=0.03, controller=controller, q_init=[0.25]
    )
    assert controller.targets == pytest.approx([0.25] * 3)
    np.testing.assert_allclose(result.tracking_errors, abs(result.qpos[:, 0] - 0.25))


def test_trajectory_errors_match_elapsed_time_even_when_duration_rounds_up() -> None:
    controller = _ZeroControl()
    result = simulate_rollout(
        _slider(0.01), duration=0.026, controller=controller, trajectory=[[0.0], [1.0]]
    )
    np.testing.assert_allclose(result.time, [0.01, 0.02, 0.03])
    np.testing.assert_allclose(controller.targets, [0.0, 0.01 / 0.026, 0.02 / 0.026])
    targets = np.minimum(result.time / 0.026, 1.0)
    np.testing.assert_allclose(result.tracking_errors, abs(result.qpos[:, 0] - targets))


def test_compensates_gravity_on_first_step() -> None:
    result = simulate_rollout(_slider(), duration=0.002)
    assert result.qvel[0, 0] == pytest.approx(0.0, abs=1e-12)


def test_rejects_empty_trajectory_with_valid_column_count() -> None:
    with pytest.raises(ValidationError, match="trajectory"):
        simulate_rollout(_slider(), trajectory=np.empty((0, 1)), duration=0.002)


def test_initial_collapse_still_counts_if_slider_recovers() -> None:
    result = simulate_rollout(
        _slider(0.01),
        q_init=[-0.75],
        duration=0.01,
        controller=_ZeroControl(),
        pelvis_collapse_threshold=0.25025,
    )
    assert 1.0 + result.qpos[0, 0] > 0.25025
    assert result.min_pelvis_height == pytest.approx(0.25)
    assert result.collapsed


def test_elapsed_time_starts_at_keyframe_and_uses_passive_body_height() -> None:
    model = mujoco.MjModel.from_xml_string(
        """<mujoco>
        <worldbody><body pos="0 0 2">
          <joint type="slide" axis="0 0 1"/>
          <geom type="sphere" size=".1"/>
        </body></worldbody>
        <keyframe><key time="3" qpos="0.1"/></keyframe>
        </mujoco>"""
    )
    result = simulate_rollout(model, duration=0.004)
    np.testing.assert_allclose(result.time, [0.002, 0.004])
    np.testing.assert_array_equal(result.tracking_errors, [0.0, 0.0])
    assert result.min_pelvis_height == pytest.approx(2.0 + result.qpos[-1, 0])
