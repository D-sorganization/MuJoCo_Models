# SPDX-License-Identifier: MIT
"""Ground contact edge cases with a single foot on a raised horizontal plane."""

import mujoco
import numpy as np
import pytest

from mujoco_models.exceptions import ValidationError
from mujoco_models.grf import compute_grf, standing_grf

pytestmark = [pytest.mark.integration, pytest.mark.requires_mujoco]


def _foot(height: float = 0.595, gap: float = 0) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        f"""<mujoco>
        <worldbody>
          <geom name="ground" type="plane" pos="0 0 .5" size="2 2 .01"/>
          <body name="foot_l" pos=".2 -.1 {height}">
            <freejoint/>
            <geom type="sphere" size=".1" mass="1" margin="{gap}" gap="{gap}"/>
          </body>
        </worldbody>
        <keyframe><key name="start"/></keyframe>
        </mujoco>"""
    )


@pytest.mark.parametrize("steps", [0, 1, 2])
def test_force_matches_final_pose(steps: int) -> None:
    model = _foot()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    expected = compute_grf(model, data)
    assert expected.total_force_n[2] > 1.0

    result = standing_grf(model, settle_s=steps * model.opt.timestep)
    assert result.ground_height_m == 0.5
    assert result.total.in_contact and result.per_foot["foot_l"].in_contact
    np.testing.assert_allclose(result.total_force_n, expected.total_force_n)
    assert result.cop_m is not None
    np.testing.assert_allclose(result.cop_m, [0.2, -0.1, 0.5])


def test_zero_threshold_with_no_load_has_no_center_of_pressure() -> None:
    model = _foot(1.0)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    result = compute_grf(model, data, min_fz_n=0.0)
    for record in (result.total, result.per_foot["foot_l"]):
        assert not record.in_contact
        assert record.cop_m is None and record.free_moment_nm is None
        np.testing.assert_array_equal(record.force_n, np.zeros(3))


def test_gap_only_contact_is_not_active() -> None:
    model = _foot(0.605, gap=0.01)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 1 and data.contact[0].efc_address < 0
    result = compute_grf(model, data)
    assert not result.total.in_contact
    assert not result.per_foot["foot_l"].in_contact


@pytest.mark.parametrize("value", [-0.01, np.inf, np.nan])
def test_rejects_invalid_threshold(value: float) -> None:
    model = _foot()
    with pytest.raises(ValidationError, match="min_fz_n"):
        compute_grf(model, mujoco.MjData(model), min_fz_n=value)


@pytest.mark.parametrize("value", [-0.01, np.inf, np.nan])
def test_rejects_invalid_settling_time(value: float) -> None:
    with pytest.raises(ValidationError, match="settle_s"):
        standing_grf(_foot(), settle_s=value)


def test_precomputed_data_is_not_advanced_or_reset() -> None:
    model = _foot()
    data = mujoco.MjData(model)
    data.qpos[2] = 1.0
    data.time = 0.75
    mujoco.mj_forward(model, data)
    before = data.qpos.copy()
    result = standing_grf(model, data)
    assert not result.total.in_contact
    assert data.time == 0.75
    np.testing.assert_array_equal(data.qpos, before)


@pytest.mark.parametrize("keyframe", [-1, 1])
def test_invalid_keyframe_is_not_silently_replaced_by_default(keyframe: int) -> None:
    with pytest.raises(ValidationError, match="keyframe"):
        standing_grf(_foot(), keyframe=keyframe, settle_s=0.0)


def test_nonfoot_ground_contact_contributes_to_total() -> None:
    model = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody>
        <geom name="platform" type="plane" size="1 1 .01"/>
        <body name="bar" pos="0 0 .09"><freejoint/>
          <geom type="sphere" size=".1"/>
        </body></worldbody></mujoco>"""
    )
    with pytest.raises(ValueError, match="no keyframe"):
        standing_grf(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with pytest.raises(ValueError, match="Ground geom"):
        compute_grf(model, data)
    result = compute_grf(model, data, ground_geom="platform")
    assert result.total_force_n[2] > 0
    np.testing.assert_allclose(result.per_foot["bar"].force_n, result.total_force_n)
