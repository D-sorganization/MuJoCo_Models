# SPDX-License-Identifier: MIT
"""Check grip measurements against forces at the recorded simulation time."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_models.exceptions import ValidationError
from mujoco_models.grip import (
    dense_efc_jacobian,
    export_grip_wrench_series,
    grip_wrenches,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_mujoco]

_BAR = """<mujoco>
  <worldbody>
    <body name="hand_l"><site name="palm"/></body>
    <body name="barbell_shaft">
      <freejoint/><geom type="sphere" size=".05" mass="1"/>
      <site name="handle"/>
    </body>
  </worldbody>
  <equality>
    <weld name="barbell_to_hand_l" body1="barbell_shaft" body2="hand_l"/>
  </equality>
  <keyframe><key qvel="1 0 0 0 1 0"/></keyframe>
</mujoco>"""


@pytest.mark.parametrize("extension", ["csv", "npz"])
def test_export_samples_match_the_recorded_instant(
    tmp_path: Path, extension: str
) -> None:
    path = tmp_path / f"grip.{extension}"
    model = mujoco.MjModel.from_xml_string(_BAR)
    series = export_grip_wrench_series(model, steps=3, output_path=path)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    for i in range(3):
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        expected = grip_wrenches(model, data)["l"]
        assert expected is not None
        assert series["time_s"][i] == pytest.approx(data.time)
        assert series["left_point_x_m"][i] == pytest.approx(data.qpos[0])
        assert series["left_force_x_n"][i] == pytest.approx(expected.force[0])
        assert series["left_torque_y_nm"][i] == pytest.approx(expected.torque[1])
    assert np.isnan(series["right_force_z_n"]).all()

    if extension == "npz":
        with np.load(path) as archive:
            recorded = dict(archive)
    else:
        table = np.genfromtxt(path, delimiter=",", names=True)
        recorded = {key: table[key] for key in table.dtype.names or ()}
    assert recorded.keys() == series.keys()
    for key, values in series.items():
        np.testing.assert_allclose(recorded[key], values, equal_nan=True)


@pytest.mark.parametrize(
    "xml",
    [
        _BAR.replace("barbell_shaft", "other"),
        _BAR.replace("<weld ", '<connect anchor="0 0 0" '),
        _BAR.replace(
            'body1="barbell_shaft" body2="hand_l"',
            'site1="handle" site2="palm"',
        ),
        _BAR.replace('name="barbell_shaft"', 'name="other"')
        .replace('body1="barbell_shaft"', 'body1="other"')
        .replace("</worldbody>", '<body name="barbell_shaft"/></worldbody>'),
    ],
    ids=["missing-bar", "connect", "site-weld", "unrelated-body"],
)
def test_misnamed_equalities_do_not_produce_bar_wrenches(xml: str) -> None:
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with pytest.raises(ValidationError, match="barbell_shaft|grip weld"):
        grip_wrenches(model, data)


def test_no_solver_rows_gives_unavailable_wrench() -> None:
    model = mujoco.MjModel.from_xml_string(_BAR)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EQUALITY
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.nefc == 0
    assert dense_efc_jacobian(model, data).shape == (0, model.nv)
    assert grip_wrenches(model, data) == {"l": None, "r": None}


def test_underconstrained_wrench_is_not_fabricated() -> None:
    xml = _BAR.replace("<freejoint/>", '<joint type="slide"/>').replace(
        'qvel="1 0 0 0 1 0"', 'qvel="1"'
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with pytest.raises(ValidationError, match="rank deficient"):
        grip_wrenches(model, data)


def test_in_memory_export_and_unknown_format(tmp_path: Path) -> None:
    series = export_grip_wrench_series(_BAR, steps=1)
    assert series["time_s"].shape == (1,)
    output = tmp_path / "series.txt"
    with pytest.raises(ValidationError, match="unsupported format"):
        export_grip_wrench_series(_BAR, steps=1, output_path=output)
    assert not output.exists()
