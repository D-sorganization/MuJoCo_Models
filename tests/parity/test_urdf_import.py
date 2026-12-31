# SPDX-License-Identifier: MIT
"""Self-contained URDF import checks that do not need a sibling checkout."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import pytest

from mujoco_models.shared.parity.urdf_import import (
    load_pinocchio_urdf,
    pinocchio_urdf_fingerprint,
    resolve_pinocchio_urdf,
    sanitize_urdf_for_mujoco,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_mujoco]

# Keep the first XML component longer than a typical filesystem name limit.
_ROBOT = (
    '<robot name="pair"><!--' + "x" * 300 + "-->"
    '<link name="pelvis"><inertial><mass value="3"/>'
    '<inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/>'
    "</inertial></link>"
    '<link name="torso"><inertial><mass value="1"/>'
    '<inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/>'
    "</inertial></link>"
    '<joint name="spine" type="continuous"><parent link="pelvis"/>'
    '<child link="torso"/><origin xyz="0 0 1"/><axis xyz="0 1 0"/>'
    "</joint></robot>"
)


@pytest.mark.parametrize("prefix", ["", "  ", "\ufeff"])
def test_inline_xml_is_not_a_filename(prefix: str) -> None:
    model = load_pinocchio_urdf(prefix + _ROBOT)
    assert model.nq == 8  # floating base and one hinge
    fp = pinocchio_urdf_fingerprint(model)
    assert fp["joint_names"] == ["spine"]
    assert fp["joint_count"] == 1
    assert fp["total_mass_kg"] == fp["human_mass_kg"] == 4.0
    assert fp["segment_masses_kg"] == {"pelvis": 3.0, "torso": 1.0}
    assert fp["com_world_m"] == pytest.approx([0.0, 0.0, 0.25])
    assert fp["com_rel_pelvis_m"] == pytest.approx([0.0, 0.0, 0.25])
    assert fp["segment_origins_rel_pelvis_m"]["torso"] == [0.0, 0.0, 1.0]


def test_path_and_string_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "two links.urdf"
    path.write_text(_ROBOT, encoding="utf-8")
    model = load_pinocchio_urdf(path)
    expected = pinocchio_urdf_fingerprint(model, mujoco.MjData(model))
    assert expected["human_mass_kg"] == 4.0
    assert pinocchio_urdf_fingerprint(load_pinocchio_urdf(str(path))) == expected


def test_missing_string_path_reports_the_filename(tmp_path: Path) -> None:
    missing = tmp_path / "missing.urdf"
    with pytest.raises(FileNotFoundError) as exc:
        load_pinocchio_urdf(str(missing))
    assert exc.value.filename == str(missing)


def test_existing_world_is_not_duplicated() -> None:
    sanitized = sanitize_urdf_for_mujoco(_ROBOT)
    root = ET.fromstring(sanitize_urdf_for_mujoco(sanitized))
    assert len(root.findall("link[@name='world']")) == 1
    assert len(root.findall("joint[@type='floating']")) == 1


def test_fixed_fixture_and_minimum_inertia() -> None:
    robot = _ROBOT.replace("pelvis", "bench").replace('ixx=".1"', 'ixx="0"')
    root = ET.fromstring(sanitize_urdf_for_mujoco(robot))
    assert root.find("joint[@type='fixed']/child[@link='bench']") is not None
    inertia = root.find("link[@name='torso']/inertial/inertia")
    assert inertia is not None
    assert float(inertia.attrib["ixx"]) > 0
    assert float(inertia.attrib["iyy"]) == 0.1


def test_resolve_explicit_path_precedes_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "override.urdf"
    path.write_text(_ROBOT, encoding="utf-8")
    alternative = _ROBOT.replace("pelvis", "base")
    (tmp_path / "pair.urdf").write_text(alternative, encoding="utf-8")
    monkeypatch.setenv("PINOCCHIO_URDF_PATH", str(path))
    monkeypatch.setenv("PINOCCHIO_URDF_DIR", str(tmp_path))
    assert resolve_pinocchio_urdf("pair") == _ROBOT
    monkeypatch.delenv("PINOCCHIO_URDF_PATH")
    assert resolve_pinocchio_urdf("pair") == alternative

    fp = pinocchio_urdf_fingerprint(load_pinocchio_urdf(tmp_path / "pair.urdf"))
    assert fp["human_mass_kg"] == 1.0
    assert fp["com_rel_pelvis_m"] == fp["com_world_m"]
    assert fp["segment_origins_rel_pelvis_m"] == {"torso": [0.0, 0.0, 1.0]}
