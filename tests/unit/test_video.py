# SPDX-License-Identifier: MIT
"""Exercise video export using real kinematics without a display or codec."""

from pathlib import Path
from unittest.mock import Mock

import imageio.v3 as iio
import mujoco
import numpy as np
import pytest

from mujoco_models.exercises import EXERCISE_REGISTRY
from mujoco_models.video import render_video

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]


@pytest.fixture
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody><body name="marker">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
        <geom type="sphere" size=".01"/>
        </body></worldbody></mujoco>"""
    )


@pytest.fixture
def renderer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    factory = Mock()
    monkeypatch.setattr(mujoco, "Renderer", factory)
    return factory


@pytest.mark.parametrize(
    "poses",
    [
        np.array(0.5),
        np.array([]),
        np.array([0.1, 0.2]),
        np.array([[0.1], [0.2]]),
        np.array([[[0.1, 0.2]]]),
        np.array([[0.1, 0.2], [np.nan, 0.3]]),
        np.array([[0.1, np.inf]]),
    ],
)
def test_invalid_pose_never_reaches_renderer(
    poses: np.ndarray, model: mujoco.MjModel, tmp_path: Path, renderer: Mock
) -> None:
    renderer.side_effect = AssertionError("invalid frames reached the renderer")
    output = tmp_path / "invalid.mp4"
    with pytest.raises(ValueError, match="trajectory"):
        render_video(model, poses, output)
    renderer.assert_not_called()
    assert not output.exists()


def test_ragged_trajectory_rejected_before_rendering(
    model: mujoco.MjModel, tmp_path: Path, renderer: Mock
) -> None:
    renderer.side_effect = AssertionError("ragged trajectory reached the renderer")
    with pytest.raises(ValueError, match="trajectory"):
        render_video(model, [[0.1, 0.2], [0.3]], tmp_path / "invalid.mp4")
    renderer.assert_not_called()


@pytest.mark.parametrize("camera", [None, 0, "front"])
def test_video_frames_follow_poses_in_order(
    model: mujoco.MjModel,
    renderer: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    camera: str | int | None,
) -> None:
    poses = [[0.1, -0.5], [0.2, 0.6]]
    positions: list[np.ndarray] = []

    def record(data: mujoco.MjData, **kwargs: object) -> None:
        assert kwargs == ({} if camera is None else {"camera": camera})
        positions.append(data.body("marker").xpos[:2].copy())

    def encode(path: str, frames: np.ndarray, *, fps: int) -> None:
        assert fps == 24
        assert frames.shape == (2, 6, 8, 3)
        np.testing.assert_array_equal(frames[:, 0, 0, 0], [1, 2])
        Path(path).touch()

    renderer.return_value.update_scene.side_effect = record
    renderer.return_value.render.side_effect = [
        np.full((6, 8, 3), i, dtype=np.uint8) for i in (1, 2)
    ]
    monkeypatch.setattr(iio, "imwrite", encode)
    output = tmp_path / "nested" / "test.mp4"
    result = render_video(
        model, poses, output, fps=24, width=8, height=6, camera=camera
    )
    np.testing.assert_allclose(positions, poses)
    assert result == output and output.is_file()
    renderer.assert_called_once_with(model, height=6, width=8)
    renderer.return_value.close.assert_called_once_with()


def test_named_exercise_releases_renderer_on_error(
    renderer: Mock, tmp_path: Path
) -> None:
    gait = mujoco.MjModel.from_xml_string(EXERCISE_REGISTRY["gait"]().build())
    renderer.return_value.render.side_effect = RuntimeError("frame failed")
    output = tmp_path / "failed.mp4"
    with pytest.raises(RuntimeError, match="frame failed"):
        render_video("gait", [gait.qpos0], output)
    renderer.return_value.close.assert_called_once_with()
    assert not output.exists()


def test_unknown_exercise(tmp_path: Path, renderer: Mock) -> None:
    with pytest.raises(ValueError, match="unknown exercise"):
        render_video("missing", [[0.1]], tmp_path / "missing.mp4")
    renderer.assert_not_called()
