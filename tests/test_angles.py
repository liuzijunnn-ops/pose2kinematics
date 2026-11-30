"""Known-geometry tests for sagittal joint-angle conventions."""

import numpy as np

from pose2kinematics.angles import compute_angles, knee_flexion
from pose2kinematics.synthetic import right_angle_pose


def test_right_angle_knee_and_standing_left():
    angles = compute_angles(right_angle_pose())
    np.testing.assert_allclose(angles.knee_r[0], 90.0, atol=1e-6)
    np.testing.assert_allclose(angles.knee_l[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(angles.hip_l[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(angles.hip_r[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(angles.ankle_l[0], 0.0, atol=1e-6)


def test_knee_flexion_uses_segment_vectors():
    # Thigh down, shank down: 0°. Thigh down, shank posterior: 90°.
    thigh = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    shank = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    np.testing.assert_allclose(knee_flexion(thigh, shank), [0.0, 90.0], atol=1e-6)


def test_hip_flexion_90_and_extension():
    from pose2kinematics.angles import hip_flexion

    pelvis_up = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    thigh = np.array(
        [
            [0.0, 0.0, -1.0],  # standing
            [1.0, 0.0, 0.0],  # 90° flexion
            [-1.0, 0.0, 0.0],  # 90° extension
        ]
    )
    np.testing.assert_allclose(hip_flexion(pelvis_up, thigh), [0.0, 90.0, -90.0], atol=1e-6)


def test_ankle_dorsi_and_plantar():
    from pose2kinematics.angles import ankle_angle

    # Shank downward. Neutral foot is +X. 30° DF raises the toes; 20° PF lowers them.
    shank = np.tile(np.array([[0.0, 0.0, -1.0]]), (3, 1))
    a = np.deg2rad(30.0)
    b = np.deg2rad(20.0)
    foot = np.array(
        [
            [1.0, 0.0, 0.0],
            [np.cos(a), 0.0, np.sin(a)],
            [np.cos(-b), 0.0, np.sin(-b)],
        ]
    )
    np.testing.assert_allclose(ankle_angle(shank, foot), [0.0, 30.0, -20.0], atol=1e-6)
