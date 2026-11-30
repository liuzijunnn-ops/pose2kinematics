"""Sagittal-plane hip, knee, and ankle flexion–extension from segment vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# After canonicalize_positions, X is anterior, Y is left, and Z is up.
# The sagittal plane is therefore the XZ plane.


def _project_sagittal(vectors: np.ndarray) -> np.ndarray:
    """Drop the mediolateral component; return ``(T, 2)`` arrays of (X, Z)."""
    v = np.asarray(vectors, dtype=float)
    return np.column_stack([v[:, 0], v[:, 2]])


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vectors, axis=1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return vectors / n


def signed_angle_2d(from_vec: np.ndarray, to_vec: np.ndarray) -> np.ndarray:
    """Signed angles in degrees from ``from_vec`` to ``to_vec`` in 2-D.

    Positive angles are counter-clockwise in a plane whose first axis
    points right and whose second axis points up. Each input is ``(T, 2)``.
    """
    a = _normalize_rows(np.asarray(from_vec, dtype=float))
    b = _normalize_rows(np.asarray(to_vec, dtype=float))
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    return np.degrees(np.arctan2(det, dot))


def angle_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unsigned 3-D angles in degrees between corresponding rows."""
    a = _normalize_rows(np.asarray(u, dtype=float))
    b = _normalize_rows(np.asarray(v, dtype=float))
    dot = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


@dataclass
class JointAngles:
    """Sagittal flexion–extension time series, in degrees, for both legs."""

    hip_l: np.ndarray
    hip_r: np.ndarray
    knee_l: np.ndarray
    knee_r: np.ndarray
    ankle_l: np.ndarray
    ankle_r: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "hip_l": self.hip_l,
            "hip_r": self.hip_r,
            "knee_l": self.knee_l,
            "knee_r": self.knee_r,
            "ankle_l": self.ankle_l,
            "ankle_r": self.ankle_r,
        }


def hip_flexion(pelvis_up: np.ndarray, thigh: np.ndarray) -> np.ndarray:
    """Sagittal hip flexion(+) / extension(−), in degrees.

    Zero when the thigh is aligned with the downward pelvis axis (quiet
    standing). Positive when the thigh is anterior to that axis.
    """
    p = _project_sagittal(pelvis_up)
    th = _project_sagittal(thigh)
    # From pelvis-down (−pelvis_up) to the thigh; a thigh that points
    # anterior (+X) while pelvis-down points toward −Z gives +flexion.
    return signed_angle_2d(-p, th)


def knee_flexion(thigh: np.ndarray, shank: np.ndarray) -> np.ndarray:
    """Sagittal knee flexion(+) / hyperextension(−), in degrees.

    Zero when the thigh and shank are aligned (full extension). Positive
    when the shank is posterior to the thigh, i.e. the knee is bent.
    """
    th = _project_sagittal(thigh)
    sh = _project_sagittal(shank)
    # In the XZ plane, a posterior (flexed) shank is clockwise from a
    # downward thigh, which is a *negative* raw CCW angle. Flip the sign
    # so flexion is positive.
    return -signed_angle_2d(th, sh)


def ankle_angle(shank: np.ndarray, foot: np.ndarray) -> np.ndarray:
    """Sagittal ankle dorsiflexion(+) / plantarflexion(−), in degrees.

    Zero when the foot is perpendicular to the shank and points anterior
    (a standing-neutral posture). Positive when the foot dorsiflexes
    (toes toward the tibia).
    """
    sh = _project_sagittal(shank)
    ft = _project_sagittal(foot)
    # Neutral foot direction: rotate the downward shank 90° CCW in XZ,
    # which sends (0, −1) to (1, 0) — anterior and horizontal.
    # CCW of (x, z) is (−z, x).
    neutral = np.column_stack([-sh[:, 1], sh[:, 0]])
    return signed_angle_2d(neutral, ft)


def _side_segments(
    positions: dict[str, np.ndarray], side: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hip = positions[f"{side}_hip"]
    knee = positions[f"{side}_knee"]
    ankle = positions[f"{side}_ankle"]
    toes = positions[f"{side}_toes"]
    thigh = knee - hip
    shank = ankle - knee
    foot = toes - ankle
    return hip, thigh, shank, foot


def compute_angles(positions: dict[str, np.ndarray]) -> JointAngles:
    """Compute left and right sagittal hip, knee, and ankle angles.

    ``positions`` must already be in the canonical frame (X anterior,
    Z up) and, for evaluation, low-pass filtered. The pelvis proximal
    axis is the vector from the mid-hip to the lower-back landmark; it
    is shared by both hips.
    """
    mid_hip = 0.5 * (positions["l_hip"] + positions["r_hip"])
    if "lowerback" in positions:
        pelvis_up = positions["lowerback"] - mid_hip
    else:
        # Fallback used by the synthetic walker, which has no spine.
        pelvis_up = positions["pelvis"] - mid_hip
        # If pelvis and mid-hip coincide, use world vertical.
        if np.linalg.norm(pelvis_up) < 1e-6:
            pelvis_up = np.zeros_like(mid_hip)
            pelvis_up[:, 2] = 1.0

    _, thigh_l, shank_l, foot_l = _side_segments(positions, "l")
    _, thigh_r, shank_r, foot_r = _side_segments(positions, "r")
    return JointAngles(
        hip_l=hip_flexion(pelvis_up, thigh_l),
        hip_r=hip_flexion(pelvis_up, thigh_r),
        knee_l=knee_flexion(thigh_l, shank_l),
        knee_r=knee_flexion(thigh_r, shank_r),
        ankle_l=ankle_angle(shank_l, foot_l),
        ankle_r=ankle_angle(shank_r, foot_r),
    )
