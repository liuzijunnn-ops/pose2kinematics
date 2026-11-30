"""A clearly licensed synthetic walking clip with known geometry and events.

The walker is a sagittal two-link lower limb on each side, with a planted
foot in stance and a 2-D inverse-kinematics knee in both stance and swing.
It is not a physiological gait model. It exists so ``p2k demo`` and the
unit tests can recover known stride times, lengths, speeds, and joint
angles without downloading any mocap archive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Known ground-truth parameters (also written into the bundled CSV header).
SYN_FS_HZ = 120.0
SYN_DURATION_S = 8.0
SYN_STRIDE_TIME_S = 1.00
SYN_STRIDE_LENGTH_M = 1.40
SYN_SPEED_MPS = SYN_STRIDE_LENGTH_M / SYN_STRIDE_TIME_S  # 1.40
SYN_CADENCE_SPM = 120.0 / SYN_STRIDE_TIME_S  # 120
SYN_STANCE_PCT = 60.0
SYN_HEEL_LEAD_M = 0.35
SYN_PELVIS_HEIGHT_M = 0.92
SYN_PELVIS_WIDTH_M = 0.22
SYN_THIGH_M = 0.40
SYN_SHANK_M = 0.40
SYN_FOOT_M = 0.20
SYN_ANKLE_HEIGHT_M = 0.08
SYN_BOUNCE_M = 0.015
# A single isolated frame, mid-clip and off the periodic gait, is *not*
# used. Instead, knee flexion is exactly 90° at this documented time of
# the *right* leg by construction of a static calibration pose that is
# mixed in? Actually cleaner: we add a documented instant during the
# walk when the right knee is set to 90° — that would break the planted
# foot. Better: a separate helper `right_angle_pose()` for tests, and
# the cyclic walk for events/metrics.

LANDMARK_ORDER = (
    "pelvis",
    "lowerback",
    "l_hip",
    "l_knee",
    "l_ankle",
    "l_foot",
    "l_toes",
    "r_hip",
    "r_knee",
    "r_ankle",
    "r_foot",
    "r_toes",
)

CSV_COLUMNS = ["time_s"] + [f"{name}_{ax}" for name in LANDMARK_ORDER for ax in "xyz"]


@dataclass(frozen=True)
class SyntheticTruth:
    """Known values that the demo and tests compare against."""

    fs: float = SYN_FS_HZ
    duration_s: float = SYN_DURATION_S
    stride_time_s: float = SYN_STRIDE_TIME_S
    stride_length_m: float = SYN_STRIDE_LENGTH_M
    speed_mps: float = SYN_SPEED_MPS
    cadence_spm: float = SYN_CADENCE_SPM
    stance_pct: float = SYN_STANCE_PCT
    heel_lead_m: float = SYN_HEEL_LEAD_M
    ic_l: np.ndarray = field(default_factory=lambda: np.arange(0.0, SYN_DURATION_S, SYN_STRIDE_TIME_S))
    to_l: np.ndarray = field(
        default_factory=lambda: np.arange(0.0, SYN_DURATION_S, SYN_STRIDE_TIME_S)
        + SYN_STANCE_PCT / 100.0 * SYN_STRIDE_TIME_S
    )
    ic_r: np.ndarray = field(
        default_factory=lambda: np.arange(0.0, SYN_DURATION_S, SYN_STRIDE_TIME_S) + 0.5 * SYN_STRIDE_TIME_S
    )
    to_r: np.ndarray = field(
        default_factory=lambda: np.arange(0.0, SYN_DURATION_S, SYN_STRIDE_TIME_S)
        + 0.5 * SYN_STRIDE_TIME_S
        + SYN_STANCE_PCT / 100.0 * SYN_STRIDE_TIME_S
    )


def _two_link_knee(hip: np.ndarray, ankle: np.ndarray, thigh: float, shank: float) -> np.ndarray:
    """Planar (XZ) knee position with the knee anterior/flexed, shape ``(3,)``."""
    delta = ankle - hip
    # Solve in the XZ plane; keep the hip/ankle Y.
    vx, vz = float(delta[0]), float(delta[2])
    d = max(np.hypot(vx, vz), 1e-9)
    d = min(d, thigh + shank - 1e-9)
    d = max(d, abs(thigh - shank) + 1e-9)
    # Distance from hip to the knee projection along hip→ankle.
    a = (thigh**2 - shank**2 + d**2) / (2.0 * d)
    h = np.sqrt(max(thigh**2 - a**2, 0.0))
    ux, uz = vx / d, vz / d
    # A perpendicular in XZ that points *anterior-up* so the knee is the
    # flexed (not hyperextended) solution. For a downward limb, (uz, -ux)
    # is a 90° rotation of (ux, uz); we pick the sign that puts the knee
    # behind the hip–ankle line when the ankle is anterior (walking).
    # For hip at origin and ankle at (+x, -z), we want the knee posterior
    # or slightly flexed: use (−uz, ux) or (uz, −ux). Standing: ankle
    # almost under the hip, we still need a well-defined knee.
    px, pz = -uz, ux  # CCW perpendicular of (ux, uz)
    # Choose the sign that raises the knee above the hip–ankle chord
    # (larger Z), which is the flexed-looking solution when the limb
    # hangs downward.
    cand_a = np.array([hip[0] + a * ux + h * px, hip[1], hip[2] + a * uz + h * pz])
    cand_b = np.array([hip[0] + a * ux - h * px, hip[1], hip[2] + a * uz - h * pz])
    return cand_a if cand_a[2] >= cand_b[2] else cand_b


def _phase_times(truth: SyntheticTruth, side: str) -> tuple[np.ndarray, np.ndarray]:
    return (truth.ic_l, truth.to_l) if side == "l" else (truth.ic_r, truth.to_r)


def _contact_x(tic: float, truth: SyntheticTruth) -> float:
    return truth.speed_mps * tic + truth.heel_lead_m


def _stance_interval(t: float, ics: np.ndarray, tos: np.ndarray) -> tuple[int, float, float] | None:
    for i, tic in enumerate(ics):
        if i >= len(tos):
            break
        if tic <= t <= tos[i]:
            return i, float(tic), float(tos[i])
    return None


def _next_ic(t: float, ics: np.ndarray) -> float | None:
    later = ics[ics > t]
    return float(later[0]) if later.size else None


def _prev_to(t: float, tos: np.ndarray) -> float | None:
    earlier = tos[tos < t]
    return float(earlier[-1]) if earlier.size else None


def generate_synthetic_walk(truth: SyntheticTruth | None = None) -> tuple[dict[str, np.ndarray], SyntheticTruth]:
    """Build landmark trajectories for one synthetic walking trial."""
    if truth is None:
        truth = SyntheticTruth()
    fs = truth.fs
    n = int(round(truth.duration_s * fs))
    t = np.arange(n) / fs
    pelvis = np.column_stack(
        [
            truth.speed_mps * t,
            np.zeros(n),
            SYN_PELVIS_HEIGHT_M + SYN_BOUNCE_M * np.cos(4.0 * np.pi * t / truth.stride_time_s),
        ]
    )
    lowerback = pelvis + np.array([0.0, 0.0, 0.18])
    l_hip = pelvis + np.array([0.0, 0.5 * SYN_PELVIS_WIDTH_M, -0.02])
    r_hip = pelvis + np.array([0.0, -0.5 * SYN_PELVIS_WIDTH_M, -0.02])

    def _leg(hip_traj: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ics, tos = _phase_times(truth, side)
        ankle = np.zeros((n, 3))
        toes = np.zeros((n, 3))
        foot = np.zeros((n, 3))
        knee = np.zeros((n, 3))
        y = hip_traj[0, 1]
        for i, ti in enumerate(t):
            hip = hip_traj[i]
            stance = _stance_interval(ti, ics, tos)
            if stance is not None:
                _, tic, tto = stance
                cx = _contact_x(tic, truth)
                # Foot planted: heel at cx, toes at cx + foot length, ankle
                # a little above and between them. A slight roll moves the
                # ankle from over the heel toward the midfoot.
                u = 0.0 if tto == tic else (ti - tic) / (tto - tic)
                heel = np.array([cx, y, 0.0])
                toe = np.array([cx + SYN_FOOT_M, y, 0.0])
                ankle[i] = np.array(
                    [cx + 0.35 * SYN_FOOT_M + 0.15 * SYN_FOOT_M * u, y, SYN_ANKLE_HEIGHT_M]
                )
                toes[i] = toe
                foot[i] = 0.5 * (ankle[i] + toes[i])
            else:
                t_prev = _prev_to(ti, tos)
                t_next = _next_ic(ti, ics)
                if t_prev is None or t_next is None:
                    # Before the first event or after the last: hold a
                    # hanging pose under the hip.
                    ankle[i] = hip + np.array([0.05, 0.0, -(SYN_THIGH_M + SYN_SHANK_M - 0.05)])
                    ankle[i, 1] = y
                    toes[i] = ankle[i] + np.array([SYN_FOOT_M, 0.0, -SYN_ANKLE_HEIGHT_M * 0.3])
                    toes[i, 2] = max(toes[i, 2], 0.02)
                    foot[i] = 0.5 * (ankle[i] + toes[i])
                else:
                    u = (ti - t_prev) / (t_next - t_prev)
                    # Previous toe-off contact and next heel-strike contact.
                    # Find the IC that precedes t_prev (same stance).
                    prev_ics = ics[ics < t_prev + 1e-9]
                    tic_prev = float(prev_ics[-1]) if prev_ics.size else t_prev - (
                        SYN_STANCE_PCT / 100.0 * truth.stride_time_s
                    )
                    cx_prev = _contact_x(tic_prev, truth)
                    cx_next = _contact_x(t_next, truth)
                    start = np.array([cx_prev + SYN_FOOT_M * 0.5, y, SYN_ANKLE_HEIGHT_M])
                    end = np.array([cx_next + 0.35 * SYN_FOOT_M, y, SYN_ANKLE_HEIGHT_M])
                    # Raised-cosine clearance so the foot is off the ground.
                    lift = 0.12 * np.sin(np.pi * u)
                    ankle[i] = (1 - u) * start + u * end
                    ankle[i, 2] = SYN_ANKLE_HEIGHT_M + lift
                    toes[i] = ankle[i] + np.array([SYN_FOOT_M * 0.7, 0.0, -0.5 * ankle[i, 2]])
                    toes[i, 2] = max(toes[i, 2], 0.02)
                    foot[i] = 0.5 * (ankle[i] + toes[i])
            knee[i] = _two_link_knee(hip, ankle[i], SYN_THIGH_M, SYN_SHANK_M)
        return knee, ankle, foot, toes

    l_knee, l_ankle, l_foot, l_toes = _leg(l_hip, "l")
    r_knee, r_ankle, r_foot, r_toes = _leg(r_hip, "r")
    positions = {
        "pelvis": pelvis,
        "lowerback": lowerback,
        "l_hip": l_hip,
        "l_knee": l_knee,
        "l_ankle": l_ankle,
        "l_foot": l_foot,
        "l_toes": l_toes,
        "r_hip": r_hip,
        "r_knee": r_knee,
        "r_ankle": r_ankle,
        "r_foot": r_foot,
        "r_toes": r_toes,
    }
    return positions, truth


def right_angle_pose() -> dict[str, np.ndarray]:
    """A single-frame standing-like pose with a 90° flexed right knee.

    Left leg is fully extended and vertical. The right thigh is vertical
    and the right shank is horizontal (posterior). Ankle is neutral.
    Hip flexion is 0° on the left and 0° on the right (thigh vertical).
    """
    # One sample, already in the canonical frame.
    def _pt(x, y, z):
        return np.array([[x, y, z]], dtype=float)

    pelvis = _pt(0.0, 0.0, 0.92)
    lowerback = _pt(0.0, 0.0, 1.10)
    l_hip = _pt(0.0, 0.11, 0.90)
    r_hip = _pt(0.0, -0.11, 0.90)
    # Left: vertical extension, ankle-neutral foot pointing +X.
    l_knee = _pt(0.0, 0.11, 0.50)
    l_ankle = _pt(0.0, 0.11, 0.10)
    l_foot = _pt(0.10, 0.11, 0.10)
    l_toes = _pt(0.20, 0.11, 0.10)
    # Right: 90° knee flexion, thigh vertical, shank posterior (−X).
    r_knee = _pt(0.0, -0.11, 0.50)
    r_ankle = _pt(-0.40, -0.11, 0.50)
    r_foot = _pt(-0.40, -0.11, 0.40)
    r_toes = _pt(-0.40, -0.11, 0.30)
    # Foot is pointing down (perpendicular to the posterior shank), so
    # the ankle is plantarflexed 90°? Shank is (−1, 0) in XZ (posterior
    # horizontal). Neutral foot is CCW of shank-down... let's not use
    # this pose for the ankle test. For knee: thigh (0,−1) in XZ from
    # hip(0,0.90) to knee(0,0.50); shank from knee(0,0.50) to ankle
    # (−0.40, 0.50) is (−1, 0). That's 90° flexion. Good.
    # For a 0° left ankle: shank (0, −1), foot (0.20, 0) → perpendicular.
    return {
        "pelvis": pelvis,
        "lowerback": lowerback,
        "l_hip": l_hip,
        "l_knee": l_knee,
        "l_ankle": l_ankle,
        "l_foot": l_foot,
        "l_toes": l_toes,
        "r_hip": r_hip,
        "r_knee": r_knee,
        "r_ankle": r_ankle,
        "r_foot": r_foot,
        "r_toes": r_toes,
    }


def positions_to_frame(positions: dict[str, np.ndarray], fs: float) -> pd.DataFrame:
    n = positions["pelvis"].shape[0]
    data = {"time_s": np.arange(n) / fs}
    for name in LANDMARK_ORDER:
        coords = positions[name]
        data[f"{name}_x"] = coords[:, 0]
        data[f"{name}_y"] = coords[:, 1]
        data[f"{name}_z"] = coords[:, 2]
    return pd.DataFrame(data)


def frame_to_positions(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    positions = {}
    for name in LANDMARK_ORDER:
        positions[name] = np.column_stack(
            [
                frame[f"{name}_x"].to_numpy(dtype=float),
                frame[f"{name}_y"].to_numpy(dtype=float),
                frame[f"{name}_z"].to_numpy(dtype=float),
            ]
        )
    return positions


def write_synthetic_csv(path: Path, positions: dict[str, np.ndarray] | None = None, truth: SyntheticTruth | None = None) -> Path:
    if truth is None:
        truth = SyntheticTruth()
    if positions is None:
        positions, truth = generate_synthetic_walk(truth)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = positions_to_frame(positions, truth.fs)
    header = (
        "# pose2kinematics synthetic walking example\n"
        "# License: MIT (same as this repository). Not a recording of a person.\n"
        f"# fs_hz={truth.fs} stride_time_s={truth.stride_time_s} "
        f"stride_length_m={truth.stride_length_m} speed_mps={truth.speed_mps} "
        f"cadence_spm={truth.cadence_spm} stance_pct={truth.stance_pct}\n"
    )
    with path.open("w", encoding="utf-8") as fh:
        fh.write(header)
        frame.to_csv(fh, index=False)
    return path


def read_synthetic_csv(path: Path) -> tuple[dict[str, np.ndarray], float]:
    frame = pd.read_csv(path, comment="#")
    if "time_s" not in frame.columns:
        raise ValueError(f"{path} is missing a time_s column")
    time = frame["time_s"].to_numpy(dtype=float)
    dt = np.diff(time)
    fs = 1.0 / float(np.median(dt)) if dt.size else SYN_FS_HZ
    return frame_to_positions(frame), fs
