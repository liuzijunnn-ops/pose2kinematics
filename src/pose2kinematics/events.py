"""Kinematic gait-event detection (Zeni, Richards, and Higginson, 2008)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from pose2kinematics.constants import (
    FS_HZ,
    HEEL_SCALE,
    MAX_STRIDE_S,
    MIN_STRIDE_S,
    PEAK_DISTANCE_FRACTION,
)
from pose2kinematics.signal_utils import estimate_period_s


@dataclass
class GaitEvents:
    """Initial-contact and toe-off times in seconds, for one trial."""

    ic_l: np.ndarray
    to_l: np.ndarray
    ic_r: np.ndarray
    to_r: np.ndarray
    period_s: float

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"ic_l": self.ic_l, "to_l": self.to_l, "ic_r": self.ic_r, "to_r": self.to_r}


def virtual_heel(positions: dict[str, np.ndarray], side: str, *, scale: float = HEEL_SCALE) -> np.ndarray:
    """Approximate a heel marker from the ankle and toe landmarks.

    The CMU skeleton has no heel joint. The virtual heel is placed on the
    backward extension of the ankle-to-toe vector, at ``scale`` times the
    ankle–toe length (default 1, so the heel is as far behind the ankle as
    the toes are in front).
    """
    ankle = positions[f"{side}_ankle"]
    toes = positions[f"{side}_toes"]
    return ankle - scale * (toes - ankle)


def _relative_anterior(point: np.ndarray, pelvis: np.ndarray) -> np.ndarray:
    """Anterior position of ``point`` relative to the pelvis (canonical X)."""
    return point[:, 0] - pelvis[:, 0]


def _peaks(signal: np.ndarray, fs: float, period_s: float, *, minima: bool = False) -> np.ndarray:
    y = -signal if minima else signal
    distance = max(1, int(round(PEAK_DISTANCE_FRACTION * period_s * fs)))
    # Prominence: a small fraction of the peak-to-peak range, to ignore jitter.
    prominence = 0.05 * (np.nanmax(y) - np.nanmin(y) + 1e-9)
    idx, _ = find_peaks(y, distance=distance, prominence=prominence)
    return idx.astype(int)


def detect_events(
    positions: dict[str, np.ndarray],
    *,
    fs: float = FS_HZ,
    min_stride_s: float = MIN_STRIDE_S,
    max_stride_s: float = MAX_STRIDE_S,
) -> GaitEvents:
    """Detect IC and toe-off from foot kinematics (Zeni et al., 2008).

    * Initial contact is a local maximum of the heel's anterior position
      relative to the pelvis (the heel is furthest in front of the body).
    * Toe-off is a local minimum of the toe's anterior position relative
      to the pelvis (the toes are furthest behind the body).

    The original paper used physical heel and toe markers. Here the heel
    is the virtual heel defined by :func:`virtual_heel`. Times are in
    seconds from the start of the trial. There is no force-plate reference
    in this dataset; timings should be treated as kinematic estimates.
    """
    pelvis = positions["pelvis"]
    # Period from the combined left/right relative-heel signal (step ~ half stride).
    heel_l = virtual_heel(positions, "l")
    rel_l = _relative_anterior(heel_l, pelvis)
    period_s = estimate_period_s(rel_l, fs, min_s=min_stride_s, max_s=max_stride_s)

    def _side(side: str) -> tuple[np.ndarray, np.ndarray]:
        heel = virtual_heel(positions, side)
        toes = positions[f"{side}_toes"]
        rel_heel = _relative_anterior(heel, pelvis)
        rel_toe = _relative_anterior(toes, pelvis)
        ic_idx = _peaks(rel_heel, fs, period_s, minima=False)
        to_idx = _peaks(rel_toe, fs, period_s, minima=True)
        return ic_idx / fs, to_idx / fs

    ic_l, to_l = _side("l")
    ic_r, to_r = _side("r")
    return GaitEvents(ic_l=ic_l, to_l=to_l, ic_r=ic_r, to_r=to_r, period_s=period_s)
