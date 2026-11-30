"""Zero-lag low-pass filtering and stride-period estimation."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from pose2kinematics.constants import FILTER_CUTOFF_HZ, FILTER_ORDER, FS_HZ


def butterworth_lowpass(
    values: np.ndarray,
    *,
    fs: float = FS_HZ,
    cutoff_hz: float = FILTER_CUTOFF_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Zero-lag Butterworth low-pass filter.

    ``order`` is the order of the *one-pass* prototype. ``filtfilt`` applies
    it forward and backward, so the magnitude response is order ``2 * order``
    and the phase is zero. With the default ``order=2`` this is the usual
    4th-order zero-lag filter used on gait trajectories.

    ``values`` may be 1-D or N-D; the filter runs along axis 0 (time).
    Short inputs (too few samples for ``filtfilt``) are returned unchanged.
    """
    data = np.asarray(values, dtype=float)
    if data.shape[0] < 12:
        return data.copy()
    nyquist = 0.5 * fs
    if cutoff_hz <= 0 or cutoff_hz >= nyquist:
        raise ValueError(f"Cutoff {cutoff_hz} Hz must be in (0, {nyquist})")
    b, a = butter(order, cutoff_hz / nyquist, btype="low")
    padlen = 3 * max(len(a), len(b))
    if data.shape[0] <= padlen:
        return data.copy()
    return filtfilt(b, a, data, axis=0, padtype="odd", padlen=padlen)


def filter_trajectories(
    positions: dict[str, np.ndarray],
    *,
    fs: float = FS_HZ,
    cutoff_hz: float = FILTER_CUTOFF_HZ,
    order: int = FILTER_ORDER,
) -> dict[str, np.ndarray]:
    """Low-pass each landmark trajectory independently on each axis."""
    return {
        name: butterworth_lowpass(coords, fs=fs, cutoff_hz=cutoff_hz, order=order)
        for name, coords in positions.items()
    }


def estimate_period_s(signal: np.ndarray, fs: float, *, min_s: float, max_s: float) -> float:
    """Estimate the dominant period of a roughly periodic 1-D signal.

    Uses the first strong peak of the biased autocorrelation between
    ``min_s`` and ``max_s``. Falls back to the midpoint of that window
    if no peak is found.
    """
    y = np.asarray(signal, dtype=float)
    y = y - np.mean(y)
    if y.size < int(fs * min_s) * 2 or np.allclose(y, 0):
        return 0.5 * (min_s + max_s)
    corr = np.correlate(y, y, mode="full")
    mid = y.size - 1
    ac = corr[mid:]
    lo = max(1, int(round(min_s * fs)))
    hi = min(ac.size - 1, int(round(max_s * fs)))
    if hi <= lo:
        return 0.5 * (min_s + max_s)
    window = ac[lo : hi + 1]
    # Require a peak above a modest fraction of the lag-0 amplitude.
    threshold = 0.15 * ac[0] if ac[0] > 0 else 0.0
    peak_idx = int(np.argmax(window))
    if window[peak_idx] < threshold:
        return 0.5 * (min_s + max_s)
    return (lo + peak_idx) / fs
