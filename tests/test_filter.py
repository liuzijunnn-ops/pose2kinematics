"""Filter frequency response on known sinusoids."""

import numpy as np

from pose2kinematics.signal_utils import butterworth_lowpass, estimate_period_s


def test_lowpass_keeps_1hz_and_attenuates_20hz():
    fs = 120.0
    t = np.arange(0, 8.0, 1.0 / fs)
    slow = np.sin(2 * np.pi * 1.0 * t)
    fast = np.sin(2 * np.pi * 20.0 * t)
    slow_f = butterworth_lowpass(slow, fs=fs, cutoff_hz=6.0)
    fast_f = butterworth_lowpass(fast, fs=fs, cutoff_hz=6.0)
    # Mid-record RMS to avoid residual edge effects.
    sl = slice(int(0.5 * fs), int(7.5 * fs))
    slow_gain = np.sqrt(np.mean(slow_f[sl] ** 2)) / np.sqrt(np.mean(slow[sl] ** 2))
    fast_gain = np.sqrt(np.mean(fast_f[sl] ** 2)) / np.sqrt(np.mean(fast[sl] ** 2))
    assert slow_gain > 0.95
    assert fast_gain < 0.05


def test_period_estimation_on_a_known_sine():
    fs = 120.0
    t = np.arange(0, 8.0, 1.0 / fs)
    y = np.sin(2 * np.pi * 1.25 * t)  # period 0.8 s
    period = estimate_period_s(y, fs, min_s=0.4, max_s=2.0)
    np.testing.assert_allclose(period, 0.8, atol=1.0 / fs)
