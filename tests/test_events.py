"""Event detection and stride metrics on the synthetic walker."""

import numpy as np

from pose2kinematics.angles import compute_angles
from pose2kinematics.events import detect_events
from pose2kinematics.metrics import extract_strides, trial_summary
from pose2kinematics.signal_utils import filter_trajectories
from pose2kinematics.synthetic import SyntheticTruth, generate_synthetic_walk


def _run():
    positions, truth = generate_synthetic_walk()
    filtered = filter_trajectories(positions, fs=truth.fs, cutoff_hz=6.0)
    angles = compute_angles(filtered)
    events = detect_events(filtered, fs=truth.fs)
    strides = extract_strides(filtered, angles, events, fs=truth.fs)
    return truth, events, strides, trial_summary(strides)


def _match_rmse(predicted, expected, window=0.15):
    # One-to-one match within the window; return RMSE of matched times and counts.
    pred = np.sort(np.asarray(predicted, dtype=float))
    exp = np.sort(np.asarray(expected, dtype=float))
    # Ignore events in the first/last 0.2 s, where the walker is still starting.
    exp = exp[(exp > 0.2) & (exp < exp.max() - 0.05)] if exp.size else exp
    used = np.zeros(pred.size, dtype=bool)
    errors = []
    matched = 0
    for t in exp:
        if pred.size == 0:
            break
        j = int(np.argmin(np.abs(pred - t)))
        if used[j] or abs(pred[j] - t) > window:
            continue
        used[j] = True
        errors.append(pred[j] - t)
        matched += 1
    rmse = float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")
    return matched, int(exp.size), rmse, errors


def test_synthetic_ic_times_are_recovered():
    truth, events, _, _ = _run()
    matched, n_ref, rmse, _ = _match_rmse(events.ic_l, truth.ic_l)
    assert matched / n_ref >= 0.8
    assert rmse < 0.08  # 80 ms; Zeni on a virtual heel need not be sample-exact


def test_synthetic_to_times_are_recovered():
    truth, events, _, _ = _run()
    matched, n_ref, rmse, _ = _match_rmse(events.to_l, truth.to_l, window=0.20)
    assert matched / n_ref >= 0.7
    assert rmse < 0.12


def test_synthetic_spatiotemporal_metrics():
    truth, _, strides, summary = _run()
    assert summary["n_strides"] >= 8
    np.testing.assert_allclose(summary["stride_time_s"], truth.stride_time_s, atol=0.05)
    np.testing.assert_allclose(summary["stride_length_m"], truth.stride_length_m, atol=0.08)
    np.testing.assert_allclose(summary["speed_mps"], truth.speed_mps, atol=0.08)
    np.testing.assert_allclose(summary["cadence_spm"], truth.cadence_spm, atol=8.0)
    np.testing.assert_allclose(summary["stance_pct"], truth.stance_pct, atol=8.0)
