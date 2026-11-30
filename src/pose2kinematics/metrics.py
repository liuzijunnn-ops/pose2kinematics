"""Spatiotemporal gait metrics, range of motion, and left–right symmetry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pose2kinematics.angles import JointAngles
from pose2kinematics.constants import CYCLE_SAMPLES, MAX_STRIDE_S, MIN_STRIDE_S
from pose2kinematics.events import GaitEvents


def _next_event(events: np.ndarray, t0: float) -> float | None:
    later = events[events > t0 + 1e-9]
    if later.size == 0:
        return None
    return float(later[0])


def _interp_on_cycle(
    time_s: np.ndarray,
    values: np.ndarray,
    t0: float,
    t1: float,
    n: int = CYCLE_SAMPLES,
) -> np.ndarray | None:
    if t1 <= t0:
        return None
    grid = np.linspace(t0, t1, n)
    return np.interp(grid, time_s, values)


@dataclass
class StrideRecord:
    """Metrics for one ipsilateral stride (IC to next IC of the same foot)."""

    side: str
    ic: float
    next_ic: float
    toe_off: float | None
    stride_time_s: float
    stride_length_m: float
    speed_mps: float
    stance_time_s: float | None
    swing_time_s: float | None
    stance_pct: float | None
    step_time_s: float | None
    step_length_m: float | None
    hip_rom_deg: float
    knee_rom_deg: float
    ankle_rom_deg: float
    hip_cycle: np.ndarray | None = field(default=None, repr=False)
    knee_cycle: np.ndarray | None = field(default=None, repr=False)
    ankle_cycle: np.ndarray | None = field(default=None, repr=False)


def symmetry_index(left: float, right: float) -> float:
    """Robinson symmetry index, in percent: ``100 * |L − R| / (0.5 (L + R))``.

    Zero is perfect symmetry. Undefined (NaN) if the mean is zero.
    """
    mean = 0.5 * (left + right)
    if mean == 0:
        return float("nan")
    return 100.0 * abs(left - right) / abs(mean)


def cadence_spm(stride_time_s: float) -> float:
    """Cadence in steps per minute from a stride time (two steps per stride)."""
    if stride_time_s <= 0:
        return float("nan")
    return 120.0 / stride_time_s


def extract_strides(
    positions: dict[str, np.ndarray],
    angles: JointAngles,
    events: GaitEvents,
    *,
    fs: float,
    min_stride_s: float = MIN_STRIDE_S,
    max_stride_s: float = MAX_STRIDE_S,
) -> list[StrideRecord]:
    """Build per-stride spatiotemporal and ROM records from detected events."""
    n = positions["pelvis"].shape[0]
    time_s = np.arange(n) / fs
    pelvis = positions["pelvis"]
    angle_map = angles.as_dict()
    records: list[StrideRecord] = []

    for side, ic, toes in (("l", events.ic_l, events.to_l), ("r", events.ic_r, events.to_r)):
        contra_ic = events.ic_r if side == "l" else events.ic_l
        hip = angle_map[f"hip_{side}"]
        knee = angle_map[f"knee_{side}"]
        ankle = angle_map[f"ankle_{side}"]
        ic = np.sort(np.asarray(ic, dtype=float))
        for i, t0 in enumerate(ic[:-1]):
            t1 = float(ic[i + 1])
            duration = t1 - t0
            if duration < min_stride_s or duration > max_stride_s:
                continue
            # Pelvis travel in the horizontal plane over the stride.
            i0 = int(round(t0 * fs))
            i1 = int(round(t1 * fs))
            i0 = int(np.clip(i0, 0, n - 1))
            i1 = int(np.clip(i1, 0, n - 1))
            delta = pelvis[i1, :2] - pelvis[i0, :2]
            stride_length = float(np.linalg.norm(delta))
            speed = stride_length / duration if duration > 0 else float("nan")

            to = _next_event(toes, t0)
            stance = swing = stance_pct = None
            if to is not None and t0 < to < t1:
                stance = to - t0
                swing = t1 - to
                stance_pct = 100.0 * stance / duration

            step_t = step_l = None
            mid = _next_event(contra_ic, t0)
            if mid is not None and t0 < mid < t1:
                step_t = mid - t0
                j = int(np.clip(round(mid * fs), 0, n - 1))
                step_l = float(np.linalg.norm(pelvis[j, :2] - pelvis[i0, :2]))

            hip_c = _interp_on_cycle(time_s, hip, t0, t1)
            knee_c = _interp_on_cycle(time_s, knee, t0, t1)
            ankle_c = _interp_on_cycle(time_s, ankle, t0, t1)
            if hip_c is None or knee_c is None or ankle_c is None:
                continue
            records.append(
                StrideRecord(
                    side=side,
                    ic=float(t0),
                    next_ic=t1,
                    toe_off=to if (to is not None and t0 < to < t1) else None,
                    stride_time_s=duration,
                    stride_length_m=stride_length,
                    speed_mps=speed,
                    stance_time_s=stance,
                    swing_time_s=swing,
                    stance_pct=stance_pct,
                    step_time_s=step_t,
                    step_length_m=step_l,
                    hip_rom_deg=float(np.nanmax(hip_c) - np.nanmin(hip_c)),
                    knee_rom_deg=float(np.nanmax(knee_c) - np.nanmin(knee_c)),
                    ankle_rom_deg=float(np.nanmax(ankle_c) - np.nanmin(ankle_c)),
                    hip_cycle=hip_c,
                    knee_cycle=knee_c,
                    ankle_cycle=ankle_c,
                )
            )
    return records


def records_to_frame(records: list[StrideRecord], **meta: object) -> pd.DataFrame:
    """Convert stride records to a table; cycle curves are dropped."""
    rows = []
    for rec in records:
        row = {
            "side": rec.side,
            "ic": rec.ic,
            "next_ic": rec.next_ic,
            "toe_off": rec.toe_off,
            "stride_time_s": rec.stride_time_s,
            "stride_length_m": rec.stride_length_m,
            "speed_mps": rec.speed_mps,
            "cadence_spm": cadence_spm(rec.stride_time_s),
            "stance_time_s": rec.stance_time_s,
            "swing_time_s": rec.swing_time_s,
            "stance_pct": rec.stance_pct,
            "step_time_s": rec.step_time_s,
            "step_length_m": rec.step_length_m,
            "hip_rom_deg": rec.hip_rom_deg,
            "knee_rom_deg": rec.knee_rom_deg,
            "ankle_rom_deg": rec.ankle_rom_deg,
        }
        row.update(meta)
        rows.append(row)
    return pd.DataFrame(rows)


def trial_summary(records: list[StrideRecord]) -> dict[str, float]:
    """Mean metrics over the strides of one trial, plus a left–right SI."""
    if not records:
        return {"n_strides": 0}

    def _mean(attr: str, side: str | None = None) -> float:
        vals = [
            getattr(r, attr)
            for r in records
            if (side is None or r.side == side) and getattr(r, attr) is not None
        ]
        vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(vals)) if vals else float("nan")

    stride_time = _mean("stride_time_s")
    left_time = _mean("stride_time_s", "l")
    right_time = _mean("stride_time_s", "r")
    left_len = _mean("stride_length_m", "l")
    right_len = _mean("stride_length_m", "r")
    return {
        "n_strides": float(len(records)),
        "n_strides_l": float(sum(r.side == "l" for r in records)),
        "n_strides_r": float(sum(r.side == "r" for r in records)),
        "stride_time_s": stride_time,
        "stride_length_m": _mean("stride_length_m"),
        "speed_mps": _mean("speed_mps"),
        "cadence_spm": cadence_spm(stride_time) if not np.isnan(stride_time) else float("nan"),
        "stance_time_s": _mean("stance_time_s"),
        "swing_time_s": _mean("swing_time_s"),
        "stance_pct": _mean("stance_pct"),
        "step_time_s": _mean("step_time_s"),
        "step_length_m": _mean("step_length_m"),
        "hip_rom_deg": _mean("hip_rom_deg"),
        "knee_rom_deg": _mean("knee_rom_deg"),
        "ankle_rom_deg": _mean("ankle_rom_deg"),
        "hip_rom_l_deg": _mean("hip_rom_deg", "l"),
        "hip_rom_r_deg": _mean("hip_rom_deg", "r"),
        "knee_rom_l_deg": _mean("knee_rom_deg", "l"),
        "knee_rom_r_deg": _mean("knee_rom_deg", "r"),
        "ankle_rom_l_deg": _mean("ankle_rom_deg", "l"),
        "ankle_rom_r_deg": _mean("ankle_rom_deg", "r"),
        "si_stride_time_pct": symmetry_index(left_time, right_time),
        "si_stride_length_pct": symmetry_index(left_len, right_len),
        "si_hip_rom_pct": symmetry_index(_mean("hip_rom_deg", "l"), _mean("hip_rom_deg", "r")),
        "si_knee_rom_pct": symmetry_index(_mean("knee_rom_deg", "l"), _mean("knee_rom_deg", "r")),
        "si_ankle_rom_pct": symmetry_index(_mean("ankle_rom_deg", "l"), _mean("ankle_rom_deg", "r")),
    }


def mean_cycle_curves(records: list[StrideRecord], side: str | None = None) -> dict[str, np.ndarray]:
    """Mean ± std of time-normalised angle curves, shape ``(3, CYCLE_SAMPLES)`` each? 

    Returns a dict of ``{joint: (mean, std)}`` arrays of length ``CYCLE_SAMPLES``.
    """
    selected = [r for r in records if side is None or r.side == side]
    out: dict[str, np.ndarray] = {}
    for name in ("hip", "knee", "ankle"):
        curves = [getattr(r, f"{name}_cycle") for r in selected if getattr(r, f"{name}_cycle") is not None]
        if not curves:
            mean = np.full(CYCLE_SAMPLES, np.nan)
            std = np.full(CYCLE_SAMPLES, np.nan)
        else:
            stacked = np.vstack(curves)
            mean = np.nanmean(stacked, axis=0)
            std = np.nanstd(stacked, axis=0, ddof=1) if stacked.shape[0] > 1 else np.zeros(CYCLE_SAMPLES)
        out[name] = np.vstack([mean, std])
    return out
