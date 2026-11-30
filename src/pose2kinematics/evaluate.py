"""Batch evaluation: joint angles, gait events, tables, and figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pose2kinematics.angles import JointAngles, compute_angles
from pose2kinematics.constants import (
    CONDITION_LABELS,
    CONDITION_ORDER,
    CYCLE_SAMPLES,
    FILTER_CUTOFF_HZ,
    FILTER_ORDER,
    FILTER_SENSITIVITY_HZ,
    LITERATURE_WALK,
    TRIALS,
)
from pose2kinematics.data import Trial, iter_trials
from pose2kinematics.events import detect_events
from pose2kinematics.metrics import (
    extract_strides,
    mean_cycle_curves,
    records_to_frame,
    trial_summary,
)
from pose2kinematics.signal_utils import filter_trajectories


def process_trial(
    trial: Trial,
    *,
    cutoff_hz: float = FILTER_CUTOFF_HZ,
    order: int = FILTER_ORDER,
) -> tuple[dict, JointAngles, list, dict[str, float]]:
    """Filter, compute angles and events, and summarise one trial."""
    filtered = filter_trajectories(trial.positions, fs=trial.fs, cutoff_hz=cutoff_hz, order=order)
    angles = compute_angles(filtered)
    events = detect_events(filtered, fs=trial.fs)
    strides = extract_strides(filtered, angles, events, fs=trial.fs)
    summary = trial_summary(strides)
    summary.update(
        {
            "trial_id": trial.trial_id,
            "subject": trial.spec.subject,
            "trial": trial.spec.trial,
            "condition": trial.spec.condition,
            "label": trial.spec.label,
            "n_samples": trial.n_samples,
            "duration_s": trial.duration_s,
            "cutoff_hz": cutoff_hz,
            "n_ic_l": int(events.ic_l.size),
            "n_ic_r": int(events.ic_r.size),
            "n_to_l": int(events.to_l.size),
            "n_to_r": int(events.to_r.size),
        }
    )
    return filtered, angles, strides, summary


def _mean_std(series: pd.Series) -> tuple[float, float, int]:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return float("nan"), float("nan"), 0
    if len(vals) == 1:
        return float(vals.iloc[0]), 0.0, 1
    return float(vals.mean()), float(vals.std(ddof=1)), int(len(vals))


def _format_mean_std(mean: float, std: float, digits: int = 3) -> str:
    if np.isnan(mean):
        return "—"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


METRIC_COLUMNS = [
    "speed_mps",
    "cadence_spm",
    "stride_time_s",
    "stride_length_m",
    "step_length_m",
    "stance_pct",
    "stance_time_s",
    "swing_time_s",
    "hip_rom_deg",
    "knee_rom_deg",
    "ankle_rom_deg",
    "si_stride_time_pct",
    "si_stride_length_pct",
    "si_hip_rom_pct",
    "si_knee_rom_pct",
    "si_ankle_rom_pct",
]


def aggregate(trial_table: pd.DataFrame, group: str) -> pd.DataFrame:
    """Mean ± std of trial-level means, grouped by ``group`` (or overall)."""
    rows = []
    if group == "overall":
        groups = [("all", trial_table)]
    else:
        groups = list(trial_table.groupby(group, sort=False))
    for key, sub in groups:
        row: dict[str, object] = {group: key, "n_trials": int(len(sub)), "n_subjects": int(sub["subject"].nunique())}
        row["n_strides"] = int(sub["n_strides"].sum()) if "n_strides" in sub else 0
        for col in METRIC_COLUMNS:
            if col not in sub.columns:
                continue
            mean, std, n = _mean_std(sub[col])
            row[f"{col}_mean"] = mean
            row[f"{col}_std"] = std
            row[f"{col}_n"] = n
        rows.append(row)
    frame = pd.DataFrame(rows)
    if group == "condition" and "condition" in frame.columns:
        frame["_ord"] = frame["condition"].map({c: i for i, c in enumerate(CONDITION_ORDER)})
        frame = frame.sort_values("_ord").drop(columns="_ord")
    return frame.reset_index(drop=True)


def literature_comparison(walk_trials: pd.DataFrame) -> pd.DataFrame:
    """Compare walking trial means to published comfortable-walking bands."""
    mapping = {
        "speed_mps": "speed_mps",
        "cadence_spm": "cadence_spm",
        "stride_length_m": "stride_length_m",
        "stance_pct": "stance_pct",
        "hip_rom_deg": "hip_rom_deg",
        "knee_rom_deg": "knee_rom_deg",
        "ankle_rom_deg": "ankle_rom_deg",
    }
    rows = []
    for col, key in mapping.items():
        band = LITERATURE_WALK[key]
        mean, std, n = _mean_std(walk_trials[col])
        inside = (not np.isnan(mean)) and (band["low"] <= mean <= band["high"])
        rows.append(
            {
                "metric": col,
                "unit": band["unit"],
                "measured_mean": mean,
                "measured_std": std,
                "n_trials": n,
                "literature_typical": band["typical"],
                "literature_low": band["low"],
                "literature_high": band["high"],
                "mean_inside_band": bool(inside),
            }
        )
    return pd.DataFrame(rows)


def cycle_table(strides_by_condition: dict[str, list]) -> pd.DataFrame:
    rows = []
    pct = np.linspace(0.0, 100.0, CYCLE_SAMPLES)
    for condition, records in strides_by_condition.items():
        for side in ("l", "r", None):
            curves = mean_cycle_curves(records, side=side)
            side_label = side if side is not None else "both"
            for joint, stacked in curves.items():
                for i, p in enumerate(pct):
                    rows.append(
                        {
                            "condition": condition,
                            "side": side_label,
                            "joint": joint,
                            "cycle_pct": p,
                            "mean_deg": float(stacked[0, i]),
                            "std_deg": float(stacked[1, i]),
                        }
                    )
    return pd.DataFrame(rows)


def _write_markdown(
    path: Path,
    trial_table: pd.DataFrame,
    by_condition: pd.DataFrame,
    by_subject_walk: pd.DataFrame,
    lit: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    lines = [
        "# pose2kinematics results",
        "",
        "Numbers in this file were written by `p2k evaluate` / `p2k run`.",
        "They are trial-level means, then mean ± standard deviation across trials",
        "(or across walking subjects). Angles are in degrees, lengths in metres,",
        "times in seconds, cadence in steps/min, speed in m/s.",
        "",
        f"Default filter: 4th-order zero-lag Butterworth, cutoff {FILTER_CUTOFF_HZ:g} Hz.",
        "",
        "## By condition (mean ± SD of trial means)",
        "",
    ]

    def _row(frame: pd.DataFrame, key_col: str, key, cols: list[str], digits: dict[str, int]) -> list[str]:
        sub = frame[frame[key_col] == key]
        if sub.empty:
            return ["—"] * len(cols)
        out = []
        rec = sub.iloc[0]
        for col in cols:
            out.append(_format_mean_std(rec[f"{col}_mean"], rec[f"{col}_std"], digits.get(col, 3)))
        return out

    spat = ["speed_mps", "cadence_spm", "stride_length_m", "stride_time_s", "stance_pct"]
    spat_d = {"speed_mps": 3, "cadence_spm": 1, "stride_length_m": 3, "stride_time_s": 3, "stance_pct": 1}
    lines.append("| Condition | Trials | Strides | Speed (m/s) | Cadence (steps/min) | Stride length (m) | Stride time (s) | Stance (% cycle) |")
    lines.append("|-----------|-------:|--------:|------------:|--------------------:|------------------:|----------------:|-----------------:|")
    for cond in CONDITION_ORDER:
        sub = by_condition[by_condition["condition"] == cond]
        if sub.empty:
            continue
        rec = sub.iloc[0]
        vals = _row(by_condition, "condition", cond, spat, spat_d)
        lines.append(
            f"| {CONDITION_LABELS[cond]} | {int(rec['n_trials'])} | {int(rec['n_strides'])} | "
            + " | ".join(vals)
            + " |"
        )
    lines += ["", "## Sagittal range of motion by condition (mean ± SD, deg)", ""]
    rom = ["hip_rom_deg", "knee_rom_deg", "ankle_rom_deg"]
    rom_d = {k: 1 for k in rom}
    lines.append("| Condition | Hip FE ROM | Knee FE ROM | Ankle DF/PF ROM |")
    lines.append("|-----------|-----------:|------------:|----------------:|")
    for cond in CONDITION_ORDER:
        sub = by_condition[by_condition["condition"] == cond]
        if sub.empty:
            continue
        vals = _row(by_condition, "condition", cond, rom, rom_d)
        lines.append(f"| {CONDITION_LABELS[cond]} | " + " | ".join(vals) + " |")

    walk = trial_table[trial_table["condition"] == "walk"]
    lines += [
        "",
        f"## Comfortable walk versus published healthy-adult bands (n = {len(walk)} trials)",
        "",
        "These bands are a sanity check, not an accuracy score. The CMU trials have no force-plate events and no independent optical-angle reference.",
        "",
        "| Metric | Measured mean ± SD | Literature typical (band) | Inside band? |",
        "|--------|-------------------:|---------------------------|:------------:|",
    ]
    labels = {
        "speed_mps": "Speed (m/s)",
        "cadence_spm": "Cadence (steps/min)",
        "stride_length_m": "Stride length (m)",
        "stance_pct": "Stance (% cycle)",
        "hip_rom_deg": "Hip FE ROM (deg)",
        "knee_rom_deg": "Knee FE ROM (deg)",
        "ankle_rom_deg": "Ankle DF/PF ROM (deg)",
    }
    for _, rec in lit.iterrows():
        meas = _format_mean_std(rec["measured_mean"], rec["measured_std"], 3 if rec["metric"] not in rom and rec["metric"] != "stance_pct" and rec["metric"] != "cadence_spm" else 1)
        band = f"{rec['literature_typical']:g} ({rec['literature_low']:g}–{rec['literature_high']:g})"
        flag = "yes" if rec["mean_inside_band"] else "no"
        lines.append(f"| {labels[rec['metric']]} | {meas} | {band} {rec['unit']} | {flag} |")

    lines += ["", "## Left–right symmetry on comfortable walk (Robinson SI, %)", ""]
    si_cols = ["si_stride_time_pct", "si_stride_length_pct", "si_hip_rom_pct", "si_knee_rom_pct", "si_ankle_rom_pct"]
    lines.append("| Metric | SI % (mean ± SD across walk trials) |")
    lines.append("|--------|------------------------------------:|")
    si_labels = {
        "si_stride_time_pct": "Stride time",
        "si_stride_length_pct": "Stride length",
        "si_hip_rom_pct": "Hip ROM",
        "si_knee_rom_pct": "Knee ROM",
        "si_ankle_rom_pct": "Ankle ROM",
    }
    walk_cond = by_condition[by_condition["condition"] == "walk"]
    if not walk_cond.empty:
        rec = walk_cond.iloc[0]
        for col in si_cols:
            lines.append(
                f"| {si_labels[col]} | {_format_mean_std(rec[f'{col}_mean'], rec[f'{col}_std'], 1)} |"
            )

    lines += ["", "## Filter cutoff sensitivity on comfortable-walk ROM (deg)", ""]
    lines.append("| Cutoff (Hz) | Hip ROM | Knee ROM | Ankle ROM |")
    lines.append("|------------:|--------:|---------:|----------:|")
    for cutoff in FILTER_SENSITIVITY_HZ:
        sub = sensitivity[sensitivity["cutoff_hz"] == cutoff]
        if sub.empty:
            continue
        rec = sub.iloc[0]
        lines.append(
            f"| {cutoff:g} | {_format_mean_std(rec['hip_rom_deg_mean'], rec['hip_rom_deg_std'], 1)} | "
            f"{_format_mean_std(rec['knee_rom_deg_mean'], rec['knee_rom_deg_std'], 1)} | "
            f"{_format_mean_std(rec['ankle_rom_deg_mean'], rec['ankle_rom_deg_std'], 1)} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation(
    data_dir: Path,
    output_dir: Path,
    figure_dir: Path,
    *,
    cutoff_hz: float = FILTER_CUTOFF_HZ,
) -> dict[str, Path]:
    """Process every selected trial and write CSV tables, Markdown, and figures."""
    from pose2kinematics.plots import write_figures

    output_dir = Path(output_dir)
    figure_dir = Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    trial_rows: list[dict] = []
    stride_frames: list[pd.DataFrame] = []
    strides_by_condition: dict[str, list] = {c: [] for c in CONDITION_ORDER}
    example_payload = None

    trials = iter_trials(Path(data_dir))
    print(f"Loaded {len(trials)} trials from {data_dir}")
    for trial in trials:
        filtered, angles, strides, summary = process_trial(trial, cutoff_hz=cutoff_hz)
        trial_rows.append(summary)
        if strides:
            stride_frames.append(
                records_to_frame(
                    strides,
                    trial_id=trial.trial_id,
                    subject=trial.spec.subject,
                    trial=trial.spec.trial,
                    condition=trial.spec.condition,
                )
            )
            strides_by_condition.setdefault(trial.spec.condition, []).extend(strides)
        print(
            f"  {trial.trial_id:8s}  {trial.spec.condition:11s}  "
            f"strides={int(summary.get('n_strides', 0)):3d}  "
            f"speed={summary.get('speed_mps', float('nan')):.3f} m/s  "
            f"cadence={summary.get('cadence_spm', float('nan')):.1f}  "
            f"knee ROM={summary.get('knee_rom_deg', float('nan')):.1f}°"
        )
        # Keep one comfortable-walk trial for the event figure (subject 35_01).
        if example_payload is None and trial.trial_id == "35_01":
            example_payload = (trial, filtered, angles, strides)
        elif example_payload is None and trial.spec.condition == "walk":
            example_payload = (trial, filtered, angles, strides)

    trial_table = pd.DataFrame(trial_rows)
    strides_table = pd.concat(stride_frames, ignore_index=True) if stride_frames else pd.DataFrame()
    by_condition = aggregate(trial_table, "condition")
    by_subject = aggregate(trial_table, "subject")
    walk_trials = trial_table[trial_table["condition"] == "walk"]
    by_subject_walk = aggregate(walk_trials, "subject") if len(walk_trials) else pd.DataFrame()
    overall_walk = aggregate(walk_trials, "overall") if len(walk_trials) else pd.DataFrame()
    lit = literature_comparison(walk_trials) if len(walk_trials) else pd.DataFrame()
    cycles = cycle_table(strides_by_condition)

    # Filter sensitivity: recompute ROM on walking trials only.
    sens_rows = []
    walk_specs = [s for s in TRIALS if s.condition == "walk"]
    walk_lookup = {t.trial_id: t for t in trials if t.spec.condition == "walk"}
    for cutoff in FILTER_SENSITIVITY_HZ:
        roms = []
        for spec in walk_specs:
            trial = walk_lookup[spec.trial_id]
            _, _, _, summary = process_trial(trial, cutoff_hz=cutoff)
            roms.append(summary)
        frame = pd.DataFrame(roms)
        rec = {
            "cutoff_hz": cutoff,
            "n_trials": int(len(frame)),
        }
        for col in ("hip_rom_deg", "knee_rom_deg", "ankle_rom_deg"):
            mean, std, n = _mean_std(frame[col])
            rec[f"{col}_mean"] = mean
            rec[f"{col}_std"] = std
            rec[f"{col}_n"] = n
        sens_rows.append(rec)
    sensitivity = pd.DataFrame(sens_rows)

    paths = {
        "trial_metrics": output_dir / "trial_metrics.csv",
        "stride_metrics": output_dir / "stride_metrics.csv",
        "summary_by_condition": output_dir / "summary_by_condition.csv",
        "summary_by_subject": output_dir / "summary_by_subject.csv",
        "summary_by_subject_walk": output_dir / "summary_by_subject_walk.csv",
        "summary_walk": output_dir / "summary_walk.csv",
        "literature_comparison": output_dir / "literature_comparison.csv",
        "filter_sensitivity": output_dir / "filter_sensitivity.csv",
        "cycle_angles": output_dir / "cycle_angles.csv",
        "summary_md": output_dir / "summary.md",
    }
    trial_table.to_csv(paths["trial_metrics"], index=False)
    strides_table.to_csv(paths["stride_metrics"], index=False)
    by_condition.to_csv(paths["summary_by_condition"], index=False)
    by_subject.to_csv(paths["summary_by_subject"], index=False)
    by_subject_walk.to_csv(paths["summary_by_subject_walk"], index=False)
    overall_walk.to_csv(paths["summary_walk"], index=False)
    lit.to_csv(paths["literature_comparison"], index=False)
    sensitivity.to_csv(paths["filter_sensitivity"], index=False)
    cycles.to_csv(paths["cycle_angles"], index=False)
    _write_markdown(paths["summary_md"], trial_table, by_condition, by_subject_walk, lit, sensitivity)

    write_figures(
        figure_dir,
        trial_table=trial_table,
        by_condition=by_condition,
        lit=lit,
        sensitivity=sensitivity,
        cycles=cycles,
        example=example_payload,
    )
    print(f"Wrote tables to {output_dir}")
    print(f"Wrote figures to {figure_dir}")
    return paths
