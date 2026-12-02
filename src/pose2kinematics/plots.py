"""Publication-style figures for the movement-assessment report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import os
import matplotlib

# These modules only write PNG files. Use a non-interactive backend unless
# the caller already chose one (e.g. MPLBACKEND=TkAgg).
if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")

from matplotlib import pyplot as plt

from pose2kinematics.constants import CONDITION_LABELS, CONDITION_ORDER, CYCLE_SAMPLES
from pose2kinematics.events import virtual_heel

CONDITION_COLORS = {
    "slow_walk": "#0072B2",
    "walk": "#009E73",
    "brisk_walk": "#E69F00",
    "run": "#D55E00",
}
JOINT_COLORS = {"hip": "#0072B2", "knee": "#D55E00", "ankle": "#009E73"}
SIDE_STYLE = {"l": "-", "r": "--"}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save(fig: plt.Figure, dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return dest


def plot_cycle_angles(cycles: pd.DataFrame, dest: Path, *, condition: str = "walk") -> Path:
    """Mean ± SD sagittal angles versus percent gait cycle (comfortable walk)."""
    _apply_style()
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.4), sharex=True)
    titles = {"hip": "Hip flexion–extension (deg)", "knee": "Knee flexion (deg)", "ankle": "Ankle dorsiflexion (deg)"}
    pct = np.linspace(0.0, 100.0, CYCLE_SAMPLES)
    for ax, joint in zip(axes, ("hip", "knee", "ankle")):
        for side, label in (("l", "Left"), ("r", "Right")):
            sub = cycles[
                (cycles["condition"] == condition)
                & (cycles["joint"] == joint)
                & (cycles["side"] == side)
            ].sort_values("cycle_pct")
            if sub.empty:
                continue
            mean = sub["mean_deg"].to_numpy()
            std = sub["std_deg"].to_numpy()
            x = sub["cycle_pct"].to_numpy()
            color = JOINT_COLORS[joint]
            ax.plot(x, mean, SIDE_STYLE[side], color=color, lw=1.6, label=label)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
        ax.set_ylabel(titles[joint])
        ax.legend(frameon=False, loc="upper right")
    axes[-1].set_xlabel("Gait cycle (%), initial contact to next ipsilateral contact")
    axes[0].set_title("Comfortable walk: sagittal angles (mean ± SD across strides)")
    axes[-1].set_xlim(0, 100)
    return _save(fig, dest)


def plot_spatiotemporal(by_condition: pd.DataFrame, dest: Path) -> Path:
    """Speed, cadence, stride length, and stance fraction by condition."""
    _apply_style()
    metrics = [
        ("speed_mps", "Walking / running speed (m/s)"),
        ("cadence_spm", "Cadence (steps/min)"),
        ("stride_length_m", "Stride length (m)"),
        ("stance_pct", "Stance (% of gait cycle)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.6))
    present = [c for c in CONDITION_ORDER if c in set(by_condition["condition"])]
    x = np.arange(len(present))
    for ax, (col, title) in zip(axes, metrics):
        means = []
        stds = []
        colors = []
        for cond in present:
            rec = by_condition[by_condition["condition"] == cond].iloc[0]
            means.append(rec[f"{col}_mean"])
            stds.append(rec[f"{col}_std"])
            colors.append(CONDITION_COLORS[cond])
        ax.bar(x, means, yerr=stds, color=colors, width=0.7, capsize=3, error_kw={"lw": 1.0})
        ax.set_xticks(x, [CONDITION_LABELS[c] for c in present], rotation=25, ha="right")
        ax.set_ylabel(title)
    fig.suptitle("Spatiotemporal metrics by locomotion condition (mean ± SD of trial means)")
    return _save(fig, dest)


def plot_rom_vs_literature(lit: pd.DataFrame, dest: Path) -> Path:
    """Walking ROM (and selected spatiotemporal metrics) against literature bands."""
    _apply_style()
    # Two panels: spatiotemporal and ROM, each with a literature band.
    spat = ["speed_mps", "cadence_spm", "stride_length_m", "stance_pct"]
    rom = ["hip_rom_deg", "knee_rom_deg", "ankle_rom_deg"]
    labels = {
        "speed_mps": "Speed\n(m/s)",
        "cadence_spm": "Cadence\n(steps/min)",
        "stride_length_m": "Stride length\n(m)",
        "stance_pct": "Stance\n(% cycle)",
        "hip_rom_deg": "Hip FE\nROM (deg)",
        "knee_rom_deg": "Knee FE\nROM (deg)",
        "ankle_rom_deg": "Ankle DF/PF\nROM (deg)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    for ax, cols, title in (
        (axes[0], spat, "Spatiotemporal vs published walking bands"),
        (axes[1], rom, "Sagittal ROM vs published walking bands"),
    ):
        # Normalise each metric by its literature typical so they share an axis?
        # That is hard to read. Instead plot raw values with twin... no, different units.
        # Better: plot measured mean as a point with SD, and a grey band for literature,
        # one group per metric, using the raw units and a broken / faceted look.
        # Simplest readable approach: horizontal bars of measured mean, error bars,
        # and a rectangular literature band in the background — but units differ
        # in the spatiotemporal panel.
        # I'll use one small column of points per metric with its own y-scale
        # via a normalised "fraction of literature typical".
        xs = np.arange(len(cols))
        meas, err, typ, lo, hi = [], [], [], [], []
        for col in cols:
            rec = lit[lit["metric"] == col].iloc[0]
            typ_v = rec["literature_typical"]
            meas.append(rec["measured_mean"] / typ_v)
            err.append(rec["measured_std"] / typ_v)
            typ.append(1.0)
            lo.append(rec["literature_low"] / typ_v)
            hi.append(rec["literature_high"] / typ_v)
        for i, (l, h) in enumerate(zip(lo, hi)):
            ax.fill_between([i - 0.3, i + 0.3], l, h, color="#BBBBBB", alpha=0.6, linewidth=0, zorder=1)
        ax.axhline(1.0, color="#666666", lw=1.0, ls=":", zorder=2)
        ax.errorbar(
            xs,
            meas,
            yerr=err,
            fmt="o",
            color="#0072B2",
            ms=7,
            capsize=4,
            zorder=3,
            label="Measured mean ± SD",
        )
        ax.set_xticks(xs, [labels[c] for c in cols])
        ax.set_ylabel("Value / literature typical")
        ax.set_title(title)
        ax.set_ylim(0.0, max(1.6, max(np.array(meas) + np.array(err)) * 1.15))
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Comfortable-walk means compared with published healthy-adult walking values", y=1.03)
    return _save(fig, dest)


def plot_symmetry(trial_table: pd.DataFrame, dest: Path) -> Path:
    """Left–right Robinson symmetry index on comfortable-walk trials."""
    _apply_style()
    walk = trial_table[trial_table["condition"] == "walk"]
    cols = [
        ("si_stride_time_pct", "Stride time"),
        ("si_stride_length_pct", "Stride length"),
        ("si_hip_rom_pct", "Hip ROM"),
        ("si_knee_rom_pct", "Knee ROM"),
        ("si_ankle_rom_pct", "Ankle ROM"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    data = [walk[c].dropna().to_numpy() for c, _ in cols]
    positions = np.arange(1, len(cols) + 1)
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        medianprops={"color": "#000000", "lw": 1.4},
        whiskerprops={"color": "#333333"},
        capprops={"color": "#333333"},
        flierprops={"marker": "o", "color": "#333333", "alpha": 0.6, "ms": 4},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#56B4E9")
        patch.set_edgecolor("#333333")
    ax.axhline(10.0, color="#D55E00", ls="--", lw=1.0, label="10% SI reference")
    ax.set_xticks(positions, [lab for _, lab in cols], rotation=15, ha="right")
    ax.set_ylabel("Robinson symmetry index (%)")
    ax.set_title("Left–right symmetry on comfortable-walk trials (lower is more symmetric)")
    ax.legend(frameon=False)
    return _save(fig, dest)


def plot_filter_sensitivity(sensitivity: pd.DataFrame, dest: Path) -> Path:
    """Walking ROM as a function of the low-pass cutoff."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for col, label, color in (
        ("hip_rom_deg", "Hip FE", JOINT_COLORS["hip"]),
        ("knee_rom_deg", "Knee FE", JOINT_COLORS["knee"]),
        ("ankle_rom_deg", "Ankle DF/PF", JOINT_COLORS["ankle"]),
    ):
        ax.errorbar(
            sensitivity["cutoff_hz"],
            sensitivity[f"{col}_mean"],
            yerr=sensitivity[f"{col}_std"],
            fmt="-o",
            color=color,
            label=label,
            capsize=4,
            lw=1.6,
            ms=6,
        )
    ax.set_xlabel("Low-pass cutoff (Hz)")
    ax.set_ylabel("Comfortable-walk ROM (deg)")
    ax.set_title("Filter sensitivity: walking ROM at 4, 6, and 10 Hz cutoffs")
    ax.legend(frameon=False)
    ax.set_xticks(list(sensitivity["cutoff_hz"]))
    return _save(fig, dest)


def plot_example_trial(example, dest: Path, *, window_s: float = 4.0) -> Path:
    """Foot-relative-to-pelvis traces with detected IC and toe-off."""
    trial, filtered, angles, strides = example
    _apply_style()
    fs = trial.fs
    n = filtered["pelvis"].shape[0]
    t = np.arange(n) / fs
    # Mid-trial window.
    mid = 0.45 * trial.duration_s
    t0 = max(0.0, mid - window_s / 2.0)
    t1 = min(trial.duration_s, t0 + window_s)
    mask = (t >= t0) & (t <= t1)

    fig, axes = plt.subplots(3, 1, figsize=(8.8, 7.0), sharex=True)
    # Panel 1: relative heel / toe AP
    pelvis = filtered["pelvis"]
    for side, color in (("l", "#0072B2"), ("r", "#D55E00")):
        heel = virtual_heel(filtered, side)
        rel_heel = heel[:, 0] - pelvis[:, 0]
        rel_toe = filtered[f"{side}_toes"][:, 0] - pelvis[:, 0]
        axes[0].plot(t[mask], rel_heel[mask], color=color, lw=1.3, label=f"{side.upper()} heel − pelvis")
        axes[0].plot(t[mask], rel_toe[mask], color=color, lw=1.0, ls="--", label=f"{side.upper()} toes − pelvis")
        ics = [s.ic for s in strides if s.side == side]
        tos = [s.toe_off for s in strides if s.side == side and s.toe_off is not None]
        for tau in ics:
            if t0 <= tau <= t1:
                axes[0].axvline(tau, color=color, lw=0.8, alpha=0.7)
        for tau in tos:
            if t0 <= tau <= t1:
                axes[0].axvline(tau, color=color, lw=0.8, ls=":", alpha=0.7)
    axes[0].set_ylabel("Anterior position\nrelative to pelvis (m)")
    axes[0].set_title(
        f"Example trial {trial.trial_id} ({trial.spec.label}): "
        "Zeni events on foot kinematics (solid IC, dotted toe-off)"
    )
    axes[0].legend(frameon=False, ncol=2, fontsize=8)

    # Panel 2: knee angles
    for side, color, label in (("l", "#0072B2", "Left knee"), ("r", "#D55E00", "Right knee")):
        y = angles.as_dict()[f"knee_{side}"]
        axes[1].plot(t[mask], y[mask], color=color, lw=1.3, label=label)
    axes[1].set_ylabel("Knee flexion (deg)")
    axes[1].legend(frameon=False)

    # Panel 3: hip and ankle, left only for readability plus right hip
    axes[2].plot(t[mask], angles.hip_l[mask], color="#0072B2", lw=1.3, label="Left hip FE")
    axes[2].plot(t[mask], angles.hip_r[mask], color="#56B4E9", lw=1.2, ls="--", label="Right hip FE")
    axes[2].plot(t[mask], angles.ankle_l[mask], color="#009E73", lw=1.3, label="Left ankle DF")
    axes[2].plot(t[mask], angles.ankle_r[mask], color="#009E73", lw=1.2, ls="--", label="Right ankle DF")
    axes[2].set_ylabel("Angle (deg)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(frameon=False, ncol=2, fontsize=8)
    axes[2].set_xlim(t0, t1)
    return _save(fig, dest)


def write_figures(
    figure_dir: Path,
    *,
    trial_table: pd.DataFrame,
    by_condition: pd.DataFrame,
    lit: pd.DataFrame,
    sensitivity: pd.DataFrame,
    cycles: pd.DataFrame,
    example,
) -> dict[str, Path]:
    figure_dir = Path(figure_dir)
    paths = {
        "cycle_angles": plot_cycle_angles(cycles, figure_dir / "gait_cycle_angles.png"),
        "spatiotemporal": plot_spatiotemporal(by_condition, figure_dir / "spatiotemporal_by_condition.png"),
        "literature": plot_rom_vs_literature(lit, figure_dir / "walk_vs_literature.png"),
        "symmetry": plot_symmetry(trial_table, figure_dir / "left_right_symmetry.png"),
        "filter": plot_filter_sensitivity(sensitivity, figure_dir / "filter_sensitivity.png"),
    }
    if example is not None:
        paths["example"] = plot_example_trial(example, figure_dir / "example_trial_events.png")
    return paths
