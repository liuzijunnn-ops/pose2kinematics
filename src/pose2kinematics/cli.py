"""Command-line interface: demo, download, evaluate, and the combined run path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from pose2kinematics import __version__
from pose2kinematics.angles import compute_angles
from pose2kinematics.constants import FILTER_CUTOFF_HZ
from pose2kinematics.data import default_data_dir, default_example_path, download_dataset, load_example
from pose2kinematics.events import detect_events
from pose2kinematics.metrics import extract_strides, trial_summary
from pose2kinematics.signal_utils import filter_trajectories
from pose2kinematics.synthetic import SyntheticTruth, right_angle_pose


def _add_data_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory for downloaded CMU ASF/AMC files (default: ./data/raw, or $P2K_DATA).",
    )


def _print_demo(summary: dict[str, float], truth: SyntheticTruth, knee_l: float, knee_r: float) -> None:
    def _fmt(name: str, measured: float, expected: float, unit: str, tol: str) -> None:
        err = measured - expected
        print(f"  {name:22s}  measured={measured:7.3f} {unit}  expected={expected:7.3f} {unit}  error={err:+7.3f}  ({tol})")

    print("Bundled synthetic walk (MIT-licensed, not a recording of a person).")
    print(
        f"This is a smoke test of the pipeline, not the CMU evaluation in results/.  "
        f"fs={truth.fs:g} Hz, duration={truth.duration_s:g} s."
    )
    n = int(summary.get("n_strides", 0))
    print(f"Detected {n} complete strides (left + right).")
    _fmt("stride time", summary["stride_time_s"], truth.stride_time_s, "s", "known")
    _fmt("stride length", summary["stride_length_m"], truth.stride_length_m, "m", "known")
    _fmt("speed", summary["speed_mps"], truth.speed_mps, "m/s", "known")
    _fmt("cadence", summary["cadence_spm"], truth.cadence_spm, "steps/min", "known")
    if not np.isnan(summary.get("stance_pct", float("nan"))):
        _fmt("stance fraction", summary["stance_pct"], truth.stance_pct, "%", "known")
    pose = right_angle_pose()
    pose_angles = compute_angles(pose)
    print("Known-geometry pose (single frame, not part of the walk):")
    print(f"  left knee flexion         {float(pose_angles.knee_l[0]):7.2f} deg   expected=  0.00 deg")
    print(f"  right knee flexion        {float(pose_angles.knee_r[0]):7.2f} deg   expected= 90.00 deg")
    print(f"  left ankle DF             {float(pose_angles.ankle_l[0]):7.2f} deg   expected=  0.00 deg")
    print(f"  left hip FE               {float(pose_angles.hip_l[0]):7.2f} deg   expected=  0.00 deg")
    # Silence unused if filter changed the walk slightly — still printed above.
    _ = (knee_l, knee_r)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="p2k",
        description=(
            "Extract lower-limb joint angles and spatiotemporal gait metrics "
            "from 3D pose / mocap trajectories for movement assessment."
        ),
    )
    parser.add_argument("--version", action="version", version=f"pose2kinematics {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download the selected CMU walking and running trials.")
    _add_data_dir(p_dl)
    p_dl.add_argument("--force", action="store_true", help="Re-download even if the files already exist.")

    p_ev = sub.add_parser("evaluate", help="Compute metrics on downloaded trials and write tables and figures.")
    _add_data_dir(p_ev)
    p_ev.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for CSV / Markdown tables.")
    p_ev.add_argument("--figure-dir", type=Path, default=Path("figures"), help="Directory for PNG figures.")
    p_ev.add_argument("--cutoff-hz", type=float, default=FILTER_CUTOFF_HZ, help="Low-pass cutoff in Hz (default: 6).")

    p_run = sub.add_parser("run", help="Download the selected trials if needed, then evaluate.")
    _add_data_dir(p_run)
    p_run.add_argument("--output-dir", type=Path, default=Path("results"))
    p_run.add_argument("--figure-dir", type=Path, default=Path("figures"))
    p_run.add_argument("--cutoff-hz", type=float, default=FILTER_CUTOFF_HZ)
    p_run.add_argument("--force-download", action="store_true")

    p_demo = sub.add_parser(
        "demo",
        help="Run the pipeline on the bundled synthetic walk (no download).",
    )
    p_demo.add_argument(
        "--example",
        type=Path,
        default=None,
        help="Synthetic CSV (default: data/examples/synthetic_walk.csv).",
    )
    p_demo.add_argument("--cutoff-hz", type=float, default=FILTER_CUTOFF_HZ)

    args = parser.parse_args(argv)
    data_dir = args.data_dir if getattr(args, "data_dir", None) is not None else default_data_dir()

    if args.command == "download":
        path = download_dataset(data_dir, force=args.force)
        print(f"Dataset ready at {path}")
        return 0

    if args.command in {"evaluate", "run"}:
        if args.command == "run":
            download_dataset(data_dir, force=args.force_download)
        from pose2kinematics.evaluate import run_evaluation

        run_evaluation(data_dir, args.output_dir, args.figure_dir, cutoff_hz=args.cutoff_hz)
        return 0

    if args.command == "demo":
        path = args.example if args.example is not None else default_example_path()
        try:
            positions, fs = load_example(path)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        filtered = filter_trajectories(positions, fs=fs, cutoff_hz=args.cutoff_hz)
        angles = compute_angles(filtered)
        events = detect_events(filtered, fs=fs)
        strides = extract_strides(filtered, angles, events, fs=fs)
        summary = trial_summary(strides)
        truth = SyntheticTruth()
        _print_demo(summary, truth, float(np.nanmean(angles.knee_l)), float(np.nanmean(angles.knee_r)))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
