"""Extract lower-limb kinematics from 3D pose / mocap trajectories."""

from pose2kinematics.angles import JointAngles, compute_angles
from pose2kinematics.events import GaitEvents, detect_events
from pose2kinematics.metrics import extract_strides, trial_summary

__version__ = "0.1.1"

__all__ = [
    "GaitEvents",
    "JointAngles",
    "compute_angles",
    "detect_events",
    "extract_strides",
    "trial_summary",
    "__version__",
]
