"""Forward kinematics on a tiny, hand-written ASF/AMC pair."""

from pathlib import Path

import numpy as np

from pose2kinematics.asf_amc import forward_kinematics, parse_amc, parse_asf
from pose2kinematics.constants import CMU_METERS_PER_RAW

MINI_ASF = """:version 1.10
:name mini
:units
  mass 1.0
  length 0.45
  angle deg
:root
  order TX TY TZ RX RY RZ
  axis XYZ
  position 0 0 0
  orientation 0 0 0
:bonedata
  begin
    id 1
    name thigh
    direction 0 0 -1
    length 10
    axis 0 0 0 XYZ
    dof rx
    limits (-180 180)
  end
  begin
    id 2
    name shank
    direction 0 0 -1
    length 10
    axis 0 0 0 XYZ
    dof rx
    limits (-180 180)
  end
:hierarchy
begin
root thigh
thigh shank
end
"""

# Frame 1: identity pose, root at the origin.
# Frame 2: thigh rx = 90°, so the thigh swings from -Z toward +Y
# (Rx sends (0,0,-1) to (0,1,0)). Shank rx = 0, so it continues along
# the thigh.
MINI_AMC = """:FULLY-SPECIFIED
:DEGREES
1
root 0 0 0 0 0 0
thigh 0
shank 0
2
root 0 0 0 0 0 0
thigh 90
shank 0
"""


def test_mini_skeleton_identity_and_90deg(tmp_path: Path):
    asf = tmp_path / "mini.asf"
    amc = tmp_path / "mini.amc"
    asf.write_text(MINI_ASF)
    amc.write_text(MINI_AMC)
    skeleton = parse_asf(asf)
    frames = parse_amc(amc)
    pos = forward_kinematics(skeleton, frames)
    length = 10 * CMU_METERS_PER_RAW
    # Standing: thigh end (knee) at (0,0,-L), shank end (ankle) at (0,0,-2L).
    np.testing.assert_allclose(pos["thigh"][0], [0.0, 0.0, -length], atol=1e-9)
    np.testing.assert_allclose(pos["shank"][0], [0.0, 0.0, -2 * length], atol=1e-9)
    # After +90° Rx on the thigh, both landmarks should lie on +Y.
    np.testing.assert_allclose(pos["thigh"][1], [0.0, length, 0.0], atol=1e-9)
    np.testing.assert_allclose(pos["shank"][1], [0.0, 2 * length, 0.0], atol=1e-9)
    # Bone length is conserved.
    np.testing.assert_allclose(
        np.linalg.norm(pos["thigh"] - pos["root"], axis=1), length, atol=1e-9
    )
