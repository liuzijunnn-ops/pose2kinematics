"""Fixed, documented parameters and the CMU trial manifest."""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Units and sampling
# ---------------------------------------------------------------------------

# CMU Graphics Lab FAQ: multiply ASF bone lengths and AMC root translations
# by (1 / 0.45) * 2.54 / 100 to convert the raw file numbers to metres.
# The :units length field in these files is 0.45; the factor is applied to
# the raw numbers, not to values already multiplied by 0.45.
# See https://mocap.cs.cmu.edu/faqs.php
CMU_LENGTH_UNIT = 0.45
CMU_METERS_PER_RAW = (1.0 / CMU_LENGTH_UNIT) * 2.54 / 100.0

# Frame rate documented on mocap.cs.cmu.edu for these locomotion subjects.
FS_HZ = 120.0

# ---------------------------------------------------------------------------
# Filtering (Winter convention)
# ---------------------------------------------------------------------------

# A 2nd-order Butterworth applied forward and backward with filtfilt has
# zero phase and a 4th-order magnitude response. This is the usual
# "4th-order zero-lag Butterworth" used on gait marker trajectories.
# Cutoff 6 Hz is a standard a-priori choice for walking kinematics
# (Winter, 2009). The same cutoff is used for running unless a sensitivity
# analysis is requested; it is not tuned on the evaluation trials.
FILTER_ORDER = 2
FILTER_CUTOFF_HZ = 6.0
FILTER_SENSITIVITY_HZ = (4.0, 6.0, 10.0)

# ---------------------------------------------------------------------------
# Gait events and strides
# ---------------------------------------------------------------------------

CYCLE_SAMPLES = 101  # 0, 1, ..., 100 % of the gait cycle
# Inclusive bounds that cover typical walking and running stride times.
MIN_STRIDE_S = 0.35
MAX_STRIDE_S = 2.50
# Minimum spacing of kinematic events, as a fraction of the estimated stride.
PEAK_DISTANCE_FRACTION = 0.60
# Virtual heel: placed as far behind the ankle as the toes are in front.
HEEL_SCALE = 1.0

# ---------------------------------------------------------------------------
# Joint landmarks
# ---------------------------------------------------------------------------

# After forward kinematics, each ASF bone's coordinate is the *distal* end
# of that bone (the landmark we want).
LANDMARKS = {
    "pelvis": "root",
    "lowerback": "lowerback",
    "l_hip": "lhipjoint",
    "l_knee": "lfemur",
    "l_ankle": "ltibia",
    "l_foot": "lfoot",
    "l_toes": "ltoes",
    "r_hip": "rhipjoint",
    "r_knee": "rfemur",
    "r_ankle": "rtibia",
    "r_foot": "rfoot",
    "r_toes": "rtoes",
}

# Canonical output frame after detection of the capture vertical and the
# walking direction: X anterior, Y left, Z up (right-handed).
AXIS_LABELS = ("X anterior", "Y left", "Z up")

# ---------------------------------------------------------------------------
# Literature ranges for comfortable adult overground walking
# ---------------------------------------------------------------------------
# These are comparison bands, not a scored accuracy target. There is no
# force-plate or optical-angle reference in the selected CMU trials.
#
# Spatiotemporal mid-points follow the healthy-adult walking values
# summarised by Perry and Burnfield (2010) and the pedestrian data
# table reproduced in Neumann, *Kinesiology of the Musculoskeletal
# System*: speed 1.37 m/s, cadence 110 steps/min, step length 0.72 m
# (stride length 1.44 m), stance about 60 % of the cycle. The intervals
# below are generous bands around those mid-points.
#
# Sagittal range-of-motion bands follow the well-known level-walking
# curves in Winter (2009) and Perry and Burnfield (2010): hip flexion–
# extension about 40°, knee flexion about 60°, ankle dorsiflexion–
# plantarflexion about 30°.

LITERATURE_WALK = {
    "speed_mps": {"low": 1.20, "high": 1.50, "typical": 1.37, "unit": "m/s"},
    "cadence_spm": {"low": 100.0, "high": 120.0, "typical": 110.0, "unit": "steps/min"},
    "stride_length_m": {"low": 1.30, "high": 1.55, "typical": 1.44, "unit": "m"},
    "stance_pct": {"low": 58.0, "high": 62.0, "typical": 60.0, "unit": "% cycle"},
    "hip_rom_deg": {"low": 35.0, "high": 50.0, "typical": 40.0, "unit": "deg"},
    "knee_rom_deg": {"low": 55.0, "high": 70.0, "typical": 60.0, "unit": "deg"},
    "ankle_rom_deg": {"low": 20.0, "high": 35.0, "typical": 30.0, "unit": "deg"},
}

CMU_BASE_URL = "https://mocap.cs.cmu.edu/subjects"
CMU_HOME = "https://mocap.cs.cmu.edu/"


@dataclass(frozen=True)
class TrialSpec:
    """One locomotion trial from the CMU Graphics Lab database."""

    subject: int
    trial: int
    condition: str  # walk, slow_walk, brisk_walk, run
    label: str  # official motion description
    fs: float = FS_HZ
    asf_sha256: str = ""
    amc_sha256: str = ""

    @property
    def trial_id(self) -> str:
        return f"{self.subject:02d}_{self.trial:02d}"

    @property
    def asf_name(self) -> str:
        return f"{self.subject:02d}.asf"

    @property
    def amc_name(self) -> str:
        return f"{self.trial_id}.amc"


def _t(
    subject: int,
    trial: int,
    condition: str,
    label: str,
    asf_sha256: str,
    amc_sha256: str,
) -> TrialSpec:
    return TrialSpec(
        subject=subject,
        trial=trial,
        condition=condition,
        label=label,
        asf_sha256=asf_sha256,
        amc_sha256=amc_sha256,
    )


# SHA-256 digests were computed on 2026-11-30 from the files served at
# mocap.cs.cmu.edu. The downloader verifies them after every fetch.
ASF_SHA256 = {
    7: "c29414591d76a34885bff0b04a2666bf9659f869751a2549591c55277cf95b04",
    8: "bcef1f4ec4741c1790ad488504fb0d46f2bf8409f75c7b9c88955f03c39852c9",
    9: "be10dbce393fd60a2d322410032d618757afcc5bb2f7a508d887c5b0213f1897",
    16: "2323f876564610f84bfbec9b90b8ebffb57515673b7f4a45b0fb0849af465bdb",
    35: "2a8e2eda3c0d7d828566b2a9a8ab36b2b8b3864110574e8b73c8f069fded416c",
    38: "599c53ef85cef2f1037db51bbaebe2a83781219a4df7df5f13a0978e34ba1206",
}

TRIALS: tuple[TrialSpec, ...] = (
    # Subject 07 — walk, slow walk, brisk walk
    _t(7, 1, "walk", "walk", ASF_SHA256[7], "3ca8e8b834481c97c32e9dd555f8c9023e33b6c52d93c9d556c83570204bf3f2"),
    _t(7, 2, "walk", "walk", ASF_SHA256[7], "a6062c6c6bce037241d345ca8d802ab36a5cf003b60f759aa7b1db545219c065"),
    _t(7, 3, "walk", "walk", ASF_SHA256[7], "9aa43e0939fedb19d0e455c2cb5258967ade4d0e62423c32503d2ec1f9be3b8a"),
    _t(7, 4, "slow_walk", "slow walk", ASF_SHA256[7], "c37994b8eefa0cf30d1822db05e698f7ce6098400b462cc0fadd185cafa3301e"),
    _t(7, 5, "slow_walk", "slow walk", ASF_SHA256[7], "edbdaec9b02746908e03efa6db9e65e0eece6659296f4602edb818135e4f6eaa"),
    _t(7, 6, "walk", "walk", ASF_SHA256[7], "2faa3808372f4253bf60da13cbcadb50563bc4a6a5e93acec27f20d4f83cc550"),
    _t(7, 12, "brisk_walk", "brisk walk", ASF_SHA256[7], "f017a78b4431e73ade6cd20d0d2323fc6e451dd4e43c247ddb19a19e6a2df6f2"),
    # Subject 08 — walk, slow walk
    _t(8, 1, "walk", "walk", ASF_SHA256[8], "419bd4d87d873de13a57791f12008b107acc4a24abbc678332423390921d082c"),
    _t(8, 2, "walk", "walk", ASF_SHA256[8], "0e4e5a9952f33a87f6c170000268bbff2826f44801701906c5ad9b7026a27551"),
    _t(8, 3, "walk", "walk", ASF_SHA256[8], "e2bcca35836888e36dad9f65e7b94131058dc90b04d682c0dd337ef83bbd71d0"),
    _t(8, 4, "slow_walk", "slow walk", ASF_SHA256[8], "518cf5b5e4815fe2f8e7a6f464dc8d362331994973ec27be2a3e11516c8da926"),
    # Subject 09 — run
    _t(9, 1, "run", "run", ASF_SHA256[9], "02c94e8c2d4d2ff05f9a784f06403700c2c9d7caedd9bd92b50284d1a05f2bee"),
    _t(9, 2, "run", "run", ASF_SHA256[9], "9e618b1c3897776e98485ad01509708b1e5190c76fc630ad6db9ccb12529b927"),
    _t(9, 3, "run", "run", ASF_SHA256[9], "2d2114dcc00c3e4d5f08b95e36a7e82883804d3dcfbcb1a4a5c976eebbc538b1"),
    _t(9, 4, "run", "run", ASF_SHA256[9], "8dab7838b13302ba49183cb506c25832d9ae398c229c690a6cdb580551064771"),
    # Subject 16 — straight walk and run/jog only (turns and veers excluded)
    _t(16, 15, "walk", "walk", ASF_SHA256[16], "0873a7753a04c34de2a94dc768b61ef4ed8395f0bd351c2019864b16883b0f89"),
    _t(16, 16, "walk", "walk", ASF_SHA256[16], "b8ec17da1da966b886215e5c4974d29d63beefd72a68139134e2863cce0a6316"),
    _t(16, 21, "walk", "walk", ASF_SHA256[16], "351283886a5fcc555f187068955472b284f00c51df44d612a1a21da271f1ad92"),
    _t(16, 31, "walk", "walk", ASF_SHA256[16], "25f37eb959b54e9a0f69920020b944f4f7b2899eb98675ce15e82ccc1ad714b5"),
    _t(16, 35, "run", "run/jog", ASF_SHA256[16], "28e83b8ee8ff46e15cb7d41d5e77faaefe3e06cf165f05fb18dd348457bdf387"),
    _t(16, 36, "run", "run/jog", ASF_SHA256[16], "d0b511189db92f754c63a3cf0d93b71ebd67cea8b657f57d722c48b9896ba5a9"),
    # Subject 35 — walk and run/jog
    _t(35, 1, "walk", "walk", ASF_SHA256[35], "0743f4ea48e7e199cd56b2810b5ce81f8ede08d32ff79aa4e363c44cc4fe33aa"),
    _t(35, 2, "walk", "walk", ASF_SHA256[35], "c2573ac32712c503d0d957a4708e0f3488348269485cdc7b00266b44d116c903"),
    _t(35, 3, "walk", "walk", ASF_SHA256[35], "268e87ca19726fe03a66b4f792e3226706afe8a393ab1587a8794de6b43dc447"),
    _t(35, 4, "walk", "walk", ASF_SHA256[35], "fa0f78d04aa0228959bb517c311da1f013c385259d5de93781dbb26b1e9bd08a"),
    _t(35, 17, "run", "run/jog", ASF_SHA256[35], "8096cd53878242dbc35e987288cef6ae81d4e1c0e207086639bbed5cc06c8fee"),
    _t(35, 18, "run", "run/jog", ASF_SHA256[35], "b83673d6f66b56eef95beda511ebca7ae9c759c1a1694c852bc602623430aa42"),
    _t(35, 19, "run", "run/jog", ASF_SHA256[35], "f7b771807befc5c353d3df94ee302faef03803d3598b97de583aeb1df5e12081"),
    _t(35, 20, "run", "run/jog", ASF_SHA256[35], "3b5fe500fac72ee62628701f78bd8069a146a556acbe6e08285732a008c3d62f"),
    # Subject 38 — straight walk (the circular run and turning walk are excluded)
    _t(38, 1, "walk", "walk", ASF_SHA256[38], "ae5d04d47ca1e4b95253dbb4d9dafb692a77e91fca4757c4a560469c329187b7"),
    _t(38, 2, "walk", "walk", ASF_SHA256[38], "e5d28240cf4c1eca8ff355279c048024bce8549abfeadb85dc96e32b81b5f327"),
)

CONDITION_ORDER = ("slow_walk", "walk", "brisk_walk", "run")
CONDITION_LABELS = {
    "slow_walk": "Slow walk",
    "walk": "Walk",
    "brisk_walk": "Brisk walk",
    "run": "Run",
}

__all__ = [
    "AXIS_LABELS",
    "CMU_BASE_URL",
    "CMU_HOME",
    "CMU_LENGTH_UNIT",
    "CMU_METERS_PER_RAW",
    "CONDITION_LABELS",
    "CONDITION_ORDER",
    "CYCLE_SAMPLES",
    "FILTER_CUTOFF_HZ",
    "FILTER_ORDER",
    "FILTER_SENSITIVITY_HZ",
    "FS_HZ",
    "HEEL_SCALE",
    "LANDMARKS",
    "LITERATURE_WALK",
    "MAX_STRIDE_S",
    "MIN_STRIDE_S",
    "PEAK_DISTANCE_FRACTION",
    "TRIALS",
    "TrialSpec",
]
