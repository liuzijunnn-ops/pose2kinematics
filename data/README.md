# Data directory

Raw CMU Graphics Lab Motion Capture files are **not** stored in this
repository. They remain under the database terms at
[mocap.cs.cmu.edu](https://mocap.cs.cmu.edu/) and can be downloaded with:

```bash
p2k download
```

This writes only the selected walking and running trials listed in
`pose2kinematics.constants.TRIALS` to `data/raw/<subject>/`. Each file is
checked against a SHA-256 digest recorded in that manifest (computed from
the files served by mocap.cs.cmu.edu on 2026-11-30). See the project
README for the citation, the NSF acknowledgement, and the terms of use.

`examples/synthetic_walk.csv` is a small, MIT-licensed synthetic walking
clip with known stride time, stride length, speed, cadence, and stance
fraction, so that `p2k demo` can run without downloading anything. It is
not a recording of a person and is not a substitute for the CMU
evaluation.

Bone lengths and root translations in the CMU ASF/AMC files are converted
to metres with the scale given in the database FAQ:
`(1 / 0.45) * 2.54 / 100`.
