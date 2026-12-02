# pose2kinematics

Extract **lower-limb joint angles** and **spatiotemporal gait metrics** from public 3D pose / motion-capture trajectories, and assess them as one would in sports-science or clinical movement analysis.

The evaluation below was produced by the commands in [Reproduce](#reproduce) on 31 straight-line walking and running trials from the [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu/) (six subjects). There is no trained model and no subject-specific fitting. Angles come from segment vectors after a documented low-pass filter; gait events come from foot kinematics (Zeni, Richards, and Higginson, 2008).

<p>
  <img src="figures/gait_cycle_angles.png" alt="Mean ± SD sagittal hip, knee, and ankle angles versus percent gait cycle for comfortable walking" width="900">
</p>

## Quick start

```bash
git clone https://github.com/liuzijunnn-ops/pose2kinematics.git
cd pose2kinematics
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
p2k demo                    # bundled synthetic walk; also: python -m pose2kinematics demo
pytest
```

The demo is a smoke test with known stride parameters, not the CMU evaluation below. GitHub Actions runs `pytest` and `p2k demo` on Python 3.10 and 3.12. Full reproduction is in [Reproduce](#reproduce).

## Problem

Sports-science and clinical movement assessment routinely need the same two families of numbers: sagittal hip, knee, and ankle flexion–extension, and the spatiotemporal descriptors of a stride (time, length, cadence, speed, stance and swing). Optical motion capture and 3D pose estimation can both provide joint-centre trajectories, but turning those trajectories into *repeatable, documented* kinematics is easy to get slightly wrong — filter cutoffs, sign conventions, and gait-event rules all move the numbers.

This repository is a small, original toolkit for that step. It asks a concrete question on public data: if we reconstruct 3D joint centres from CMU locomotion trials, low-pass filter them, compute sagittal angles from segment vectors, and detect initial contact and toe-off from foot kinematics, do the resulting metrics behave like healthy walking and running, and where do they not?

## Methods

### Data

The evaluation uses 31 overground trials from six CMU subjects, downloaded individually (not the full database):

| Condition | Subjects | Trials | Official labels |
|-----------|----------|--------|-----------------|
| Slow walk | 07, 08 | 3 | slow walk |
| Walk | 07, 08, 16, 35, 38 | 17 | walk |
| Brisk walk | 07 | 1 | brisk walk |
| Run | 09, 16, 35 | 10 | run or run/jog |

Trials with turns, veers, stops, or uneven terrain were excluded *a priori*. The database records these sessions at 120 Hz. ASF/AMC files give a calibrated skeleton and joint angles; this toolkit runs **forward kinematics** to world-frame joint centres, then works only from those 3D points, so the same angle and event code can be pointed at any similarly labelled pose sequence.

Bone lengths and root translations are converted to metres with the scale stated in the [CMU FAQ](https://mocap.cs.cmu.edu/faqs.php): \((1/0.45)\times 2.54/100\). After reconstruction, each trial is rotated into a right-handed anatomical frame (X anterior along the pelvis path, Y left, Z up).

### Filtering

Marker-style trajectories are low-pass filtered with a **4th-order zero-lag Butterworth** (a 2nd-order prototype applied forward and backward with `filtfilt`). The cutoff is **6 Hz**, fixed *a priori* as a standard choice for walking kinematics (Winter, 2009). The same cutoff is used for running. It was not tuned on these trials. A sensitivity check at 4, 6, and 10 Hz is reported below.

### Joint angles

Sagittal flexion–extension is the signed angle between segment vectors after projection onto the XZ (sagittal) plane.

- **Hip** flexion (+) / extension (−): thigh (hip→knee) relative to the downward pelvis axis (mid-hip→lower back). Zero is a standing alignment; positive is an anterior thigh.
- **Knee** flexion (+) / hyperextension (−): shank (knee→ankle) relative to the thigh. Zero is full extension.
- **Ankle** dorsiflexion (+) / plantarflexion (−): foot (ankle→toes) relative to a standing-neutral axis that is perpendicular to the shank and points anterior. Zero is a foot at right angles to the shank.

Units are degrees. Left and right legs are computed independently. This is a two-segment planar convention, not a full Cardan decomposition in an ISB joint coordinate system; the pelvis axis in particular is a two-landmark estimate, not a three-marker pelvic frame.

### Gait events and spatiotemporal metrics

Initial contact (IC) and toe-off (TO) are detected with the coordinate method of Zeni, Richards, and Higginson (2008), which was proposed for walking when force plates are unavailable:

- **IC** is a local maximum of the heel's anterior position relative to the pelvis.
- **TO** is a local minimum of the toe's anterior position relative to the pelvis.

The CMU skeleton has no heel joint. A **virtual heel** is placed on the backward extension of the ankle-to-toe vector, as far behind the ankle as the toes are in front. Event times are therefore kinematic estimates, not kinetic events. The database does not include force-plate contacts, so event timing is not scored against a laboratory reference.

A stride is IC to the next ipsilateral IC. Complete strides with duration between 0.35 and 2.50 s are kept. From each stride the toolkit computes:

- stride time (s), stride length (m; horizontal pelvis travel), speed (m/s), cadence (steps/min = \(120 / T_{\text{stride}}\));
- step time and step length, when a contralateral IC falls inside the stride;
- stance time, swing time, and stance percentage, when a toe-off falls inside the stride;
- per-stride sagittal ROM (max − min) at the hip, knee, and ankle.

Trial-level values are means across the strides of that trial. Condition-level values are mean ± standard deviation of those trial means. Left–right symmetry is the Robinson symmetry index, \(100 \times |L-R| / (0.5(L+R))\), computed from the left and right trial means; lower is more symmetric.

Time-normalised angle curves are interpolated to 101 points (0–100% of the gait cycle) and summarised as mean ± SD across strides.

### Comparison, not a scored accuracy test

Comfortable-walk trial means are compared with published bands for healthy adult overground walking, used only as a sanity check:

- Spatiotemporal mid-points follow Perry and Burnfield (2010) and the pedestrian table reproduced in Neumann, *Kinesiology of the Musculoskeletal System*: speed 1.37 m/s, cadence 110 steps/min, step length 0.72 m (stride length 1.44 m), stance about 60% of the cycle. The bands in the table below are generous intervals around those mid-points.
- Sagittal ROM mid-points follow the well-known level-walking curves in Winter (2009) and Perry and Burnfield (2010): hip about 40°, knee about 60°, ankle about 30°.

There is no second optical-angle pipeline and no force-plate reference on these trials. A result outside a band is a discrepancy to explain, not a failed test score. No random seed is used; the pipeline is deterministic.

## Results

Mean ± standard deviation across trials (default 6 Hz filter). Full tables are in [`results/`](results/).

### Spatiotemporal metrics

| Condition | Trials | Strides | Speed (m/s) | Cadence (steps/min) | Stride length (m) | Stride time (s) | Stance (% cycle) |
|-----------|-------:|--------:|------------:|--------------------:|------------------:|----------------:|-----------------:|
| Slow walk | 3 | 11 | 0.986 ± 0.060 | 83.7 ± 7.2 | 1.417 ± 0.079 | 1.441 ± 0.122 | 67.2 ± 0.8 |
| Walk | 17 | 60 | 1.313 ± 0.194 | 109.0 ± 7.2 | 1.437 ± 0.119 | 1.105 ± 0.071 | 65.8 ± 1.4 |
| Brisk walk | 1 | 3 | 1.947 | 136.7 | 1.709 | 0.878 | 63.0 |
| Run | 10 | 12 | 3.276 ± 0.323 | 158.7 ± 5.1 | 2.473 ± 0.190 | 0.757 ± 0.025 | 53.9 ± 0.9 |

<p>
  <img src="figures/spatiotemporal_by_condition.png" alt="Speed, cadence, stride length, and stance percentage by locomotion condition" width="900">
</p>

Speed, cadence, and stride length increase monotonically from slow walk to run, and stride time falls, as expected for overground locomotion. Comfortable-walk speed (1.313 ± 0.194 m/s), cadence (109.0 ± 7.2 steps/min), and stride length (1.437 ± 0.119 m) all sit inside the published healthy-adult bands.

Two limitations are visible in the same table. First, the CMU capture volume is short: comfortable-walk trials contribute only a handful of complete strides each, and the ten running trials contribute just twelve strides in total, so the running means are thinly sampled. Second, walk stance is 65.8 ± 1.4% of the cycle, above the usual ~60% band, and run stance is 53.9 ± 0.9%, lower than walking (the right direction) but still high for running at ~3.3 m/s, where stance is often reported nearer 35–40%. Zeni et al. (2008) proposed the coordinate rule for walking, the heel used here is virtual, and there is no force-plate check. The stance fraction should be read as a kinematic estimate with a likely late toe-off, not as a kinetic stance time.

### Sagittal range of motion

| Condition | Hip FE ROM (deg) | Knee FE ROM (deg) | Ankle DF/PF ROM (deg) |
|-----------|-----------------:|------------------:|----------------------:|
| Slow walk | 63.1 ± 6.8 | 63.4 ± 3.2 | 34.6 ± 3.8 |
| Walk | 54.3 ± 8.4 | 63.5 ± 7.2 | 38.5 ± 6.5 |
| Brisk walk | 69.4 | 72.6 | 41.2 |
| Run | 64.6 ± 8.2 | 86.8 ± 13.6 | 57.1 ± 5.3 |

The time-normalised comfortable-walk curves have the standard qualitative shape: hip flexed ~23° at initial contact and extended late in stance; knee almost extended in mid-stance, with a loading-response bump and a swing peak near 70°; ankle dorsiflexed in mid-stance and plantarflexed at push-off. Left and right mean curves overlie closely at the hip and knee.

Per-stride walk knee ROM (63.5 ± 7.2°) is inside the 55–70° band. Hip (54.3 ± 8.4°) and ankle (38.5 ± 6.5°) sit a little above the 35–50° and 20–35° bands. Two remarks belong with those discrepancies rather than against them. The hip uses a two-landmark pelvis axis (mid-hip to lower back), not an anatomical pelvic frame, and the mean curve reaches about −28° of extension — deeper than the ~10–20° often quoted from Winter — which inflates ROM even though the *shape* of the curve is conventional. Per-stride ankle ROM is larger than the ROM of the *mean* cycle (~31° on the left mean curve, inside the band), because individual strides overshoot the average; the CMU FAQ also warns that the toe joints are noisy, which is consistent with the ankle being the joint most sensitive to the filter cutoff and the least left–right symmetric (below).

<p>
  <img src="figures/walk_vs_literature.png" alt="Comfortable-walk means divided by published typical values, with literature bands" width="900">
</p>

### Left–right symmetry and filter sensitivity

On comfortable-walk trials, the Robinson SI is 1.5 ± 2.1% for stride time and 1.1 ± 1.6% for stride length — well below a 10% reference often used as a rough healthy cutoff. Hip ROM SI is 5.5 ± 3.6% and knee ROM SI is 10.0 ± 8.5%. Ankle ROM SI is much larger and more variable (25.1 ± 20.3%). Combined with the known toe-joint noise, ankle symmetry from this skeleton is not a reliable clinical sign.

<p>
  <img src="figures/left_right_symmetry.png" alt="Left-right Robinson symmetry index on comfortable-walk trials" width="700">
</p>

Raising the low-pass cutoff from 4 to 10 Hz changes comfortable-walk hip ROM from 53.4 ± 8.1° to 55.0 ± 8.8° and knee ROM from 61.8 ± 7.6° to 63.9 ± 6.5° — a modest increase. Ankle ROM moves more, from 34.6 ± 5.9° to 41.3 ± 7.1°. The 6 Hz choice is a documented convention, not a sharp optimum; the ankle is the quantity that depends on it.

<p>
  <img src="figures/filter_sensitivity.png" alt="Walking ROM at 4, 6, and 10 Hz low-pass cutoffs" width="700">
</p>

<p>
  <img src="figures/example_trial_events.png" alt="Example walking trial with Zeni events marked on relative foot position and joint-angle traces" width="900">
</p>

## Dataset and licence

The CMU Graphics Lab Motion Capture Database is **not** redistributed in this repository. The [project homepage](https://mocap.cs.cmu.edu/) states that the data are free for use in research, may be included in commercially sold products, but may not be resold directly, even in converted form. The [FAQ](https://mocap.cs.cmu.edu/faqs.php) adds that the files may be copied, modified, or redistributed without permission. If you publish results obtained with this data, the maintainers ask that you write to jkh+mocap@cs.cmu.edu and include the following acknowledgement:

> The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

`p2k download` fetches only the ASF/AMC files listed in `pose2kinematics.constants.TRIALS` and checks a SHA-256 digest for each file (computed from the copies served by mocap.cs.cmu.edu on 2026-11-30). As of that date the site presented a Let's Encrypt YE2 certificate without a stapled intermediate; if default SSL verification fails, the downloader retries and **accepts the bytes only when the digest matches**.

Please cite the database together with this software if you use the evaluation.

## Install

Python 3.10 or newer is required.

See [Quick start](#quick-start) for a complete install, including the development extra needed for `pytest`.

## Reproduce

Run the bundled synthetic walk (no download). The clip is MIT-licensed, is not a recording of a person, and has known stride time 1.00 s, stride length 1.40 m, speed 1.40 m/s, cadence 120 steps/min, and a 60% stance. This is a smoke test of the pipeline, not the CMU evaluation:

```bash
p2k demo
```

On the copy shipped in this repository, that command recovers stride time 0.997 s, stride length 1.396 m, speed 1.400 m/s, cadence 120.4 steps/min, and stance 57.4%. A separate single-frame pose with a 90° flexed right knee, a fully extended left knee, and a neutral left ankle is recovered to machine precision.

To reproduce the full tables and figures:

```bash
p2k run
```

This downloads the selected CMU trials if needed (on the order of 8 MB, not the full database) and writes [`results/`](results/) and [`figures/`](figures/). The two steps can also be run separately:

```bash
p2k download
p2k evaluate
```

On this machine the evaluation took a few seconds on CPU after the files were already local. Unit tests do not need the mocap archive:

```bash
pip install -e ".[dev]"
pytest
```

## Repository layout

```
src/pose2kinematics/
  asf_amc.py           # ASF/AMC parser and forward kinematics
  signal_utils.py      # 4th-order zero-lag Butterworth, period estimate
  angles.py            # sagittal hip, knee, and ankle flexion–extension
  events.py            # Zeni et al. (2008) IC / toe-off from foot kinematics
  metrics.py           # stride metrics, ROM, Robinson symmetry index
  data.py              # download, checksum, trial loader
  evaluate.py          # batch evaluation and table writers
  plots.py             # figure writers
  synthetic.py         # known-geometry walker for the demo and tests
  cli.py               # p2k download | evaluate | run | demo
tests/                 # known 90° poses, synthetic gait, filter, FK, and CLI demo
.github/workflows/     # pytest + demo on Python 3.10 and 3.12
data/examples/         # bundled synthetic walk for `p2k demo`
figures/               # gait-cycle curves, condition bars, symmetry, sensitivity
results/               # CSV tables and summary.md from the evaluation in this README
```

## Licence

The **code** in this repository, and the bundled synthetic example, are [MIT](LICENSE). The **CMU mocap files** remain under the database terms and are not included here; see [Dataset and licence](#dataset-and-licence) for how to obtain and acknowledge them.

## References

> Zeni, J. A., Jr., Richards, J. G., & Higginson, J. S. (2008). Two simple methods for determining gait events during treadmill and overground walking using kinematic data. *Gait & Posture, 27*(4), 710–714. https://doi.org/10.1016/j.gaitpost.2007.07.007
>
> Winter, D. A. (2009). *Biomechanics and Motor Control of Human Movement* (4th ed.). John Wiley & Sons.
>
> Perry, J., & Burnfield, J. M. (2010). *Gait Analysis: Normal and Pathological Function* (2nd ed.). SLACK Incorporated.
>
> Robinson, R. O., Herzog, W., & Nigg, B. M. (1987). Use of force platform variables to quantify the effects of chiropractic manipulation on gait symmetry. *Journal of Manipulative and Physiological Therapeutics, 10*(4), 172–176.
>
> Carnegie Mellon University Graphics Lab Motion Capture Database. https://mocap.cs.cmu.edu/

## 中文简介

本仓库从公开的三维关节轨迹中计算下肢矢状面髋、膝、踝关节角，以及步幅时间、步幅长度、步频、速度和支撑相比例，用于运动科学或临床步态评估，而不是做动画重定向。评估数据来自 CMU Graphics Lab 动作捕捉库中 6 名被试、31 次直线行走或跑步试验；仓库不包含原始动作文件，需按数据库条款自行下载。安装后可先运行 `p2k demo`，使用仓库内的合成行走轨迹，不下载 CMU 数据。

方法是：先把 ASF/AMC 做正向运动学得到以米为单位的关节中心，再用 6 Hz、四阶零相位 Butterworth 滤波，由节段向量计算关节角，并用 Zeni 等（2008）的足部前后位置极值检测着地和离地。这些试验没有测力台参考，事件时间只能当作运动学估计。

在 17 次普通行走试验上，速度 1.313 ± 0.194 m/s、步频 109.0 ± 7.2 步/分钟、步幅长度 1.437 ± 0.119 m，都落在文献中健康成人舒适走的常见范围内；膝关节活动度 63.5 ± 7.2° 也在范围内。支撑相比例偏高（65.8%，文献约 60%），跑步支撑相虽然低于行走，但以约 3.3 m/s 的速度来看仍然偏高。Zeni 方法是为行走提出的，这里的足跟又是由踝和趾反推的虚拟点，所以支撑相不宜当作动力学结果。髋关节活动度略高于常见的约 40°，与只用「髋中点–腰椎」作为骨盆轴、支撑末期伸髋更深有关；踝关节的左右对称性和对滤波截止频率的敏感性更差，这与 CMU 文档中趾关节较吵的说明一致。从慢走到跑步，速度、步频和步幅长度单调上升，说明这套流程能跟上不同运动强度，但跑步试验在捕获空间里往往只有一两个完整步幅，统计更薄。
