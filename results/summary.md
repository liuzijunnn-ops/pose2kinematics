# pose2kinematics results

Numbers in this file were written by `p2k evaluate` / `p2k run`.
They are trial-level means, then mean ± standard deviation across trials
(or across walking subjects). Angles are in degrees, lengths in metres,
times in seconds, cadence in steps/min, speed in m/s.

Default filter: 4th-order zero-lag Butterworth, cutoff 6 Hz.

## By condition (mean ± SD of trial means)

| Condition | Trials | Strides | Speed (m/s) | Cadence (steps/min) | Stride length (m) | Stride time (s) | Stance (% cycle) |
|-----------|-------:|--------:|------------:|--------------------:|------------------:|----------------:|-----------------:|
| Slow walk | 3 | 11 | 0.986 ± 0.060 | 83.7 ± 7.2 | 1.417 ± 0.079 | 1.441 ± 0.122 | 67.2 ± 0.8 |
| Walk | 17 | 60 | 1.313 ± 0.194 | 109.0 ± 7.2 | 1.437 ± 0.119 | 1.105 ± 0.071 | 65.8 ± 1.4 |
| Brisk walk | 1 | 3 | 1.947 ± 0.000 | 136.7 ± 0.0 | 1.709 ± 0.000 | 0.878 ± 0.000 | 63.0 ± 0.0 |
| Run | 10 | 12 | 3.276 ± 0.323 | 158.7 ± 5.1 | 2.473 ± 0.190 | 0.757 ± 0.025 | 53.9 ± 0.9 |

## Sagittal range of motion by condition (mean ± SD, deg)

| Condition | Hip FE ROM | Knee FE ROM | Ankle DF/PF ROM |
|-----------|-----------:|------------:|----------------:|
| Slow walk | 63.1 ± 6.8 | 63.4 ± 3.2 | 34.6 ± 3.8 |
| Walk | 54.3 ± 8.4 | 63.5 ± 7.2 | 38.5 ± 6.5 |
| Brisk walk | 69.4 ± 0.0 | 72.6 ± 0.0 | 41.2 ± 0.0 |
| Run | 64.6 ± 8.2 | 86.8 ± 13.6 | 57.1 ± 5.3 |

## Comfortable walk versus published healthy-adult bands (n = 17 trials)

These bands are a sanity check, not an accuracy score. The CMU trials have no force-plate events and no independent optical-angle reference.

| Metric | Measured mean ± SD | Literature typical (band) | Inside band? |
|--------|-------------------:|---------------------------|:------------:|
| Speed (m/s) | 1.313 ± 0.194 | 1.37 (1.2–1.5) m/s | yes |
| Cadence (steps/min) | 109.0 ± 7.2 | 110 (100–120) steps/min | yes |
| Stride length (m) | 1.437 ± 0.119 | 1.44 (1.3–1.55) m | yes |
| Stance (% cycle) | 65.8 ± 1.4 | 60 (58–62) % cycle | no |
| Hip FE ROM (deg) | 54.3 ± 8.4 | 40 (35–50) deg | no |
| Knee FE ROM (deg) | 63.5 ± 7.2 | 60 (55–70) deg | yes |
| Ankle DF/PF ROM (deg) | 38.5 ± 6.5 | 30 (20–35) deg | no |

## Left–right symmetry on comfortable walk (Robinson SI, %)

| Metric | SI % (mean ± SD across walk trials) |
|--------|------------------------------------:|
| Stride time | 1.5 ± 2.1 |
| Stride length | 1.1 ± 1.6 |
| Hip ROM | 5.5 ± 3.6 |
| Knee ROM | 10.0 ± 8.5 |
| Ankle ROM | 25.1 ± 20.3 |

## Filter cutoff sensitivity on comfortable-walk ROM (deg)

| Cutoff (Hz) | Hip ROM | Knee ROM | Ankle ROM |
|------------:|--------:|---------:|----------:|
| 4 | 53.4 ± 8.1 | 61.8 ± 7.6 | 34.6 ± 5.9 |
| 6 | 54.3 ± 8.4 | 63.5 ± 7.2 | 38.5 ± 6.5 |
| 10 | 55.0 ± 8.8 | 63.9 ± 6.5 | 41.3 ± 7.1 |
