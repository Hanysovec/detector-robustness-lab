# Robustness score

Author: Jan Solar

The report summarises how much accuracy a detector keeps on corrupted images. It always shows three numbers together: rPC, mPC and the clean mAP.

## Definition

`mAP` is the COCO box metric averaged over IoU thresholds from 0.50 to 0.95. `mAP_clean` is measured on the uncorrupted images and `mAP(c, s)` on the same images with corruption `c` at severity `s`. There are `C` corruptions with the same `S` severities each.

| Quantity | Formula | Meaning |
|---|---|---|
| `R(c, s)` | `mAP(c, s) / mAP_clean` | Share of the clean mAP kept in one condition |
| `R(c)` | `(1/S) * sum over s of R(c, s)` | Average share kept under one corruption |
| `rPC` | `(1/C) * sum over c of R(c)` | Relative performance under corruption |
| `mPC` | `(1/C) * sum over c of (1/S) * sum over s of mAP(c, s)` | Mean performance under corruption |

Every corruption and every severity has the same weight. The clean result is not part of either average.

## Worked example

The numbers are invented. Clean mAP is 40.0, with two corruptions at two severities.

| Corruption | Severity | mAP | `R(c, s)` |
|---|---|---|---|
| gaussian_noise | 1 | 30.0 | 75% |
| gaussian_noise | 2 | 10.0 | 25% |
| fog | 1 | 36.0 | 90% |
| fog | 2 | 28.0 | 70% |

- `R(gaussian_noise) = (75 + 25) / 2 = 50%`
- `R(fog) = (90 + 70) / 2 = 80%`
- `rPC = (50 + 80) / 2 = 65%`
- `mPC = ((30 + 10) / 2 + (36 + 28) / 2) / 2 = (20 + 32) / 2 = 26.0`

Check: `mPC / mAP_clean = 26.0 / 40.0 = 65%`, which equals rPC.

## Interpretation

- **rPC** answers how much of its own accuracy a detector keeps. 100% means no loss and 0% means it detects nothing useful on corrupted images.
- **mPC** answers how accurate the detector still is. The paper ranks models by mPC.
- **Read them together.** A detector that falls from 20 to 16 mAP has an rPC of 80%. One that falls from 50 to 35 has only 70%, yet it is far more accurate on the corrupted images.
- **`R(c)` shows what to fix.** The average can hide a single corruption under which the detector fails.

### Values above 100%

`R(c, s)` is not clipped. A mild corruption can raise mAP slightly, for example when a brighter image makes objects easier to find, or through noise in the metric. Clipping would hide this, bias the average downwards and break the equality `rPC = mPC / mAP_clean`.

### Clean mAP of zero

The ratio is undefined, so no score is computed and an error is raised. The usual cause is a faulty adapter, for example wrong category IDs.

## Intervals

Every score has a 95% interval from 1000 bootstrap samples of the images. It estimates where the score would lie with many more images of the same kind.

- **The measured value is often near the upper end.** Small sets of images overestimate mAP. The interval is corrected for this, the value is not.
- **Do not compare two detectors by checking whether their intervals overlap.** Both are measured on the same images, so the interval of the difference has to be computed separately. `drlab compare` does this, see [D-019](DECISIONS.md).

The method and its check are described in [D-018](DECISIONS.md).

## Comparison with the paper

The metrics come from Michaelis et al. (2019), equations 1 and 2. The paper defines `rPC = mPC / P_clean`. This project averages the ratios `R(c, s)` instead, because the report shows them individually. Both give the same number, since `mAP_clean` is a constant divisor.

The formulas are the same, but the protocol differs, so **the values are not comparable with the results in the paper**:

| | Paper (COCO-C) | This project |
|---|---|---|
| Corruptions | 15 | The ones listed in the report |
| Images | All 5000 of val2017 | A 1000-image subset by default |
| Corruption code | `imagecorruptions` | Own implementation, see [D-003](DECISIONS.md) |

## Limits

- **A subset is not the COCO mAP.** Small subsets overestimate mAP on average, see [D-013](DECISIONS.md). Compare models only on the same images. With 1000 images and the four corruptions of v0.1.0, rPC of `yolo26n` was 0.8 points too high on average and at most 2.1 points off, see [D-015](DECISIONS.md).
- **The choice of corruptions drives the result.** Scores are comparable only between runs with the same corruptions, severities and corruption seed. Going from the four corruptions of v0.1.0 to the current eight raised rPC of `yolo26n` from 59.8% to 67.9% on all 5000 images, although the detector did not change.
- **The intervals cover the choice of images only.** They do not cover other corruption seeds, datasets or real conditions, and they are too narrow with fewer than 1000 images.
- **Synthetic corruptions do not prove real-world safety.** They approximate some effects of weather, sensors and motion, and do not cover others.
- **The score is not a safety certification.** It says nothing about the system around the detector or about which objects were missed.

## Result file

The JSON result contains the measured metrics, the computed `score` and, since schema version 2, the `uncertainty` with all intervals. It is `null` if some bootstrap samples have a clean mAP of 0 or no annotated objects. Files of version 1 can still be read. mAP values and ratios are stored as fractions between 0 and 1 (ratios can exceed 1), while the report shows them multiplied by 100. When a result is read, the score is computed again and a file whose stored score does not match is rejected.

## Citation

Claudio Michaelis, Benjamin Mitzkus, Robert Geirhos, Evgenia Rusak, Oliver Bringmann, Alexander S. Ecker, Matthias Bethge, Wieland Brendel: "Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming", 2019. [arXiv:1907.07484](https://arxiv.org/abs/1907.07484)
