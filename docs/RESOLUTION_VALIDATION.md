# Validation of severities at a larger image size

Author: Jan Solar

Question: after [D-020](DECISIONS.md), does a severity mean the same load on a 1280 x 720 photo as on the same photo reduced to the size of COCO images?

## Plan

This section was written and committed before the change of D-020 was implemented and before any detector was run on it. It has not been changed since.

### Why

The [validation on real driving conditions](REAL_CONDITIONS_VALIDATION.md) showed that the noise of `low_light` is defined per pixel. Faster R-CNN kept 66.3% of its mAP at severity 3 when the noise was added to photos reduced to 640 x 360, but 81.6% when the noise was added at 1280 x 720 and the photo was reduced afterwards. That check was not planned and used 500 photos. D-020 scales four corruptions with the image size. It has no free parameter, so nothing is tuned on the data below.

### Data

The 1764 `clear_day` photos of the BDD100K validation split, 1280 x 720 pixels, with the classes and labels of the earlier validation. The photos are reduced to 640 x 360 by averaging 2 x 2 pixels (PIL `BOX`). At that size D-020 changes nothing, so a corruption of the reduced photo is the reference.

### Variants

| Variant | Image the corruption is applied to | Image given to the detector |
|---|---|---|
| `full` | 1280 x 720 | 1280 x 720 |
| `reduced` | 640 x 360 | 640 x 360 |

Boxes detected on `reduced` are multiplied by 2 before evaluation. The share kept is relative to the clean photo of the same variant.

### Checks

**1. Pixels, no detector.** On the first 100 photos in sorted order, for `gaussian_noise`, `low_light`, `gaussian_blur` and `motion_blur` at severities 1 to 5:

- `a`: corrupt the full photo, then reduce it.
- `b`: reduce the photo, then corrupt it.
- The size of the change is the root mean square difference from a baseline on the reduced photo. The baseline is the clean photo, and for `low_light` the photo after `darkness` at the same severity, which has the same nominal exposure, so that only the noise is measured.
- The statistic is the median over photos of the ratio `change(a) / change(b)`.

**Criterion 1 holds** if the median ratio lies between 0.9 and 1.1 for all four corruptions at severities 1 to 3. Severities 4 and 5 are reported. Clipping at black and white may move them, because it happens before the reduction in `a` and after it in `b`.

**2. One detector that reduces the photo itself.** `yolo26n` reduces every photo to 640 pixels across, so it should see almost the same input in both variants. For `low_light` at severities 1 to 5, the difference of the share kept, `full` minus `reduced`, gets a paired 95% basic bootstrap interval with 1000 samples and seed 0.

- **Criterion 2 holds** if all five intervals lie within ±3 percentage points.
- **It fails** if any interval excludes 0.
- Otherwise it is unclear.

**3. Descriptive, no criterion.** Both reference detectors, `low_light` at severities 1 to 5 on `full`, compared with the real night of the earlier validation and its bootstrap samples:

- Between which severities real night lies for each detector.
- The difference of the share kept, `yolo26n` minus Faster R-CNN, per severity. Before D-020 it was 4 to 17 points on these photos and 1.9 points on COCO. If the size explained the gap, it shrinks.

### What is not changed

- The constants of all corruptions, the reference size and the seed.
- COCO images and the reduced LIS photos have a longer side of at most 640 pixels. Their corruptions and every published score stay the same.

## Results

Measured with version 0.4.0 plus the change of D-020, on a MacBook Air M5.

### 1. Pixels

Median ratio `change(a) / change(b)` on 100 photos. **Criterion 1 holds:** all values at severities 1 to 3 lie between 0.9 and 1.1.

| Corruption | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `gaussian_noise` | 0.97 | 0.96 | 0.93 | 0.89 | 0.83 |
| `low_light` | 1.02 | 1.00 | 0.97 | 0.95 | 0.93 |
| `gaussian_blur` | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 |
| `motion_blur` | 0.91 | 0.98 | 0.98 | 0.99 | 1.01 |

- The noise of `gaussian_noise` is clipped more often at black and white when it is added at full size, so at severities 4 and 5 the full photo changes by 11% and 17% less. The same holds for `low_light` to a smaller degree.
- `motion_blur` at severity 1 is closest to the limit. Its radius of 10 pixels becomes 20, and the rounding of the shifts to whole pixels differs between the two sizes.

### 2. `yolo26n`, full size against reduced

Share of the clean mAP kept under `low_light`, 1764 photos. **Criterion 2 holds:** all five differences lie within ±3 points.

| Severity | Full | Reduced | Full minus reduced |
|---|---|---|---|
| 1 | 99.6% | 99.6% | 0.0 [−0.7, +0.8] |
| 2 | 94.3% | 94.4% | −0.1 [−1.1, +1.0] |
| 3 | 78.9% | 79.0% | −0.1 [−1.6, +1.3] |
| 4 | 47.8% | 46.3% | +1.5 [0.0, +2.8] |
| 5 | 8.7% | 8.2% | +0.6 [−0.2, +1.5] |

### 3. Both detectors and real night

Share of the daylight mAP kept, with the values of the earlier validation before D-020:

| | `yolo26n` | before | Faster R-CNN | before | Difference | before |
|---|---|---|---|---|---|---|
| `low_light` 1 | 99.6% | 100.3% | 94.4% | 96.1% | +5.2 [+3.4, +7.3] | +4.2 |
| `low_light` 2 | 94.3% | 98.3% | 84.4% | 92.3% | +9.9 [+7.5, +12.7] | +6.1 |
| `low_light` 3 | 78.9% | 90.1% | 63.2% | 78.7% | +15.7 [+13.0, +19.0] | +11.4 |
| `low_light` 4 | 47.8% | 69.0% | 30.1% | 51.6% | +17.7 [+15.5, +20.4] | +17.3 |
| `low_light` 5 | 8.7% | 32.7% | 3.4% | 15.8% | +5.3 [+3.7, +6.2] | +16.8 |
| Real night | 64.7% | | 61.5% | | +3.1 [−1.7, +8.3] | |

- **Real night now lies between severities 3 and 4 for both detectors.** Before, it was between 4 and 5 for `yolo26n`.
- **The size does not explain the gap between the detectors.** The difference grew at severities 1 to 3 and only shrank at severity 5, where both detectors keep almost nothing. `low_light` still favours `yolo26n` far more on these photos than real night does, or `low_light` on COCO, where the mean difference is 1.9 points. The hypothesis of the earlier validation, that the input size of the detector explains part of the gap, is not supported.
- Faster R-CNN enlarges these photos to about 1333 x 750 pixels before detecting, so it sees finer noise than `yolo26n`. Why that costs it more is not tested here.

## Limits

- **One dataset with one size.** Only the factor 2 was tested. Factors that are not whole numbers are covered by the unit tests only.
- **Averaging of pixels.** The reference reduction averages 2 x 2 pixels. `yolo26n` uses its own reduction, and a camera has its own processing.
- **Check 2 uses one detector.** A detector that works at full size is not expected to see the same input in both variants.
- **JPEG compression and fog** were not changed and not tested.

## Reproduce

The run needs the BDD100K archives of the [validation on real driving conditions](REAL_CONDITIONS_VALIDATION.md) and reuses its clean predictions, if they exist. It took 2 minutes for the pixels, about 29 minutes for `yolo26n` and 31 minutes for Faster R-CNN on a MacBook Air M5, with at most 2.5 GB of memory.

```bash
uv run python -m detector_robustness_lab.validation.resolution pixels
uv run --extra ultralytics python -m detector_robustness_lab.validation.resolution detectors --detector ultralytics:yolo26n
uv run python -m detector_robustness_lab.validation.resolution detectors --detector torchvision:fasterrcnn_mobilenet_v3_large_fpn
```

Results are written to `results/bdd100k_resolution/`.
