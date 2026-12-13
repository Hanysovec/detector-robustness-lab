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
