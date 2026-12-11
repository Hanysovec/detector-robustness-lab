# Validation of the low light corruption

Author: Jan Solar

Question: does the noise model behind `low_light` ([D-017](DECISIONS.md)) reduce mAP as much as real low light does?

## Plan

This section was written and committed before any detector was run on the data. It has not been changed since.

### Data

[LIS](https://huggingface.co/datasets/Linwei-Chen/LIS) (Chen et al., 2023, CC BY 4.0) contains 2051 pairs of photos of the same static scene, taken with a Canon EOS 5D Mark IV on a tripod. The dark photo has the same ISO and an exposure time that is 10 to 100 times shorter. Eight COCO classes are annotated. All 2051 pairs are used, because nothing is trained or tuned here.

- The class names in the LIS annotation files are wrong, which the authors document. The true meaning of the class IDs is used and was checked on sample images.
- All photos are reduced to 640 x 427 pixels, the size of COCO images, before any corruption is applied.

### Conditions

LIS shortens the exposure and does not restore brightness with gain. The severities of `low_light` restore half of the lost light, so they cannot be compared with LIS directly. The test therefore uses the same noise model and the same constants (10,000 electrons, 2 electrons of read noise) with the exposure ratio of each pair and no gain.

| Condition | Image | Exposure | Noise |
|---|---|---|---|
| `normal` | real, long exposure | | |
| `real_dark` | real, short exposure | | |
| `exposure` | synthetic | nominal ratio | no |
| `noise` | synthetic | nominal ratio | yes |
| `matched_exposure` | synthetic | brightness as measured in the pair | no |
| `matched_noise` | synthetic | brightness as measured in the pair | yes |
| `low_light_1` to `low_light_5` | synthetic | standard severities | yes |

The matched conditions exist because the tone curve of the camera can make the dark photo darker than the ratio alone.

### Measure and criteria

The measure is the share of the `normal` mAP that a detector keeps, for `yolo26n` and `fasterrcnn_mobilenet_v3_large_fpn`. The 95% intervals come from 200 bootstrap samples of the images.

The noise model is **supported** if both statements hold for both detectors on all pairs:

1. `noise` is closer to `real_dark` than `exposure` is.
2. `noise` differs from `real_dark` by at most 10 percentage points.

The matched conditions, the results per ratio and the standard severities are for interpretation only. The parameters of `low_light` will not be changed, whatever the result.

## Results

Measured on 2026-12-11 with all 2051 pairs. **The noise model is supported: both criteria hold for both detectors. It is still too mild**, because both detectors keep more mAP on the synthetic images than on the real ones.

The mAP on the `normal` photos is 52.1 for YOLO26n and 40.9 for Faster R-CNN. The table shows the share of it that is kept, with 95% intervals. Differences are in percentage points.

| Condition | YOLO26n | Difference to real | Faster R-CNN | Difference to real |
|---|---|---|---|---|
| `real_dark` | 52.1% (50.1 to 54.5) | | 45.7% (43.8 to 48.1) | |
| `exposure` | 63.2% (61.3 to 65.3) | +11.1 (10.2 to 12.1) | 53.9% (51.7 to 56.3) | +8.2 (7.3 to 9.2) |
| `noise` | 59.0% (57.1 to 61.1) | **+6.9 (6.0 to 7.9)** | 49.1% (47.1 to 51.4) | **+3.4 (2.2 to 4.4)** |
| `matched_exposure` | 62.2% (60.2 to 64.7) | +10.1 (9.2 to 11.0) | 53.8% (51.7 to 56.4) | +8.1 (7.1 to 9.1) |
| `matched_noise` | 58.4% (56.2 to 60.7) | +6.3 (5.4 to 7.1) | 49.1% (47.0 to 51.7) | +3.4 (2.4 to 4.3) |

| Criterion | YOLO26n | Faster R-CNN |
|---|---|---|
| 1. `noise` is closer to `real_dark` than `exposure` | 6.9 against 11.1, holds | 3.4 against 8.2, holds |
| 2. `noise` differs by at most 10 points | 6.9, holds | 3.4, holds |

### What the noise model adds

- It closes 38% of the gap between underexposure and real low light for YOLO26n, and 59% for Faster R-CNN. The rest is not explained.
- Criterion 2 is weak on its own. For Faster R-CNN, underexposure without noise would also meet it. The evidence for the noise model is mainly criterion 1.
- The brightness of the camera explains little of the rest, because the matched conditions are almost the same.

### By exposure ratio

| Ratio | Pairs | YOLO26n: real | `exposure` | `noise` | Faster R-CNN: real | `exposure` | `noise` |
|---|---|---|---|---|---|---|---|
| 10 | 453 | 83.2% | 90.9% | 89.4% | 79.6% | 85.5% | 81.8% |
| 20 | 456 | 68.5% | 79.7% | 75.4% | 61.6% | 69.9% | 64.6% |
| 30 | 184 | 53.6% | 67.9% | 62.8% | 42.0% | 56.9% | 54.2% |
| 40 | 183 | 49.4% | 59.9% | 54.3% | 45.8% | 53.9% | 47.3% |
| 50 | 389 | 40.9% | 55.1% | 49.2% | 31.3% | 43.2% | 36.9% |
| 100 | 386 | 14.4% | 28.2% | 22.6% | 10.4% | 19.6% | 16.0% |

`noise` is closer than `exposure` and too mild in every row. The difference is above 10 points once, for Faster R-CNN at ratio 30 (12.3 points). At ratio 100 the synthetic images keep about 1.5 times as much mAP as the real ones. Each ratio contains different scenes, so differences between rows are not caused by the ratio alone.

### Standard severities

Share of the `normal` mAP kept under `low_light`, as used by `drlab run`:

| Severity | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| YOLO26n | 97.5% | 90.9% | 67.0% | 20.8% | 1.4% |
| Faster R-CNN | 94.2% | 82.2% | 55.8% | 16.2% | 1.9% |

The loss on the real dark photos lies between severity 3 and 4. This does not calibrate the severities, because the real photos have no gain.

The results also depend on the images. YOLO26n keeps 67.9% under underexposure alone at ratio 30, which is 4.9 stops, but 89.8% under 5 stops of `darkness` on COCO. Scores from COCO should not be read as the loss to expect at night.

## Limits

- **Gain is not validated.** The real photos are not brightened, so the half of the lost stops that `low_light` restores has no comparison here.
- The `normal` photos already contain noise and are processed by the camera. The synthetic images inherit this.
- The dark photos went through the processing and JPEG compression of the camera, which the model leaves out. This may explain part of the remaining gap, but it was not tested.
- The real noise was reduced together with the photo, from 1200 x 800 to 640 x 427 pixels. The synthetic noise was added afterwards.
- The ISO of each photo is not known, so one set of constants is used for all.
- Many scenes are similar to each other. The intervals treat images as independent and are therefore too narrow.
- One camera, static scenes and eight classes. Motion blur, lamps and glare are not covered.

## Reproduce

The data needs about 5.3 GB in `data/lis/`, including the reduced copies. The run took about 22 minutes for YOLO26n and 38 minutes for Faster R-CNN on a MacBook Air M5, including the data preparation.

```bash
uv run python -m detector_robustness_lab.validation.low_light --detector torchvision:fasterrcnn_mobilenet_v3_large_fpn
uv run --extra ultralytics python -m detector_robustness_lab.validation.low_light --detector ultralytics:yolo26n
```

Results are written to `results/lis_low_light/`. The dataset revision is pinned and every file is verified with SHA-256.

## Citation

Linwei Chen, Ying Fu, Kaixuan Wei, Dezhi Zheng, Felix Heide: "Instance Segmentation in the Dark", International Journal of Computer Vision, 2023. [arXiv:2304.14298](https://arxiv.org/abs/2304.14298)
