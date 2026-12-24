# Comparison of six detectors

Author: Jan Solar

Question: does the share of mAP that a detector keeps on corrupted images depend on its size or on its type?

## Plan

This section was written and committed before any result of the four new detectors on corrupted images was seen. It has not been changed since. Already known at that time: the full results of `yolo26n` (rPC 69.0%) and `fasterrcnn_mobilenet_v3_large_fpn` (rPC 71.8%), and the clean mAP of `rtdetr-l`. The run of `rtdetr-l` had been started, but its results had not been opened.

### Detectors

| Detector | Type | Published mAP |
|---|---|---|
| `torchvision:fasterrcnn_mobilenet_v3_large_fpn` | two stages, small backbone | 32.8 |
| `torchvision:fasterrcnn_resnet50_fpn_v2` | two stages, larger backbone | 46.7 |
| `torchvision:retinanet_resnet50_fpn_v2` | one stage, same backbone type | 41.5 |
| `ultralytics:yolo26n` | one stage, small | 40.9 |
| `ultralytics:yolo26l` | one stage, large | 55.0 |
| `ultralytics:rtdetr-l` | transformer decoder | 53.0 |

The detectors were chosen for the pairs below, not for their results.

### Measurement

`drlab run` with its defaults: the committed subset of 1000 images, 8 corruptions at 5 severities and corruption seed 0. Pairs are compared with `drlab compare`, which gives a paired 95% interval ([D-019](DECISIONS.md)).

### Main comparisons

The score is rPC, the share of the clean mAP that is kept on average.

| | Pair | Expectation |
|---|---|---|
| 1 | `fasterrcnn_resnet50_fpn_v2` minus `fasterrcnn_mobilenet_v3_large_fpn` | Above 0, the larger model keeps more |
| 2 | `yolo26l` minus `yolo26n` | Above 0, the larger model keeps more |
| 3 | `rtdetr-l` minus `yolo26l` | None. Both are similarly accurate on clean images, but only one has a transformer decoder |

An expectation is **confirmed** if the interval lies above 0, **contradicted** if it lies below 0 and **unclear** otherwise. For pair 3, an interval without 0 means that the two differ.

Everything else, including single corruptions and `retinanet_resnet50_fpn_v2`, is descriptive.

### Limits known in advance

- The detectors differ in more than size and type, for example in training length, augmentation and input size. A difference in a pair does not prove its cause.
- One model per type cannot represent the whole type.
- The three intervals are not corrected for multiple comparisons.

## Results

Measured on a MacBook Air M5 with MPS. The two detectors known before the plan were measured with version 0.3.0.dev0, the other four with 0.5.0. The corruptions of COCO images are the same in both versions ([D-020](DECISIONS.md)). Values in brackets are 95% intervals, differences are in percentage points.

### Overview

| Detector | Clean mAP | mPC | rPC |
|---|---|---|---|
| `rtdetr-l` | 54.3 | 43.8 | **80.5%** [79.1, 81.3] |
| `yolo26l` | 56.3 | 42.5 | **75.5%** [74.1, 76.1] |
| `fasterrcnn_mobilenet_v3_large_fpn` | 35.5 | 25.5 | **71.8%** [70.1, 72.7] |
| `yolo26n` | 42.7 | 29.5 | **69.0%** [67.4, 69.6] |
| `fasterrcnn_resnet50_fpn_v2` | 48.0 | 32.9 | **68.5%** [66.8, 69.1] |
| `retinanet_resnet50_fpn_v2` | 43.2 | 28.9 | **66.9%** [65.3, 67.7] |

The clean mAP is higher than the published one because it is measured on the subset of 1000 images.

### Main comparisons

| | Pair | Difference in rPC | Verdict |
|---|---|---|---|
| 1 | `fasterrcnn_resnet50_fpn_v2` minus `fasterrcnn_mobilenet_v3_large_fpn` | −3.4 [−4.7, −2.2] | **Contradicted** |
| 2 | `yolo26l` minus `yolo26n` | +6.5 [+5.6, +7.6] | **Confirmed** |
| 3 | `rtdetr-l` minus `yolo26l` | +5.1 [+4.3, +5.9] | **They differ**, `rtdetr-l` keeps more |

- **A larger model does not always keep a larger share.** It did for YOLO26, but not for Faster R-CNN.
- **A larger share is not a higher accuracy.** The larger Faster R-CNN keeps less, but its mPC is still 7.3 points higher than that of the smaller one.
- **`rtdetr-l` is 2.0 points less accurate than `yolo26l` on clean images, but 1.3 points more accurate on corrupted ones.**

### Share kept per corruption

Descriptive. Percent of the clean mAP, mean of severities 1 to 5, the highest value in bold.

| Corruption | `rtdetr-l` | `yolo26l` | Faster R-CNN MobileNet | `yolo26n` | Faster R-CNN ResNet50 | RetinaNet |
|---|---|---|---|---|---|---|
| `gaussian_noise` | **68.6** | 48.3 | 47.6 | 37.4 | 50.2 | 43.3 |
| `gaussian_blur` | 66.7 | **72.4** | 56.8 | 65.8 | 57.0 | 51.4 |
| `motion_blur` | **62.6** | 60.5 | 57.5 | 48.8 | 51.5 | 45.4 |
| `brightness` | **94.5** | 93.2 | 90.6 | 93.4 | 91.5 | 89.3 |
| `darkness` | 97.5 | **97.9** | 92.5 | 96.2 | 92.5 | 93.4 |
| `low_light` | **82.5** | 80.2 | 71.6 | 73.4 | 74.0 | 71.7 |
| `fog` | 94.8 | **97.7** | 90.1 | 88.4 | 86.7 | 87.6 |
| `jpeg_compression` | **77.2** | 53.9 | 68.1 | 48.5 | 44.2 | 53.2 |

- `rtdetr-l` and `yolo26l` together have the highest value for every corruption. `rtdetr-l` leads mainly under noise (+20.3 [+19.0, +21.9]) and JPEG compression (+23.3 [+21.8, +25.4]), `yolo26l` under Gaussian blur (+5.7 [+4.5, +7.3]) and fog (+2.8 [+1.7, +4.0]).
- `retinanet_resnet50_fpn_v2` has almost the same clean mAP as `yolo26n`, and keeps 2.1 [1.1, 3.2] points less. It is better under noise and JPEG compression, and worse under both blurs.

### Added after the results: the effect of JPEG compression

This part was not planned. It was added because one corruption stood out in pair 1, so it does not change the verdicts.

| rPC without `jpeg_compression` | Difference | With it |
|---|---|---|
| Pair 1, Faster R-CNN | −0.4 [−1.8, +0.8] | −3.4 |
| Pair 2, YOLO26 | +6.7 [+5.8, +7.7] | +6.5 |
| Pair 3, `rtdetr-l` minus `yolo26l` | +2.4 [+1.7, +3.2] | +5.1 |

- **The result of pair 1 comes almost only from JPEG compression.** Without it, the difference is unclear.
- **Under strong JPEG compression, the smaller Faster R-CNN is also more accurate**, not only relative to its clean mAP:

| mAP at severity | Clean | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Faster R-CNN ResNet50 | 48.0 | 36.5 | 28.2 | 23.4 | 12.4 | 5.7 |
| Faster R-CNN MobileNet | 35.5 | 30.2 | 28.1 | 26.3 | 20.8 | 15.5 |

Both enlarge the photo to the same size, so the input size does not explain this. They differ in the backbone and in the training recipe: torchvision trained the ResNet50 version with an enhanced recipe, the MobileNet version with one close to the original paper. Which of the two matters was not tested.

## Limits

- **The causes are not known.** Size, architecture and training change together. The advantage of `rtdetr-l` does not prove that transformers are more robust, and pair 1 does not prove that a larger backbone is less robust.
- **One model per type**, and one set of weights per model.
- **The three intervals are not corrected for multiple comparisons.** They cover only the choice of images ([D-018](DECISIONS.md)).
- **The detectors run with the defaults of their libraries.** torchvision drops detections with a score below 0.05, the Ultralytics adapter below 0.001. How much this affects the share kept was not tested, but it does not affect the main comparisons, because both detectors of a pair use the same limit.
- **1000 images.** The values are for comparing detectors on this subset and are not the COCO mAP of the models.
- **Synthetic corruptions.** The order of the detectors may differ in real conditions.

## Reproduce

| Detector | Run time | Peak memory |
|---|---|---|
| `yolo26l` | 39 min | 2.5 GB |
| `rtdetr-l` | 52 min | 1.7 GB |
| `retinanet_resnet50_fpn_v2` | about 2 h 20 min, in two parts | 2.6 GB |
| `fasterrcnn_resnet50_fpn_v2` | 3 h 32 min | 3.0 GB |

The times of the other two detectors are in the [README](../README.md#example-results).

```bash
uv run --extra ultralytics drlab run --detector ultralytics:rtdetr-l
uv run --extra ultralytics drlab run --detector ultralytics:yolo26l
uv run --extra ultralytics drlab run --detector ultralytics:yolo26n
uv run drlab run --detector torchvision:fasterrcnn_mobilenet_v3_large_fpn
uv run drlab run --detector torchvision:fasterrcnn_resnet50_fpn_v2
uv run drlab run --detector torchvision:retinanet_resnet50_fpn_v2
uv run drlab compare results/<detector A>/result.json results/<detector B>/result.json
```
