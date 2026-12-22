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
