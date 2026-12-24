# detector-robustness-lab

Stress-test object detectors against image corruptions and report how much accuracy they keep.

`drlab` corrupts COCO val2017 images with noise, blur, motion blur, brightness changes, darkness, low light, fog and JPEG compression at five severities, runs a detector on them and writes a JSON result and an HTML report. It is meant for people who work on perception, for example in automotive, and for ML researchers.

> **Status:** v0.5.0. Options and file formats may still change before 1.0. See the [changelog](CHANGELOG.md).

![Robustness report of YOLO26n: rPC 69.0%, mPC 29.5, clean mAP 42.7, and one plot per corruption showing mAP falling with severity](docs/images/report_yolo26n.png)

## Quickstart

You need [uv](https://docs.astral.sh/uv/), about 3 GB of disk space and a clone of this repository.

```bash
uv run drlab download-data && uv run drlab run
```

This downloads COCO val2017 (about 1.1 GB), evaluates a torchvision Faster R-CNN on 1000 images under 40 corrupted conditions and prints the path of the HTML report. The evaluation takes about 65 minutes on a MacBook Air M5. An interrupted run continues where it stopped.

## Example results

Measured on the committed subset of 1000 images, on a MacBook Air M5 with MPS:

| | Faster R-CNN MobileNetV3 | YOLO26n |
|---|---|---|
| Clean mAP | 35.5 | **42.7** |
| mPC, mean mAP on corrupted images | 25.5 | **29.5** |
| rPC, share of clean mAP kept | **71.8%** | 69.0% |
| 95% interval of rPC | 70.1% to 72.7% | 67.4% to 69.6% |
| Kept under Gaussian noise | **47.6%** | 37.4% |
| Kept under Gaussian blur | 56.8% | **65.8%** |
| Kept under motion blur | **57.5%** | 48.8% |
| Kept under brightness | 90.6% | **93.4%** |
| Kept under darkness | 92.5% | **96.2%** |
| Kept under low light | 71.6% | **73.4%** |
| Kept under fog | **90.1%** | 88.4% |
| Kept under JPEG compression | **68.1%** | 48.5% |
| Run time | about 65 min | about 19 min |

YOLO26n is more accurate on average even on corrupted images, but it loses a larger share of its accuracy, mainly to noise, motion blur and JPEG compression. Darkness and fog cost both models little, and their difference under fog is too small to be clear on 1000 images. Low light has the same nominal exposure as darkness but adds sensor noise: at severity 5, YOLO26n keeps 18% of its mAP under low light and 90% under darkness. This is why the report always shows rPC together with mPC and the values per corruption. The formulas are in [Robustness score](docs/ROBUSTNESS_SCORE.md).

**These values are not the COCO mAP of the models.** Small subsets overestimate mAP on average, and rPC a little less. For YOLO26n the same run on all 5000 images took about 103 minutes and gave:

| YOLO26n | Subset, 1000 images | Full val2017, 5000 images |
|---|---|---|
| Clean mAP | 42.7 (39.9 to 43.7) | 40.7 (39.5 to 41.3) |
| mPC | 29.5 (27.3 to 30.1) | 27.7 (26.7 to 28.0) |
| rPC | 69.0% (67.4% to 69.6%) | 67.9% (67.2% to 68.3%) |

The brackets contain 95% intervals. They are corrected for the overestimate, so the measured value often lies near the upper end.

Run times are the sum of two runs, because the conditions were measured in two steps. The intervals were computed later from the same predictions and are not included in the times. rPC and mPC from v0.1.0 are lower because it had only four corruptions, not because the detectors changed.

The same run with four more detectors is in the [comparison of six detectors](docs/DETECTOR_COMPARISON.md). RT-DETR-L keeps the largest share, 80.5%. A larger model kept more than a smaller one for YOLO26, but less for Faster R-CNN.

Use `--full` for values you want to publish. Details are in [D-013](docs/DECISIONS.md) and [D-015](docs/DECISIONS.md).

## Commands

| Command | Purpose |
|---|---|
| `drlab download-data` | Download COCO val2017, or verify the files already in `data/` |
| `drlab make-subset` | Select a reproducible subset of image IDs |
| `drlab baseline` | Evaluate a detector on clean images and compare it with its published mAP |
| `drlab run` | Run the full robustness evaluation and write the report |
| `drlab compare` | Compare two detectors measured on the same images, with an interval for every difference |
| `drlab report` | Render the HTML report again from `result.json` |

Run them with `uv run`, for example `uv run drlab run --help`. Results are written to `results/`.

`drlab run` reads an optional YAML file, and command line options override it:

```bash
uv run drlab run --config configs/default.yaml --seed 1
```

Use `--full` to evaluate all 5000 images.

To find out whether a difference between two detectors could be chance, run both on the same images and compare the results:

```bash
uv run drlab compare results/<detector A>/result.json results/<detector B>/result.json
```

## Detectors

Detectors are named `<adapter>:<model>`.

- **`torchvision:<model>`** is installed by default and supports the torchvision detectors trained on all COCO classes, for example `torchvision:fasterrcnn_resnet50_fpn_v2`.
- **`ultralytics:<model>`** supports YOLO models and the transformer RT-DETR (`rtdetr-l`, `rtdetr-x`), and needs an optional dependency licensed under **AGPL-3.0**. Check whether that license suits your use. The adapter turns off Ultralytics usage statistics.

```bash
uv run --extra ultralytics drlab run --detector ultralytics:yolo26n
```

Another library can be added with an adapter that implements the `Detector` protocol in [`types.py`](src/detector_robustness_lab/types.py) and an entry in the adapter registry. Check a new adapter with `drlab baseline --full`.

## Limitations

- **The score is not a safety certification.** It describes one detector on one dataset.
- **The corruptions are synthetic.** Good results do not prove that a detector works in real fog, at night or with a dirty lens.
- **Low light is not a complete night.** It has underexposure and sensor noise, but no lamps, glare, colour cast or in-camera denoising. Motion blur is a separate corruption. See [D-017](docs/DECISIONS.md). On 2051 [real photo pairs](docs/LOW_LIGHT_VALIDATION.md), its noise model was closer to real low light than underexposure alone, but still too mild. Its gain has not been validated. On [real night photos](docs/REAL_CONDITIONS_VALIDATION.md) from dashboard cameras, both reference detectors keep about 62% to 65% of their daylight mAP, which lies between severities 3 and 4 of `low_light` once noise is [scaled to the photo size](docs/RESOLUTION_VALIDATION.md).
- **Darkness is underexposure only**, and fog ignores depth, so distant objects are not hidden more than near ones.
- **Scores are comparable only between runs with the same images, corruptions, severities and seed.** They are not comparable with published COCO-C results.
- **Intervals cover only the choice of images.** They say nothing about other corruption seeds, datasets or real conditions, and they are too narrow with fewer than 1000 images. See [D-018](docs/DECISIONS.md).

## Data and licenses

COCO annotations are licensed under CC BY 4.0. The images belong to their authors, and many of them do not allow commercial use. This repository contains only image IDs, no images, annotations or model weights.

The code of this project is licensed under [Apache-2.0](LICENSE). The optional Ultralytics dependency is licensed under AGPL-3.0, so expect AGPL-3.0 terms if you distribute or host this project together with it. Dependencies and their licenses are listed in [DEPENDENCIES.md](docs/DEPENDENCIES.md), the reasons for the license in [D-008](docs/DECISIONS.md).

## Development

```bash
uv sync
uv run pre-commit install
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

Design decisions are recorded in [DECISIONS.md](docs/DECISIONS.md).

## Author

Jan Solar
