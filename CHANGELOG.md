# Changelog

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change options and file formats.

## 0.6.0 - 2026-12-24

A transformer detector and a comparison of six detectors.

### Added

- The `ultralytics` adapter supports the transformer detector RT-DETR as `ultralytics:rtdetr-l` and `ultralytics:rtdetr-x`.
- A [comparison of six detectors](docs/DETECTOR_COMPARISON.md) on 1000 COCO images, with expectations written down before the results. RT-DETR-L keeps the largest share of its mAP, 80.5%. A larger model kept more than a smaller one for YOLO26, but less for Faster R-CNN.

### Changed

- The run directory includes the tool version, so the first run with 0.6.0 evaluates everything again. The corruptions did not change, so results of 0.5.0 stay comparable.

### Known limitations

- The baseline of `rtdetr-l` was checked on all 5000 images and is 0.2 points below the published mAP. `rtdetr-x` has not been run.
- The comparison does not show why the detectors differ, because size, architecture and training change together.
- torchvision detectors drop detections with a score below 0.05, Ultralytics detectors below 0.001. How this affects comparisons between the two libraries was not tested.

## 0.5.0 - 2026-12-19

Severities that mean the same load at any image size.

### Changed

- Noise and blur are defined for a photo whose longer side is 640 pixels, and scaled for larger photos, so that a severity is the same load at any size. COCO images are at most 640 pixels across, so their results do not change. See [D-020](docs/DECISIONS.md) and [the validation](docs/RESOLUTION_VALIDATION.md).
- On the 1280 x 720 photos of BDD100K, `gaussian_noise`, `low_light`, `gaussian_blur` and `motion_blur` are now stronger. Real night lies between severities 3 and 4 of `low_light` for both reference detectors.
- The run directory includes the tool version, so the first run with 0.5.0 evaluates everything again.

### Known limitations

- JPEG compression still works on blocks of 8 pixels, so its severity depends on the image size.
- The scaling was tested on real photos for a factor of 2 only.
- `low_light` favours `yolo26n` more on BDD100K photos than on COCO or on real night, and the image size does not explain it.

## 0.4.0 - 2026-12-13

A first check of the synthetic corruptions against real night, rain and snow photos from cars.

### Added

- A validation on real night, rain and snow photos from BDD100K. Night costs both reference detectors about a third of their mAP, and `low_light` between severities 3 and 5 matches it. See [the results](docs/REAL_CONDITIONS_VALIDATION.md).

### Changed

- The corruptions, the detectors and the evaluation have not changed, so scores are the same as in 0.3.0. The run directory still includes the tool version, so the first run with 0.4.0 evaluates everything again.

### Known limitations

- The same severity of noise is a heavier load on smaller photos. Severities measured on COCO do not carry over directly to photos of another size, such as 1280×720 frames from cars.
- BDD100K may be used only for education, research and non-commercial purposes. The validation downloads about 6 GB.

## 0.3.0 - 2026-12-11

Intervals for every score and a statistical comparison of two detectors.

### Added

- 95% intervals for the clean mAP, mPC, rPC and all shares of kept mAP, in the command output, `result.json` and the report. The method was checked on 200 subsets of val2017, see [D-018](docs/DECISIONS.md).
- `drlab compare` compares two detectors measured on the same images and shows an interval for every difference.
- `drlab run` writes `samples.npz` with the bootstrap samples, which `drlab compare` needs.

### Changed

- The result file has schema version 2. Files of version 1 can still be read, but earlier versions of `drlab` cannot read the new files.
- A run takes 1 to 2 minutes longer with 1000 images and about 6 minutes longer with all 5000.
- Cached predictions from earlier versions are not reused, so the first run with 0.3.0 evaluates everything again.

### Known limitations

- The intervals describe the choice of images only. They were checked for two detectors, and the comparison for one pair at severity 3.
- With fewer than 1000 images the intervals are too narrow.

## 0.2.0 - 2026-12-11

Four new corruptions, including darkness and low light, and a first comparison with real photos.

### Added

- `darkness`: an exposure loss of 1 to 5 stops.
- `low_light`: the same nominal exposure with shot noise, read noise and gain.
- `motion_blur`: ImageNet-C parameters, centred so that objects stay at their annotated boxes.
- `fog`: ImageNet-C parameters.
- A validation of the `low_light` noise model on real photo pairs from the LIS dataset. The model is supported but too mild. See [the results](docs/LOW_LIGHT_VALIDATION.md).
- The project is licensed under Apache-2.0.

### Changed

- All four are part of the default run, so it has 40 corrupted conditions instead of 20 and takes about 2.5 to 3 times as long.
- **Default rPC and mPC are not comparable with 0.1.0.** To reproduce the old set, list its four corruptions in the configuration file. Their results have not changed.
- Cached predictions from earlier versions are not reused, so the first run with 0.2.0 evaluates everything again.

### Known limitations

- The noise model of `low_light` is too mild compared with real photos, and its gain has not been validated.
- The prediction cache does not detect changes in corruption or adapter code. Use `drlab run --fresh` after such changes.
- Scores have no uncertainty estimate.

## 0.1.0 - 2026-12-10

First version: a complete robustness run from the dataset to the report.

### Added

- `drlab download-data` downloads COCO val2017 and verifies it with SHA-256.
- `drlab make-subset` selects a reproducible subset. A manifest with 1000 images is included in the repository.
- `drlab baseline` evaluates a detector on clean images and compares it with its published mAP.
- `drlab run` evaluates a detector on clean and corrupted images and writes `result.json` and `report.html`. Interrupted runs continue where they stopped.
- `drlab report` renders the HTML report again from a result file.
- Four corruptions with five severities each: Gaussian noise, Gaussian blur, brightness and JPEG compression.
- Detector adapters for torchvision and, as an optional AGPL-3.0 dependency, Ultralytics.
- Robustness scores rPC and mPC.

### Known limitations

- Brightness only makes images brighter. Darkness and weather effects are not covered.
- The prediction cache does not detect changes in corruption or adapter code. Use `drlab run --fresh` after such changes.
- Scores have no uncertainty estimate.
- The project has no license yet.
