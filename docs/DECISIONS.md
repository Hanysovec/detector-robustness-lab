# Design decisions

Author: Jan Solar

Each entry records what was decided, why, and what would change it. New entries go at the end.

## D-001: Detector access goes through a Protocol

**Date:** 2026-12-09. **Status:** accepted, implemented.

The core talks to detectors only through a `typing.Protocol`. Adapters live in `detector_robustness_lab.adapters` and are the only modules allowed to import torch, torchvision or ultralytics. Ruff rule `TID251` enforces this.

A Protocol was preferred over an abstract base class so that a third-party adapter does not have to inherit from this package.

Adapters receive RGB `uint8` images at original resolution and return boxes in original pixel coordinates with original COCO category IDs. Resizing and normalization belong to the adapter, so every detector sees the same corruption.

## D-002: Ultralytics is an optional extra

**Date:** 2026-12-09. **Status:** accepted, implemented.

Ultralytics is licensed under AGPL-3.0. It will be available only through `pip install .[ultralytics]` and is never imported by the core. A torchvision adapter keeps the project usable without it.

The adapter changes four Ultralytics defaults:

- **Telemetry is off.** The library sends usage statistics to Google Analytics on every prediction unless disabled. The adapter disables this for its own process only.
- **Automatic package installation is off**, unless `YOLO_AUTOINSTALL` is set.
- **The confidence threshold is 0.001**, the Ultralytics validation default. The prediction default of 0.25 would lower mAP.
- **One box can carry several classes** (`multi_label=True`), as in Ultralytics validation. On all 5000 images this raised the mAP of `yolo26n` from 40.17 to 40.72, against a published 40.9. It overrides an internal method, so an Ultralytics update can break it.

Loading a custom `.pt` file can execute code stored in it, so only trusted files should be used.

Keeping it optional does not remove the AGPL obligations for someone who installs the extra and distributes or hosts the combination. See D-008.

## D-003: Corruptions are implemented in this project

**Date:** 2026-12-09. **Status:** accepted, implemented.

- `imagecorruptions` had its last PyPI release in December 2020, has an open `TypeError` report (issue 30) and draws noise from the global `np.random` state.
- `albumentations` is archived, and its successor AlbumentationsX is AGPL-3.0.

Severity parameters follow ImageNet-C (Hendrycks and Dietterich, 2019). They are fixed in advance and are not tuned on val2017. The values were checked against `corruptions.py` in `bethgelab/imagecorruptions` on 2026-12-10. The code is written from these parameters, not copied.

| Corruption | Parameter | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `gaussian_noise` | standard deviation, pixel range 0 to 1 | 0.08 | 0.12 | 0.18 | 0.26 | 0.38 |
| `gaussian_blur` | sigma in pixels | 1 | 2 | 3 | 4 | 6 |
| `brightness` | added to the HSV value, range 0 to 1 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
| `jpeg_compression` | Pillow quality, 4:2:0 subsampling | 25 | 18 | 15 | 10 | 7 |

Results are rounded to `uint8`, while `imagecorruptions` truncates them. Outputs are therefore close to that package but not identical.

Each noise seed is the SHA-256 digest of `seed:image_id:corruption:severity`, used as an integer seed for a local PCG64 generator. Results do not depend on processing order or batch size, and the global `np.random` state is not used. NumPy does not guarantee identical random streams across its versions, so exact reproduction needs the locked version.

## D-004: pycocotools computes mAP

**Date:** 2026-12-09. **Status:** accepted, implemented.

It is the reference implementation, so results are comparable with published numbers. `faster-coco-eval` (Apache-2.0) is the fallback if evaluation time becomes a problem.

## D-005: The robustness score is relative performance under corruption

**Date:** 2026-12-09. **Status:** accepted, implemented.

For corruption `c` and severity `s`:

- `R(c, s) = mAP(c, s) / mAP_clean`
- `R(c)` is the mean of `R(c, s)` over severities
- `rPC` is the mean of `R(c)` over corruptions

This is the rPC metric from Michaelis et al., "Benchmarking Robustness in Object Detection" (2019). The absolute mean, `mPC`, is always reported next to it, because a ratio alone can favour a weak detector.

Formulas, a worked example and limits are in [ROBUSTNESS_SCORE.md](ROBUSTNESS_SCORE.md).

## D-006: The default subset has 1000 images

**Date:** 2026-12-09. **Status:** accepted, implemented.

Image IDs are ordered by `sha256(seed:id)` and the first N are used. The selection does not depend on library versions, and smaller subsets are contained in larger ones.

The size is a compromise between class coverage and run time. One robustness run evaluates every image 21 times: once clean, then 4 corruptions at 5 severities.

| Images | Classes in fewer than 5 images | Classes in fewer than 10 images | Estimated run time |
|---|---|---|---|
| 300 | 20 of 80 | 55 of 80 | 9 min |
| 500 | 8 | 27 | 16 min |
| **1000** | **3** | **7** | **31 min** |
| 2000 | 0 | 2 | 63 min |
| 5000 | 0 | 2 | 157 min |

Run time is extrapolated from inference alone with `fasterrcnn_mobilenet_v3_large_fpn` on a MacBook Air M5 with MPS: 11.1 images per second, measured on 60 images. Corruption and evaluation time is not included.

Per-class results from the subset remain unreliable, and its absolute mAP is only approximate. The baseline check will therefore use a looser tolerance on the subset than on all 5000 images.

## D-007: Tooling

**Date:** 2026-12-09. **Status:** accepted.

- **mypy over pyright:** pydantic ships a mypy plugin, and mypy does not need a Node runtime.
- **One tool version everywhere:** pre-commit runs ruff and mypy from `uv.lock`, the same versions as CI.
- **Python:** 3.11 is the minimum, 3.13 is the development version. CI tests both.
- **CI triggers:** pull requests and pushes to `main`, so a branch with an open PR is not tested twice.
- **Dependencies are added when first used**, not all in the scaffold.

## D-008: Project license

**Date:** 2026-12-09. **Status:** open. There is intentionally no LICENSE file yet.

Without a license, default copyright applies and others have no general permission to reuse the code.

| Option | Consequence |
|---|---|
| MIT or BSD-3-Clause | Short and permissive. No explicit patent grant. |
| Apache-2.0 | Permissive with an explicit patent grant. One-way compatible with AGPL-3.0. Matches the upstream license of the ImageNet-C code. |
| AGPL-3.0 | Aligns with Ultralytics. Many companies avoid it, which conflicts with the automotive audience. |

Points to settle before publishing:

- **Ultralytics:** whether the optional adapter affects the license of the combined work. This is a legal question, not a technical one.
- **ImageNet-C:** copied or adapted Apache-2.0 code would require keeping its notices. Reimplementing from the published parameters avoids copying.
- **Model weights:** torchvision states that its pre-trained models may carry terms derived from their training data.

## D-009: No COCO images in the repository or in reports

**Date:** 2026-12-09. **Status:** accepted.

The COCO Consortium licenses the annotations under CC BY 4.0 but does not own the images. According to `instances_val2017.json`, 3475 of the 5000 val2017 images carry a non-commercial Creative Commons license.

Only image-ID manifests are committed. Reports contain plots, not photographs. README figures will use images owned by the author.

## D-010: Dataset downloads are pinned by SHA-256

**Date:** 2026-12-09. **Status:** accepted, implemented.

No official SHA-256 checksums were found for COCO. The pinned values were computed from archives downloaded on 2026-12-09 from the COCO bucket. Their MD5-based ETags matched the ones reported by the server: `f4bbac642086de4f52a3fdda2de5fa2c` for the annotations and `d366be60d3dc737327160d62453e3973-98` for the images (98 parts of 8 MiB).

- **Source:** `https://s3.amazonaws.com/images.cocodataset.org`, because HTTPS on `images.cocodataset.org` did not respond.
- **Two checks:** the archive is verified before extraction and the extracted content after it. The second check also validates data that is already present.
- **Existing data is never overwritten.** A mismatch is reported and the user decides.
- **Interrupted downloads start again.** Resuming was left out to keep the code small.

## D-011: Images are evaluated one at a time

**Date:** 2026-12-10. **Status:** accepted, implemented.

Detectors pad images in a batch to a common size, and this changes their output. Comparing batches of 4 with single images on 40 val2017 images, the number of detections was the same in only 13 cases for `fasterrcnn_mobilenet_v3_large_fpn` and 7 for `yolo26n`. The fixed-size `ssdlite320_mobilenet_v3_large` matched in all 40.

Batch size 1 keeps results independent of image order. The adapter interface still accepts several images.

## D-012: Published mAP comes from the model provider

**Date:** 2026-12-10. **Status:** accepted, implemented.

- **torchvision:** read from the metadata of the weights.
- **Ultralytics:** a table in the adapter, copied from the Ultralytics README on 2026-12-09. It uses the values for regular NMS, because that is what YOLO26 runs by default. The README lists slightly lower values for the end-to-end mode.
- **Other weights:** no published value, so no comparison is made.

## D-013: The baseline tolerance depends on the number of images

**Date:** 2026-12-10. **Status:** accepted, implemented.

`drlab baseline` warns when the measured mAP differs from the published one by more than

`0.5 + 150 * sqrt(1/n - 1/5000)` mAP points, where `n` is the number of images.

That is 0.5 points on all 5000 images and 4.7 points on 1000.

**Full set.** Both reference models are within the tolerance on MPS:

| Model | Measured | Published |
|---|---|---|
| `fasterrcnn_mobilenet_v3_large_fpn` | 32.77 | 32.8 |
| `yolo26n` | 40.72 | 40.9 |

**Subsets.** The sampling term was fitted to the two models above, evaluated on subsets from 60 seeds. These runs used `yolo26n` before the `multi_label` change. Values are the larger of the two models, in mAP points relative to the full set:

| Images | Mean deviation | Standard deviation | Largest deviation |
|---|---|---|---|
| 100 | +7.1 | 2.6 | 13.7 |
| 300 | +3.7 | 1.6 | 8.6 |
| 1000 | +1.5 | 1.0 | 4.0 |
| 2000 | +0.7 | 0.6 | 1.8 |

**Small subsets overestimate mAP on average.** Subset results must not be quoted as the COCO mAP of a model. The committed subset (seed 0) deviates by +2.7 points for the torchvision model. The seed was not changed because of that, since picking a seed by its result would be cherry-picking.

On a subset the check finds only serious mistakes, such as wrong category IDs. Use `--full` to verify an adapter.

## D-014: Predictions are cached per condition

**Date:** 2026-12-10. **Status:** accepted, implemented.

`drlab run` stores the detections of every condition in `predictions/` inside the run directory. An interrupted run continues with the first missing condition, and a finished run can be scored again without inference.

The directory name contains a hash of the tool version, detector, dataset, image IDs, corruption seed and library versions. Changing any of them starts a new directory. Corruptions and severities are not part of the hash, so a run can be extended.

**Known gap:** changing the corruption or adapter code without changing the tool version does not invalidate the cache. Use `--fresh` in that case.
