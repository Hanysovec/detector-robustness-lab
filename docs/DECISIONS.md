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

**RT-DETR** (`rtdetr-l`, `rtdetr-x`) keeps the Ultralytics predictor unchanged, except for the confidence threshold. It selects the 300 best pairs of box and class itself and needs no NMS, and its output has a different format. Ultralytics stretches every image to 640 x 640 pixels for it, while YOLO models keep the proportions.

Loading a custom `.pt` file can execute code stored in it, so only trusted files should be used.

Keeping it optional does not remove the AGPL obligations for someone who installs the extra and distributes or hosts the combination. See D-008.

## D-003: Corruptions are implemented in this project

**Date:** 2026-12-09. **Status:** accepted, implemented.

- `imagecorruptions` had its last PyPI release in December 2020, has an open `TypeError` report (issue 30) and draws noise from the global `np.random` state.
- `albumentations` is archived, and its successor AlbumentationsX is AGPL-3.0.

Severity parameters follow ImageNet-C (Hendrycks and Dietterich, 2019), except for `darkness` ([D-016](#d-016-darkness-is-an-exposure-loss-in-stops)) and `low_light` ([D-017](#d-017-night-is-covered-by-low-light-and-motion-blur)). They are fixed in advance and are not tuned on val2017. The values were checked against `corruptions.py` in `bethgelab/imagecorruptions` on 2026-12-10. The code is written from these parameters, not copied.

| Corruption | Parameter | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `gaussian_noise` | standard deviation, pixel range 0 to 1 | 0.08 | 0.12 | 0.18 | 0.26 | 0.38 |
| `gaussian_blur` | sigma in pixels | 1 | 2 | 3 | 4 | 6 |
| `motion_blur` | radius; sigma in pixels | 10; 3 | 15; 5 | 15; 8 | 15; 12 | 20; 15 |
| `brightness` | added to the HSV value, range 0 to 1 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
| `darkness` | exposure loss in photographic stops | 1 | 2 | 3 | 4 | 5 |
| `low_light` | stops of light lost; stops restored by gain | 2; 1 | 4; 2 | 6; 3 | 8; 4 | 10; 5 |
| `fog` | fog strength; roughness decay per level | 1.5; 2 | 2; 2 | 2.5; 1.7 | 2.5; 1.5 | 3; 1.4 |
| `jpeg_compression` | Pillow quality, 4:2:0 subsampling | 25 | 18 | 15 | 10 | 7 |

Results are rounded to `uint8`, while `imagecorruptions` truncates them. Outputs are therefore close to that package but not identical.

Fog adds one grey plasma fractal (diamond-square algorithm) to the image and rescales the result to the original maximum. Three properties are easy to get wrong or to misread:

- The random displacement shrinks by the **square** of the decay at each level, as in ImageNet-C. The textbook version divides by the decay itself.
- The map side is the smallest power of two that covers the image, as in `imagecorruptions`, and the top left part is used. ImageNet-C has a fixed map of 256 pixels.
- Every image and severity has its own pattern. A single image can therefore have less fog at a higher severity. The order holds on average.

Motion blur is a streak with a one-sided Gaussian profile at a random angle of up to 45 degrees from horizontal. It differs from ImageNet-C in one point: the streak is **centred on its centroid**. The original also moves the image content, by 2, 4, 6, 9 and 11 pixels on average from severity 1 to 5. That is harmless for classification, but it moves objects away from their annotated boxes, so mAP would fall even for a perfect detector. As with fog, the order of severities holds on average, because every condition has its own angle.

Each seed for random corruptions is the SHA-256 digest of `seed:image_id:corruption:severity`, used as an integer seed for a local PCG64 generator. Results do not depend on processing order or batch size, and the global `np.random` state is not used. NumPy does not guarantee identical random streams across its versions, so exact reproduction needs the locked version.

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

The size is a compromise between class coverage and run time. One robustness run evaluates every image 41 times: once clean, then 8 corruptions at 5 severities.

| Images | Classes in fewer than 5 images | Classes in fewer than 10 images | Estimated run time |
|---|---|---|---|
| 300 | 20 of 80 | 55 of 80 | 18 min |
| 500 | 8 | 27 | 31 min |
| **1000** | **3** | **7** | **62 min** |
| 2000 | 0 | 2 | 123 min |
| 5000 | 0 | 2 | 308 min |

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

**Date:** 2026-12-09, updated 2026-12-11. **Status:** accepted. The project is licensed under Apache-2.0.

| Option | Consequence |
|---|---|
| **Apache-2.0** (chosen) | Permissive with an explicit patent grant. Can be combined with AGPL-3.0 code, but not the other way round. |
| MIT or BSD-3-Clause | Short and permissive. No explicit patent grant. |
| AGPL-3.0 | Modified versions offered over a network must provide their source. Many companies avoid it, which conflicts with the automotive audience. |

Reasons for Apache-2.0:

- The target audience includes companies, for which a permissive license with a patent grant is easier to accept.
- All direct runtime dependencies have permissive licenses. Ultralytics is the only exception and it is optional.
- The corruption code is written from published parameters and descriptions of the algorithms, not copied. The origin of fog is discussed below.

Known limits of this choice:

- **Ultralytics:** the adapter calls Ultralytics functions and overrides one of its methods. The FSF considers plug-ins that share data structures with a program to form one combined work. Someone who distributes or hosts this project together with Ultralytics should therefore expect AGPL-3.0 terms for the combination, or needs an Ultralytics Enterprise License. The project's own code can still be offered under Apache-2.0. This is an interpretation, not legal advice.
- **Origin of the fog algorithm:** the fractal in ImageNet-C and `imagecorruptions` (both Apache-2.0) is marked as a modification of `FLHerne/mapgen`, which is GPL-2.0. The code here was written from a description of the algorithm and then checked against `imagecorruptions`. Diamond-square itself is a published algorithm (Fournier, Fussell and Carpenter, 1982). The fractal was therefore kept. If the origin is ever disputed, it can be replaced by another noise field, which changes the fog results.
- **Ownership:** if the project becomes part of a thesis, coursework or employment, the rules of the university or employer apply as well.
- **Model weights:** torchvision states that its pre-trained models may carry terms derived from their training data. Weights are not distributed with the project.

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
- **Ultralytics:** a table in the adapter, copied from the Ultralytics README on 2026-12-09. It uses the values for regular NMS, because that is what YOLO26 runs by default. The README lists slightly lower values for the end-to-end mode. The RT-DETR values were copied from the [Ultralytics documentation](https://docs.ultralytics.com/models/rtdetr/) on 2026-12-22.
- **Other weights:** no published value, so no comparison is made.

## D-013: The baseline tolerance depends on the number of images

**Date:** 2026-12-10. **Status:** accepted, implemented.

`drlab baseline` warns when the measured mAP differs from the published one by more than

`0.5 + 150 * sqrt(1/n - 1/5000)` mAP points, where `n` is the number of images.

That is 0.5 points on all 5000 images and 4.7 points on 1000.

**Full set.** All three tested models are within the tolerance on MPS:

| Model | Measured | Published |
|---|---|---|
| `fasterrcnn_mobilenet_v3_large_fpn` | 32.77 | 32.8 |
| `yolo26n` | 40.72 | 40.9 |
| `rtdetr-l` | 52.78 | 53.0 |

**Subsets.** The sampling term was fitted to the first two models above, evaluated on subsets from 60 seeds. These runs used `yolo26n` before the `multi_label` change. Values are the larger of the two models, in mAP points relative to the full set:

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

## D-015: The 1000-image subset stays the default for robustness runs

**Date:** 2026-12-10. **Status:** accepted. Measured with the four corruptions of v0.1.0.

A full run of `yolo26n` on all 5000 images gave clean mAP 40.72, mPC 24.33 and rPC 59.75%. Its cached predictions were then scored on subsets from 30 seeds. Deviations are in points relative to the full run:

| Images | rPC, mean | rPC, standard deviation | rPC, largest | mPC, mean | Clean mAP, mean |
|---|---|---|---|---|---|
| 300 | +2.0 | 1.1 | 3.9 | +3.0 | +3.6 |
| **1000** | **+0.8** | **0.6** | **2.1** | **+1.2** | **+1.5** |
| 2000 | +0.5 | 0.4 | 1.7 | +0.6 | +0.6 |

- **rPC is less affected than mAP**, because the overestimate partly cancels out in the ratio.
- **The committed subset (seed 0)** gives an rPC of 61.28%, which is 1.5 points too high. With all eight corruptions it is 69.00% against 67.92%, 1.1 points too high. The other subsets were not measured again.
- **Rule of thumb:** an rPC difference of about 2 points or less between two models on the subset should be confirmed with `--full`.

[D-018](#d-018-intervals-come-from-a-basic-bootstrap-over-images) adds an interval to every score.

The measurement covers one model only. The subsets are drawn from the same 5000 images, so the numbers do not describe the uncertainty of val2017 itself.

## D-016: Darkness is an exposure loss in stops

**Date:** 2026-12-11. **Status:** accepted, implemented.

ImageNet-C has no darkness, and no established COCO benchmark for it with five fixed severities was found. `darkness` decodes sRGB to linear light, divides it by `2^severity` and encodes it again. Severity `k` is therefore an underexposure of `k` photographic stops.

| Input level | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 255 | 188 | 137 | 99 | 71 | 49 |
| 128 | 92 | 66 | 46 | 31 | 19 |

| Alternative | Reason against it |
|---|---|
| Low light from 3D Common Corruptions, also used by RoboDepth | Squares gamma-encoded values, stretches each image by its own range and mixes in noise. The code has a non-commercial license. |
| HSV value reduced by 0.1 to 0.5, the reverse of `brightness` | Clips dark regions to black, which underexposure does not do |

Scaling linear light has a precedent in AegisBench (2026), which reports its levels in stops. The grid from 1 to 5 stops is a choice of this project, not a published one. It was fixed before the first evaluation.

**Result:** darkness is the mildest corruption for both tested models. `yolo26n` keeps 96.25% of its mAP on all 5000 images, and 89.8% at severity 5. The severities were not changed afterwards, because tuning them on val2017 would make the score depend on the tested models.

**Limits:** this is underexposure, not night. [D-017](#d-017-night-is-covered-by-low-light-and-motion-blur) adds sensor noise. There is no sensor noise, point light, colour shift or motion blur, so a good value does not show that a detector works at night. Severities are not equally difficult across corruptions.

## D-017: Night is covered by low light and motion blur

**Date:** 2026-12-11. **Status:** accepted, implemented.

A camera makes up for missing light with gain, which shows noise, or with a longer exposure, which causes blur. Full noise and full blur in one corruption would count the same missing light twice and hide which of them hurts the detector. They are therefore two corruptions.

### Low light

At severity `s` the scene loses `2s` stops of light and the camera restores `s` stops by gain:

1. Decode sRGB to linear light. White is 10,000 electrons before the loss.
2. Draw the electrons of every pixel and channel from a Poisson distribution (shot noise).
3. Add Gaussian read noise with a standard deviation of 2 electrons.
4. Apply the gain, clip to the valid range, encode to sRGB and round.

| Severity | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Electrons from white | 2500 | 625 | 156 | 39 | 9.8 |
| Signal-to-noise ratio at input level 128, before clipping | 23 | 12 | 5.5 | 2.4 | 0.9 |

| Parameter | Basis |
|---|---|
| Poisson and Gaussian noise in linear light | Foi et al. (2008) |
| 10,000 electrons | Corresponds to the lowest shot noise of 0.0001 in Brooks et al. (2019) and to measured sensors with about 10,000 to 11,000 electrons |
| 2 electrons | Measured sensors have about 1.3 to 2.7 electrons at raised gain |
| Half of the lost stops restored | **Choice of this project.** The published pipelines we checked restore nothing or everything |

The nominal exposure equals `darkness` at the same severity. The difference between the two shows the cost of noise, including its clipping at black. This clipping makes severity 5 slightly brighter: on 40 images the mean linear light was 24% above the nominal value, and 3.5% at severity 4.

### Left out

| Effect | Reason |
|---|---|
| Colour cast | Published casts go in opposite directions, and automatic white balance removes an unknown part |
| Lamps, glare and flare | Without scene understanding they land on objects and measure occlusion instead |
| Vignetting | A property of the lens, not of the night |
| In-camera denoising, row noise and demosaicing | Would need invented camera parameters |

### Result

Share of the clean mAP that `yolo26n` keeps on all 5000 images:

| Severity | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `darkness` | 100.0% | 99.1% | 97.5% | 94.8% | 89.8% |
| `low_light` | 99.1% | 96.8% | 88.5% | 64.4% | 16.0% |
| `motion_blur` | 82.8% | 67.0% | 43.5% | 25.5% | 17.0% |

Missing light alone costs little. Noise dominates from severity 4. All parameters were fixed before the first evaluation and not changed afterwards.

**Limits:** electrons are counted per output pixel. A 12-megapixel photo reduced to COCO size averages many pixels and has less noise than this model. The input is already processed and compressed, so its linear light is approximate. Gain has not been compared with real photos.

**Validation:** on 2051 real pairs from LIS, the noise model without gain is closer to real low light than underexposure alone, but too mild: detectors keep 3.4 and 6.9 percentage points more mAP than on the real photos. The parameters were not changed. See [Validation of the low light corruption](LOW_LIGHT_VALIDATION.md).

## D-018: Intervals come from a basic bootstrap over images

**Date:** 2026-12-11. **Status:** accepted, implemented.

`drlab run` reports a 95% interval for the clean mAP, mPC, rPC and every share of kept mAP. It draws 1000 bootstrap samples of the images (seed 0), uses the same sample for the clean and all corrupted conditions, and computes each score within the sample.

**The common percentile interval does not work here.** Small sets of images overestimate mAP ([D-013](#d-013-the-baseline-tolerance-depends-on-the-number-of-images)). A bootstrap sample repeats images and contains fewer different ones, so it adds the same bias again. The basic interval mirrors the percentiles around the measured value, `2 * value - percentile`, which removes this bias instead.

**Check.** The cached predictions of `yolo26n` on all 5000 images were scored on 200 random subsets, with 200 bootstrap samples each. The table shows how often the interval contained the value of the full set. The target is 95%.

| Score | 1000 images, percentile | 1000 images, **basic** | 300 images, basic |
|---|---|---|---|
| Clean mAP | 34% | **93%** | 75% |
| mPC | 20% | **95%** | 70% |
| rPC | 43% | **94%** | 78% |
| Kept per corruption, lowest and highest | 41% to 94% | **91% to 95%** | 76% to 87% |
| Kept per condition, mean of 40 | 78% | **93%** | 85% |

- With 1000 images the basic interval is close to its target. With 300 images it is too narrow, and the report says so below 1000 images.
- The measured value can lie near the upper end of its interval, because the interval is corrected for the bias and the value is not.
- **Comparing two detectors:** they are measured on the same images, so their errors are related. Whether intervals overlap is not a valid test. The difference has to be bootstrapped, see [D-019](#d-019-detectors-are-compared-by-the-bootstrapped-difference).

**Implementation:** pycocotools needs 0.2 to 3 seconds per sample, which would take hours for 41 conditions. `evaluation/resampling.py` matches detections once with pycocotools and then computes the mAP with a weight per image in 1 to 8 milliseconds. Tests compare it with pycocotools on sets with repeated images. The two can differ if one image has several detections of the same class with exactly equal scores, because pycocotools then interleaves the copies. This did not occur in the checked predictions of the two reference models, but an adapter with rounded scores would be affected.

**Second detector:** the same check for `fasterrcnn_mobilenet_v3_large_fpn`, at severity 3 only, gave 93% for the clean mAP, 94% for mPC, 93% for rPC and 91% to 96% per corruption with 1000 images.

**Limits:** the subsets in the check come from the same 5000 images, which makes the coverage look slightly better than it is. The intervals describe the choice of images only, not other corruption seeds, datasets or real conditions.

## D-019: Detectors are compared by the bootstrapped difference

**Date:** 2026-12-11. **Status:** accepted, implemented.

`drlab compare` takes two `result.json` files and shows the difference of every score with a 95% interval. If the interval contains 0, the result is "unclear".

**Why not compare the two intervals.** Both detectors are measured on the same images, so a difficult sample lowers both. This shared part cancels in the difference, and two separate intervals cannot show that. `drlab run` therefore stores the mAP of every bootstrap sample in `samples.npz`. Both runs use the same samples, and `drlab compare` subtracts them sample by sample.

**Check.** Both reference detectors were run on all 5000 images at severity 3 and compared on 200 random subsets, with 200 bootstrap samples each. The table shows how often the interval contained the difference on the full set. The target is 95%.

| Difference | 1000 images, **basic** | 1000 images, percentile | 300 images, basic | 300 images, percentile |
|---|---|---|---|---|
| Clean mAP | **93%** | 95% | 90% | 97% |
| mPC | **96%** | 97% | 89% | 95% |
| rPC | **96%** | 96% | 89% | 97% |
| Kept per corruption, lowest and highest | **91% to 96%** | 95% to 99% | 85% to 93% | 93% to 97% |

With 1000 images, an interval named the wrong detector in at most 0.5% of the subsets for any score.

**Why the basic interval is used although the percentile interval covered more here.** The percentile interval fails for single scores because of the bias of small sets ([D-018](#d-018-intervals-come-from-a-basic-bootstrap-over-images)). These two detectors have almost the same bias, for example 1.18 points of clean mAP each with 1000 images, so it cancels in the difference. Other pairs may not be so similar. The basic interval does not depend on that, and one pair is not enough evidence to change the method. For the two reference runs on 1000 images, both intervals lead to the same conclusions.

**What is refused:** results with different annotations, images, corruptions, severities, corruption seeds, bootstrap samples or confidence levels, and results whose `samples.npz` is missing or does not match `result.json`. Different tool or library versions and fewer than 1000 images only give a note.

**Limits:**

- The check covers one pair of detectors at severity 3, and its subsets come from the same 5000 images.
- With fewer than 1000 images the intervals are too narrow.
- One comparison shows 11 intervals without a correction for multiple tests. A single clear result close to 0 can be chance.
- "Unclear" does not mean that the detectors are equal. Fog at severity 3 differs by 1.9 points on the full set, but only 34% of the subsets with 1000 images showed it clearly.
- The interval describes the choice of images only, as in D-018.

## D-020: Severities are defined at a longer side of 640 pixels

**Date:** 2026-12-13. **Status:** accepted, implemented.

Noise and blur were defined per pixel. A photo with more pixels across shows the same scene with smaller pixels, so the same severity was a lighter load on it. On 1280 x 720 photos from BDD100K, Faster R-CNN kept 66% of its mAP at severity 3 of `low_light` when the noise was added after reducing the photo to 640 x 360, but 82% when it was added before. See [the validation on real driving conditions](REAL_CONDITIONS_VALIDATION.md).

Every severity is now defined for a photo whose longer side is 640 pixels, the size of COCO images. For a larger photo, `s` is its longer side divided by 640. For a photo of 640 pixels or less, `s` is 1.

| Corruption | Change for `s > 1` |
|---|---|
| `gaussian_noise` | Standard deviation multiplied by `s` |
| `low_light` | Electrons from white divided by `s²`, read noise divided by `s` |
| `gaussian_blur` | Sigma multiplied by `s` |
| `motion_blur` | Radius and sigma multiplied by `s`, radius rounded |
| `brightness`, `darkness` | None, they change every pixel on its own |
| `fog` | None, its pattern already follows the size of the photo |
| `jpeg_compression` | None, its 8 x 8 blocks are fixed by the format |

With these factors, averaging `s x s` pixels gives the noise of the photo at 640 pixels, before clipping. A blur of sigma `s·σ` followed by the reduction is close to the reduction followed by a blur of sigma `σ`.

**Why 640 and why only larger photos.** All 5000 images of val2017 have a longer side of at most 640 pixels, and 4097 have exactly 640. Every published COCO score therefore stays the same. Enlarging a smaller photo does not add independent pixels, so smaller photos are not scaled.

| Alternative | Reason against it |
|---|---|
| Reduce the photo to 640, corrupt it and enlarge it again | Loses detail, which is a blur of its own |
| Corrupt at the input size of the detector | Depends on the detector, and the core must not |

**Result:** on 1764 BDD100K photos, the change of the image after the reduction stays within 10% of the reference for all four corruptions at severities 1 to 3. `yolo26n` keeps the same share of its mAP under `low_light` at full size as on the reduced photos, within 1.5 points. Real night now lies between severities 3 and 4 for both reference detectors. The larger advantage of `yolo26n` under `low_light` on these photos remains and is not explained by the size. See [the validation](RESOLUTION_VALIDATION.md).

**Limits:** JPEG blocks stay at 8 pixels. The reduction of a camera or of a detector is not an exact average of pixels. Only a factor of 2 was tested on real photos.
