# Validation of the low light corruption

Author: Jan Solar

Question: does the noise model behind `low_light` ([D-017](DECISIONS.md)) reduce mAP as much as real low light does?

## Plan

This section was written and committed before any detector was run on the data.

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
