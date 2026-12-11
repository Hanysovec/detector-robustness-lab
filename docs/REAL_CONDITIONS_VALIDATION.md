# Validation on real driving conditions

Author: Jan Solar

Question: do detectors lose accuracy at night, in rain and in snow on real driving photos, and does the synthetic suite on COCO predict which of two detectors keeps more of it at night?

## Plan

This section was written and committed before any detector was run on the data. It has not been changed since. Only the image labels were read to choose the groups and classes below.

### Data

The validation split of [BDD100K](https://github.com/bdd100k/bdd100k) (Yu et al., 2020): 10,000 photos of 1280 x 720 pixels from dashboard cameras in the USA. Every photo is labelled with its weather, time of day and type of scene. The data may be used for education, research and non-profit purposes only, see its license. Nothing is trained or tuned here.

- **Source.** The official download portal and the ETH mirror did not work on 2026-12-11. The files come from the mirror of the dataset's first author, `http://dl.yf.io/bdd100k/`.
- **Labels.** The detection labels of 2020 (`det_20`) are not on that mirror: the file of that name contains 2003 images and no labels. The labels of 2018 (`bdd100k_labels.zip`) are used instead. They have boxes and the same attributes, but no crowd regions, and the 2020 release corrected some labels. Both archives are pinned by SHA-256.
- **Image size.** Photos are used at their full size. Corruptions are applied at that size too.

### Groups

| Group | Time of day | Weather | Images | Images in city streets |
|---|---|---|---|---|
| `clear_day` | daytime | clear | 1764 | 933 |
| `night` | night | clear | 3274 | 2133 |
| `rain` | daytime | rainy | 396 | 241 |
| `snow` | daytime | snowy | 422 | 268 |

`clear_day` is the reference. Rain and snow are compared in daylight only, so that their loss is not mixed with darkness. Fog is left out, because only 13 validation photos are foggy.

**The groups contain different photos.** Unlike LIS, there are no pairs of the same scene. A loss can also come from different places, traffic or camera settings. Restricting the groups to city streets is a check for one of these differences.

### Classes

Seven BDD100K categories are mapped to six COCO classes:

| BDD100K | COCO |
|---|---|
| person, rider | person |
| car | car |
| truck | truck |
| bus | bus |
| bike | bicycle |
| traffic light | traffic light |

Riders are merged with persons, because COCO labels a person on a bicycle as a person. Left out:

- traffic signs, which have no COCO class;
- trains, with 15 objects in the whole split;
- motorcycles, with 16 objects in `rain` and 7 in `snow`.

Detections of other COCO classes are not evaluated.

### Synthetic conditions

The `darkness` and `low_light` corruptions, severities 1 to 5, are applied to the `clear_day` photos with the corruption seed 0. This shows which severity loses as much as real night.

### Measure

The measure is the share of the `clear_day` mAP that a detector keeps in a group, for `yolo26n` and `fasterrcnn_mobilenet_v3_large_fpn`. The mAP is the COCO mAP over the six classes.

- **Intervals.** 95%, from 1000 bootstrap samples of the images (seed 0), drawn separately in each group. Basic intervals are used, as in [D-018](DECISIONS.md).
- **Comparing the detectors.** Both use the same samples, and the difference is bootstrapped, as in [D-019](DECISIONS.md).

### Criteria

The synthetic suite on COCO predicts that `yolo26n` keeps more than Faster R-CNN under `low_light` (+1.9 points, 95% interval +0.6 to +3.3) and under `darkness` (+3.7 points, +2.3 to +5.2), on the subset of 1000 images.

1. **Real night costs accuracy.** For both detectors, the whole interval of the share kept at `night` lies below 100%.
2. **The ranking at night agrees with COCO.** The difference of the share kept at `night`, `yolo26n` minus Faster R-CNN, is:
   - **confirmed** if its interval lies above 0;
   - **contradicted** if it lies below 0;
   - **unclear** otherwise.

Both criteria are evaluated on all scenes. The city-street groups, rain, snow and the synthetic severities are for interpretation only. No parameter of `drlab` will be changed, whatever the result.

## Results

Not measured yet.
