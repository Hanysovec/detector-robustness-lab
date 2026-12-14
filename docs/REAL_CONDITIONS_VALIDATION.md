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

Measured on 2026-12-11. **Real night costs both detectors about a third of their accuracy. Whether `yolo26n` keeps more of it than Faster R-CNN is unclear.** Each image set drew its own bootstrap samples, with seeds 0 to 7 in the order of the set names.

### Accuracy in clear daylight

| | `yolo26n` | Faster R-CNN |
|---|---|---|
| mAP, all scenes | 18.1 (16.9 to 18.9) | 15.1 (14.0 to 15.9) |
| mAP, city streets | 18.8 (17.5 to 19.8) | 15.4 (14.2 to 16.4) |

The mAP is much lower than on COCO, where the two detectors reach 40.7 and 32.8 on all of val2017. Half of the boxes in these groups are smaller than 32 x 32 pixels. Traffic lights make up a fifth of the boxes, and 88% of them are that small.

### Share of the clear-day mAP that is kept

| Group | `yolo26n` | Faster R-CNN | Difference |
|---|---|---|---|
| `night` | **64.7%** (57.0 to 71.5) | **61.5%** (53.4 to 68.6) | **+3.1 (−1.7 to +8.3)** |
| `rain` | 109.5% (95.5 to 122.3) | 101.3% (86.7 to 114.6) | +8.2 (−0.5 to +17.0) |
| `snow` | 104.6% (91.0 to 115.7) | 99.8% (84.0 to 113.3) | +4.8 (−4.5 to +14.1) |
| `night`, city streets | 65.1% (56.8 to 72.7) | 64.3% (55.4 to 71.9) | +0.9 (−4.4 to +6.3) |
| `rain`, city streets | 106.2% (89.4 to 120.9) | 101.0% (82.1 to 114.9) | +5.3 (−4.9 to +15.3) |
| `snow`, city streets | 107.8% (93.1 to 121.6) | 104.7% (86.4 to 119.3) | +3.1 (−6.3 to +14.9) |

Differences are `yolo26n` minus Faster R-CNN, in percentage points.

| Criterion | Result |
|---|---|
| 1. Real night costs accuracy | **Holds** for both detectors |
| 2. The ranking at night agrees with COCO | **Unclear**: the difference points the same way as on COCO, but its interval contains 0 |

- **Night.** The loss is about the same in city streets, so the different mix of scenes does not explain it.
- **Rain and snow** cost no measurable accuracy in daylight. These groups have about 400 images, so their intervals are wide and, as D-018 shows, still somewhat too narrow. The weather labels describe the sky, not the road, so many of these photos may show only light rain or old snow.

### Synthetic conditions on the clear-day photos

| Severity | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `darkness`, `yolo26n` | 100.6% | 99.5% | 95.4% | 88.4% | 77.9% |
| `darkness`, Faster R-CNN | 98.2% | 97.0% | 94.1% | 87.4% | 76.4% |
| `low_light`, `yolo26n` | 100.3% | 98.3% | 90.1% | 69.0% | 32.7% |
| `low_light`, Faster R-CNN | 96.1% | 92.3% | 78.7% | 51.6% | 15.8% |
| Difference under `low_light` | +4.2 | +6.1 | +11.4 | +17.3 | +16.8 |

- The synthetic values in this section were measured before [D-020](DECISIONS.md), which makes noise and blur stronger on photos larger than 640 pixels. See [the new values](RESOLUTION_VALIDATION.md).
- **Real night lies between severities 3 and 4 of `low_light`** for Faster R-CNN and between 4 and 5 for `yolo26n`. `darkness` keeps more than real night even at severity 5, so underexposure alone is too mild here as well.
- **On these photos `low_light` favours `yolo26n` by 4 to 17 points**, while real night favours it by 3 points with an unclear sign, and `low_light` on COCO by 1.9 points.

### Why `low_light` favours `yolo26n` more on these photos

This check was not planned. It was added after the results above were seen.

`yolo26n` reduces every photo to 640 pixels across before detecting, which averages out part of the noise. Faster R-CNN works at almost the full size. To test how much this explains, Faster R-CNN was run on the first 500 `clear_day` photos with the noise added before or after reducing them to 640 x 360. The share kept is relative to the clean photos at the same size.

| Faster R-CNN, `low_light` | Severity 3 | Severity 4 |
|---|---|---|
| Noise and detection at full size, as in the main run | 77.3% | 47.3% |
| Noise at full size, then reduced, like `yolo26n` | 81.6% | 55.4% |
| Reduced first, then noise, like COCO photos | 66.3% | 35.7% |
| `yolo26n`, main run, all 1764 photos | 90.1% | 69.0% |

- **The input size explains only part of the gap.** Reducing the photos after the noise helps Faster R-CNN by 4 to 8 points, but `yolo26n` still keeps far more.
- **The same severity is a different load at a different size.** The noise of `low_light` is defined per pixel. The same severity costs much more when it is added to a smaller photo. Severities from COCO, whose photos are about 640 pixels across, are therefore not comparable with photos from a dashboard camera.

## Limits

- **Different photos in each group.** The groups differ in places, traffic and camera settings, not only in light and weather. The check on city streets addresses only the type of scene.
- **Labels of 2018.** The newer detection labels were not available. They have no crowd regions, so detections in dense groups that are not labelled one by one count as false positives.
- **Weather labels describe the sky.** Rain and snow may often be light, which can explain why they cost nothing here.
- **Night is everything at once:** darkness, lamps, headlights, glare and the processing of the camera. The check cannot tell which of them costs the most.
- **Two detectors, one dataset**, and only six classes. Motorcycles and trains are too rare to evaluate.
- **The intervals treat photos as independent.** Photos taken on the same drive may be similar.

## Reproduce

The run needs about 6 GB in `data/bdd100k/`, including the extracted photos. It took about 60 minutes for Faster R-CNN and 27 minutes for `yolo26n` on a MacBook Air M5.

```bash
uv run python -m detector_robustness_lab.validation.real_conditions --detector torchvision:fasterrcnn_mobilenet_v3_large_fpn
uv run --extra ultralytics python -m detector_robustness_lab.validation.real_conditions --detector ultralytics:yolo26n
```

The archives are downloaded from the mirror if they are missing and are verified with SHA-256. Results are written to `results/bdd100k_real_conditions/`, and the comparison of the two detectors once both have run.

## Citation

Fisher Yu, Haofeng Chen, Xin Wang, Wenqi Xian, Yingying Chen, Fangchen Liu, Vashisht Madhavan, Trevor Darrell: "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning", CVPR 2020. [arXiv:1805.04687](https://arxiv.org/abs/1805.04687)
