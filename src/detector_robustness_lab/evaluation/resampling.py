from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pycocotools.cocoeval import COCOeval


@dataclass(frozen=True, slots=True)
class ThresholdMatches:
    true_positives: NDArray[np.intp]
    true_positive_starts: NDArray[np.intp]
    ignored: NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class MatchTable:
    object_counts: NDArray[np.int64]
    detection_images: NDArray[np.intp]
    detection_starts: NDArray[np.intp]
    thresholds: tuple[ThresholdMatches, ...]
    recall_levels: NDArray[np.float64]

    @classmethod
    def from_evaluation(cls, evaluation: COCOeval) -> "MatchTable":
        parameters = evaluation.params
        categories = len(parameters.catIds)
        images = len(parameters.imgIds)
        levels = len(parameters.iouThrs)
        areas = len(parameters.areaRng)
        object_counts = np.zeros((categories, images), dtype=np.int64)
        detection_images, matched, ignored, counts = [], [], [], []
        for category in range(categories):
            first = category * areas * images
            found = [
                (position, entry)
                for position, entry in enumerate(evaluation.evalImgs[first : first + images])
                if entry is not None
            ]
            for position, entry in found:
                object_counts[category, position] = np.count_nonzero(entry["gtIgnore"] == 0)
            scores = np.array([s for _, entry in found for s in entry["dtScores"]])
            order = np.argsort(-scores, kind="stable")
            positions = np.repeat(
                np.array([position for position, _ in found], dtype=np.intp),
                np.array([len(entry["dtScores"]) for _, entry in found], dtype=np.intp),
            )
            detection_images.append(positions[order])
            counts.append(len(order))
            if found:
                matches = np.concatenate([entry["dtMatches"] for _, entry in found], axis=1)
                skipped = np.concatenate([entry["dtIgnore"] for _, entry in found], axis=1)
                matched.append(matches[:, order] != 0)
                ignored.append(skipped[:, order] != 0)
        all_matched = np.concatenate([np.zeros((levels, 0), dtype=bool), *matched], axis=1)
        all_ignored = np.concatenate([np.zeros((levels, 0), dtype=bool), *ignored], axis=1)
        detection_starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.intp)
        thresholds = []
        for level in range(levels):
            true_positives = np.flatnonzero(all_matched[level] & ~all_ignored[level])
            thresholds.append(
                ThresholdMatches(
                    true_positives=true_positives,
                    true_positive_starts=np.searchsorted(true_positives, detection_starts),
                    ignored=np.flatnonzero(all_ignored[level]),
                )
            )
        return cls(
            object_counts=object_counts,
            detection_images=np.concatenate(detection_images),
            detection_starts=detection_starts,
            thresholds=tuple(thresholds),
            recall_levels=np.asarray(parameters.recThrs, dtype=np.float64),
        )

    def mean_average_precision(self, image_weights: NDArray[np.int64]) -> float:
        objects = self.object_counts @ image_weights
        present = objects > 0
        if not np.any(present):
            return float("nan")
        needed = _objects_needed(objects, self.recall_levels)
        weights = image_weights[self.detection_images]
        seen = _cumulative(weights)
        total = sum(
            float(np.sum(self._precision(level, weights, seen, needed)[present]))
            for level in self.thresholds
        )
        return float(total / (np.count_nonzero(present) * len(self.thresholds) * needed.shape[1]))

    def _precision(
        self,
        level: ThresholdMatches,
        weights: NDArray[np.int64],
        seen: NDArray[np.int64],
        needed: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        found = _cumulative(weights[level.true_positives])
        skipped = _cumulative(weights[level.ignored])
        starts = level.true_positive_starts
        sizes = np.diff(starts)
        category = np.repeat(np.arange(len(sizes)), sizes)
        correct = found[1:] - found[starts[category]]
        before = self.detection_starts[category]
        ends = level.true_positives + 1
        counted = seen[ends] - seen[before]
        if len(level.ignored):
            counted = counted - (
                skipped[np.searchsorted(level.ignored, ends)]
                - skipped[np.searchsorted(level.ignored, before)]
            )
        precision = np.append(correct / (counted + np.spacing(1)), 0.0)
        stride = int(np.max(needed)) + int(found[-1]) + 1
        rows = np.arange(len(sizes))[:, np.newaxis]
        first = np.searchsorted(correct + category * stride, needed + rows * stride)
        reached = first < starts[1:, np.newaxis]
        best = np.maximum.reduceat(precision, first.ravel()).reshape(first.shape)
        return np.maximum.accumulate(np.where(reached, best, 0.0)[:, ::-1], axis=1)


def resampling_weights(images: int, samples: int, seed: int) -> NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    return rng.multinomial(images, np.full(images, 1 / images), size=samples)


def _cumulative(values: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(values, dtype=np.int64)])


def _objects_needed(
    objects: NDArray[np.int64], recall_levels: NDArray[np.float64]
) -> NDArray[np.int64]:
    totals = np.maximum(objects, 1)[:, np.newaxis]
    needed = np.ceil(recall_levels * totals).astype(np.int64)
    needed -= (needed > 0) & ((needed - 1) / totals >= recall_levels)
    needed += needed / totals < recall_levels
    return needed
