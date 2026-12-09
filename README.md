# detector-robustness-lab

Stress-test object detectors against image corruptions and report how much accuracy they keep.

> Status: early development. No usable release yet.

The goal of v0.1.0 is one working vertical slice: corrupt COCO val2017 images at several severities, evaluate a detector on them, and produce a JSON and HTML robustness report.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pre-commit install
uv run drlab --version
```

Run the checks:

```bash
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

## Data

```bash
uv run drlab download-data
uv run drlab make-subset
```

`download-data` fetches COCO val2017 (about 1.1 GB) into `data/`, or verifies the files if they are already there. `make-subset` selects 1000 images with a fixed seed. The resulting list of image IDs is committed in `manifests/`.

## Baseline

```bash
uv run drlab baseline
uv run drlab baseline --full
uv run --extra ultralytics drlab baseline --detector ultralytics:yolo26n
```

`baseline` evaluates a detector on clean images and compares the result with its published mAP. The default uses the 1000-image subset, where mAP is only approximate and tends to be too high. `--full` uses all 5000 images. Ultralytics is an optional dependency licensed under AGPL-3.0.

## Documentation

- [Design decisions](docs/DECISIONS.md)
- [Dependencies and licenses](docs/DEPENDENCIES.md)

## Author

Jan Solar
