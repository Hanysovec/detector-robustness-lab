# Dependencies and licenses

Author: Jan Solar

Checked on 2026-12-09 against PyPI metadata and the upstream GitHub repositories. Versions are the latest at that date. The exact versions in use are in `uv.lock`. Transitive dependencies are not audited here.

On Linux, uv installs the CPU builds of torch and torchvision from the PyTorch index. The PyPI builds pull in NVIDIA CUDA packages, which neither CI nor the development machine needs.

## In use

| Package | Version | Released | License | Purpose |
|---|---|---|---|---|
| typer | 0.29.3 | 2026-11 | MIT | CLI |
| pydantic | 2.14.4 | 2026-11 | MIT | Data and config validation |
| rich | 15.0.0 | 2026-04 | MIT | Progress output |
| numpy | 2.5.5 | 2026-11 | BSD-3-Clause and other permissive licenses | Arrays |
| torch | 2.15.0 | 2026-10 | BSD-3-Clause and other permissive licenses | Inference |
| torchvision | 0.29.2 | 2026-10 | BSD-3-Clause | Default detector adapter |
| pillow | 13.0.0 | 2026-10 | MIT-CMU | Image I/O, JPEG |
| pycocotools | 2.0.11 | 2025-12 | BSD-2-Clause | COCO mAP |
| scipy | 1.18.1 | 2026-08 | BSD | Gaussian blur |
| jinja2 | 3.1.6 | 2025-03 | BSD-3-Clause | HTML report |
| matplotlib | 3.11.2 | 2026-09 | Matplotlib license (PSF-based) | Plots |
| pyyaml | 6.0.4 | 2026-11 | MIT | Config files |
| uv-build | 0.13.13 | 2026-12 | MIT OR Apache-2.0 | Build backend |

### Optional extra

| Package | Version | Released | License | Note |
|---|---|---|---|---|
| ultralytics | 8.4.231 | 2026-12 | **AGPL-3.0** | Never a core dependency, see D-002. Pulls in opencv-python, polars, psutil and other packages |

### Development only

| Package | Version | Released | License | Purpose |
|---|---|---|---|---|
| ruff | 0.17.6 | 2026-11 | MIT | Lint and format |
| mypy | 2.4.1 | 2026-10 | MIT | Type checking |
| pytest | 9.2.0 | 2026-10 | MIT | Tests |
| types-PyYAML | 6.0.12.20261206 | 2026-12 | Apache-2.0 | Type stubs for pyyaml |
| pre-commit | 4.7.0 | 2026-10 | MIT | Git hooks |
| pre-commit-hooks | 6.0.0 | not checked | MIT | Basic file checks |
| actions/checkout | 7.0.1 | not checked | MIT | CI |
| astral-sh/setup-uv | 10.4.2 | not checked | MIT | CI |

## Candidates

| Package | Version | Released | License | Status |
|---|---|---|---|---|
| faster-coco-eval | 1.8.1 | 2026-11 | Apache-2.0 | Fallback for pycocotools |
| adversarial-robustness-toolbox | 1.20.1 | 2025-07 | MIT | Candidate for adversarial perturbations, repository active |

## Rejected

| Package | Version | Released | License | Reason |
|---|---|---|---|---|
| imagecorruptions | 1.1.2 | 2020-12 | Apache-2.0 | Old release, open `TypeError` report, global random state |
| albumentations | 2.0.8 | 2025-05 | MIT | Repository archived |
| albumentationsx | 2.7.3 | 2026-12 | AGPL-3.0 | License |
| foolbox | 3.3.4 | 2024-03 | MIT | Old release |
| torchattacks | 3.5.1 | 2023-10 | MIT | Old release |

## Data

| Asset | Terms |
|---|---|
| COCO annotations | CC BY 4.0, COCO Consortium |
| COCO images | Not owned by the COCO Consortium. Flickr Terms of Use and per-image licenses apply |
| LIS photos and annotations, only for the [low light validation](LOW_LIGHT_VALIDATION.md) | CC BY 4.0, Chen et al. (2023) |
| BDD100K photos and labels, only for the [validation on real driving conditions](REAL_CONDITIONS_VALIDATION.md) | Educational, research and non-profit use only, UC Berkeley (2018). Commercial use needs a license from Berkeley. The repository is unmaintained and its official download sites did not work on 2026-12-11 |
| torchvision weights | May carry terms derived from the training data |
