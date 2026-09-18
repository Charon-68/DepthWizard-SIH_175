# DepthWizard — SIH 2026

Single-View Height Estimation and 3D Flythrough for SIH Problem Statement 26175.

## Current progress

This repository currently contains the initial GAMUS data-ingestion and PyTorch data pipeline:

- GAMUS RGB / AGL / semantic-class inspection
- Small local GAMUS subset workflow
- HDF5 loading
- RGB/AGL/CLS spatial-alignment checks
- Valid AGL masking (`AGL < 0` masked; `AGL = 0` retained as valid)
- PyTorch Dataset and DataLoader
- MPS device compatibility for Apple Silicon

## Local dataset

GAMUS is not committed to this repository because the dataset is large. Download the required samples separately and place them under:

```text
data/gamus_small/
├── images/train/
├── heights/train/
└── classes/train/
```

## Environment

Python 3.11 is used for development. See `requirements.txt`.

## Repository structure

```text
src/       Reusable dataset / pipeline code
scripts/   Executable inspection and testing scripts
data/      Local data only; ignored by Git
```
