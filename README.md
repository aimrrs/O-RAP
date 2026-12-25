# O-RAP v2.0

## Orbital Reliability Assessment and Prediction

O-RAP is a machine-learning research framework investigating the reliability of SGP4-based orbital predictions using historical Two-Line Element (TLE) data.

The research evaluates whether orbital characteristics can help estimate the risk of significant position disagreement between consecutive TLE-derived SGP4 position estimates.

## Research Overview

| Component | Description |
|---|---|
| Satellites | 14 |
| Constructed pairs | 242,575 consecutive TLE pairs |
| Boundary-crossing pairs excluded | 28 |
| Retained pairs | 242,547 |
| Retained positive labels (>1 km) | 19,825 |
| Retained negative labels (≤1 km) | 222,722 |
| Orbit propagation | SGP4 |
| Reference frame | TEME |
| Primary threshold | 1 km |
| Models | XGBoost, Logistic Regression |
| Evaluation | Chronological holdout, LOSO |
| Calibration | Platt scaling |

**Scientific qualification:** The labels represent disagreement between two TLE-derived SGP4 position estimates. They are not independently measured physical orbit errors.

## Research Method

For each satellite, consecutive distinct TLE epochs are paired. The older TLE is propagated to the newer TLE's epoch and compared with the newer TLE propagated at that same epoch.

A binary label is assigned using the resulting 3D position disagreement:

- **Reliable (0):** Disagreement at or below 1 km.
- **Unreliable (1):** Disagreement above 1 km.

The research compares orbital-only features with an interval-inclusive configuration. The interval feature is retrospective because it is known only when the newer TLE becomes available.

## Repository Structure

```text
O-RAP/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── dataset/
│   ├── experiments/
│   ├── reporting/
│   ├── audits/
│   ├── validation/
│   └── run_all_experiments.py
├── results/
│   ├── dataset/
│   │   ├── 01_dataset_construction/
│   │   ├── 02_metadata_correction/
│   │   ├── 03_chronological_splitting/
│   │   └── 04_feature_extraction/
│   ├── experiments/
│   │   ├── 05_model_comparison/
│   │   ├── 06_orbital_only_analysis/
│   │   ├── 07_loso_evaluation/
│   │   └── 08_threshold_sensitivity/
│   ├── reporting/
│   │   ├── tables/
│   │   └── figures/
│   ├── models/
│   └── audits/
├── docs/
├── webapp/
├── README.md
└── requirements.txt
```

## Setup

Python 3 and the required dependencies are needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Research Workflow

The ten numbered stages are organized into three phases:

| Phase | Stages | Purpose |
|---|---|---|
| Dataset Preparation | 01–04 | Dataset construction, metadata correction, chronological splitting, and feature extraction |
| Research Experiments | 05–08 | Model comparison, orbital-only analysis, LOSO evaluation, and threshold sensitivity |
| Reporting | 09–10 | Generation of research tables and figures |

To execute all ten stages:

```bash
python src/run_all_experiments.py
```

**Warning:** This runner executes the full workflow and regenerates experiment outputs and models. It is not required for normal repository browsing. Existing research results should be backed up before intentionally rerunning the workflow.

Optional audit and validation scripts are available under `src/audits/` and `src/validation/`.

## Research Outputs

- `results/dataset/` — Outputs from dataset preparation stages.
- `results/experiments/` — Outputs from the four research experiment stages.
- `results/reporting/tables/` — Generated research tables in CSV format.
- `results/reporting/figures/` — Generated research figures in PNG format.
- `results/models/` — Saved trained models and calibration artifacts.
- `results/audits/` — Outputs from raw-data and other audit scripts.

## Reproducibility

The repository preserves the data-processing, feature-extraction, modeling, evaluation, audit and validation workflows, together with generated research artifacts.

Install dependencies using `requirements.txt`. Run the experiment workflow from the repository root when a complete regeneration is intended.

## Project Status

O-RAP v2.0 contains the expanded 14-satellite consecutive-TLE research workflow, model evaluations, validation evidence, and publication-ready tables and figures.

The framework is intended for research into TLE-derived prediction disagreement. Its outputs should not be interpreted as ground-truth physical orbit error or as a replacement for SGP4.

## Citation

If you use this work, please cite the O-RAP research paper. Publication details will be added when available.

## Acknowledgement

AI tools, including ChatGPT, were used as supporting aids during project development and documentation. All research decisions, implementation, and final content were reviewed by the project authors.
