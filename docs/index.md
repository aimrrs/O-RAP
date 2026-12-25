# O-RAP Documentation

## Orbital Reliability Assessment and Prediction

O-RAP is a machine-learning research framework that investigates the reliability of SGP4-based orbital predictions using historical Two-Line Element (TLE) data.

The project studies whether orbital characteristics derived from TLE records can help estimate the risk of significant position disagreement between consecutive TLE-based SGP4 estimates.

This documentation describes the research dataset, methodology, experiments, results, software implementation, and reproducibility workflow.

---

## Research at a Glance

|Component|Description|
|---|---|
|Research focus|Reliability assessment of TLE/SGP4 orbital predictions|
|Input data|Historical General Perturbations (GP) element records|
|Orbit propagation|SGP4|
|Reference frame|TEME|
|Primary disagreement threshold|1 km|
|Machine learning models|XGBoost and Logistic Regression|
|Evaluation strategies|Chronological holdout and Leave-One-Satellite-Out (LOSO)|
|Probability calibration|Platt scaling|

## Main Research Objective

The objective is to investigate whether machine-learning models can estimate the likelihood of significant disagreement between two SGP4 position estimates derived from consecutive TLE records.

The framework constructs consecutive TLE pairs for each satellite, propagates the older TLE to the newer TLE's epoch, and compares its estimated position with the position obtained from the newer TLE.

A disagreement threshold of 1 km is used to construct the binary research label:

- **Reliable (0):** Position disagreement is at or below 1 km.

- **Unreliable (1):** Position disagreement exceeds 1 km.


**Scientific qualification:** These labels represent disagreement between two TLE-derived SGP4 position estimates. They are not independently measured physical orbit errors or verified ground-truth prediction errors.

## Documentation

### Research foundations

- [Dataset](data.md) — Data sources, satellite coverage, pair construction, dataset composition, and feature information.

- [Methodology](methodology.md) — Research design, SGP4 propagation, label construction, feature engineering, and data splitting.


### Experiments and findings

- [Experiments](experiments.md) — The objectives and workflow of the ten numbered stages across dataset preparation, research experiments, and reporting.

- [Results and Analysis](results.md) — Main findings, model comparisons, evaluation metrics, calibration, and limitations.


### Implementation and reproducibility

- [Software and Architecture](software.md) — Repository structure, implementation components, and software workflow.

- [Reproducibility](reproducibility.md) — Environment setup, execution instructions, validation scripts, and reproducibility considerations.


## Research Scope and Limitations

O-RAP is an exploratory research framework. Its predictions estimate the risk of disagreement under the project's defined methodology and threshold.

The interval between consecutive TLE records is included in some retrospective experiments. However, this interval is not available when making a prediction using only the currently available source TLE. The orbital-only configuration therefore excludes this feature when investigating pre-use reliability assessment.

Model performance may also vary across satellites and evaluation settings. Results should be interpreted within the dataset and experimental conditions used in this research.

## Repository

The complete source code, research data, experiment outputs, and supporting validation materials are maintained in the [O-RAP GitHub repository](https://github.com/aimrrs/O-RAP).
