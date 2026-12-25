# Software

## 1. Overview

O-RAP is implemented as a Python-based research framework for constructing consecutive TLE datasets, evaluating SGP4-derived position disagreement, and developing machine-learning models for reliability assessment.

The software is organized into separate components for:

- Dataset preparation.

- Research experiments.

- Result generation.

- Data auditing and validation.

- Model artifacts.

- Research result visualization.


This organization separates data processing, experimentation, and reporting to make the research workflow easier to understand and maintain.

## 2. Repository Organization

The main repository directories are:

|Directory|Purpose|
|---|---|
|`data/raw/`|Original historical satellite GP records|
|`data/processed/`|Processed consecutive TLE pair data|
|`src/dataset/`|Dataset construction, metadata correction, splitting, and feature extraction|
|`src/experiments/`|Model comparison and research experiment implementations|
|`src/reporting/`|Research table and figure generation scripts|
|`src/audits/`|Independent dataset and pair-construction audit utilities|
|`src/validation/`|Supporting validation implementations|
|`results/dataset/`|Outputs from dataset preparation stages|
|`results/experiments/`|Outputs from research experiment stages|
|`results/reporting/`|Generated research tables and figures|
|`results/audits/`|Audit outputs|
|`results/models/`|Trained model and calibration artifacts|
|`webapp/`|Web-based research prototype|
|`docs/`|Research and software documentation|

The repository also includes `README.md` for the project overview and `requirements.txt` for Python dependencies.

## 3. Software Architecture

The O-RAP software workflow is divided into four main layers.

### 3.1 Dataset Preparation

The dataset preparation layer converts historical GP element records into model-ready datasets.

It contains four processing stages:

|Stage|Script|Responsibility|
|---|---|---|
|01|`01_dataset_construction.py`|Construct consecutive TLE pairs and calculate position disagreement|
|02|`02_metadata_correction.py`|Correct and standardize dataset metadata|
|03|`03_chronological_splitting.py`|Generate chronological training, validation, and testing partitions|
|04|`04_feature_extraction.py`|Extract orbital and interval features|

These implementations are located in `src/dataset/`.

### 3.2 Research Experiments

The research experiment layer evaluates the machine-learning configurations and their behaviour.

|Stage|Script|Responsibility|
|---|---|---|
|05|`05_model_comparison.py`|Compare classification models and feature configurations|
|06|`06_orbital_only_analysis.py`|Evaluate the orbital-only feature configuration|
|07|`07_loso_evaluation.py`|Evaluate Leave-One-Satellite-Out generalization|
|08|`08_threshold_sensitivity.py`|Investigate classification decision thresholds|

These implementations are located in `src/experiments/`.

### 3.3 Reporting

The reporting layer generates research tables and figures from the experiment outputs.

It contains:

- `src/reporting/09_generate_research_tables.py` — generates research tables in CSV format.

- `src/reporting/10_generate_research_figures.py` — generates research figures in PNG format.


The generated outputs are stored separately:

- `results/reporting/tables/`

- `results/reporting/figures/`


This separation keeps reporting artifacts distinct from the original experiment outputs.

### 3.4 Auditing and Validation

Supporting audit and validation utilities provide additional checks on the research data and processing workflow.

They are maintained in:

- `src/audits/`

- `src/validation/`


These utilities support independent inspection of dataset construction, TLE records, pair relationships, and related validation evidence.

They are separate from the ten-stage main research pipeline.

## 4. Main Pipeline Execution

The main pipeline is orchestrated by:

`src/run_all_experiments.py`

The orchestrator organizes the ten processing stages into three phases:

1. **Dataset Preparation:** Stages 01–04.

2. **Research Experiments:** Stages 05–08.

3. **Reporting:** Stages 09–10.


The overall workflow is:

```
Historical GP Records
         |
         v
Dataset Preparation
    Stages 01–04
         |
         v
Research Experiments
    Stages 05–08
         |
         v
Reporting
    Stages 09–10
         |
         v
Research Tables and Figures
```

The pipeline provides a centralized entry point for the research workflow.

Individual scripts are maintained in their respective directories to keep each stage independently identifiable.

## 5. Machine-Learning Components

O-RAP evaluates two primary classification approaches:

### XGBoost

XGBoost is used to investigate nonlinear relationships between source-TLE orbital characteristics and the binary disagreement label.

### Logistic Regression

Logistic Regression provides a baseline classification approach for comparison with XGBoost.

### Probability Calibration

Platt scaling is used to calibrate the probability output of the evaluated model configuration.

The resulting model and calibration artifacts are maintained under `results/models/`.

## 6. Research Prototype

The repository includes a web-based prototype under `webapp/`.

The prototype provides an interface for demonstrating the reliability-assessment workflow using TLE-related inputs and model outputs.

The prototype is a software demonstration component. Its displayed outputs should be distinguished from the independently generated research evaluation results documented in `results/`.

The prototype does not replace the underlying SGP4 propagation process or establish independent physical orbit accuracy.

## 7. Technology Stack

The project uses a Python-based scientific computing and machine-learning environment.

|Technology|Role|
|---|---|
|Python|Main implementation language|
|SGP4|TLE-based orbital propagation|
|XGBoost|Nonlinear classification|
|Scikit-learn|Machine-learning evaluation and supporting model utilities|
|NumPy|Numerical computation|
|Pandas|Dataset processing and tabular data handling|
|Matplotlib|Research figure generation|

The exact dependency versions used by the project are maintained in `requirements.txt`.

## 8. Output Organization

The software keeps intermediate datasets, experiment outputs, and reporting artifacts in separate locations.

|Output location|Contents|
|---|---|
|`results/dataset/`|Dataset preparation outputs|
|`results/experiments/`|Individual experiment outputs|
|`results/reporting/tables/`|Generated CSV research tables|
|`results/reporting/figures/`|Generated PNG research figures|
|`results/audits/`|Supporting audit outputs|
|`results/models/`|Model and calibration artifacts|

This structure makes it easier to identify the origin and purpose of generated research files.

## 9. Software Design Considerations

The repository organization follows several practical principles:

1. **Separation of responsibilities:** Dataset preparation, experimentation, and reporting are maintained independently.

2. **Traceability:** Experiment stages and output directories use corresponding stage identifiers.

3. **Reproducibility:** The main pipeline provides a centralized workflow for executing the research stages.

4. **Validation support:** Separate audit and validation utilities provide additional checks.

5. **Artifact organization:** Generated tables, figures, datasets, and models are stored in dedicated locations.

6. **Documentation:** Research methodology, experiments, results, and software organization are documented separately.


## 10. Summary

O-RAP uses a modular Python software structure to support consecutive TLE pair construction, SGP4-based disagreement analysis, machine-learning experiments, probability calibration, and research reporting.

The separation of dataset preparation, experiments, reporting, auditing, and prototype components provides an organized foundation for maintaining and extending the research framework.
