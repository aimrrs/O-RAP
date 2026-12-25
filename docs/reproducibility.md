# Reproducibility

## 1. Overview

Reproducibility is an important part of the O-RAP research workflow. The repository organizes the data preparation process, machine-learning experiments, validation utilities, and generated research outputs so that the methodology can be inspected and the experiments can be repeated.

O-RAP provides:

- Historical GP element records.

- Consecutive TLE pair construction scripts.

- Dataset preparation and feature extraction scripts.

- Chronological splitting procedures.

- Machine-learning experiment implementations.

- Supporting audit and validation utilities.

- Model and calibration artifacts.

- Generated research tables and figures.


This page describes the repository workflow and the steps required to reproduce the research process.

## 2. Repository Requirements

O-RAP is implemented primarily in Python.

The repository includes a `requirements.txt` file containing the Python dependencies used by the project.

To reproduce the workflow, users should have:

- Python installed.

- Git installed to obtain the repository.

- Access to the required historical GP input data.

- A Python environment with the project dependencies installed.

- Sufficient storage for the input datasets and generated experiment outputs.


The exact dependency versions should be taken from the repository's `requirements.txt`.

## 3. Obtaining the Repository

Clone the O-RAP repository:

```
git clone https://github.com/aimrrs/O-RAP.git
```

Enter the repository directory:

```
cd O-RAP
```

The research scripts should be executed from the repository root so that their relative data and output paths resolve correctly.

## 4. Environment Setup

Create a Python virtual environment:

```
python -m venv .venv
```

Activate the environment.

**macOS and Linux:**

```
source .venv/bin/activate
```

**Windows:**

```
.venv\Scripts\activate
```

Install the project dependencies:

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Using a virtual environment helps isolate project dependencies from other Python installations.

## 5. Input Data

The original historical GP element records are maintained under:

`data/raw/`

Processed consecutive TLE pair data is maintained under:

`data/processed/`

The dataset construction process uses historical TLE records to identify consecutive distinct epochs, construct source-reference pairs, propagate both TLEs using SGP4, and calculate their three-dimensional position disagreement.

The required input data should be available in the expected repository locations before running the dataset preparation stages.

The dataset documentation provides further details about satellite coverage, data construction, labels, and feature extraction.

## 6. Reproducing Dataset Preparation

The dataset preparation workflow consists of four stages.

|Stage|Script|Purpose|
|---|---|---|
|01|`src/dataset/01_dataset_construction.py`|Construct consecutive TLE pairs|
|02|`src/dataset/02_metadata_correction.py`|Correct dataset metadata|
|03|`src/dataset/03_chronological_splitting.py`|Create chronological partitions|
|04|`src/dataset/04_feature_extraction.py`|Extract model features|

These stages generate the datasets required by the research experiments.

Their outputs are organized under:

`results/dataset/`

The expected processing order should be maintained because later stages depend on outputs produced by earlier stages.

## 7. Reproducing Research Experiments

The research experiment workflow consists of four stages.

|Stage|Script|Purpose|
|---|---|---|
|05|`src/experiments/05_model_comparison.py`|Compare models and feature configurations|
|06|`src/experiments/06_orbital_only_analysis.py`|Evaluate orbital-only features|
|07|`src/experiments/07_loso_evaluation.py`|Evaluate unseen-satellite generalization|
|08|`src/experiments/08_threshold_sensitivity.py`|Examine classification threshold sensitivity|

The experiments use the prepared datasets and extracted features.

Their outputs are organized under:

`results/experiments/`

The experiments should be performed using the same dataset preparation and evaluation procedures described in the methodology documentation.

## 8. Pipeline Orchestration

The main workflow is organized by:

`src/run_all_experiments.py`

The orchestrator groups the ten processing stages into three phases:

1. Dataset Preparation (Stages 01–04).

2. Research Experiments (Stages 05–08).

3. Reporting (Stages 09–10).


The orchestrator provides a centralized entry point for the research workflow.

Before executing the complete pipeline, ensure that the required input data and dependencies are available. Running the pipeline may regenerate intermediate datasets, experiment outputs, models, tables, and figures.

For this reason, existing research artifacts should be preserved when a reproduction run is not intended to overwrite them.

## 9. Reporting and Generated Artifacts

The reporting workflow contains two stages:

|Stage|Script|Generated output|
|---|---|---|
|09|`src/reporting/09_generate_research_tables.py`|CSV research tables|
|10|`src/reporting/10_generate_research_figures.py`|PNG research figures|

Generated artifacts are stored under:

- `results/reporting/tables/`

- `results/reporting/figures/`


Model and calibration artifacts are maintained under:

`results/models/`

The repository also contains generation manifests that document reporting inputs and generated artifacts.

These outputs provide supporting evidence for the quantitative results presented in the research documentation.

## 10. Auditing and Validation

In addition to the main ten-stage workflow, O-RAP contains independent audit and validation utilities.

They are organized under:

- `src/audits/`

- `src/validation/`


These utilities support checks involving:

- TLE record structure and metadata.

- Consecutive pair construction.

- Source and reference record provenance.

- Chronological ordering.

- SGP4 propagation status.

- Position-vector validity.

- Dataset partition integrity.


The audit outputs are maintained under:

`results/audits/`

These checks provide additional evidence about the quality and consistency of the research data.

They should be distinguished from the main experiment pipeline.

## 11. Reproducibility Considerations

Several factors should be considered when repeating the O-RAP experiments.

### 11.1 Input Data Consistency

The same historical GP records and dataset preparation procedures should be used when attempting to reproduce the reported results.

Changes in the input records can affect consecutive pair construction, disagreement values, labels, and the resulting model datasets.

### 11.2 Processing Order

Dataset preparation stages should be executed in their intended order.

Research experiments depend on the datasets and features generated by the preceding preparation stages.

### 11.3 Dependency Versions

Different Python or library versions may affect numerical operations, model behaviour, and generated outputs.

The repository's dependency specification should be used when setting up the environment.

### 11.4 Randomness and Model Configuration

Machine-learning results may depend on model configuration, random seeds, data ordering, and library implementations.

The experiment scripts and stored model artifacts should be consulted when checking the exact configuration used for a reported result.

### 11.5 Scientific Interpretation

Reproducing the computational workflow does not change the scientific meaning of the target.

The labels represent disagreement between two TLE-derived SGP4 position estimates, not independently verified physical orbit errors.

### 11.6 Existing Results

Generated datasets, models, tables, and figures should be retained when they are required for comparison with a reproduction run.

Newly generated results should be distinguished from the existing reported artifacts.

## 12. Reproducibility Checklist

The following checklist summarizes the main requirements for reproducing the research.

- Obtain the O-RAP repository.

- Install the required Python dependencies.

- Place the required historical GP records in the expected input location.

- Verify that the required input files are available.

- Execute the dataset preparation stages in order.

- Verify the generated chronological partitions.

- Execute the research experiment stages.

- Inspect the generated model and calibration artifacts.

- Generate the research tables and figures.

- Review the audit and validation outputs.

- Compare the reproduced results with the documented findings.


## 13. Summary

O-RAP provides an organized research workflow containing dataset preparation, machine-learning experiments, reporting scripts, and supporting audit and validation utilities.

The repository structure and documented processing stages support inspection and repetition of the research workflow.

Reproducibility should be assessed using consistent input data, dependency specifications, processing procedures, model configurations, and evaluation conditions.

The scientific interpretation of the results remains limited to disagreement between consecutive TLE-derived SGP4 position estimates.
