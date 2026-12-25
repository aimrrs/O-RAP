# Experiments

## 1. Overview

O-RAP evaluates machine-learning approaches for estimating the risk of significant disagreement between consecutive TLE-derived SGP4 position estimates.

The research experiment workflow consists of four stages:

|Stage|Experiment|Main purpose|
|---|---|---|
|05|Model Comparison|Compare classification models and feature configurations|
|06|Orbital-Only Analysis|Investigate model performance using orbital features without the retrospective interval|
|07|Leave-One-Satellite-Out (LOSO) Evaluation|Examine generalization to satellites excluded from model development|
|08|Threshold Sensitivity|Investigate the effect of different classification decision thresholds|

These experiments use the prepared dataset and extracted features produced by the preceding dataset preparation stages.

## 2. Stage 05 — Model Comparison

### Objective

The model comparison experiment evaluates different classification approaches and feature configurations to identify how well they distinguish between reliable and unreliable TLE-derived position estimates.

### Models

The experiment evaluates:

- XGBoost.

- Logistic Regression.


### Feature Configurations

The research compares configurations that use different combinations of available information:

- **Interval-only:** Uses the interval between consecutive TLE epochs.

- **Orbital-only:** Uses the 13 orbital features.

- **Combined:** Uses the 13 orbital features together with `interval_hours`.


The interval-only and combined configurations are retrospective because the interval is known only after the subsequent TLE becomes available.

The orbital-only configuration does not require this future reference-TLE information.

### Evaluation

The models are evaluated using the chronological training, validation, and testing partitions.

The experiment considers classification performance and probability quality using metrics such as:

- ROC-AUC.

- PR-AUC.

- F1-score.

- Brier score.

- Log-loss.


The comparison provides the baseline experimental evidence for the later analyses.

## 3. Stage 06 — Orbital-Only Analysis

### Objective

The orbital-only experiment investigates whether orbital characteristics from the source TLE provide useful information for estimating disagreement risk without relying on the interval between consecutive TLE records.

### Feature Configuration

This experiment uses the 13 orbital features:

- Mean motion.

- Eccentricity.

- Inclination.

- Right ascension of the ascending node.

- Argument of pericenter.

- Mean anomaly.

- BSTAR.

- First derivative of mean motion.

- Second derivative of mean motion.

- Semi-major axis.

- Orbital period.

- Apoapsis.

- Periapsis.


The `interval_hours` feature is excluded.

### Research Significance

The interval-inclusive configuration has access to information that becomes available only after a newer TLE is received.

By examining the orbital-only configuration separately, the research evaluates a feature set that does not depend on knowing the next TLE epoch.

This distinction is important when considering the practical use of O-RAP as a source-TLE-based reliability assessment framework.

## 4. Stage 07 — Leave-One-Satellite-Out Evaluation

### Objective

The LOSO experiment investigates whether relationships learned from some satellites generalize to a satellite that was not included in model development.

### Evaluation Procedure

The experiment follows a held-out-satellite evaluation strategy:

1. Select one satellite as the held-out satellite.

2. Use the remaining satellites for model development.

3. Exclude the held-out satellite from training and model selection.

4. Evaluate the resulting model on the held-out satellite.

5. Repeat the procedure for the other satellites.


This allows each satellite to serve as an unseen evaluation target.

### Research Significance

Chronological evaluation measures performance on later observations from the represented satellite population.

LOSO evaluation addresses a different question: whether a model can generalize to a satellite excluded from its development data.

Differences in performance across held-out satellites can reveal satellite-level distribution shift and limitations in cross-satellite generalization.

## 5. Stage 08 — Threshold Sensitivity Analysis

### Objective

Threshold sensitivity analysis investigates how the classification decision threshold affects the identification of unreliable cases.

A classifier produces a probability estimate for the positive class. A decision threshold converts that probability into a binary classification.

For example, a predicted probability can be classified as unreliable when it meets or exceeds the selected decision threshold.

### Evaluation

The experiment examines classification behaviour across different decision thresholds.

Relevant measures include:

- Precision.

- Recall.

- F1-score.

- Positive-class detection performance.


Changing the threshold affects the balance between identifying more unreliable cases and generating false alarms.

### Research Significance

A single classification threshold does not necessarily provide the best operating point for every application.

Threshold sensitivity analysis therefore helps explain the trade-offs involved in converting model probabilities into practical classification decisions.

The 1 km disagreement threshold defines the research target. The classification decision threshold is a separate parameter applied to the model's predicted probability.

## 6. Experiment Outputs

The experiment implementations are maintained in `src/experiments/`.

Their outputs are organized by stage under `results/experiments/`:

|Stage directory|Description|
|---|---|
|`05_model_comparison/`|Model comparison experiment outputs|
|`06_orbital_only_analysis/`|Orbital-only experiment outputs|
|`07_loso_evaluation/`|Leave-One-Satellite-Out evaluation outputs|
|`08_threshold_sensitivity/`|Threshold sensitivity analysis outputs|

Research tables and figures generated from the experiment outputs are maintained separately under:

- `results/reporting/tables/`

- `results/reporting/figures/`


## 7. Interpretation of Experimental Results

The experiments investigate different aspects of model performance and should be interpreted together.

- **Model comparison** establishes how the evaluated models and feature configurations perform under chronological evaluation.

- **Orbital-only analysis** examines the contribution of source-TLE orbital characteristics without retrospective interval information.

- **LOSO evaluation** examines generalization to satellites excluded from model development.

- **Threshold sensitivity** examines how classification decisions change with different probability thresholds.


Performance should not be judged using a single metric or experiment.

In particular, strong chronological performance does not automatically establish generalization to unseen satellites. Similarly, good classification discrimination does not necessarily imply well-calibrated probability estimates.

## 8. Experimental Scope and Limitations

The experiments are subject to the following considerations:

1. The target represents disagreement between two TLE-derived SGP4 estimates rather than independently measured physical orbit error.

2. The interval-inclusive configurations use retrospective information.

3. The dataset contains an imbalanced distribution of positive and negative labels.

4. Model performance may vary across satellites.

5. Classification results depend on the selected probability decision threshold.

6. Experimental findings apply to the dataset and evaluation conditions used in this research.


These considerations should be taken into account when comparing experimental configurations and interpreting the results.

## 9. Summary

The four O-RAP research experiments evaluate model performance, source-TLE orbital information, cross-satellite generalization, and classification threshold behaviour.

Together, they provide complementary evidence about the usefulness and limitations of machine-learning-based reliability assessment for consecutive TLE-derived SGP4 position estimates.
