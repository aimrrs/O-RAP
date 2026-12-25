# Methodology

## 1. Overview

O-RAP investigates whether orbital characteristics derived from historical Two-Line Element (TLE) records can help estimate the likelihood of significant disagreement between consecutive TLE-based SGP4 position estimates.

The methodology consists of the following stages:

1. Historical TLE data collection and preparation.

2. Consecutive TLE pair construction.

3. SGP4 propagation and disagreement calculation.

4. Binary reliability label generation.

5. Feature extraction.

6. Chronological dataset splitting.

7. Machine-learning model training and evaluation.

8. Probability calibration and threshold analysis.


The framework evaluates both orbital-only and interval-inclusive feature configurations to distinguish information available from a source TLE from information that becomes available only when a subsequent TLE is received.

## 2. Consecutive TLE Pair Construction

Historical General Perturbations (GP) element records are processed independently for each satellite.

Records are grouped by their exact normalized TLE epoch. When multiple records share an epoch, a deterministic selection procedure retains one representative record using the following priorities:

1. Latest `CREATION_DATE`.

2. Highest `GP_ID` when creation dates are tied.

3. Latest original record index when the preceding criteria are tied.


The selected records are sorted chronologically. Each distinct epoch is paired with its immediately following epoch.

For each pair:

- The older record is designated as the source TLE.

- The newer record is designated as the reference TLE.


This approach creates consecutive TLE pairs without imposing a fixed time interval between records.

## 3. SGP4 Propagation and Disagreement Calculation

Both TLEs in a pair are propagated using the Simplified General Perturbations 4 (SGP4) model to the epoch of the newer, reference TLE.

The resulting position vectors are expressed in the True Equator Mean Equinox (TEME) reference frame.

Let the propagated source-TLE position be:

$$\mathbf{r}_s = (x_s,y_s,z_s)$$

and the reference-TLE position be:

$$\mathbf{r}_r = (x_r,y_r,z_r)$$

The three-dimensional position disagreement is calculated using Euclidean distance:

$$e_{3D} =
\sqrt{
(x_s-x_r)^2+
(y_s-y_r)^2+
(z_s-z_r)^2
}
$$

The resulting disagreement is expressed in kilometres.

This quantity measures the difference between two TLE-derived SGP4 estimates evaluated at the same epoch. It is not an independently measured physical orbit error.

## 4. Binary Reliability Label Generation

O-RAP uses a primary disagreement threshold of 1 km to construct the binary target.

The target column is named `label_1km`.

$$
y =
\begin{cases}
0, & e_{3D} \leq 1\text{ km}\
1, & e_{3D} > 1\text{ km}
\end{cases}
$$

The two classes are defined as:

- **Reliable (0):** Position disagreement is at or below 1 km.

- **Unreliable (1):** Position disagreement exceeds 1 km.


The 1 km threshold is a research parameter used to define the classification task. It should not be interpreted as a universal operational reliability boundary.

## 5. Feature Extraction

Features are extracted from the source TLE record. The feature set contains 13 orbital characteristics and one additional interval feature.

### 5.1 Orbital Features

The orbital feature set includes:

|Feature|Description|
|---|---|
|`mean_motion`|Mean orbital motion|
|`eccentricity`|Orbital eccentricity|
|`inclination`|Orbital inclination|
|`raan`|Right ascension of the ascending node|
|`argument_of_pericenter`|Argument of pericenter|
|`mean_anomaly`|Mean anomaly|
|`bstar`|BSTAR drag term|
|`mean_motion_dot`|First derivative of mean motion|
|`mean_motion_ddot`|Second derivative of mean motion|
|`semimajor_axis`|Semi-major axis|
|`orbital_period`|Orbital period|
|`apoapsis`|Apoapsis|
|`periapsis`|Periapsis|

These features represent orbital characteristics derived from the source TLE and associated orbital calculations.

### 5.2 Interval Feature

The additional feature, `interval_hours`, represents the elapsed time between the source TLE epoch and the reference TLE epoch, expressed in hours.

This feature is useful for investigating whether the time separating consecutive TLE records contributes to the prediction of position disagreement.

However, the interval is only known after the subsequent TLE becomes available. It is therefore retrospective information rather than a feature available when making a prediction using only the source TLE.

### 5.3 Feature Configurations

Two principal feature configurations are investigated:

**Orbital-only configuration**

- Uses the 13 orbital features.

- Excludes `interval_hours`.

- Represents the feature configuration that can be constructed without knowing the next TLE record.


**Interval-inclusive configuration**

- Uses the 13 orbital features.

- Includes `interval_hours`.

- Supports retrospective analysis of the contribution of the interval between consecutive TLE records.


The distinction is important when interpreting the results because the interval-inclusive configuration has access to information unavailable at the time of a strictly source-TLE-based assessment.

## 6. Chronological Dataset Splitting

The dataset is divided independently for each satellite according to chronological TLE epochs.

The intended allocation is:

- **Training:** Earliest 70%.

- **Validation:** Next 15%.

- **Testing:** Latest 15%.


A pair is retained in a partition only when both its source and reference epochs belong to that same partition.

Pairs crossing partition boundaries are excluded. This prevents the same TLE epoch from being shared between different partitions.

The training partition is used for model development. The validation partition supports model selection and related development decisions. The testing partition contains later observations and is reserved for final chronological evaluation.

## 7. Machine-Learning Models

O-RAP evaluates two classification approaches:

### 7.1 XGBoost

XGBoost is used as the primary nonlinear classification model. It learns relationships between the extracted orbital characteristics and the binary disagreement label.

Its evaluation helps determine whether nonlinear relationships among orbital features provide useful information for distinguishing reliable and unreliable cases.

### 7.2 Logistic Regression

Logistic Regression is included as a baseline classification model.

It provides a simpler reference against which the performance of the nonlinear XGBoost model can be compared.

Both approaches are evaluated using the research feature configurations and the defined chronological evaluation procedure.

## 8. Experimental Evaluation Strategies

The methodology uses chronological holdout evaluation and Leave-One-Satellite-Out (LOSO) evaluation.

### 8.1 Chronological Holdout Evaluation

Chronological evaluation uses the training, validation, and testing partitions described earlier.

It measures model performance on later observations from the satellite population represented in the development data.

The test partition is reserved for final evaluation rather than model selection.

### 8.2 Leave-One-Satellite-Out Evaluation

LOSO evaluation investigates whether a model can generalize to a satellite excluded from its training data.

In each evaluation, one satellite is held out while the remaining satellites provide the model-development data.

The held-out satellite is used to assess performance on an unseen satellite.

This evaluation provides evidence about satellite-level distribution shift and the limitations of transferring learned relationships between different satellites.

### 8.3 Threshold Sensitivity Analysis

The research also examines how classification performance changes with different decision thresholds.

A model produces a probability estimate, while a classification threshold determines whether a sample is assigned to the reliable or unreliable class.

Threshold sensitivity analysis helps examine the trade-off between identifying positive disagreement cases and avoiding false alarms.

## 9. Probability Calibration

O-RAP investigates probability calibration using Platt scaling.

A classifier's raw output may not correspond closely to the observed frequency of positive cases. Calibration is used to improve the interpretation of model outputs as probabilities.

Platt scaling applies a logistic transformation to the model's prediction scores to produce calibrated probability estimates.

The calibrated output represents the estimated probability of the defined positive class:

$$
P(y=1\mid x)
$$

where (y=1) indicates disagreement greater than 1 km and (x) represents the input feature vector.

Calibration performance is assessed using probability-oriented metrics, including the Brier score and log-loss.

Calibration does not change the definition of the target label. It changes how the model's predicted probabilities are mapped and interpreted.

## 10. Evaluation Metrics

The research uses complementary classification and probability metrics.

| Metric      | Purpose                                                                                        |
| ----------- | ---------------------------------------------------------------------------------------------- |
| ROC-AUC     | Measures discrimination across classification thresholds                                       |
| PR-AUC      | Measures precision-recall performance, particularly relevant to the imbalanced positive class  |
| F1-score    | Balances precision and recall at a selected classification threshold                           |
| Brier score | Measures the accuracy of predicted probabilities                                               |
| Log-loss    | Evaluates the quality of predicted probabilities and penalizes confident incorrect predictions |

No single metric is sufficient to describe model performance. Discrimination, positive-class detection, and probability calibration are considered separately.

## 11. Methodological Limitations

The methodology has several limitations that affect the interpretation of its findings:

1. **TLE-derived comparison:** The target measures disagreement between two SGP4 estimates derived from TLE records, not independently verified physical orbit error.

2. **Irregular observation intervals:** Consecutive TLE epochs do not necessarily have uniform intervals.

3. **Class imbalance:** The positive disagreement class represents a relatively small portion of the dataset.

4. **Satellite distribution shift:** Orbital characteristics and disagreement patterns may vary between satellites.

5. **Retrospective interval feature:** The interval-inclusive configuration uses information unavailable when only the source TLE is available.

6. **Threshold dependence:** The classification outcome depends on the selected 1 km research threshold.


These limitations are considered when interpreting the experimental results and assessing the scope of the framework.

## 12. Methodology Summary

O-RAP combines consecutive TLE pair construction, SGP4 propagation, orbital feature extraction, machine-learning classification, probability calibration, and distribution-shift evaluation.

The methodology is designed to investigate whether TLE-derived orbital characteristics can provide useful estimates of disagreement risk while explicitly distinguishing retrospective information from features available using only the source TLE.

The resulting framework is a research approach to reliability assessment, not a replacement for SGP4 propagation or an independent verification of physical satellite position accuracy.
