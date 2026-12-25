# Results

## 1. Overview

This page presents the experimental results of O-RAP v2.0, which investigates machine-learning-based assessment of disagreement between consecutive TLE-derived SGP4 position estimates.

The research evaluates:

- Classification performance across different models.

- The contribution of orbital and interval features.

- Probability calibration.

- Generalization to satellites excluded from model development.

- The effect of classification decision thresholds.


The results are based on the 14-satellite research dataset and its chronological evaluation procedure.

**Scientific qualification:** The target represents disagreement between two TLE-derived SGP4 position estimates. It is not independently measured physical orbit error or verified ground truth.

## 2. Dataset Summary

The final retained dataset contains 242,547 consecutive TLE pairs.

|Dataset characteristic|Value|
|---|---|
|Satellites|14|
|Constructed pairs|242,575|
|Boundary-crossing pairs excluded|28|
|Retained samples|242,547|
|Positive labels|19,825|
|Negative labels|222,722|
|Positive class proportion|8.174%|

The dataset is imbalanced, with positive disagreement cases representing approximately 8.17% of the retained samples.

## 3. Chronological Evaluation Results

The chronological evaluation uses the per-satellite training, validation, and testing partitions.

|Partition|Samples|Positive|Negative|Positive rate|
|---|---|---|---|---|
|Training|169,791|14,299|155,492|8.422%|
|Validation|36,374|2,431|33,943|6.683%|
|Testing|36,382|3,095|33,287|8.507%|
|**Total**|**242,547**|**19,825**|**222,722**|**8.174%**|

The testing partition contains later chronological observations and is reserved for final model evaluation.

## 4. Model Comparison

The model comparison experiment evaluates XGBoost and Logistic Regression using different feature configurations.

### 4.1 Test Performance

The following table presents the reported chronological test metrics.

|Model configuration|PR-AUC|ROC-AUC|F1-score|Brier score|Log-loss|
|---|---|---|---|---|---|
|Interval-only XGBoost|0.2304|0.7620|0.2860|0.2067|0.5975|
|Orbital-only XGBoost|0.2990|0.8245|0.3435|0.3108|0.8869|
|Combined XGBoost|0.3813|0.8621|0.4187|0.2506|0.7448|
|Combined Logistic Regression|0.3497|0.8489|0.3059|0.1695|0.5109|
|Combined XGBoost with Platt scaling|0.3813|0.8621|0.4187|0.0661|0.2205|

### 4.2 Interpretation

The combined XGBoost configuration achieves the strongest reported discrimination among the evaluated configurations, with:

- PR-AUC: 0.3813

- ROC-AUC: 0.8621

- F1-score: 0.4187


The combined configuration performs better in PR-AUC and ROC-AUC than the orbital-only and interval-only XGBoost configurations.

This indicates that combining orbital characteristics with the interval between consecutive TLE records provides additional predictive information under the retrospective evaluation setting.

The combined Logistic Regression model provides a useful baseline. Its results show that a simpler classification model can also distinguish between the two classes, although its reported PR-AUC and F1-score are lower than those of combined XGBoost.

The interval-only configuration performs less strongly than the combined configuration. This suggests that the interval feature alone does not capture all the information available in the orbital characteristics.

## 5. Probability Calibration Results

O-RAP applies Platt scaling to investigate whether the predicted probabilities can be made more suitable for probabilistic interpretation.

For the combined XGBoost configuration, the reported probability metrics are:

|Metric|Raw XGBoost|Platt-calibrated XGBoost|
|---|---|---|
|Brier score|0.2506|0.0661|
|Log-loss|0.7448|0.2205|

Both metrics improve after calibration in the reported chronological test results.

The calibrated model retains the same reported discrimination metrics:

- PR-AUC: 0.3813

- ROC-AUC: 0.8621

- F1-score: 0.4187


This is consistent with calibration changing the probability mapping without changing the reported classification ranking or selected-threshold classification performance.

The results indicate that probability calibration is an important part of interpreting the combined XGBoost output.

## 6. Orbital-Only Analysis

The orbital-only experiment evaluates the 13 orbital features without `interval_hours`.

Its reported XGBoost test metrics are:

|Metric|Orbital-only XGBoost|
|---|---|
|PR-AUC|0.2990|
|ROC-AUC|0.8245|
|F1-score|0.3435|
|Brier score|0.3108|
|Log-loss|0.8869|

The results show that source-TLE orbital characteristics contain useful information for distinguishing disagreement cases.

However, the orbital-only configuration has lower reported discrimination than the combined configuration.

This comparison highlights the contribution of interval information while preserving the distinction between retrospective evaluation and a source-TLE-only assessment.

## 7. Leave-One-Satellite-Out Evaluation

The LOSO experiment evaluates generalization to satellites excluded from model development.

Each satellite is held out in turn, while the remaining satellites provide the model-development data.

This experiment investigates whether patterns learned from the available satellite population transfer to an unseen satellite.

LOSO results should be interpreted separately from chronological holdout results because the two evaluation strategies measure different forms of generalization.

Satellite-level differences are important: aggregate performance alone may hide variation in the difficulty of predicting disagreement for individual satellites.

Detailed per-satellite LOSO metrics should be presented using the generated experiment outputs. They should not be inferred from the aggregate chronological test results.

## 8. Threshold Sensitivity Analysis

The threshold sensitivity experiment investigates how different probability decision thresholds affect the classification of unreliable cases.

The 1 km disagreement threshold defines the research target. The probability decision threshold is a separate parameter used to convert the model's estimated probability into a binary prediction.

Changing the probability decision threshold affects the balance between:

- Identifying more positive disagreement cases.

- Reducing false-positive classifications.

- Maintaining precision and recall.

- Achieving a useful F1-score.


The appropriate threshold depends on the intended balance between missed unreliable cases and false alarms.

Detailed threshold-specific values should be reported from the generated threshold sensitivity experiment outputs.

## 9. Main Findings

The current experiments support the following observations:

1. **Orbital information is useful:** The orbital-only XGBoost model achieves a ROC-AUC of 0.8245 and PR-AUC of 0.2990.

2. **Combined features improve discrimination:** The combined XGBoost configuration achieves a PR-AUC of 0.3813 and ROC-AUC of 0.8621.

3. **The interval feature contributes information:** The combined configuration performs better than the interval-only and orbital-only configurations in the reported discrimination metrics.

4. **Calibration improves probability quality:** Platt scaling reduces the reported Brier score from 0.2506 to 0.0661 and log-loss from 0.7448 to 0.2205.

5. **Generalization requires separate evaluation:** LOSO analysis is necessary to investigate performance on satellites excluded from model development.

6. **Decision thresholds matter:** Classification behaviour depends on the probability threshold, so threshold sensitivity must be considered alongside ranking metrics.


## 10. Limitations of the Results

The findings should be interpreted within the scope of the research design.

- The labels measure disagreement between two TLE-derived SGP4 estimates, not independently verified physical orbit errors.

- The dataset contains an imbalanced positive class.

- The interval-inclusive configuration uses retrospective information.

- Performance may vary across satellites.

- Chronological holdout performance does not establish generalization to every unseen satellite.

- Calibration quality is specific to the evaluation data and should not be assumed to remain unchanged under distribution shift.


The results demonstrate the usefulness of the evaluated machine-learning approaches for the defined disagreement-classification task. They do not establish universal orbital prediction reliability.

## 11. Result Artifacts

Generated research tables and figures are organized separately from the experiment implementations.

|Repository location|Contents|
|---|---|
|`results/reporting/tables/`|Generated CSV research tables|
|`results/reporting/figures/`|Generated PNG research figures|
|`results/experiments/05_model_comparison/`|Model comparison outputs|
|`results/experiments/06_orbital_only_analysis/`|Orbital-only analysis outputs|
|`results/experiments/07_loso_evaluation/`|LOSO evaluation outputs|
|`results/experiments/08_threshold_sensitivity/`|Threshold sensitivity outputs|

The reporting scripts are maintained in `src/reporting/`.

## 12. Conclusion

The chronological evaluation indicates that combining orbital characteristics with interval information provides stronger discrimination than either feature configuration alone in the reported experiments.

Platt scaling also improves the reported probability metrics for the combined XGBoost model.

The orbital-only experiment remains important because it evaluates information available without waiting for a subsequent TLE record. LOSO and threshold sensitivity experiments provide additional perspectives on generalization and classification behaviour.

Together, these results provide experimental evidence for O-RAP as a framework for assessing disagreement risk between consecutive TLE-derived SGP4 position estimates.
