# Dataset

## 1. Overview

O-RAP uses historical General Perturbations (GP) element records containing Two-Line Element (TLE) data to construct a dataset for studying disagreement between consecutive TLE-derived SGP4 orbital estimates.

The dataset is organized around consecutive TLE epochs for each satellite. Each pair contains an older source TLE and the immediately following reference TLE.

The dataset construction process produces a binary target based on the 3D position disagreement between the two SGP4 estimates.

## 2. Satellite Coverage

The research dataset contains historical TLE records from 14 satellites:

1. AQUA
2. AURA
3. COSMO-SKYMED 1
4. DMSP 5D-3 F16 (USA 172)
5. ISS (ZARYA)
6. LANDSAT 8
7. METOP-A
8. NOAA-19
9. NOAA-20
10. RADARSAT-2
11. SENTINEL-2A
12. SUOMI NPP
13. TERRA
14. TERRASAR-X

The satellite records are processed independently before being combined into the research dataset.

## 3. Dataset Construction

### 3.1 Consecutive TLE Pairing

For each satellite, the records are grouped by their exact TLE epoch.

When multiple records share the same epoch, one representative record is selected deterministically using:

1. Latest `CREATION_DATE`.
2. Highest `GP_ID` when creation dates are tied.
3. Latest original record index when the preceding criteria are tied.

The selected records are sorted chronologically. Each distinct epoch is then paired with the immediately following epoch.

This produces consecutive TLE pairs without imposing a fixed prediction horizon.

### 3.2 SGP4 Propagation

For each pair:

- The older TLE is treated as the source TLE.
- The newer TLE is treated as the reference TLE.
-  Both the source TLE and reference TLE are propagated using SGP4 to the reference TLE's epoch.
- Their resulting position vectors are compared in the TEME reference frame.

The 3D position disagreement is calculated using the Euclidean distance:

$$
e_{3D} = \sqrt{(x_s - x_r)^2 + (y_s - y_r)^2 + (z_s - z_r)^2}
$$

Where:

- ($x_s,y_s,z_s$) represent the source-TLE propagated position.
- ($x_r,y_r,z_r$) represent the reference-TLE position at the same epoch.
- ($e_{3D}$) is expressed in kilometres.

### 3.3 Binary Label Construction

The primary research threshold is 1 km.

|Label|Classification|Condition|
|---|---|---|
|0|Reliable|Disagreement ≤ 1 km|
|1|Unreliable|Disagreement > 1 km|

The target column is named `label_1km`.

**Important:** This target measures disagreement between two TLE-derived SGP4 estimates. It does not represent independently measured physical orbit error or verified ground truth.

## 4. Dataset Size and Class Distribution

The dataset construction stage generated 242,575 consecutive TLE pairs.

During chronological splitting, 28 pairs crossing partition boundaries were excluded to prevent shared TLE epochs from appearing across different partitions.

**Final retained dataset:**

| Category                           | Count       |
| ---------------------------------- | ----------- |
| Constructed pairs                  | 242,575     |
| Boundary-crossing pairs excluded   | 28          |
| Retained pairs                     | **242,547** |
| Positive labels (above 1 km)       | 19,825      |
| Negative labels (at or below 1 km) | 222,722     |

The retained dataset contains approximately 8.17% positive labels and 91.83% negative labels.
This class imbalance is considered during model development and evaluation.

## 5. Chronological Dataset Splitting

The dataset is divided independently for each satellite using chronological TLE epochs.

The intended allocation is:

- Training: 70%
- Validation: 15%
- Testing: 15%

A pair is assigned to a partition only when both its source and reference epochs belong to that same partition. Pairs crossing partition boundaries are excluded.

This prevents a TLE epoch from being shared between training, validation, and testing.

### Final split distribution

|Partition|Samples|Positive|Negative|Positive rate|
|---|---|---|---|---|
|Training|169,791|14,299|155,492|8.422%|
|Validation|36,374|2,431|33,943|6.683%|
|Testing|36,382|3,095|33,287|8.507%|
|**Total**|**242,547**|**19,825**|**222,722**|**8.174%**|

The testing partition contains the later chronological observations for each satellite and is reserved for final model evaluation.

## 6. Feature Information

O-RAP extracts features from the source TLE record.

The feature extraction stage contains 13 orbital features and one additional interval feature.

### 6.1 Orbital Features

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

### 6.2 Interval Feature

`interval_hours` represents the time difference between the source TLE epoch and the reference TLE epoch, expressed in hours.

This feature is included in the interval-inclusive experimental configuration.

However, the interval is only known once the subsequent TLE becomes available. Therefore, it is retrospective information rather than a feature available when making a prediction using only the source TLE.

The orbital-only configuration excludes `interval_hours` and uses the 13 orbital features.

## 7. Data Quality and Validation

The dataset construction and supporting audit processes include checks for:

- TLE line checksums.
- Matching satellite numbers in TLE Line 1 and Line 2.
- Consistency between encoded TLE epochs and recorded epochs.
- Duplicate TLE epochs.
- Positive chronological intervals between consecutive records.
- SGP4 propagation status.
- Position-vector validity.
- Pair provenance using source and reference GP IDs.

Short intervals, long intervals, and unusually large disagreements are flagged for investigation. These flags are not automatically treated as exclusion criteria.

The chronological splitting stage also verifies:

- No shared TLE epochs between partitions.
- No shared GP IDs between partitions.
- Unique pair IDs across partitions.
- All retained pairs are accounted for.

## 8. Dataset Limitations

The dataset has several important limitations:

1. **TLE-derived reference:** The newer TLE is used as a comparison reference, not as independently verified physical ground truth.

2. **Class imbalance:** Positive disagreement cases form a relatively small proportion of the retained dataset.

3. **Satellite variation:** The number of observations and positive-label rates differ across satellites.

4. **Irregular intervals:** Consecutive TLE records do not necessarily have uniform time intervals.

5. **Retrospective interval information:** The interval feature is unavailable when only the source TLE is available.


These limitations are considered when interpreting the model results and comparing the experimental configurations.

## 9. Repository Locations

The main dataset-related files are organized as follows:

| Location | Purpose |
|---|---|
| `data/raw/` | Original satellite GP history records |
| `data/processed/` | Processed consecutive TLE pair data |
| `results/dataset/01_dataset_construction/` | Constructed and labelled dataset outputs |
| `results/dataset/02_metadata_correction/` | Metadata-corrected dataset |
| `results/dataset/03_chronological_splitting/` | Training, validation, and testing partitions |
| `results/dataset/04_feature_extraction/` | Extracted model features |

The dataset preparation implementations are located in `src/dataset/`. Research experiment implementations are located in `src/experiments/`. Additional pair-generation and validation utilities are available in `src/audits/` and `src/validation/`.
