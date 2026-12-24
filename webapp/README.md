# O-RAP Research Interface

The O-RAP web interface provides three pages: Prediction, Research, and About.

It uses the repository's saved orbital-only XGBoost model and Platt calibrator. It reads existing research outputs and does not retrain or modify the research pipeline.

## Run Locally

From the repository root, activate the project environment and start the application:

```bash
source .venv/bin/activate
python webapp/app.py
```

Open http://127.0.0.1:8000 in your browser.

To use another local port:

```bash
python webapp/app.py 8080
```

## Prediction

The Prediction page accepts a standard two-line TLE. You can paste your own TLE or load an example from the historical GP records stored in the repository.

The application extracts the 13 orbital features used by the orbital-only research model and applies the saved estimator and Platt calibrator.

The classification threshold is selected using the validation partition. Its configuration is stored at:

`results/experiments/06_orbital_only_analysis/orbital_only_analysis_configuration.json`

## Navigation

The application uses the following routes:

- `/` — Prediction
- `/research` — Research
- `/about` — About

## Interpretation

The model estimates the likelihood of more than 1 km of disagreement between successive TLE-derived SGP4 position estimates in the study's comparison.

This is a research result, not a measurement of independently observed physical orbit error, collision risk, or operational safety.
