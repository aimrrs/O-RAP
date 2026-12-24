#!/usr/bin/env python3

"""
O-RAP: Sequential Research Experiment Runner

Executes experiment stages 01–10 in dependency order.

Run from any directory:
    python src/run_all_experiments.py

Uses the Python interpreter that launches this script.
Stops immediately if any stage fails.
"""

import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ROOT / "src" / "experiments"

STAGES = [
    ("01", "Dataset Construction", "01_dataset_construction.py"),
    ("02", "Metadata Correction", "02_metadata_correction.py"),
    ("03", "Chronological Splitting", "03_chronological_splitting.py"),
    ("04", "Feature Extraction", "04_feature_extraction.py"),
    ("05", "Model Comparison", "05_model_comparison.py"),
    ("06", "Orbital-Only Analysis", "06_orbital_only_analysis.py"),
    ("07", "LOSO Evaluation", "07_loso_evaluation.py"),
    ("08", "Threshold Sensitivity", "08_threshold_sensitivity.py"),
    ("09", "Research Table Generation", "09_generate_research_tables.py"),
    ("10", "Research Figure Generation", "10_generate_research_figures.py"),
]


def main():
    print("=" * 76)
    print("O-RAP — SEQUENTIAL EXPERIMENT RUNNER")
    print("=" * 76)
    print(f"Repository : {ROOT}")
    print(f"Python     : {sys.executable}")
    print(f"Started    : {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print("=" * 76)

    # Validate all scripts before starting any experiment.
    missing = [
        filename
        for _, _, filename in STAGES
        if not (EXPERIMENT_DIR / filename).is_file()
    ]

    if missing:
        print("\nERROR: Required experiment scripts are missing:")
        for filename in missing:
            print(f"  - {filename}")
        return 1

    results = []
    overall_start = time.perf_counter()

    for number, name, filename in STAGES:
        script = EXPERIMENT_DIR / filename

        print("\n" + "=" * 76)
        print(f"STARTING STAGE {number}: {name}")
        print(f"Script: {script.relative_to(ROOT)}")
        print("=" * 76, flush=True)

        stage_start = time.perf_counter()

        try:
            completed = subprocess.run(
                [sys.executable, str(script)],
                cwd=ROOT,
                check=False,
            )

            duration = time.perf_counter() - stage_start

            if completed.returncode != 0:
                results.append((number, name, "FAILED", duration))

                print("\n" + "!" * 76)
                print(f"STAGE {number} FAILED")
                print(f"Exit code: {completed.returncode}")
                print(f"Duration : {duration:.2f} seconds")
                print("Execution stopped. Later stages were not started.")
                print("!" * 76)

                break

            results.append((number, name, "SUCCESS", duration))

            print(f"\nSTAGE {number} COMPLETED in {duration:.2f} seconds.")

        except KeyboardInterrupt:
            duration = time.perf_counter() - stage_start
            results.append((number, name, "INTERRUPTED", duration))
            print("\nExecution interrupted by user.")
            break

        except Exception as error:
            duration = time.perf_counter() - stage_start
            results.append((number, name, "ERROR", duration))
            print(f"\nSTAGE {number} ERROR: {error}")
            break

    total_duration = time.perf_counter() - overall_start

    print("\n" + "=" * 76)
    print("O-RAP EXPERIMENT EXECUTION SUMMARY")
    print("=" * 76)

    for number, name, status, duration in results:
        print(
            f"Stage {number} | {name:<30} | "
            f"{status:<11} | {duration:>10.2f}s"
        )

    completed_count = sum(
        status == "SUCCESS"
        for _, _, status, _ in results
    )

    print("-" * 76)
    print(f"Completed stages : {completed_count}/{len(STAGES)}")
    print(f"Total duration   : {total_duration:.2f} seconds")

    if completed_count == len(STAGES):
        print("FINAL STATUS     : ALL STAGES COMPLETED")
        return 0

    print("FINAL STATUS     : EXECUTION INCOMPLETE")
    return 1


if __name__ == "__main__":
    sys.exit(main())
