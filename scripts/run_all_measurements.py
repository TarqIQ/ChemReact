#!/usr/bin/env python3
"""
scripts/run_all_measurements.py

Orchestrate all measurement scripts in order.
Run the simple ones first, then the extended ones as resources become available.

Usage:
    python scripts/run_all_measurements.py --stage simple
    python scripts/run_all_measurements.py --stage kg
    python scripts/run_all_measurements.py --stage training
    python scripts/run_all_measurements.py --stage all
"""

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = {
    "simple": ["scripts/measure_simple.py"],
    "dedup": ["scripts/measure_dedup_corpus.py"],
    "safety": ["scripts/measure_safety_data.py"],
    "kg": ["scripts/measure_kg_pipeline.py"],
    "training": ["scripts/measure_memory_training.py"],
    "contamination": ["scripts/measure_contamination.py"],
    "evaluation": ["scripts/measure_evaluation.py"],
    "mechanism_uspto": ["scripts/measure_mechanism_uspto.py"],
}

STAGES = {
    "quick": ["simple", "dedup", "safety"],
    "extended": ["kg", "training", "contamination", "evaluation", "mechanism_uspto"],
    "all": ["simple", "dedup", "safety", "kg", "training", "contamination", "evaluation", "mechanism_uspto"],
}


def run_script(script_path):
    print(f"\n{'#'*70}")
    print(f"# Running: {script_path}")
    print(f"{'#'*70}")
    result = subprocess.run([sys.executable, script_path], cwd=Path.cwd())
    if result.returncode != 0:
        print(f"\nWARNING: {script_path} exited with code {result.returncode}")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="Run measurement scripts")
    parser.add_argument("--stage", choices=list(STAGES.keys()) + list(SCRIPTS.keys()),
                        default="quick", help="Stage to run")
    parser.add_argument("--script", type=str, help="Run a single script by path")
    args = parser.parse_args()

    if args.script:
        run_script(args.script)
        return

    stage = args.stage
    if stage not in STAGES:
        print(f"Unknown stage: {stage}")
        sys.exit(1)

    print(f"Running stage: {stage}")
    for group in STAGES[stage]:
        for script in SCRIPTS.get(group, []):
            run_script(script)

    print(f"\n{'#'*70}")
    print(f"Stage '{stage}' complete.")
    print(f"Results in: scripts/results/")
    print(f"{'#'*70}")


if __name__ == "__main__":
    main()
