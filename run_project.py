"""One-command entry point for the project.

Usage:
    python run_project.py

The command validates the dataset, trains the reproducible CPU baseline models,
and writes metrics/figures to the results directory. By default it expects an
ImageFolder-style dataset in data/raw/PlantVillage where every class is a folder.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full reproducible plant disease pipeline")
    parser.add_argument("--data_dir", default="data/raw/PlantVillage", help="Path to ImageFolder dataset")
    parser.add_argument("--results_dir", default="results", help="Directory for metrics and figures")
    parser.add_argument("--max_per_class", type=int, default=180, help="Max images per class for CPU baseline")
    parser.add_argument("--image_size", type=int, default=48, help="Image size for feature extraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def validate_dataset(data_dir: Path) -> None:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}.\n"
            "Put the dataset into data/raw/PlantVillage/ so that each class is a separate folder."
        )
    class_dirs = [p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith("__")]
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least two class folders in {data_dir}, found {len(class_dirs)}")


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    validate_dataset(data_dir)

    command = [
        sys.executable,
        "src/run_ml_baselines_real.py",
        "--data_dir", str(data_dir),
        "--results_dir", str(results_dir),
        "--max_per_class", str(args.max_per_class),
        "--image_size", str(args.image_size),
        "--seed", str(args.seed),
    ]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    print("\nDone. Main outputs:")
    print(f"- {results_dir / 'metrics.json'}")
    print(f"- {results_dir / 'metrics.csv'}")
    print(f"- {results_dir / 'figures'}")


if __name__ == "__main__":
    main()
