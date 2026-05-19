"""Train reproducible CPU baselines for plant disease classification.

This module is intentionally dependency-light: it uses classical image features
(HOG + RGB histograms) and scikit-learn classifiers. It is useful when a GPU is
not available, and it produces the standardized metrics.json required by the
assignment.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFile
from skimage.feature import hog
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class DatasetIndex:
    """Image paths and numeric labels for an ImageFolder-style dataset."""

    classes: list[str]
    files: list[Path]
    labels: list[int]
    full_counts: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CPU baselines on PlantVillage-style dataset")
    parser.add_argument("--data_dir", default="data/raw/PlantVillage", help="Folder with class subfolders")
    parser.add_argument("--results_dir", default="results", help="Output directory")
    parser.add_argument("--max_per_class", type=int, default=180, help="Images sampled per class")
    parser.add_argument("--image_size", type=int, default=48, help="Resize square side before feature extraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def index_dataset(data_dir: Path, max_per_class: int) -> DatasetIndex:
    """Collect image files and use a stratified cap per class for fast experiments."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    classes: list[str] = []
    files: list[Path] = []
    labels: list[int] = []
    full_counts: dict[str, int] = {}

    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith("__")):
        images = [p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("._")]
        if not images:
            continue
        full_counts[class_dir.name] = len(images)
        classes.append(class_dir.name)
        label = len(classes) - 1
        random.shuffle(images)
        for path in images[: min(max_per_class, len(images))]:
            files.append(path)
            labels.append(label)

    if len(classes) < 2:
        raise ValueError(f"Need at least two non-empty classes in {data_dir}")
    return DatasetIndex(classes=classes, files=files, labels=labels, full_counts=full_counts)


def extract_features(path: Path, image_size: int) -> np.ndarray:
    """Convert an image into HOG shape features plus simple color statistics."""
    image = Image.open(path).convert("RGB").resize((image_size, image_size))
    arr = np.asarray(image).astype("float32") / 255.0
    gray = np.mean(arr, axis=2)

    hog_features = hog(
        gray,
        orientations=6,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    color_histogram: list[float] = []
    for channel in range(3):
        color_histogram.extend(np.histogram(arr[:, :, channel], bins=12, range=(0, 1), density=True)[0])

    channel_means = arr.reshape(-1, 3).mean(axis=0)
    channel_stds = arr.reshape(-1, 3).std(axis=0)
    return np.concatenate([hog_features, np.array(color_histogram), channel_means, channel_stds])


def build_models(seed: int) -> dict[str, object]:
    """Return five diverse, deterministic baseline classifiers."""
    return {
        "SGD-SVM": make_pipeline(
            StandardScaler(),
            SGDClassifier(loss="hinge", alpha=1e-4, max_iter=1200, tol=1e-3, random_state=seed),
        ),
        "SGD-LogLoss": make_pipeline(
            StandardScaler(),
            SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1200, tol=1e-3, random_state=seed),
        ),
        "RidgeClassifier": make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0)),
        "RandomForest": RandomForestClassifier(
            n_estimators=80,
            max_depth=18,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=100,
            max_depth=None,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced",
        ),
    }


def evaluate_models(models: dict[str, object], x_train: np.ndarray, x_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> tuple[list[dict], str, np.ndarray]:
    """Train all models and return metrics plus predictions of the best model."""
    results: list[dict] = []
    best_f1 = -1.0
    best_model_name = ""
    best_predictions: np.ndarray | None = None

    for name, model in models.items():
        started = time.time()
        print(f"Training {name}...", flush=True)
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average="macro", zero_division=0
        )
        row = {
            "model": name,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
            "train_seconds": float(time.time() - started),
        }
        results.append(row)
        print(row, flush=True)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_model_name = name
            best_predictions = predictions

    assert best_predictions is not None
    return results, best_model_name, best_predictions


def save_metrics(output_dir: Path, summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with (output_dir / "metrics.csv").open("w", encoding="utf-8") as file:
        file.write("model,accuracy,precision_macro,recall_macro,f1_macro,train_seconds\n")
        for row in summary["results"]:
            file.write(
                f"{row['model']},{row['accuracy']},{row['precision_macro']},"
                f"{row['recall_macro']},{row['f1_macro']},{row['train_seconds']}\n"
            )


def plot_results(figures_dir: Path, classes: list[str], full_counts: dict[str, int], results: list[dict], y_test: np.ndarray, best_predictions: np.ndarray, best_model_name: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 4.8))
    plt.bar([row["model"] for row in results], [row["f1_macro"] for row in results])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Macro F1")
    plt.title("Сравнение моделей по macro F1")
    plt.tight_layout()
    plt.savefig(figures_dir / "model_comparison_f1.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 4.8))
    plt.bar([row["model"] for row in results], [row["accuracy"] for row in results])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Accuracy")
    plt.title("Сравнение моделей по Accuracy")
    plt.tight_layout()
    plt.savefig(figures_dir / "model_comparison_accuracy.png", dpi=160)
    plt.close()

    matrix = confusion_matrix(y_test, best_predictions, labels=list(range(len(classes))))
    plt.figure(figsize=(10, 8))
    plt.imshow(matrix)
    plt.colorbar()
    plt.xticks(range(len(classes)), classes, rotation=90, fontsize=6)
    plt.yticks(range(len(classes)), classes, fontsize=6)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion matrix: {best_model_name}")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix_best.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(full_counts.keys(), full_counts.values())
    plt.xticks(rotation=90, fontsize=6)
    plt.ylabel("Количество изображений")
    plt.title("Распределение изображений по классам")
    plt.tight_layout()
    plt.savefig(figures_dir / "class_distribution.png", dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.results_dir)
    figures_dir = output_dir / "figures"

    dataset = index_dataset(data_dir, max_per_class=args.max_per_class)
    print(f"Classes: {len(dataset.classes)}; sampled images: {len(dataset.files)}", flush=True)
    features = np.vstack([extract_features(path, image_size=args.image_size) for path in dataset.files])
    labels = np.array(dataset.labels)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        stratify=labels,
        random_state=args.seed,
    )
    results, best_model_name, best_predictions = evaluate_models(
        build_models(args.seed), x_train, x_test, y_train, y_test
    )

    summary = {
        "mode": "real dataset CPU fast baseline: HOG+color features",
        "seed": args.seed,
        "image_size": args.image_size,
        "max_per_class": args.max_per_class,
        "classes": dataset.classes,
        "class_counts_full": dataset.full_counts,
        "feature_count": int(features.shape[1]),
        "split_sizes": {"train": int(len(y_train)), "test": int(len(y_test))},
        "results": results,
        "best_model": best_model_name,
    }
    save_metrics(output_dir, summary)
    plot_results(figures_dir, dataset.classes, dataset.full_counts, results, y_test, best_predictions, best_model_name)
    print(f"Done. Best model: {best_model_name}. Metrics saved to {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
