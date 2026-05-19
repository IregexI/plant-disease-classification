from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_history(metrics_path: Path, out_dir: Path):
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    history = data.get("history", [])
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    for key in ["train_loss", "val_loss", "train_accuracy", "val_accuracy"]:
        plt.figure()
        plt.plot(epochs, [h[key] for h in history], marker="o")
        plt.xlabel("Epoch")
        plt.ylabel(key)
        plt.title(key)
        plt.grid(True)
        out_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_dir / f"{key}.png", dpi=160, bbox_inches="tight")
        plt.close()


def plot_confusion(metrics_path: Path, out_dir: Path):
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    cm = data.get("test", {}).get("confusion_matrix")
    classes = data.get("classes", [])
    if not cm:
        return
    cm = np.array(cm)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    if classes and len(classes) <= 20:
        plt.xticks(range(len(classes)), classes, rotation=90)
        plt.yticks(range(len(classes)), classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="results/metrics.json")
    parser.add_argument("--out_dir", default="results/figures")
    args = parser.parse_args()
    metrics_path, out_dir = Path(args.metrics), Path(args.out_dir)
    plot_history(metrics_path, out_dir)
    plot_confusion(metrics_path, out_dir)
    print(f"Figures saved to {out_dir}")

if __name__ == "__main__":
    main()
