from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch import nn

# Allow running from project root: python scripts/evaluate_all_checkpoints.py
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from data.datasets import get_imagefolder_loaders
from evaluation.metrics import classification_metrics
from models.model_factory import create_model
from training.loops import run_epoch
from utils.io import load_yaml, save_json


def evaluate_checkpoint(checkpoint_path: Path, cfg: dict, out_dir: Path) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders, classes = get_imagefolder_loaders(
        data_dir=cfg["data"]["data_dir"],
        image_size=int(cfg["data"]["image_size"]),
        batch_size=int(cfg["training"]["batch_size"]),
        val_ratio=float(cfg["data"]["val_ratio"]),
        test_ratio=float(cfg["data"]["test_ratio"]),
        num_workers=int(cfg["data"].get("num_workers", 2)),
        seed=cfg.get("seed", 42),
    )

    ckpt = torch.load(checkpoint_path, map_location=device)
    model_name = ckpt.get("model_name", checkpoint_path.stem.replace("best_", ""))
    saved_classes = ckpt.get("classes")
    if saved_classes is not None and list(saved_classes) != list(classes):
        raise ValueError(
            f"Class order mismatch for {checkpoint_path}. "
            "Use the same dataset directory and class names as during training."
        )

    model = create_model(model_name, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    res = run_epoch(model, loaders["test"], nn.CrossEntropyLoss(), optimizer=None, device=device)
    metrics = classification_metrics(res["y_true"], res["y_pred"], labels=list(range(len(classes))))
    full = {
        "model_name": model_name,
        "device": device,
        "classes": classes,
        "test": {"loss": res["loss"], **metrics},
        "checkpoint": str(checkpoint_path),
    }
    save_json(full, out_dir / f"eval_{model_name}.json")
    return full


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all best_*.pt checkpoints and build a comparison table.")
    parser.add_argument("--config", default="configs/baseline_resnet.yaml")
    parser.add_argument("--checkpoints_dir", default="results")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    checkpoints_dir = Path(args.checkpoints_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(checkpoints_dir.glob("best_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}. Expected files like best_resnet18.pt")

    rows = []
    details = []
    for ckpt in checkpoints:
        print(f"Evaluating {ckpt}...")
        item = evaluate_checkpoint(ckpt, cfg, out_dir)
        details.append(item)
        test = item["test"]
        rows.append({
            "model_name": item["model_name"],
            "device": item["device"],
            "accuracy": test["accuracy"],
            "precision_macro": test["precision_macro"],
            "recall_macro": test["recall_macro"],
            "f1_macro": test["f1_macro"],
            "loss": test["loss"],
            "checkpoint": item["checkpoint"],
        })

    fields = ["model_name", "device", "accuracy", "precision_macro", "recall_macro", "f1_macro", "loss", "checkpoint"]
    with (out_dir / "gpu_models_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "gpu_models_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)

    print(f"Saved {out_dir / 'gpu_models_comparison.csv'}")
    print(f"Saved {out_dir / 'gpu_models_comparison.json'}")


if __name__ == "__main__":
    main()
