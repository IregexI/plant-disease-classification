from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch import nn

from data.datasets import get_imagefolder_loaders
from evaluation.metrics import classification_metrics
from models.model_factory import create_model
from training.loops import run_epoch
from utils.io import load_yaml, save_json


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained image classifier")
    parser.add_argument("--config", default="configs/baseline_resnet.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="results/eval_metrics.json")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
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
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_name = ckpt.get("model_name", cfg["training"]["model_name"])
    model = create_model(model_name, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    res = run_epoch(model, loaders["test"], nn.CrossEntropyLoss(), optimizer=None, device=device)
    metrics = classification_metrics(res["y_true"], res["y_pred"], labels=list(range(len(classes))))
    metrics["loss"] = res["loss"]
    save_json(metrics, args.out)
    print(f"Saved evaluation metrics to {args.out}")

if __name__ == "__main__":
    main()
