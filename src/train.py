from __future__ import annotations
import argparse
from pathlib import Path
import csv
import torch
from torch import nn

from data.datasets import get_imagefolder_loaders, get_fake_loaders
from evaluation.metrics import classification_metrics
from models.model_factory import create_model
from training.loops import run_epoch
from utils.io import load_yaml, save_json, set_seed


def choose_device(device_cfg: str) -> str:
    if device_cfg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_cfg


def main():
    parser = argparse.ArgumentParser(description="Train image classifier for plant disease project")
    parser.add_argument("--config", default="configs/baseline_resnet.yaml")
    parser.add_argument("--smoke_test", action="store_true", help="Run on FakeData to check that pipeline works without real dataset")
    parser.add_argument("--model_name", default=None, help="Override model name from config")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    parser.add_argument("--pretrained", type=str, default=None, choices=["true", "false"], help="Override pretrained flag")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    out_dir = Path(cfg["output"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = args.model_name or train_cfg["model_name"]
    epochs = args.epochs or int(train_cfg["epochs"])
    pretrained = train_cfg.get("pretrained", True) if args.pretrained is None else (args.pretrained == "true")
    device = choose_device(train_cfg.get("device", "auto"))

    if args.smoke_test:
        # Smaller setup, no downloading pretrained weights.
        loaders, classes = get_fake_loaders(image_size=32, batch_size=3, num_classes=3, seed=cfg.get("seed", 42))
        pretrained = False
        model_name = "small_cnn"
        epochs = min(epochs, 1)
    else:
        loaders, classes = get_imagefolder_loaders(
            data_dir=data_cfg["data_dir"],
            image_size=int(data_cfg["image_size"]),
            batch_size=int(train_cfg["batch_size"]),
            val_ratio=float(data_cfg["val_ratio"]),
            test_ratio=float(data_cfg["test_ratio"]),
            num_workers=int(data_cfg.get("num_workers", 2)),
            seed=cfg.get("seed", 42),
        )

    model = create_model(model_name, num_classes=len(classes), pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history = []
    best_val = -1.0
    ckpt_path = out_dir / f"best_{model_name}.pt"
    for epoch in range(1, epochs + 1):
        train_res = run_epoch(model, loaders["train"], criterion, optimizer=optimizer, device=device)
        val_res = run_epoch(model, loaders["val"], criterion, optimizer=None, device=device)
        scheduler.step()
        history.append({
            "epoch": epoch,
            "train_loss": train_res["loss"],
            "train_accuracy": train_res["accuracy"],
            "val_loss": val_res["loss"],
            "val_accuracy": val_res["accuracy"],
        })
        print(f"Epoch {epoch}/{epochs}: train_loss={train_res['loss']:.4f}, val_acc={val_res['accuracy']:.4f}")
        if val_res["accuracy"] > best_val:
            best_val = val_res["accuracy"]
            torch.save({"model_state": model.state_dict(), "classes": classes, "model_name": model_name}, ckpt_path)

    # Evaluate best/last model on test set.
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state"])
    test_res = run_epoch(model, loaders["test"], criterion, optimizer=None, device=device)
    test_metrics = classification_metrics(test_res["y_true"], test_res["y_pred"], labels=list(range(len(classes))))
    metrics = {
        "model_name": model_name,
        "device": device,
        "classes": classes,
        "history": history,
        "test": {"loss": test_res["loss"], **test_metrics},
        "checkpoint": str(ckpt_path),
        "note": "Smoke test metrics are not scientific results." if args.smoke_test else "Real dataset experiment.",
    }
    
    # Save both a model-specific metrics file and a copy named metrics.json for compatibility.
    # The model-specific file prevents accidental overwriting when several models are trained sequentially.
    model_metrics_path = out_dir / f"metrics_{model_name}.json"
    save_json(metrics, model_metrics_path)
    save_json(metrics, out_dir / "metrics.json")

    # Append/update a compact CSV summary for quick comparison across runs.
    summary_path = out_dir / "metrics_summary.csv"
    existing = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                existing[row["model_name"]] = row
    existing[model_name] = {
        "model_name": model_name,
        "device": device,
        "epochs": str(epochs),
        "accuracy": str(metrics["test"]["accuracy"]),
        "precision_macro": str(metrics["test"]["precision_macro"]),
        "recall_macro": str(metrics["test"]["recall_macro"]),
        "f1_macro": str(metrics["test"]["f1_macro"]),
        "loss": str(metrics["test"]["loss"]),
        "checkpoint": str(ckpt_path),
    }
    fields = ["model_name", "device", "epochs", "accuracy", "precision_macro", "recall_macro", "f1_macro", "loss", "checkpoint"]
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key in sorted(existing):
            writer.writerow(existing[key])

    print(f"Saved metrics: {model_metrics_path}")
    print(f"Updated summary: {summary_path}")


if __name__ == "__main__":
    main()
