from __future__ import annotations
import torch
from torch import nn
from tqdm import tqdm


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, total, correct = 0.0, 0, 0
    all_y, all_pred = [], []
    with torch.set_grad_enabled(is_train):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            pred = logits.argmax(dim=1)
            total_loss += loss.item() * y.size(0)
            total += y.size(0)
            correct += (pred == y).sum().item()
            all_y.extend(y.detach().cpu().tolist())
            all_pred.extend(pred.detach().cpu().tolist())
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1), "y_true": all_y, "y_pred": all_pred}
