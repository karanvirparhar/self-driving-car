"""Train the stop-sign classifier."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import load_config
from .dataset import STOP_SIGN_CLASSES, load_stop_sign_dataset
from .model import StopSignCNN
from .train import backup_existing_model, run_epoch


STOP_SIGN_MODEL_FILENAME = "stop-sign-model.pt"


def evaluate_accuracy(model, loader, device, threshold=0.5):
    """Return the fraction of validation images classified correctly."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            probabilities = torch.sigmoid(model(x)).reshape(-1).cpu()
            labels = y.reshape(-1)
            predictions = (probabilities >= threshold).to(labels.dtype)
            correct += (predictions == labels).sum().item()
            total += labels.numel()
    return correct / max(total, 1)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the stop-sign classifier.")
    parser.add_argument("--data", default="data/stop-sign-data",
                        help="Dataset root with stop/ and no-stop/ folders")
    parser.add_argument("--output", default="models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be greater than zero.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1 (exclusive).")
    return args


def main():
    args = parse_args()
    cfg = load_config()
    model_cfg = cfg.model
    image_size = [model_cfg.height, model_cfg.width]

    train_ds, val_ds = load_stop_sign_dataset(
        args.data,
        val_fraction=args.val_fraction,
        seed=args.seed,
        image_size=tuple(image_size),
    )
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(
        f"Dataset: {len(train_ds)} train / {len(val_ds)} validation images "
        f"({args.data}; classes: {', '.join(STOP_SIGN_CLASSES)})"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StopSignCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / STOP_SIGN_MODEL_FILENAME
    backup_existing_model(model_path)

    best_loss = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_dl, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_dl, loss_fn, device)
        val_accuracy = evaluate_accuracy(model, val_dl, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })
        print(
            f"Epoch {epoch:03d}: train={train_loss:.5f} val={val_loss:.5f} "
            f"val_accuracy={val_accuracy:.2%}"
        )
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "image_size": image_size,
                "normalization": {"mean": [0.5] * 3, "std": [0.5] * 3},
                "outputs": ["stop_probability"],
                "classes": list(STOP_SIGN_CLASSES),
                "best_val_loss": best_loss,
                "best_val_accuracy": val_accuracy,
            }, model_path)
        (out / "stop-sign-history.json").write_text(json.dumps(history, indent=2))

    print(
        f"Best validation loss: {best_loss:.5f}; saved best checkpoint to {model_path}"
    )


if __name__ == "__main__":
    main()
