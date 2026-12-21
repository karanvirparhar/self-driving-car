"""Train the driving model."""
from datetime import datetime
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from .dataset import DrivingDataset
from .model import DrivingCNN
from config import load_config


MODEL_FILENAME = "lane-following-model.pt"


def backup_existing_model(model_path):
    """Keep a timestamped copy of an existing checkpoint before training."""
    if not model_path.is_file():
        return None

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup_path = model_path.with_name(
        f"{model_path.stem}.backup-{timestamp}{model_path.suffix}"
    )
    counter = 1
    while backup_path.exists():
        backup_path = model_path.with_name(
            f"{model_path.stem}.backup-{timestamp}-{counter}{model_path.suffix}"
        )
        counter += 1

    shutil.copy2(model_path, backup_path)
    print(f"Previous model backed up to {backup_path}")
    return backup_path


def parse_args():
    """Parse: [--epochs 30] [--batch-size 32] [--lr 1e-3] [--data data] [--output models] [--splits data/splits.json]"""
    args = sys.argv[1:]
    
    # Config defaults for paths
    cfg = load_config()
    epochs = 30
    batch_size = 32
    lr = 1e-3
    data_dir = "data"
    output = "models"
    splits = "data/splits.json"
    
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--epochs" and i + 1 < len(args):
            epochs = int(args[i + 1])
            i += 2
        elif arg == "--batch-size" and i + 1 < len(args):
            batch_size = int(args[i + 1])
            i += 2
        elif arg == "--lr" and i + 1 < len(args):
            lr = float(args[i + 1])
            i += 2
        elif arg == "--data" and i + 1 < len(args):
            data_dir = args[i + 1]
            i += 2
        elif arg == "--output" and i + 1 < len(args):
            output = args[i + 1]
            i += 2
        elif arg == "--splits" and i + 1 < len(args):
            splits = args[i + 1]
            i += 2
        else:
            print(f"Unknown flag: {arg}")
            sys.exit(1)
    
    return data_dir, splits, output, epochs, batch_size, lr, cfg


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            pred = model(x)
            loss = loss_fn(pred, y)
            if training:
                loss.backward()
                optimizer.step()
        total += loss.item() * x.size(0)
        count += x.size(0)
    return total / max(count, 1)


def main():
    data_dir, splits, output, epochs, batch_size, lr, cfg = parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_data = json.loads(Path(splits).read_text())
    train_ds = DrivingDataset(data_dir, splits_data["train"])
    val_ds = DrivingDataset(data_dir, splits_data["val"])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    model = DrivingCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / MODEL_FILENAME
    backup_existing_model(model_path)
    best = float("inf")
    history = []
    
    # Model config from config.yaml (not hardcoded)
    model_cfg = cfg.model
    image_size = [model_cfg.height, model_cfg.width]
    normalization = {"mean": [0.5]*3, "std": [0.5]*3}
    
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_dl, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_dl, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"Epoch {epoch:03d}: train={train_loss:.5f} val={val_loss:.5f}")
        if val_loss < best:
            best = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "image_size": image_size,
                "normalization": normalization,
                "outputs": ["steering", "throttle"],
                "best_val_loss": best,
            }, model_path)
        (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best validation loss: {best:.5f}")


if __name__ == "__main__":
    main()