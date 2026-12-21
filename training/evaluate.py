"""Evaluate model on validation set."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import torch
from torch.utils.data import DataLoader
from .dataset import DrivingDataset
from .model import DrivingCNN
from config import load_config


def parse_args():
    """Parse: [--model models/lane-following-model.pt] [--batch-size 32] [--data data] [--splits data/splits.json]"""
    args = sys.argv[1:]
    
    cfg = load_config()
    model_path = "models/lane-following-model.pt"
    batch_size = 32
    data_dir = "data"
    splits = "data/splits.json"
    
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--model" and i + 1 < len(args):
            model_path = args[i + 1]
            i += 2
        elif arg == "--batch-size" and i + 1 < len(args):
            batch_size = int(args[i + 1])
            i += 2
        elif arg == "--data" and i + 1 < len(args):
            data_dir = args[i + 1]
            i += 2
        elif arg == "--splits" and i + 1 < len(args):
            splits = args[i + 1]
            i += 2
        else:
            print(f"Unknown flag: {arg}")
            sys.exit(1)
    
    return model_path, batch_size, data_dir, splits


def main():
    model_path, batch_size, data_dir, splits = parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_data = json.loads(Path(splits).read_text())
    ds = DrivingDataset(data_dir, splits_data["val"])
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = DrivingCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    abs_errors = torch.zeros(2)
    sq_errors = torch.zeros(2)
    n = 0
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(device)).cpu()
            abs_errors += (pred - y).abs().sum(dim=0)
            sq_errors += (pred - y).pow(2).sum(dim=0)
            n += y.size(0)
    
    mae = abs_errors / n
    rmse = torch.sqrt(sq_errors / n)
    
    print(f"Validation steering MAE:  {mae[0].item():.4f}  RMSE: {rmse[0].item():.4f}")
    print(f"Validation throttle MAE: {mae[1].item():.4f}  RMSE: {rmse[1].item():.4f}")


if __name__ == "__main__":
    main()