import csv
from pathlib import Path
from PIL import Image
import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

STOP_CLASS = "stop"
NO_STOP_CLASS = "no-stop"
STOP_SIGN_CLASSES = (NO_STOP_CLASS, STOP_CLASS)  # label index order: 0=no-stop, 1=stop

class DrivingDataset(Dataset):
    def __init__(self, data_root, sessions, image_size=(120, 160)):
        self.data_root = Path(data_root)
        self.rows = []
        self.transform = T.Compose([
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        for session in sessions:
            session_dir = self.data_root / session
            labels = session_dir / "labels.csv"
            if not labels.exists():
                continue
            with labels.open(newline="") as f:
                for row in csv.DictReader(f):
                    image_path = session_dir / "frames" / row["frame"]
                    if image_path.exists():
                        self.rows.append((image_path, float(row["steering"]), float(row["throttle"])))
        if not self.rows:
            raise RuntimeError("No usable labeled images found. Check data/<session>/labels.csv.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, steering, throttle = self.rows[idx]
        image = Image.open(path).convert("RGB")
        x = self.transform(image)
        y = torch.tensor([steering, throttle], dtype=torch.float32)
        return x, y


class StopSignDataset(Dataset):
    """Stop/no-stop classification images captured by record_stop_sign_data."""

    def __init__(self, image_paths, labels, image_size=(120, 160)):
        if len(image_paths) != len(labels):
            raise ValueError("image_paths and labels must have the same length.")
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.transform = T.Compose([
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        y = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return self.transform(image), y


def load_stop_sign_dataset(data_dir, val_fraction=0.2, seed=7, image_size=(120, 160)):
    """Load stop-sign images and split them randomly into train and validation sets."""
    root = Path(data_dir)
    train_rows, val_rows = [], []
    for label_index, class_name in enumerate(STOP_SIGN_CLASSES):
        class_dir = root / class_name
        if not class_dir.is_dir():
            raise RuntimeError(
                f"Missing class folder {class_dir}. Capture images first with "
                "python -m recording.record_stop_sign_data"
            )
        paths = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not paths:
            raise RuntimeError(
                f"No images found in {class_dir}. Capture images first with "
                "python -m recording.record_stop_sign_data"
            )
        rows = [(path, label_index) for path in paths]
        rng = random.Random(seed)
        rng.shuffle(rows)
        n_val = max(1, round(len(rows) * val_fraction))
        val_rows.extend(rows[:n_val])
        train_rows.extend(rows[n_val:])
    if not train_rows:
        raise RuntimeError("Stop-sign split left no training images; lower --val-fraction.")
    train_paths, train_labels = zip(*train_rows)
    val_paths, val_labels = zip(*val_rows)
    return (
        StopSignDataset(train_paths, train_labels, image_size),
        StopSignDataset(val_paths, val_labels, image_size),
    )
