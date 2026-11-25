import csv
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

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
