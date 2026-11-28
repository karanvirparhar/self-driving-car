"""Prepare train/val split from recorded sessions (by session, not frame)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import csv, json, random
from config import load_config


def parse_args():
    """Parse: [--val-fraction 0.2] [--seed 7] [--data data] [--output data/splits.json]"""
    args = sys.argv[1:]
    
    cfg = load_config()
    data_dir = "data"
    output = "data/splits.json"
    val_fraction = 0.2
    seed = 7
    
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--val-fraction" and i + 1 < len(args):
            val_fraction = float(args[i + 1])
            i += 2
        elif arg == "--seed" and i + 1 < len(args):
            seed = int(args[i + 1])
            i += 2
        elif arg == "--data" and i + 1 < len(args):
            data_dir = args[i + 1]
            i += 2
        elif arg == "--output" and i + 1 < len(args):
            output = args[i + 1]
            i += 2
        else:
            print(f"Unknown flag: {arg}")
            sys.exit(1)
    
    return data_dir, output, val_fraction, seed


def main():
    data_dir, output, val_fraction, seed = parse_args()
    
    root = Path(data_dir)
    sessions = []
    for d in sorted(root.iterdir()):
        csv_path = d / "labels.csv"
        if d.is_dir() and csv_path.exists():
            with csv_path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            valid = [r for r in rows if (d / "frames" / r["frame"]).exists()]
            if valid:
                sessions.append(d.name)
                print(f"{d.name}: {len(valid)} valid frames")
    
    if len(sessions) < 2:
        raise SystemExit("Record at least TWO separate sessions so validation can be held out by session.")
    
    random.Random(seed).shuffle(sessions)
    n_val = max(1, round(len(sessions) * val_fraction))
    val = sessions[:n_val]
    train = sessions[n_val:]
    if not train:
        train, val = sessions[:-1], sessions[-1:]
    
    result = {"train": train, "val": val}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()