"""View recorded session frames and labels."""
import sys, csv
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image


def parse_args():
    """Parse: <session_dir> [--step 10]"""
    args = sys.argv[1:]
    
    session_dir = None
    step = 10
    
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--step" and i + 1 < len(args):
            step = int(args[i + 1])
            i += 2
        elif not arg.startswith("-"):
            if session_dir is None:
                session_dir = arg
            else:
                print(f"Unknown argument: {arg}")
                sys.exit(1)
            i += 1
        else:
            print(f"Unknown flag: {arg}")
            sys.exit(1)
    
    if session_dir is None:
        print("Usage: python -m tools.view_session <session_dir> [--step 10]")
        sys.exit(1)
    
    return session_dir, step


def main():
    session_dir, step = parse_args()
    
    root = Path(session_dir)
    with (root / "labels.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows = rows[::max(1, step)]
    if not rows:
        raise SystemExit("No labels found")
    
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    first = rows[0]
    axes[0].imshow(Image.open(root / "frames" / first["frame"]))
    axes[0].set_title(f"Example frame: {first['frame']}")
    axes[0].axis("off")
    axes[1].plot([float(r["steering"]) for r in rows], label="steering")
    axes[1].plot([float(r["throttle"]) for r in rows], label="throttle")
    axes[1].legend()
    axes[1].set_title("Recorded labels (subsampled)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()