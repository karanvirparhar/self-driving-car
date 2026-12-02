"""View recorded session frames and labels."""
import sys, csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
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
    with Image.open(root / "frames" / rows[0]["frame"]) as first_frame:
        image = axes[0].imshow(first_frame.copy())
    axes[0].set_title(rows[0]["frame"])
    axes[0].axis("off")
    positions = list(range(len(rows)))
    axes[1].plot(positions, [float(r["steering"]) for r in rows], label="steering")
    axes[1].plot(positions, [float(r["throttle"]) for r in rows], label="throttle")
    axes[1].legend()
    axes[1].set_title("Recorded labels")
    axes[1].set_xlabel("Displayed frame")
    cursor = axes[1].axvline(0, color="black", alpha=0.5)

    selected = 0

    def show_frame(index):
        nonlocal selected
        selected = max(0, min(index, len(rows) - 1))
        frame_path = root / "frames" / rows[selected]["frame"]
        with Image.open(frame_path) as frame:
            image.set_data(frame.copy())
        axes[0].set_title(rows[selected]["frame"])
        cursor.set_xdata([selected, selected])
        fig.canvas.draw_idle()

    def move_frame(delta):
        show_frame(selected + delta)

    def on_key(event):
        if event.key in ("right", "d"):
            move_frame(1)
        elif event.key in ("left", "a"):
            move_frame(-1)

    previous_axis = fig.add_axes([0.38, 0.04, 0.12, 0.08])
    next_axis = fig.add_axes([0.52, 0.04, 0.12, 0.08])
    previous_button = Button(previous_axis, "← Previous")
    next_button = Button(next_axis, "Next →")
    previous_button.on_clicked(lambda _event: move_frame(-1))
    next_button.on_clicked(lambda _event: move_frame(1))

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.suptitle("Browse frames with the buttons or Left/Right keys (A/D)")
    fig.subplots_adjust(bottom=0.2, top=0.88, wspace=0.3)
    plt.show()


if __name__ == "__main__":
    main()