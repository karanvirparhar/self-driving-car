"""Visualize model predictions on a recorded session."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import csv
import torch
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np

from training.model import DrivingCNN
from config import load_config


def parse_args():
    """Parse: <session_dir> [--model models/lane-following-model.pt] [--step 1] [--max-frames 50] [--save output.png]"""
    args = sys.argv[1:]
    
    session_dir = None
    model_path = "models/lane-following-model.pt"
    step = 1
    max_frames = 50
    save_path = None
    
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--model" and i + 1 < len(args):
            model_path = args[i + 1]
            i += 2
        elif arg == "--step" and i + 1 < len(args):
            step = int(args[i + 1])
            i += 2
        elif arg == "--max-frames" and i + 1 < len(args):
            max_frames = int(args[i + 1])
            i += 2
        elif arg == "--save" and i + 1 < len(args):
            save_path = args[i + 1]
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
        print("Usage: python -m tools.predict_on_session <session_dir> [--model models/lane-following-model.pt] [--step 1] [--max-frames 50] [--save output.png]")
        sys.exit(1)
    
    return session_dir, model_path, step, max_frames, save_path


def main():
    session_dir, model_path, step, max_frames, save_path = parse_args()
    
    session_path = Path(session_dir)
    if not session_path.exists():
        raise SystemExit(f"Session not found: {session_path}")
    
    labels_csv = session_path / "labels.csv"
    frames_dir = session_path / "frames"
    if not labels_csv.exists() or not frames_dir.exists():
        raise SystemExit(f"Invalid session: missing labels.csv or frames/")
    
    # Load config for normalization
    cfg = load_config()
    model_cfg = cfg.model
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    
    model = DrivingCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    # Transform (match training)
    transform = T.Compose([
        T.Resize((model_cfg.height, model_cfg.width)),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3),
    ])
    
    # Load labels
    with labels_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    
    rows = rows[::step]
    rows = rows[:max_frames]
    
    if not rows:
        raise SystemExit("No frames to process")
    
    print(f"Processing {len(rows)} frames from {session_path.name}...")
    
    # Run predictions
    predictions = []
    ground_truth = []
    
    for row in rows:
        frame_path = frames_dir / row["frame"]
        if not frame_path.exists():
            continue
        
        img = Image.open(frame_path).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            pred_steer, pred_throttle = model(x).squeeze(0).cpu().tolist()
        
        true_steer = float(row["steering"])
        true_throttle = float(row["throttle"])
        
        predictions.append((pred_steer, pred_throttle))
        ground_truth.append((true_steer, true_throttle))
    
    if not predictions:
        raise SystemExit("No valid frames found")
    
    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)
    
    # Compute metrics
    steer_mae = np.mean(np.abs(predictions[:, 0] - ground_truth[:, 0]))
    throttle_mae = np.mean(np.abs(predictions[:, 1] - ground_truth[:, 1]))
    steer_rmse = np.sqrt(np.mean((predictions[:, 0] - ground_truth[:, 0])**2))
    throttle_rmse = np.sqrt(np.mean((predictions[:, 1] - ground_truth[:, 1])**2))
    
    print(f"Steering  MAE: {steer_mae:.4f}  RMSE: {steer_rmse:.4f}")
    print(f"Throttle  MAE: {throttle_mae:.4f}  RMSE: {throttle_rmse:.4f}")
    
    # Plot 1: Time series comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Session: {session_path.name} | Model: {Path(model_path).name}", fontsize=14)
    
    n = len(predictions)
    x_axis = np.arange(n)
    
    # Steering over time
    axes[0, 0].plot(x_axis, ground_truth[:, 0], 'b-', label='Ground Truth', alpha=0.7)
    axes[0, 0].plot(x_axis, predictions[:, 0], 'r--', label='Predicted', alpha=0.7)
    axes[0, 0].set_ylabel("Steering")
    axes[0, 0].set_title(f"Steering over Time (MAE={steer_mae:.3f})")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(-1.1, 1.1)
    
    # Throttle over time
    axes[0, 1].plot(x_axis, ground_truth[:, 1], 'b-', label='Ground Truth', alpha=0.7)
    axes[0, 1].plot(x_axis, predictions[:, 1], 'r--', label='Predicted', alpha=0.7)
    axes[0, 1].set_ylabel("Throttle")
    axes[0, 1].set_title(f"Throttle over Time (MAE={throttle_mae:.3f})")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(-1.1, 1.1)
    
    # Scatter: Predicted vs Ground Truth
    axes[1, 0].scatter(ground_truth[:, 0], predictions[:, 0], alpha=0.5, s=20)
    axes[1, 0].plot([-1, 1], [-1, 1], 'k--', alpha=0.5)
    axes[1, 0].set_xlabel("Ground Truth Steering")
    axes[1, 0].set_ylabel("Predicted Steering")
    axes[1, 0].set_title("Steering: Predicted vs Actual")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim(-1.1, 1.1)
    axes[1, 0].set_ylim(-1.1, 1.1)
    axes[1, 0].set_aspect('equal')
    
    axes[1, 1].scatter(ground_truth[:, 1], predictions[:, 1], alpha=0.5, s=20)
    axes[1, 1].plot([-1, 1], [-1, 1], 'k--', alpha=0.5)
    axes[1, 1].set_xlabel("Ground Truth Throttle")
    axes[1, 1].set_ylabel("Predicted Throttle")
    axes[1, 1].set_title("Throttle: Predicted vs Actual")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim(-1.1, 1.1)
    axes[1, 1].set_ylim(-1.1, 1.1)
    axes[1, 1].set_aspect('equal')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()
    
    # Plot 2: Frame grid with predictions (optional, for visual inspection)
    if n <= 20:
        plot_frame_grid(frames_dir, rows, predictions, ground_truth, save_path)


def plot_frame_grid(frames_dir, rows, predictions, ground_truth, save_path=None):
    """Show frames with prediction overlays."""
    n = len(rows)
    cols = min(5, n)
    rows_grid = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows_grid, cols, figsize=(4*cols, 4*rows_grid))
    if rows_grid == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for i, (row, pred, gt) in enumerate(zip(rows, predictions, ground_truth)):
        img = Image.open(frames_dir / row["frame"])
        axes[i].imshow(img)
        axes[i].axis('off')
        
        steer_err = abs(pred[0] - gt[0])
        throt_err = abs(pred[1] - gt[1])
        
        title = f"{row['frame']}\n"
        title += f"GT: steer={gt[0]:+.2f} thr={gt[1]:+.2f}\n"
        title += f"PD: steer={pred[0]:+.2f} thr={pred[1]:+.2f}\n"
        title += f"Err: steer={steer_err:.2f} thr={throt_err:.2f}"
        
        color = 'green' if steer_err < 0.1 and throt_err < 0.1 else 'red'
        axes[i].set_title(title, fontsize=8, color=color)
    
    # Hide unused subplots
    for i in range(n, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle("Frame Predictions (Green=Good, Red=High Error)", fontsize=12)
    plt.tight_layout()
    
    if save_path:
        base, ext = save_path.rsplit('.', 1)
        grid_path = f"{base}_frames.{ext}"
        plt.savefig(grid_path, dpi=150, bbox_inches='tight')
        print(f"Saved frame grid to {grid_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()