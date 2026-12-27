# predict_on_session — Model Prediction Visualization

Visualize and evaluate model predictions on recorded driving sessions.

---

## Purpose

- **Qualitative evaluation**: See where model succeeds/fails on real data
- **Debug training**: Identify problematic scenarios (sharp turns, shadows, etc.)
- **Compare models**: Test different checkpoints on same session
- **Generate reports**: Save plots for documentation

---

## Installation

Requires: `matplotlib`, `torch`, `torchvision`, `pillow`, `numpy` (already in requirements)

---

## Usage

```bash
python -m tools.predict_on_session <session_dir> [options]
```

### Required Argument

| Argument | Description |
|----------|-------------|
| `session_dir` | Path to session (e.g., `data/session_001`) containing `frames/` and `labels.csv` |

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `models/lane-following-model.pt` | Model checkpoint to evaluate |
| `--step` | `1` | Process every N frames (skip frames for speed) |
| `--max-frames` | `50` | Maximum frames to display |
| `--save` | (show interactively) | Save plot to file (e.g., `analysis.png`) |

---

## Output

### 1. Console Metrics
```
Steering  MAE: 0.0847  RMSE: 0.1123
Throttle  MAE: 0.0421  RMSE: 0.0589
```

### 2. 4-Panel Plot (saved or displayed)
| Panel | Description |
|-------|-------------|
| Top-left | Steering over time: GT (blue) vs Predicted (red) |
| Top-right | Throttle over time: GT vs Predicted |
| Bottom-left | Scatter: Predicted vs Actual steering |
| Bottom-right | Scatter: Predicted vs Actual throttle |

### 3. Frame Grid (if ≤20 frames)
- Each frame with GT, Prediction, Error overlay
- Green title = low error, Red title = high error
- Saved as `<save_path>_frames.png` when using `--save`

---

## Example Workflow

### Basic Evaluation
```bash
# After recording and training
python -m tools.predict_on_session data/session_001 --model models/best.pt
```

### Quick Scan (every 5th frame, max 20)
```bash
python -m tools.predict_on_session data/session_001 \
    --model models/best.pt \
    --step 5 \
    --max-frames 20
```

### Save for Reports
```bash
python -m tools.predict_on_session data/session_001 \
    --model models/best.pt \
    --save reports/session_001_analysis.png
# Creates:
#   reports/session_001_analysis.png      (4-panel plot)
#   reports/session_001_analysis_frames.png  (frame grid)
```

### Compare Model Versions
```bash
# Current model
python -m tools.predict_on_session data/session_001 \
    --model models/lane-following-model.pt \
    --save reports/current.png

# A previously trained model (train.py backs up prior checkpoints)
python -m tools.predict_on_session data/session_001 \
    --model models/lane-following-model.backup-<timestamp>.pt \
    --save reports/backup.png

# Compare side-by-side in your report
```

### Compare Multiple Sessions
```bash
for s in data/session_00{1..5}; do
    python -m tools.predict_on_session "$s" \
        --model models/best.pt \
        --save "reports/$(basename "$s")_analysis.png"
done
```

---

## Interpreting Results

### Good Predictions (Green)
- Steering MAE < 0.10
- Throttle MAE < 0.05
- Scatter points near diagonal
- Frame grid shows green titles

### Problem Areas (Red)
| Pattern | Likely Cause |
|---------|--------------|
| High error on sharp turns | Insufficient turn data in training |
| High error in shadows | Lighting variation not covered |
| Systematic steering bias | Calibration offset in labels |
| Throttle always near zero | Model not learning speed control |

### Actionable Fixes
1. **Collect more data** for failing scenarios
2. **Add augmentation** (brightness, blur) for lighting robustness
3. **Check label calibration** — verify steering center
4. **Adjust loss weights** — increase steering loss if throttle dominates

---

## Tips

| Goal | Recommendation |
|------|----------------|
| Fast iteration | `--step 10 --max-frames 10` |
| Publication quality | `--save report.png` (150 DPI) |
| Compare checkpoints | Same `--step` and `--max-frames` for fair comparison |
| Debug specific frame | Note frame number from plot, inspect `frames/000000XXX.jpg` |

---

## Related Tools

| Tool | Purpose |
|------|---------|
| `tools/view_session.py` | View raw recorded data (no model) |
| `training/evaluate.py` | Quantitative validation set metrics |
| `training/prepare_data.py` | Train/val split by session |

---

## File Format Reference

Session directory structure:
```
data/session_001/
├── frames/
│   ├── 000000001.jpg
│   ├── 000000002.jpg
│   └── ...
└── labels.csv
    # frame,steering,throttle
    # 000000001.jpg,0.12,0.08
```

Model checkpoint (`models/lane-following-model.pt`):
```python
{
    "model_state": {...},
    "image_size": [120, 160],
    "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "outputs": ["steering", "throttle"],
    "best_val_loss": 0.0034
}
```