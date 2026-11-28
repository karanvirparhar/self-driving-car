# Complete Workflow: Calibration → Training → Deployment

This document outlines the complete end-to-end workflow for the self-driving car pipeline.

---

## Prerequisites

- Raspberry Pi with Robot HAT (PCA9685) + CSI camera
- Battery charged (LiPo balance charged)
- Wheels lifted (blocks under chassis) for all hardware tests
- SSH access to Pi from laptop

---

## Phase 0: Pi Setup (One-time)

```bash
# On Pi - first boot
sudo raspi-config nonint do_i2c 0
sudo reboot

# System packages
sudo apt update && sudo apt install -y \
    python3-venv python3-pip \
    python3-opencv python3-picamera2 \
    i2c-tools python3-smbus \
    libatlas-base-dev

# Enable I2C
sudo raspi-config nonint do_i2c 0
sudo reboot

# Clone repo
git clone https://github.com/karanvirparhar/self-driving-car.git
cd self-driving-car

# Python environment (data collection only - no training packages)
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements-pi.txt

# Verify camera
python -m recording.camera_test --camera picamera2
# Should output: "Saved camera-test.jpg (240, 320, 3)"
```

---

## Phase 1: PWM Calibration (Per Car, One-time)

**Goal:** Find PWM values for your specific servos/ESC.

```bash
# On Pi - WHEELS LIFTED!
python -m tools.calibrate_pwm
```

**Interactive prompts guide you through:**

1. **Steering Center** — wheels straight
2. **Steering Left** — full left lock
3. **Steering Right** — full right lock
4. **Throttle Neutral** — motor silent
5. **Throttle Forward Max** — desired max speed
6. **Throttle Reverse Max** — desired max reverse
7. **Safety limits** — max steering/throttle

**Output:** Saves to `config.local.yaml` (gitignored)

```yaml
# Example config.local.yaml
car:
  steering_center_pwm: 390
  steering_left_pwm: 290
  steering_right_pwm: 470
  throttle_neutral_pwm: 385
  throttle_forward_max_pwm: 440
  throttle_reverse_max_pwm: 320
  max_steering: 0.65
  max_throttle: 0.15
```

**Verify:**
```bash
python -c "
from car.car_adapter import CarAdapter
c = CarAdapter()
print('Config loaded OK')
"
```

---

## Phase 2: Gamepad Test (Optional but Recommended)

**Goal:** Verify gamepad input maps correctly to calibrated PWM.

```bash
# Test input only (safe, no hardware)
python -m tools.test_gamepad

# Test with hardware - WHEELS LIFTED!
python -m tools.test_gamepad --hardware
```

**Gamepad mapping (Xbox-style):**
| Control | Action |
|---------|--------|
| Left Stick X | Steering |
| Right Trigger | Forward |
| Left Trigger | Reverse |
| A Button | Emergency stop |
| Start Button | Quit |

---

## Phase 3: Data Recording

**Goal:** Collect training data by driving manually.

```bash
# Auto-named session (timestamped)
python -m recording.record

# Or custom name
python -m recording.record --output data/my_track_lap1

# Force keyboard (no gamepad)
python -m recording.record --no-gamepad
```

**Controls:**
| Gamepad | Keyboard | Action |
|---------|----------|--------|
| Left Stick X | ←/→ or A/D | Steer |
| Right Trigger | ↑/W | Forward |
| Left Trigger | ↓/S | Reverse |
| A Button | Space | Emergency stop |
| Start Button | Q | Quit & save |

**Output:** `data/session_YYYYMMDD_HHMMSS/`
```
data/session_20261128_143000/
├── frames/
│   ├── 000000001.jpg
│   └── ...
└── labels.csv
    # frame,steering,throttle
    # 000000001.jpg,0.02,0.08
```

**Target:** 3-5 sessions, 2000+ frames each, varied conditions.

**Review recorded data:**
```bash
python -m tools.view_session data/session_20261128_143000
```

---

## Phase 4: Copy Data to Laptop (for Training)

**Goal:** Transfer recorded sessions from Pi to laptop for faster training.

```bash
# On laptop - create data directory
mkdir -p data

# Copy all sessions from Pi (replace pi@pi-ip with actual IP)
scp -r pi@<PI_IP>:~/self-driving-car/data/ .

# Or copy specific sessions
scp -r pi@<PI_IP>:~/self-driving-car/data/session_20261128_* data/

# Verify on laptop
ls data/
# session_20261128_143000/  session_20261128_150000/  ...
```

**Verify data integrity:**
```bash
# On laptop
python -m tools.view_session data/session_20261128_143000
# Should show plots correctly
```

---

## Phase 5: Train/Val Split

**Goal:** Split sessions (not frames!) to prevent data leakage.

```bash
# On laptop (faster) or Pi
python -m training.prepare_data --val-fraction 0.2 --seed 42

# Output: data/splits.json
{
  "train": ["session_...", "session_..."],
  "val": ["session_..."]
}
```

**Why session split:** Whole tracks held out → true generalization test.

---

## Phase 5: Model Training

```bash
# On laptop (GPU recommended) - install full requirements first
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt

# Train
python -m training.train --epochs 50 --batch-size 32 --lr 0.001

# Custom paths
python -m training.train --data my_data --output my_models --splits my_splits.json --epochs 50
```

**Output:** `models/`
```
models/
├── best.pt          # Best validation loss
├── history.json     # Per-epoch train/val loss
└── checkpoint_epochXX.pt  # Periodic (if enabled)
```

**Monitor:** Validation loss should decrease then plateau.

---

## Phase 6: Model Evaluation & Visualization

### 6a. Quantitative Metrics

```bash
python -m training.evaluate --checkpoint models/best.pt
```

**Output:**
```
Validation steering MAE:  0.0847  RMSE: 0.1123
Validation throttle MAE: 0.0421  RMSE: 0.0589
```

**Good targets:** Steering MAE < 0.10, Throttle MAE < 0.05

---

### 6b. Qualitative Visualization (Critical!)

```bash
# Generate evaluation plots
python -m tools.predict_on_session data/session_... --checkpoint models/best.pt --save eval.png
```

**Outputs:**
| File | Description |
|------|-------------|
| `eval.png` | 4-panel plot: steering/throttle time series + scatter plots |
| `eval_frames.png` | Frame grid with GT/pred overlay (green=good, red=high error) |

**What to look for:**
- **Time series:** Pred (red) should track GT (blue) closely
- **Scatter:** Points near diagonal = good; systematic bias = calibration issue
- **Frame grid:** Red titles = high error frames → inspect those conditions

```bash
# Quick scan (every 10th frame, max 20)
python -m tools.predict_on_session data/session_... --checkpoint models/best.pt --step 10 --max-frames 20 --save quick_eval.png
```

---

### 6c. Training History Visualization

```bash
# Plot training curves from history.json
python -c "
import json, matplotlib.pyplot as plt
h = json.load(open('models/history.json'))
epochs = [x['epoch'] for x in h]
train = [x['train_loss'] for x in h]
val = [x['val_loss'] for x in h]
plt.plot(epochs, train, label='train')
plt.plot(epochs, val, label='val')
plt.yscale('log')
plt.legend()
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training History')
plt.savefig('models/training_curves.png', dpi=150)
print('Saved models/training_curves.png')
"
```

**What to look for:**
- Both curves decreasing → learning
- Val loss plateauing → stop training
- Val loss increasing → overfitting (add dropout, more data)
- Large gap train/val → overfitting

---

### 6d. Session Data Visualization (Pre-training)

```bash
# View recorded session (steering/throttle plots + sample frame)
python -m tools.view_session data/session_...
```

---

**Good targets:** Steering MAE < 0.10, Throttle MAE < 0.05

---

## Phase 7: Copy Trained Model to Pi

**Goal:** Transfer trained model from laptop to Pi for deployment.

```bash
# On laptop - copy best model to Pi
scp models/best.pt pi@<PI_IP>:~/self-driving-car/models/

# Also copy config if changed
scp config.yaml pi@<PI_IP>:~/self-driving-car/config.yaml

# Verify on Pi
ssh pi@<PI_IP> "cd ~/self-driving-car && python -c '
import torch
ckpt = torch.load(\"models/best.pt\", map_location=\"cpu\")
print(\"Model loaded:\", list(ckpt.keys()))
print(\"Best val loss:\", ckpt[\"best_val_loss\"])
print(\"Image size:\", ckpt[\"image_size\"])
'"
```

**Expected output:**
```
Model loaded: ['model_state', 'image_size', 'normalization', 'outputs', 'best_val_loss']
Best val loss: 0.0034
Image size: [120, 160]
```

---

## Phase 8: Autonomous Testing (Progressive)

### 8a. Dry Run (No Motors)
```bash
python -m driving.drive --checkpoint models/best.pt --dry-run
# Watch predictions: "prediction steering=+0.12 throttle=+0.08"
```

### 8b. Motor Test (Wheels Lifted)
```bash
python -m driving.drive --checkpoint models/best.pt --enable-motors --max-throttle 0.05
```

### 8c. Tethered (Wheels Down, You Hold Safety Line)
```bash
python -m driving.drive --checkpoint models/best.pt --enable-motors --max-throttle 0.08
```

### 8d. Free Run (Large Safe Area)
```bash
python -m driving.drive --checkpoint models/best.pt --enable-motors --max-throttle 0.10
```

---

## Complete Command Reference

| Phase | Command | Location |
|-------|---------|----------|
| Pi Setup (system) | `sudo apt install -y python3-venv python3-opencv python3-picamera2 i2c-tools` | Pi |
| Pi Python Env | `pip install -r requirements-pi.txt` | Pi |
| Laptop Python Env | `pip install -r requirements.txt` | Laptop |
| Calibrate PWM | `python -m tools.calibrate_pwm` | Pi |
| Test Gamepad | `python -m tools.test_gamepad` | Pi |
| Test Gamepad + HW | `python -m tools.test_gamepad --hardware` | Pi (lifted) |
| Record | `python -m recording.record` | Pi |
| Copy Data to Laptop | `scp -r pi@<PI_IP>:~/self-driving-car/data/ .` | Laptop |
| Review Session | `python -m tools.view_session data/session_...` | Laptop |
| Split Data | `python -m training.prepare_data --val-fraction 0.2` | Laptop |
| Train | `python -m training.train --epochs 50` | Laptop |
| Evaluate | `python -m training.evaluate --checkpoint models/best.pt` | Laptop |
| Visualize Preds | `python -m tools.predict_on_session data/session_... --checkpoint models/best.pt` | Laptop |
| Copy Model to Pi | `scp models/best.pt pi@<PI_IP>:~/self-driving-car/models/` | Laptop |
| Dry Run | `python -m driving.drive --checkpoint models/best.pt --dry-run` | Pi |
| Motor Test | `python -m driving.drive --checkpoint models/best.pt --enable-motors --max-throttle 0.05` | Pi (lifted) |

---

## Safety Checklist

| Phase | Requirement |
|-------|-------------|
| Calibration | Wheels **lifted** |
| Gamepad HW test | Wheels **lifted** |
| Recording | Human driving, kill switch ready |
| Dry run | `--dry-run` flag (default) |
| First motor test | Wheels **lifted**, `--max-throttle 0.05` |
| Tethered | You hold physical tether |
| Free run | Large clear area, kill switch in hand |

---

## File Structure After Complete Run

```
self-driving-car/
├── config.yaml              # Base config
├── config.local.yaml        # Your calibration (gitignored)
├── data/
│   ├── session_20261128_143000/
│   │   ├── frames/
│   │   └── labels.csv
│   ├── session_20261128_150000/
│   └── splits.json
├── models/
│   ├── best.pt
│   └── history.json
├── tools/
│   ├── calibrate_pwm.py
│   ├── test_gamepad.py
│   ├── view_session.py
│   └── predict_on_session.py
└── ...
```

---

## Troubleshooting Quick Reference

| Issue | Check |
|-------|-------|
| Servo buzzing | PWM calibration off → re-run calibrate_pwm |
| Motor won't spin | ESC not armed / throttle neutral wrong |
| Pi reboots under load | Battery voltage sag / BEC issue |
| Model predicts zeros | Check `--dry-run` predictions first |
| High MAE | More data / better calibration / more epochs |