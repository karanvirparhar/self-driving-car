# Complete Workflow: Calibration → Training → Deployment

This document outlines the complete end-to-end workflow for the self-driving car pipeline.

---

## Prerequisites

- Waveshare car kit with Raspberry Pi + CSI camera
- SSH access to Pi from laptop

### Interactive Command Menu

From the project root, run the Bash menu to choose common calibration, camera, gamepad, recording, driving, and training commands:

```bash
./tools/pitlane.sh
```

It creates and uses the project `.venv` on first launch (with system packages enabled for Raspberry Pi camera libraries); install the dependencies from the Pi setup steps below if they are not already present. It always uses this project environment, even if another environment is active. Choose **Run autonomously** to start motor-enabled driving; the default `--max-throttle` is `0.40` and can be overridden with `./tools/pitlane.sh --max-throttle VALUE` or at the prompt. That option requires typing `yes`; **Drive to Record** starts without the extra confirmation prompt. Lift the drive wheels for initial tests and keep a physical power disconnect within reach. **Clean up recorded sessions** can prompt before deleting sessions individually or delete all recorded sessions after you type `clear`. The throttle ceiling is `MAX_THROTTLE_CEILING` in `config.py` (0.5), and `car.max_throttle` in `config.yaml` caps every mode. Commands can also be run directly using the examples in the phases below.

### Host Menu (Laptop or PC)

From the project root on your laptop or PC, run:

```bash
./tools/host_menu.sh
```

The host menu can copy session folders from the Pi over SSH, prepare a session-level train/validation split and run training plus evaluation, or transfer `models/best.pt` back to the Pi. Set up the host Python environment with `requirements.txt` before building a model. Session copying prompts for the Pi SSH target and project path (default `~/self-driving-car`); model transfer defaults to `~/self-driving-car/models/`. The Pi's `config.local.yaml` is left unchanged.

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

# Clone repo (replace <YOUR_GITHUB_USER> with the repository owner)
git clone https://github.com/<YOUR_GITHUB_USER>/self-driving-car.git
cd self-driving-car

# Python environment
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements-pi.txt

# Verify camera
python -m recording.camera_test
# Should output: "Saved camera-test.jpg (240, 320, 3)"
```

---

## Phase 1: PWM Calibration (Per Car, One-time)

```bash
# On the Pi
python -m tools.calibrate_pwm
```

Open `http://127.0.0.1:8760` on the Pi. From a laptop, first create an SSH tunnel:

```bash
ssh -L 8760:127.0.0.1:8760 pi@<PI_IP>
```

Open `http://127.0.0.1:8760`. Pair the gamepad in Raspberry Pi OS first. Use the live axes and buttons to set its mapping, calibrate steering, then save the settings.

The saved values are stored in `config.local.yaml`. Example:

```yaml
camera:
  rotate_180: true  # Set true only if the captured image is upside down.
car:
  steering_center_pwm: 390
  steering_left_pwm: 290
  steering_right_pwm: 470
  max_steering: 0.7
  max_throttle: 0.2
gamepad:
  device_index: 0
  steering_axis: 0
  throttle_axis: 4
  steering_invert: false
  throttle_invert: true
  deadzone: 0.01
  emergency_stop_button: 0
  quit_button: 7
  record_start_button: 7
  record_stop_button: 2
```

These are example values. Set the gamepad indexes and invert options to match its live readings.

Keep the drive wheels lifted and power disconnect within reach for all hardware tests. **Test Wheels Motors** runs a brief motor pulse; **Enable Live Gamepad Test** lets the mapped controls move the car until stopped or the page loses connection.

If Picamera2 reports that the camera is busy, stop any other camera preview, camera test, or recorder on the Pi before starting a recording.

---

## Phase 2: Gamepad Test (Optional but Recommended)

```bash
# Verify gamepad input only
python -m tools.test_gamepad

# Verify motor and steering control with wheels lifted
python -m tools.test_gamepad --hardware
```

---

## Phase 3: Data Recording

```bash
# Start recording directly with the gamepad Start button; press X to stop/save.
python -m recording.record

# Or choose an output folder
python -m recording.record --output data/my_track_lap1

# Labels only, without motor control
python -m recording.record --dry-run

# Cap this session's throttle below car.max_throttle
python -m recording.record --max-throttle 0.2
```

Recording waits for Start before creating the session and saving frames. Press X to stop recording and save; Ctrl+C also stops and saves. On the default Xbox mapping, Start is button 7 and X is button 2. Configure `gamepad.record_start_button` and `gamepad.record_stop_button` in `config.local.yaml` for a different controller. Release controls before launching; the controller treats each axis position at startup as neutral, including trigger axes resting at an endpoint. Motor mode is the default: motor and steering hardware remain inactive until a control moves from that startup position. Start with wheels lifted and keep the emergency-stop button and power disconnect ready. Gamepad driving steers like an RC toy car: the wheels follow the stick and spring back to straight on release, and the stick's deadzone filters resting jitter. The emergency-stop button sets throttle to zero and straightens the wheels; a watchdog stops the car if control updates stall. `--max-throttle` can only lower the throttle below the configured `car.max_throttle` for one session.

The session is saved under `data/` with `frames/` and `labels.csv`. With `--dry-run`, the recorder saves frames and control labels without moving the car.

### Phase 3b: Stop-Sign Data Capture (Pi)

Capture still images for the stop/no-stop classifier (motors enabled by default so you can drive the car into position; `--dry-run` captures images only):
```bash
python -m recording.record_stop_sign_data
```
Images land in `data/stop-sign-data/stop` and `data/stop-sign-data/no-stop`. Press the configured stop-sign gamepad button (default 3) when a stop sign is visible and the no-stop button (default 1) when it is not; one image per press. The gamepad steers and drives the car (wheels follow the stick and spring back to straight on release; the emergency-stop button straightens the wheels and stops), so you can drive to a spot, aim, and tap a capture button; motors activate only when you move a control, with the same watchdog as the recorder. Capture a few hundred images per class across different distances, angles, and lighting for a usable classifier. Copy `data/stop-sign-data/` to the laptop alongside the driving sessions.

### Phase 5b: Stop-Sign Classifier Training (Laptop)

Train the binary stop-sign classifier and verify validation accuracy:
```bash
python -m training.train_stop_sign --data data/stop-sign-data --epochs 20
```
The best checkpoint is saved to `models/stop-sign-model.pt` (previous ones are backed up), with per-epoch metrics in `models/stop-sign-history.json`. Target near-100% validation accuracy on a balanced dataset; collect more data if it plateaus lower. Copy the checkpoint to the Pi:
```bash
scp models/stop-sign-model.pt pi@<PI_IP>:~/self-driving-car/models/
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
├── lane-following-model.pt   # Best validation loss (lane model)
├── history.json              # Per-epoch train/val loss (lane model)
└── stop-sign-model.pt        # Stop-sign classifier (from training.train_stop_sign)
```

**Monitor:** Validation loss should decrease then plateau.

---

## Phase 6: Model Evaluation & Visualization

### 6a. Quantitative Metrics

```bash
python -m training.evaluate --model models/best.pt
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
python -m tools.predict_on_session data/session_... --model models/best.pt --save eval.png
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
python -m tools.predict_on_session data/session_... --model models/best.pt --step 10 --max-frames 20 --save quick_eval.png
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
python -m driving.drive --model models/best.pt --dry-run
# Watch predictions: "prediction steering=+0.12 throttle=+0.08"
# Check the reported cycle time before enabling motors; it should be below --timeout.
```

### 8b. Motor Test (Wheels Lifted)
```bash
python -m driving.drive --model models/best.pt --max-throttle 0.05
```

### 8c. Tethered (Wheels Down, You Hold Safety Line)
```bash
python -m driving.drive --model models/best.pt --max-throttle 0.08
```

### 8d. Free Run (Large Safe Area)
```bash
python -m driving.drive --model models/best.pt --max-throttle 0.10
```

### 8e. Stop-Sign-Aware Autonomous Run
Drive with the lane-following model while stopping at stop signs. Train the stop-sign classifier first (see Phase 3b), then:
```bash
python -m driving.drive_stop_aware --lane-model models/lane-following-model.pt \
    --stop-model models/stop-sign-model.pt --dry-run
# Watch "stop_prob" and the limiting reason in the output before the motor run.
python -m driving.drive_stop_aware --lane-model models/lane-following-model.pt \
    --stop-model models/stop-sign-model.pt --max-throttle 0.05
```
The lane model supplies steering and throttle each frame; the stop-sign classifier gates the throttle. A stop triggers after `stop_sign.debounce_frames` consecutive detections at or above `stop_sign.probability_threshold`; the car then holds for `stop_sign.hold_seconds` and resumes, ignoring further detections for `stop_sign.cooldown_seconds` so one sign is not processed twice. The HC-SR04 obstacle gate runs alongside: at or inside `obstacle.stop_cm` the throttle is cut, and up to `obstacle.slow_cm` the car creeps at `obstacle.creep_throttle`. Obstacle avoidance has the highest priority and overrides stop-sign decisions. Tune these under `stop_sign:` and `obstacle:` in `config.yaml` after inspecting the printed probabilities and distances.

### ONNX Runtime on Raspberry Pi
Export the checkpoint on the laptop, then copy both generated files to the Pi:
```bash
python -m training.export_onnx --model models/best.pt --output models/best.onnx
scp models/best.onnx models/best.json <PI_USER>@<PI_IP>:~/self-driving-car/models/
```
On the Pi:
```bash
pip install -r requirements-pi-onnx.txt
python -m driving.drive_onnx --model models/best.onnx --dry-run
```
The ONNX driver does not require PyTorch. It defaults to motor mode and requires typing `yes` at the safety prompt; `--dry-run` uses mock controls. Check ONNX Runtime compatibility with the Pi's OS, architecture, and Python version.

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
| Evaluate | `python -m training.evaluate --model models/best.pt` | Laptop |
| Visualize Preds | `python -m tools.predict_on_session data/session_... --model models/best.pt` | Laptop |
| Copy Model to Pi | `scp models/best.pt pi@<PI_IP>:~/self-driving-car/models/` | Laptop |
| Dry Run | `python -m driving.drive --model models/best.pt --dry-run` | Pi |
| Motor Test | `python -m driving.drive --model models/best.pt --max-throttle 0.05` | Pi (lifted) |
| Stop-Sign Data | `python -m recording.record_stop_sign_data` | Pi |
| Train Stop-Sign Model | `python -m training.train_stop_sign --data data/stop-sign-data` | Laptop |
| Stop-Aware Dry Run | `python -m driving.drive_stop_aware --dry-run` | Pi |
| Stop-Aware Motor Test | `python -m driving.drive_stop_aware --max-throttle 0.05` | Pi (lifted) |

---

## Safety Checklist

| Phase | Requirement |
|-------|-------------|
| Calibration | Wheels **lifted** |
| Gamepad HW test | Wheels **lifted** |
| Recording | Human driving, kill switch ready |
| Dry run | `--dry-run` flag |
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
│   ├── lane-following-model.pt
│   ├── stop-sign-model.pt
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
| Motor won't spin | Check TB6612FNG wiring/channels and throttle value in `tools.test_gamepad --hardware` |
| Pi reboots under load | Battery voltage sag / BEC issue |
| Model predicts zeros | Check `--dry-run` predictions first |
| High MAE | More data / better calibration / more epochs |

---
