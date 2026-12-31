# Self-Driving Car — Behavioral Cloning Pipeline

This project teaches a small car to drive by learning from human demonstrations. I drive the car manually while it records camera frames and my steering/throttle inputs. A neural network then learns to predict steering and throttle from the camera images.

The code is written in Python using PyTorch. It doesn't use heavy frameworks like DonkeyCar or ROS — just plain Python code I wrote to understand how everything works.

The system started as a lane-following model. I then added a stop-sign classifier so the car stops at stop signs, and later added an ultrasonic sensor so it also stops for unexpected obstacles. Each capability was added as a separate layer, so they work together without interfering with each other.

---

## System Overview

The car is built on the Waveshare AI Kit platform:

- **Raspberry Pi 4 (4–8 GB)** — Runs the AI model and control logic
- **CSI Camera (Pi Camera Module v2, HQ, or compatible CSI camera)** — Captures frames at 120+ fps via Picamera2
- **PCA9685 Steering Controller** — Drives the steering servo via PWM
- **TB6612FNG Dual Motor Driver** — Controls the rear wheels

The Raspberry Pi runs a small convolutional neural network that processes camera frames in real time, outputting steering angle and throttle commands. The system runs at 20–30 Hz on a Pi 4.

> **Safety Notice:** This vehicle lacks an electronic speed controller (ESC). The TB6612FNG H-bridge drives the motors directly with no current limiting or regenerative braking. **Always keep the drive wheels elevated during development and testing. Validate all changes with `--dry-run` before enabling motor output. Maintain a physical power disconnect within reach at all times.**

---

## System Overview

The car is built on the Waveshare AI Kit platform:

- **Raspberry Pi 4 (4–8 GB)** — Runs the AI model and control logic
- **CSI Camera (Pi Camera Module v2, HQ, or compatible CSI camera)** — Captures frames at 120+ fps via Picamera2
- **PCA9685 Steering Controller** — Drives the steering servo via PWM
- **TB6612FNG Dual Motor Driver** — Controls the rear wheels

The Raspberry Pi runs a small convolutional neural network that processes camera frames in real time, outputting steering angle and throttle commands. The system runs at 20–30 Hz on a Pi 4.

> **Safety Notice:** This vehicle lacks an electronic speed controller (ESC). The TB6612FNG H-bridge drives the motors directly with no current limiting or regenerative braking. **Always keep the drive wheels elevated during development and testing. Validate all changes with `--dry-run` before enabling motor output. Maintain a physical power disconnect within reach at all times.**

---

## System Architecture

The autonomous pipeline has three stages:

1. **Data Collection** — Manual driving records synchronized camera frames and control inputs
2. **Model Training** — Supervised learning on recorded sessions produces a steering/throttle policy
3. **Autonomous Deployment** — The trained model runs inference on the Pi, issuing control commands at 20–30 Hz

Additional perception modules (stop-sign detection, obstacle avoidance) integrate via a gating architecture that modulates throttle authority without affecting steering.

---

## Exporting to ONNX (Faster Inference on Pi)

For better inference speed on the Raspberry Pi, you can convert the PyTorch model to ONNX format, which runs via ONNX Runtime without needing PyTorch installed:

```bash
# Export on laptop/workstation
python -m training.export_onnx --model models/lane-following-model.pt --output models/lane-following-model.onnx
scp models/lane-following-model.onnx models/lane-following-model.json pi@<PI_IP>:~/self-driving-car/models/
```

On the Pi:
```bash
pip install -r requirements-pi-onnx.txt
python -m driving.drive_onnx --model models/lane-following-model.onnx --dry-run
```

ONNX Runtime is lighter than PyTorch and typically runs 2–3× faster on the Pi's CPU. However, wheel support varies by OS/architecture/Python version — test on your target hardware before committing.

---

## Hardware Requirements

### Development Host (Training)
- Python 3.9+
- PyTorch 2.0+
- CUDA-capable GPU recommended

### Target Platform (Deployment)
- **Raspberry Pi 4 Model B** (4 GB or 8 GB RAM) running Raspberry Pi OS 64-bit (Bookworm or newer)
- **Pi Camera Module v2** or **HQ Camera** (CSI interface) — used via Picamera2 at 120+ fps
- **PCA9685 Steering Controller** (I²C address 0x40, channel 0) — drives steering servo via PWM
  - PWM center/left/right values calibrated per vehicle and stored in `config.local.yaml`
- **TB6612FNG Dual Motor Driver** (I²C address 0x60, PCA9685 channels 1,2,5,6,7,0) — drives two DC motors directly
  - No ESC: the TB6612FNG H-bridge drives the two DC motors directly with no current limiting or regenerative braking
- **USB gamepad** (any HID-compliant device; tested with Xbox and Logitech controllers)
  - Button/axis mappings configured in `config.yaml` under `gamepad:`
  - Default mapping: left stick X = steering, right stick Y = throttle, A = emergency stop, Start = record, X = stop recording

**Important hardware notes:**
- No ESC: the TB6612FNG H-bridge drives the two DC motors directly — no current limiting, no regenerative braking
- Keep the drive wheels elevated during development and testing
- Use the low configured throttle cap for initial tests
- Keep a physical power disconnect within reach

---

## Development Environment Setup

### Host Machine (Training)

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux/macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Raspberry Pi Setup

Use Raspberry Pi OS 64-bit (Bookworm or newer). Install system dependencies:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip python3-opencv python3-picamera2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install numpy pillow pyyaml
```

Install a Pi-compatible PyTorch build via the official selector at https://pytorch.org/get-started/locally/. **Do not install Windows/macOS wheels on ARM.**

For the Pi Camera Module, install Picamera2:

```bash
sudo apt install -y python3-picamera2
```

**Camera verification:**
```bash
rpicam-hello --list-cameras
python -m recording.camera_test
```

---

## Step-by-Step Deployment

### 1. Configure the Pi

```bash
# On the Pi
sudo apt update
sudo apt install -y python3-venv python3-pip python3-opencv python3-picamera2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install numpy pillow pyyaml
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Enable the camera via `sudo raspi-config` (Interface Options → Camera → Enable) if not already active. Validate:

```bash
rpicam-hello --list-cameras
python -m recording.camera_test
```

### 2. Calibrate Steering

The PCA9685 servo driver requires PWM calibration for center, left-extreme, and right-extreme positions:

```bash
python -m tools.calibrate_pwm
```

Follow the interactive prompts. Calibration values persist to `config.local.yaml`.

### 3. Configure Gamepad

Most HID-compliant USB gamepads are supported. Validate mapping:

```bash
python -m tools.test_gamepad
```

If axis/button mappings are off, use the web calibrator:

```bash
python -m tools.calibrate_web
```

Apply the generated configuration to `config.local.yaml`.

### 4. Record Your Driving

**Just record (no motors):**
```bash
python -m recording.record --dry-run
```

**Drive and record (motors on):**
```bash
python -m recording.record
```

Press **Start** on the gamepad to start recording. Press **X** to stop and save. Each press of the capture buttons saves one frame.

**Want to go slower?** Add `--max-throttle 0.2` to cap the speed.

The car won't move until you move a stick — it's safe by default. Emergency stop (button A) kills the throttle and centers the steering.

### 5. Copy Recordings to Your Laptop

```bash
# From your laptop
scp -r pi@<PI_IP>:~/self-driving-car/data/ ~/self-driving-car/data/
```

### 6. Split and Train

Partition sessions into training/validation splits:
```bash
python -m training.prepare_data --data data --output data/splits.json
```

Train the lane-following policy:
```bash
python -m training.train --data data --splits data/splits.json --epochs 30 --batch-size 32
```

Monitor validation loss; the best checkpoint saves to `models/lane-following-model.pt` with history in `models/history.json`.

### Stop-Sign Classifier

Collect a balanced dataset:
```bash
python -m recording.record_stop_sign_data
```
Press **Y** when a stop sign is visible, **B** when not. Aim for several hundred images per class.

Train the binary classifier:
```bash
python -m training.train_stop_sign --data data/stop-sign-data --epochs 20
```
Outputs `models/stop-sign-model.pt` with training history in `models/stop-sign-history.json`. Watch validation accuracy.

### Deploy Models to Pi

```bash
scp models/lane-following-model.pt models/stop-sign-model.pt pi@<PI_IP>:~/self-driving-car/models/
```

---

## Autonomous Operation

### Lane Following Only
```bash
# Dry run (no motor output)
python -m driving.drive --model models/lane-following-model.pt --dry-run

# Live operation — wheels lifted initially!
python -m driving.drive --model models/lane-following-model.pt --max-throttle 0.05
```

### Stop-Sign Awareness
```bash
# Dry run
python -m driving.drive_stop_aware --dry-run

# Live
python -m driving.drive_stop_aware --max-throttle 0.05
```

Behavior: The vehicle stops at detected stop signs, pauses for a configured hold time, then resumes. A cooldown period prevents the same sign from re-triggering.

### Obstacle Avoidance (Optional)

Wire an HC-SR04 ultrasonic sensor:
- VCC → 5V, GND → GND
- TRIG → GPIO 23
- ECHO → GPIO 24 (via 1kΩ/2kΩ voltage divider!)

Enable in `config.local.yaml`:
```yaml
obstacle:
  enabled: true
```

Then run the same command — the car will also stop for unexpected obstacles.

## Architecture

The autonomous pipeline processes each frame through this pipeline:

```
                    ┌────────────────────────────────┐
                    │         PERCEPTION             │
                    │                                │
   Camera ─────────►│  Lane Model (steering+speed)   │
   (CSI/USB)        │  Stop-Sign Model (probability) │
  Distance Sensor-─►│  Distance Sensor (cm)          │
   (GPIO)           └────────────────────────────────┘
                       │                            │
                       ▼                            │
              ┌──────────────────────┐              │
              │   Sensor Data        │              │
              │  (stop_prob, dist_cm)│              │
              └──────────┬───────────┘              │
                         │  sent to each gate        │
                         ▼                          ▼
        ┌─────────────────────────────────────────────────┐
        │                    GATES                        │
        │                                                 │
        │  Stop-Sign Gate         Obstacle Gate (optional)│
        │  wait → hold →          distance zones          │
        │  cooldown timer         from sensor             │
        │                                                 │
        │  each returns (reason, speed limit) or None     │
        └───────────────────────┬─────────────────────────┘
                                │
                                ▼
                  ┌──────────────────────────┐
                  │      Speed Limiter       │
                  │ lowest limit wins; gates │
                  │  can only LOWER the      │
                  │  lane model's speed      │
                  └────────────┬─────────────┘
                               │ final steering + limited speed
                               ▼
                  ┌──────────────────────────┐
                  │     ControlWatchdog      │── control loop stalls ──► car.stop()
                  └────────────┬─────────────┘     for some reason
                               ▼
                        ┌────────────┐
                        │  CarAdapter│  steering servo + motors
                        └────────────┘
```

---

## System Behavior

### Per-Frame Execution Pipeline

1. **Capture** — Acquire camera frame
2. **Lane Inference** — CNN predicts (steering, throttle)
3. **Stop-Sign Inference** — Binary classifier outputs stop probability
4. **Rangefinder Read** — HC-SR04 reports distance (if enabled)
5. **Gating** — Throttle = min(lane_throttle, stop_gate_cap, obstacle_gate_cap)
6. **Actuate** — Steering servo + motor driver receive commands

**Key invariants:**
- Steering always comes from the lane model
- Throttle is the minimum of all active gates (lane, stop-sign, obstacle)
- A missing sensor reading never triggers a stop
- Watchdog timer halts motors if the control loop stalls


---

## Results

**Step 1 — Lane following.** I trained a model by driving the car manually. It learned to steer and throttle on its own:

![Lane-following autonomous driving](assets/lane-following.gif)

**Step 2 — Stop-sign awareness.** I added a stop-sign classifier. The car now stops at stop signs, waits a moment, then keeps going:

![Stop-sign aware autonomous driving](assets/stop-sign.gif)

**Step 3 — Obstacle detection (incremental update).** I added an ultrasonic sensor. The car now also stops for unexpected obstacles — not just stop signs.

```bash
python -m driving.drive_stop_aware
```

(Requires `obstacle.enabled: true` in `config.local.yaml`; defaults to `false` so an unwired sensor never stops the car.)

---

### Key Parameters in Config File

```yaml
car:
  max_steering: 0.65    # Steering range (normalized, maps to PWM range)
  max_throttle: 0.5     # Maximum throttle (0.5 = 50% duty cycle)

stop_sign:
  probability_threshold: 0.5    # Classification threshold
  debounce_frames: 3            # Consecutive frames required
  hold_seconds: 2.0             # Stop duration
  cooldown_seconds: 3.0         # Re-detection lockout

obstacle:
  enabled: false
  trig_pin: 23
  echo_pin: 24
  stop_cm: 40
  slow_cm: 80
  creep_throttle: 0.02
```

Store vehicle-specific calibration (PWM centers, limits) in `config.local.yaml`—it overrides `config.yaml` automatically and is excluded from version control.

---

## Troubleshooting

| Symptom | Diagnosis |
|---------|-----------|
| Vehicle immobile | Verify `--dry-run` is absent; confirm wheels elevated; check emergency stop |
| Reversed steering | Swap `steering_left_pwm` / `steering_right_pwm` in config |
| Persistent drift | Recalibrate steering center PWM |
| Lane departure | Augment training data for problematic segments; retrain |
| Missed stop signs | Lower `probability_threshold`; expand stop-sign dataset |
| Erratic obstacle behavior | Verify ECHO voltage divider; check for wiring faults |

---

## Design Philosophy

Most autonomous vehicle stacks are monolithic and opaque. This project prioritizes **transparency over feature breadth** — every module is independently inspectable, the control logic is explicit, and the entire stack fits in a few thousand lines of readable Python.

The gate-based architecture makes extension trivial: to add traffic-light recognition, lane-change logic, or speed-limit compliance, simply implement a new gate that consumes `PerceptionSnapshot` and emits a throttle cap. The arbitration logic remains unchanged.

---

## Key Files

```
recording/record.py                 # Teleoperation data collection
recording/record_stop_sign_data.py  # Stop-sign dataset capture
training/train.py                   # Lane-following model training
training/train_stop_sign.py         # Stop-sign classifier training
driving/drive.py                    # Lane-following inference
driving/drive_stop_aware.py         # Multi-gate autonomous loop
driving/drive_onnx.py               # ONNX Runtime inference
driving/gates.py                    # Throttle arbitration logic
car/car_adapter.py                  # Hardware abstraction layer
config.yaml                         # Committed defaults
config.local.yaml                   # Per-vehicle calibration (gitignored)
```



