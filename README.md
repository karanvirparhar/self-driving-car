# Self-Driving Car — Behavioral Cloning Pipeline

Python/PyTorch pipeline for training and autonomouly driving an assesmbled Waveshare car. 

## Hardware
Target hardware is the Waveshare car kit (Raspberry Pi + CSI camera, PCA9685 steering output, and onboard TB6612FNG dual-motor H-bridge). The adapter uses the `robot-hat` PCA9685 API for those boards; it is specific to this kit's addresses and motor channels.

## Important hardware note
The project containes a mock hardware adapter for safe development. The `robot-hat` library must be installed and the steering calibration checked with `python -m tools.calibrate_pwm` before enabling motors. The Waveshare kit has no ESC: its two DC motors are driven by the onboard TB6612FNG H-bridge. Keep the drive wheels lifted during initial hardware tests, use the low configured throttle cap, and keep a physical way to disconnect power.

## Workflow
1. Install and test the project on a laptop or PC (training/data tools).
2. Set up Raspberry Pi OS 64-bit on the Pi and confirm SSH/camera.
3. Install `robot-hat` and calibrate/implement `car/car_adapter.py`.
4. Record manual driving sessions using `recording/record.py`.
5. Copy sessions to your laptop or PC.
6. Validate/split data, train with `training/train.py`, inspect with `training/evaluate.py`.
7. Copy `models/lane-following-model.pt` and `models/stop-sign-model.pt` to the Pi.
8. Test inference first with `--dry-run` in any driving script; motor mode is the default, so verify the hardware adapter and safety checks before running without it.

## ONNX Runtime on Raspberry Pi
Export the trained checkpoint on your laptop or PC, then copy both generated files (`.onnx` and `.json`) to the Pi:
```bash
python -m training.export_onnx --model models/lane-following-model.pt --output models/lane-following-model.onnx
scp models/lane-following-model.onnx models/lane-following-model.json pi@<PI_IP>:~/self-driving-car/models/
```
On the Pi, install the optional ONNX Runtime dependency after the base Pi requirements:
```bash
pip install -r requirements-pi-onnx.txt
python -m driving.drive_onnx --model models/lane-following-model.onnx --dry-run
```
Motors are enabled by default; use `--dry-run` for mock controls. Keep the wheels lifted for initial tests. ONNX Runtime wheel support depends on the Pi OS, architecture, and Python version; verify installation on the Pi.

## Laptop or PC setup

The training and data tools can be used on a laptop or PC; this Windows/PowerShell example is for Windows users. For other operating systems, create and activate a Python virtual environment using that platform's commands, then install compatible project dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Raspberry Pi setup
Use Raspberry Pi OS 64-bit. Install system camera packages as appropriate for your OS:
```bash
sudo apt update
sudo apt install -y python3-venv python3-pip python3-opencv
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install numpy pillow pyyaml
```
Install a PyTorch build compatible with your Pi OS/Python version using the current official PyTorch installation selector. A Windows wheel will not work on ARM.

For the Pi camera, install/verify Picamera2 using the Raspberry Pi OS packages if available:
```bash
sudo apt install -y python3-picamera2
```

## Camera check
```bash
rpicam-hello --list-cameras
```
Then:
```bash
python -m recording.camera_test
```

## Record
Start recording directly with (motors are enabled by default):
```bash
python -m recording.record
# Or choose an output folder:
python -m recording.record --output data/session_001
# Labels only, without motor control:
python -m recording.record --dry-run
# Cap this session's throttle below car.max_throttle:
python -m recording.record --max-throttle 0.2
```
Press gamepad **Start** to begin saving frames and labels; press **X** to stop and save. On the default Xbox mapping, Start is button 7 and X is button 2; configure `gamepad.record_start_button` and `gamepad.record_stop_button` in `config.local.yaml` for another controller. Motor and steering hardware stay inactive until a control moves from its startup position. Keep the area clear, test with wheels lifted first, and keep power disconnect accessible. A watchdog stops the car if control updates stall. Gamepad driving steers like an RC toy car: the wheels follow the stick and spring back to straight on release. `--max-throttle` can only lower the throttle below the configured `car.max_throttle`. With `--dry-run`, recording collects labels only.

If the camera is mounted upside down, add `camera: { rotate_180: true }` to `config.local.yaml`. This rotates frames for recording and inference. Keep training images in the same orientation; rotate or recollect older upside-down recordings before combining them with corrected sessions.

Keyboard:
- arrows / WASD: steering and throttle requests
- space: stop
- q: quit

**Do not use the recorder to move the car until `car/car_adapter.py` has been calibrated and bench-tested.**

## Dataset
Each session contains:
- `frames/000000001.jpg`, ...
- `labels.csv` with `frame,steering,throttle`

Steering and throttle labels are normalized to [-1, 1]. Confirm and calibrate the adapter mapping before collecting training data.

Throttle and steering are each capped by a single config value: `car.max_throttle` (default 0.5) and `car.max_steering` (default 0.65) in `config.yaml` — manual recording, autonomous driving, and hardware tests all use them. `--max-throttle` on the driving and recording scripts can only lower the throttle below the configured cap for one run, never raise it. The absolute ceilings — `MAX_THROTTLE_CEILING = 0.5` and `MAX_STEERING_CEILING = 1.0` — live in `config.py` and validate every configured and requested value; raise them only deliberately, after testing shows the car is trustworthy at higher speeds.

Capture images for a stop-sign classifier with (motors enabled by default for positioning; `--dry-run` captures images only; `--max-throttle` caps the session like in `recording/record.py`):
```bash
python -m recording.record_stop_sign_data
```
Images are saved under `data/stop-sign-data/stop` and `data/stop-sign-data/no-stop`. Press the configured stop-sign or no-stop gamepad button to save one image; release before capturing another. The default button indices are 3 for stop and 1 for no-stop, configurable with `gamepad.stop_sign_button` and `gamepad.no_stop_sign_button`. The gamepad steers and drives the car (wheels follow the stick and spring back to straight on release; emergency stop straightens and stops) so you can position it, then press a capture button to save the current view; motor control uses the same watchdog and safety limits as `recording/record.py`, and motors activate only when you move a control.

Validate and split by session:
```bash
python -m training.prepare_data --data data --output data/splits.json
```

## Train
```bash
python -m training.train --data data --splits data/splits.json --epochs 30 --batch-size 32
```

Evaluate:
```bash
python -m training.evaluate --data data --splits data/splits.json --model models/lane-following-model.pt
```

## Stop-sign classifier
Train the stop/no-stop classifier on the images captured with `recording/record_stop_sign_data`:
```bash
python -m training.train_stop_sign --data data/stop-sign-data --epochs 20
```
Images are split randomly (default 20% validation, fixed seed). The best checkpoint is saved to `models/stop-sign-model.pt` with per-epoch history in `models/stop-sign-history.json`; watch validation accuracy there. The classifier is a binary CNN (`training/model.py: StopSignCNN`) trained with `BCEWithLogitsLoss`; the threshold used while driving is configured separately (see below), so pick the threshold after inspecting validation results.

## Stop-sign-aware driving
Autonomous mode that stops the car at stop signs and then resumes (motors enabled by default; use `--dry-run` to preview predictions without moving the car):
```bash
python -m driving.drive_stop_aware --lane-model models/lane-following-model.pt --stop-model models/stop-sign-model.pt
```
The lane-following model sets steering and throttle each frame; the stop-sign classifier gates the throttle. When the classifier reports a stop sign for `stop_sign.debounce_frames` consecutive frames (probability ≥ `stop_sign.probability_threshold`), the car stops, holds for `stop_sign.hold_seconds`, then resumes; a `stop_sign.cooldown_seconds` cooldown prevents the same sign from re-triggering the stop. Behavior parameters live under `stop_sign:` in `config.yaml`, and `--max-throttle` (default 0.40) can lower the session's cap further. The same watchdog and safety rules as `driving/drive.py` apply.

### Rollout in increments
1. **Stop signs only (no obstacle sensor):** collect data, train `models/stop-sign-model.pt`, and drive with `obstacle.enabled: false` in `config.local.yaml`. The obstacle gate is left out entirely, so an unwired sensor can never produce phantom stops; dry runs and motor runs work unchanged.
2. **Add the sensor:** wire the HC-SR04 (below), set `obstacle.enabled: true`, verify the printed `dist=...cm` with the wheels lifted, then test the stop/creep zones in free space.

## Obstacle collision avoidance
The same orchestrator (`driving/drive_stop_aware.py`) caps the throttle from an HC-SR04 ultrasonic rangefinder mounted on the front: at or inside `obstacle.stop_cm` the throttle is cut to zero; between `stop_cm` and `obstacle.slow_cm` the car creeps at `obstacle.creep_throttle`; beyond that the lane model's throttle is used unchanged. The obstacle gate is listed last so it outranks the stop-sign gate when both want the same throttle. A missing reading is never treated as an obstacle. Set `obstacle.enabled: false` in `config.local.yaml` until the sensor is wired.

Wire the sensor (BCM pins configurable under `obstacle:` in `config.yaml`):
- VCC → 5V, GND → GND
- TRIG → GPIO `obstacle.trig_pin` (default 23)
- ECHO → GPIO `obstacle.echo_pin` (default 24; the ECHO line is 5V — use a voltage divider (e.g. 1kΩ/2kΩ) to protect the 3.3V Pi pin)

The sensor is only opened in motor mode on a Raspberry Pi (RPi.GPIO); `--dry-run` uses a mock distance sensor.

## Architecture

`driving/drive_stop_aware.py` runs this loop several times per second:

```
                    ┌──────────────────────────────┐
                    │           PERCEPTION         │
                    │                              │
   Camera ────────► │  Lane CNN (steering+throttle │──┐
   (CSI/USB)        │  Stop-sign CNN (stop prob)   │  │
   HC-SR04 ───────► │  Rangefinder (distance_cm)   │  │
   (GPIO)           └──────────────────────────────┘  │
                        │                             │
                        ▼                             │
              ┌──────────────────────┐                │
              │   PerceptionSnapshot │                │
              │  (stop_prob, dist_cm)│                │
              └──────────┬───────────┘                │
                         │  handed to every gate      │
                         ▼                            ▼
        ┌─────────────────────────────────────────────────┐
        │                    GATES                        │
        │                                                 │
        │  StopSignGate          ObstacleGate (optional)  │
        │  debounce → hold →    stop_cm / slow_cm zones   │
        │  cooldown state machine  from rangefinder       │
        │                                                 │
        │  each returns (reason, throttle_cap) or None    │
        └───────────────────────┬─────────────────────────┘
                                │
                                ▼
                  ┌──────────────────────────┐
                  │      limit_throttle      │
                  │  lowest cap wins; gates  │
                  │  can only REDUCE the     │
                  │  lane model's throttle   │
                  └────────────┬─────────────┘
                               │ final steering + throttled throttle
                               ▼
                  ┌──────────────────────────┐
                  │     ControlWatchdog      │── stalls ──► car.stop()
                  │  (motors enabled only)   │
                  └────────────┬─────────────┘
                               ▼
                        ┌────────────┐
                        │  CarAdapter│  steering servo + motors
                        └────────────┘
```

Key properties:
- **Steering always comes from the lane model.** Gates only limit the throttle; they never steer.
- **Gates can only slow the car down**, never speed it up.
- **A missing sensor reading is never an obstacle**, and with `obstacle.enabled: false` the obstacle gate is not constructed at all.
- **The watchdog is independent of everything above it** — if perception or gating stalls or crashes, the car stops.

## Extending the orchestrator
Perception results are collected into a `PerceptionSnapshot` (`driving/gates.py`) each cycle. Each capability implements a gate — `update(snapshot) -> (reason, throttle_cap)` or `None` — and `limit_throttle` keeps the lowest cap, so gates can only ever reduce the lane model's throttle. Gates are listed in increasing precedence; the later gate wins ties. Steering always comes from the lane model. To add a new capability (traffic lights, ...): add its perception output to `PerceptionSnapshot`, implement a gate, and register it in `driving/drive_stop_aware.main()`.

## Autonomous driving
Motors are enabled by default; use `--dry-run` to print predictions without moving the car. A verified `car/car_adapter.py` and a local command watchdog stop the car if inference/control updates stall.
Check the printed cycle time in dry-run first; in motor mode, an independent watchdog stops the car if a control update takes longer than the configured timeout.
```bash
# Dry run first:
python -m driving.drive --model models/lane-following-model.pt --dry-run

# Motor test (keep the wheels lifted for the first run):
python -m driving.drive --model models/lane-following-model.pt 
```

To also stop at stop signs, run the same model through `driving/drive_stop_aware.py` instead:
```bash
python -m driving.drive_stop_aware 
```

## Results

**Step 1 — Lane following.** As a first step, I trained a behavioral-cloning model trained on manual driving sessions that steers and throttles the car around the track on its own:

![Lane-following autonomous driving](assets/lane-following.gif)

**Step 2 — Stop-sign awareness.** Next, I added a stop-sign classifier that works along side the lane-following model. The orchestrator's gates cut the throttle when a stop-sign is detected, hold it for a moment, and then resumes, so the car stops at the sign and drives on:

![Stop-sign aware autonomous driving](assets/stop-sign.gif)

**Step 3 — Obstacle detection (incremental update).** Building on the stop-sign behavior, I added an HC-SR04 ultrasonic rangefinder. With the sensor wired (TRIG→GPIO23, ECHO→GPIO24 via 1k/2k divider) and `obstacle.enabled: true` in `config.local.yaml`, the orchestrator's obstacle gate now also cuts throttle at 40cm, creeps at 80cm, and overrides both the lane model and stop-sign gate — so the car stops for unexpected obstacles in addition to stop signs:

```bash
python -m driving.drive_stop_aware
```

(Requires `obstacle.enabled: true` in `config.local.yaml`; defaults to `false` so an unwired sensor never stops the car.)
