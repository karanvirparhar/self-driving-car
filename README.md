# Self-Driving Car — Behavioral Cloning Pipeline

This is an independent Python/PyTorch workflow. It does **not** use DonkeyCar.

## Hardware
Tested with Raspberry Pi + CSI camera + PCA9685 servo driver (Robot HAT or compatible).
Uses `robot-hat` library for hardware control. Adapter in `car/car_adapter.py` works with any hardware exposing steering/throttle via PWM.

## Important hardware note
The project deliberately ships with a **mock hardware adapter** for safe development. The `robot-hat` library must be installed and `car/car_adapter.py` calibrated for your specific car before enabling motors. Do not guess motor or servo commands. Keep the car's drive wheels lifted during initial hardware tests, use low throttle, and keep a physical way to disconnect power.

## Workflow
1. Install and test the project on Windows (training/data tools).
2. Set up Raspberry Pi OS 64-bit on the Pi and confirm SSH/camera.
3. Install `robot-hat` and calibrate/implement `car/car_adapter.py`.
4. Record manual driving sessions using `recording/record.py`.
5. Copy sessions to the Windows laptop.
6. Validate/split data, train with `training/train.py`, inspect with `training/evaluate.py`.
7. Copy `models/best.pt` and its config to the Pi.
8. Test inference first with `--dry-run`; only enable motors after the hardware adapter and safety checks are verified.

## Windows setup (PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-windows.txt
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
Install a PyTorch build compatible with your Pi OS/Python version using the current official PyTorch installation selector. Do not assume the Windows wheel works on ARM.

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
The included recorder uses keyboard control as a starter interface. It records only when a real hardware adapter is configured; the mock adapter refuses motor operation. The initial version is designed to test the camera/data format, not drive the car. Use `--camera opencv` only if your camera is exposed as a V4L2 device. For the Pi CSI camera use `--camera picamera2`.

Example:
```bash
python -m recording.record --camera picamera2 --output data/session_001
```
Keyboard:
- arrows / WASD: steering and throttle requests
- space: stop
- q: quit

**Do not use the recorder to move the car until `car/car_adapter.py` has been calibrated and bench-tested.**

## Dataset
Each session contains:
- `frames/000000001.jpg`, ...
- `labels.csv` with `timestamp_ns,frame,steering,throttle,session`

Steering and throttle labels are normalized to [-1, 1]. Confirm and calibrate the adapter mapping before collecting training data.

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
python -m training.evaluate --data data --splits data/splits.json --checkpoint models/best.pt
```

## Autonomous dry run
```bash
python -m driving.drive --checkpoint models/best.pt --camera picamera2 --dry-run
```
The current drive script is dry-run by default. Motor output requires `--enable-motors` and a verified `car/car_adapter.py`. A local command watchdog stops the car if inference/control updates stop.

## Design limitations / next improvements
This is a safe, deliberately conservative starter, not a finished autonomous vehicle. Add a physical emergency stop, obstacle detection, robust gamepad support, steering calibration, session-level data review, and extensive low-speed testing before autonomous operation. Behavioral cloning can fail on situations absent from training data.
