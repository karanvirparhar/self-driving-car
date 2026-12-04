# Self-Driving Car — Behavioral Cloning Pipeline

This is an independent Python/PyTorch workflow. It does **not** use DonkeyCar.

## Hardware
Target hardware is the Waveshare PiRacer AI Kit (Raspberry Pi + CSI camera, PCA9685 steering output, and onboard TB6612FNG dual-motor H-bridge). The adapter uses the `robot-hat` PCA9685 API for those boards; it is specific to this kit's addresses and motor channels.

## Important hardware note
The project deliberately ships with a **mock hardware adapter** for safe development. The `robot-hat` library must be installed and the steering calibration checked with `python -m tools.calibrate_pwm` before enabling motors. The Waveshare kit has no ESC: its two DC motors are driven by the onboard TB6612FNG H-bridge. Keep the drive wheels lifted during initial hardware tests, use the low configured throttle cap, and keep a physical way to disconnect power.

## Workflow
1. Install and test the project on Windows (training/data tools).
2. Set up Raspberry Pi OS 64-bit on the Pi and confirm SSH/camera.
3. Install `robot-hat` and calibrate/implement `car/car_adapter.py`.
4. Record manual driving sessions using `recording/record.py`.
5. Copy sessions to the Windows laptop.
6. Validate/split data, train with `training/train.py`, inspect with `training/evaluate.py`.
7. Copy `models/best.pt` and its config to the Pi.
8. Test inference first with `--dry-run`; only enable motors after the hardware adapter and safety checks are verified.

## ONNX Runtime on Raspberry Pi
Export the trained checkpoint on the laptop, then copy both generated files (`.onnx` and `.json`) to the Pi:
```bash
python -m training.export_onnx --checkpoint models/best.pt --output models/best.onnx
scp models/best.onnx models/best.json pi@<PI_IP>:~/self-driving-car/models/
```
On the Pi, install the optional ONNX Runtime dependency after the base Pi requirements:
```bash
pip install -r requirements-pi-onnx.txt
python -m driving.drive_onnx models/best.onnx --dry-run
```
Motor control is opt-in with `--enable-motors` and requires typing `yes` at the safety prompt. Keep the wheels lifted for initial tests. ONNX Runtime wheel support depends on the Pi OS, architecture, and Python version; verify installation on the Pi.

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
Start recording directly with:
```bash
python -m recording.record --drive
# Or choose an output folder:
python -m recording.record --drive --output data/session_001
```
Press gamepad **Start** to begin saving frames and labels; press **X** to stop and save. On the default Xbox mapping, Start is button 7 and X is button 2; configure `gamepad.record_start_button` and `gamepad.record_stop_button` in `config.local.yaml` for another controller. Motor and steering hardware stay inactive until a control moves from its startup position. `--drive` enables manual motor control; keep the area clear, test with wheels lifted first, and keep power disconnect accessible. A watchdog stops the car if control updates stall. Without `--drive`, recording collects labels only.

The alternative [gamepad launcher](#gamepad-launcher-alternative) lets you choose recording or autonomous driving from one menu.

If the camera is mounted upside down, add `camera: { rotate_180: true }` to `config.local.yaml`. This rotates frames for recording and inference. Keep training images in the same orientation; rotate or recollect older upside-down recordings before combining them with corrected sessions.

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
python -m driving.drive --model models/best.pt --dry-run
```
The current drive script is dry-run by default. Motor output requires `--enable-motors` and a verified `car/car_adapter.py`. A local command watchdog stops the car if inference/control updates stop.
Check the printed cycle time in dry-run first; with motors enabled, an independent watchdog stops the car if a control update takes longer than the configured timeout.

For an initial low-throttle motor test, keep the wheels lifted:
```bash
python -m driving.drive --model models/best.pt --enable-motors --max-throttle 0.05
```

### Gamepad launcher alternative
Instead of starting the scripts directly, launch the menu:
```bash
python -m tools.gamepad_launcher
```
Press **B** for manual recording (`recording.record --drive`) or **A** for autonomous driving with `models/best.pt` and a 0.05 throttle cap. Default Xbox button indexes are B=1 and A=0; configure `gamepad.menu_record_button` / `gamepad.menu_drive_button` in `config.local.yaml` if needed. Keep wheels lifted for initial motor tests.

To auto-start the launcher on a headless Pi, install [`gamepad-launcher.service`](./tools/gamepad-launcher.service) from the project root:
```bash
mkdir -p ~/.config/systemd/user
cp tools/gamepad-launcher.service ~/.config/systemd/user/
```
If the project is not at `/home/karan/self-driving-car`, edit `WorkingDirectory` and `ExecStart` in the copied unit. Then enable it:
```bash
systemctl --user daemon-reload
sudo loginctl enable-linger karan
systemctl --user enable --now gamepad-launcher.service
```
View logs with `journalctl --user -u gamepad-launcher.service -f`. Stop temporarily with `systemctl --user stop gamepad-launcher.service`; stop and disable auto-start with `systemctl --user disable --now gamepad-launcher.service`.

## Design limitations / next improvements
This is a safe, deliberately conservative starter, not a finished autonomous vehicle. Add a physical emergency stop, obstacle detection, session-level data review, and extensive low-speed testing before autonomous operation. Behavioral cloning can fail on situations absent from training data.
