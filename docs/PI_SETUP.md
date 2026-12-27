# Raspberry Pi Setup Guide for the Waveshare Car Kit

## Hardware Overview

This project is configured for the **Waveshare car kit with Raspberry Pi 4B (3 GB RAM)**. Its steering and drive systems are controlled by onboard PWM and motor-driver boards; it does not use an ESC.

| Component | Details |
|-----------|---------|
| Computer | Raspberry Pi 4B, 3 GB RAM |
| Steering | Front steering servo controlled by a PCA9685 at I2C address `0x40`, channel 0 |
| Drive | Two DC drive motors controlled by the onboard TB6612FNG dual H-bridge, through a PCA9685 at I2C address `0x60` |
| Motor control channels | Left: IN1=5, IN2=6, PWM=7; right: IN1=1, IN2=2, PWM=0 |
| Camera | Raspberry Pi CSI camera connected by ribbon cable |
| Gamepad | Bluetooth or USB gamepad used for calibration, recording, and manual control |

The PCA9685 addresses and motor channels match the defaults in `config.yaml`. Steering PWM calibration and controller mappings can vary by car and gamepad; keep those per-device values in `config.local.yaml`. Lift the drive wheels for initial hardware tests and keep a physical way to disconnect power.

## Hardware Setup Sequence
1. **Flash SD card** on laptop (Raspberry Pi Imager)
2. **Insert SD card** into Pi's slot (metal contacts facing board)
3. **Connect power** to Pi (USB-C)
4. **Wait 30–60 seconds** for boot + WiFi connection
5. **SSH from laptop**: `ssh pi@raspberrypi.local` (or IP from router)

---

## 1. Flash Raspberry Pi OS (64-bit)
1. Download **Raspberry Pi Imager** on your laptop
2. Choose device: your Pi model
3. Choose OS: **Raspberry Pi OS (64-bit)** — *not* "Lite", not "Legacy", not SunFounder's image
4. Click gear icon (⚙️) → Advanced options:
   - ✅ Enable SSH (use password authentication)
   - ✅ Set username: `pi` (or your choice)
   - ✅ Set password
   - ✅ Configure wireless LAN (your WiFi SSID + password)
   - ✅ Set locale/timezone
5. Write to SD card

> **Why standard OS?** SunFounder's `robot-hat` library installs cleanly on standard Raspberry Pi OS via pip. Using their pre-built image adds unnecessary bloat and makes debugging harder.

---

## 2. First Boot — SSH In
```bash
# Find Pi IP (from router or)
ssh pi@raspberrypi.local
# or
ssh pi@<IP_ADDRESS>
```

---

## 3. System Packages
```bash
sudo apt update
sudo apt install -y \
    python3-venv \
    python3-pip \
    python3-opencv \
    python3-picamera2 \
    git \
    vim \
    i2c-tools \
    python3-smbus
```

### Enable I2C (required for PCA9685 servo driver)
```bash
sudo raspi-config nonint do_i2c 0
sudo reboot
# After reboot, verify:
i2cdetect -y 1
# Should show device at 0x40 (PCA9685)
```

---

## 4. Python Virtual Environment (with system packages)
```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

# Verify Picamera2 is accessible
python3 -c "from picamera2 import Picamera2; print('Picamera2 OK')"
```

---

## 5. Python Dependencies
```bash
pip install --upgrade pip
pip install numpy pillow pyyaml
# Note: PyTorch installed separately (see step 7)
```

---

## 5b. Install SunFounder robot-hat Library
```bash
pip install robot-hat
# Verify:
python3 -c "from robot_hat import PWM, Pin; print('robot-hat OK')"
```

> **Alternative:** If `robot-hat` not on PyPI, install from source:
> ```bash
> pip install git+https://github.com/sunfounder/robot-hat.git
> ```

---

## 6. Enable Camera (if not auto-detected)
```bash
# Check config.txt
grep camera_auto_detect /boot/firmware/config.txt

# If missing, add it:
echo "camera_auto_detect=1" | sudo tee -a /boot/firmware/config.txt
sudo reboot
```

---

## 7. Verify Camera Hardware
```bash
rpicam-hello --list-cameras
```
Expected:
```
Available cameras:
0: imx708 [4056x3044] (/base/soc/i2c0mux/i2c@1/imx708@1a)
```

---

## 8. Clone Project
```bash
cd ~
git clone <YOUR_REPO_URL> self-driving-car
cd self-driving-car
source .venv/bin/activate
```

---

## 9. Verify PyTorch (ARM64 build)
PyTorch is included in `requirements-pi.txt`. Check that it imports in the project environment:
```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.version.cuda)"
```
Use a CPU-only PyTorch build compatible with the Pi's OS, Python version, and CPU. If the installed build is incompatible, reinstall using the current ARM64 CPU instructions from pytorch.org. The PyTorch `driving.drive` script does not require `torchvision`; install `torchvision` on the laptop for training and evaluation tools.

Run a model forward-pass check before enabling motors:
```bash
python - <<'PY'
import torch
from training.model import DrivingCNN
with torch.inference_mode():
    print(DrivingCNN().eval()(torch.zeros(1, 3, 120, 160)))
PY
```

---

## 10. Run Camera Test
```bash
cd ~/self-driving-car
source .venv/bin/activate
python -m recording.camera_test --camera picamera2
```

**Success output:**
```
Saved camera-test.jpg (240, 320, 3)
```

---

## 11. View Test Image
```bash
# Option A: Copy to laptop
scp pi@<PI_IP>:~/self-driving-car/camera-test.jpg ~/Downloads/

# Option B: If Pi has display
python3 -c "from PIL import Image; Image.open('camera-test.jpg').show()"
```

---

## 12. Record First Session (Mock Mode)
```bash
python -m recording.record --camera picamera2 --output data/session_001 --mock
```
Controls: **Arrows/WASD** = steer/throttle, **Space** = stop, **Q** = quit

---

## 13. View Recorded Session
```bash
python -m tools.view_session data/session_001
```

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: picamera2` | Recreate venv with `--system-site-packages` |
| `Could not open camera` | Check ribbon cable, `camera_auto_detect=1`, reboot |
| `Permission denied /dev/video0` | `sudo usermod -a -G video $USER && sudo reboot` |
| `torch not found` | Install PyTorch CPU build from pytorch.org |
| `torchvision` missing while running `driving.drive` | Update the project; autonomous inference no longer needs `torchvision` |
| `Illegal instruction` after camera starts | This is a native-library/CPU compatibility failure, not a camera error. Keep wheels lifted and power disconnected; test a standalone PyTorch model forward pass. If it also crashes, use a PyTorch build compatible with the Pi's OS/Python/ARM CPU, or export on the laptop and try the documented ONNX Runtime driver. |
| `pygame not found` | `pip install pygame` (needed for recording) |

---

## Quick Command Reference
```bash
# Daily workflow
ssh pi@<PI_IP>
cd ~/self-driving-car
source .venv/bin/activate

# Camera test
python -m recording.camera_test --camera picamera2

# Record (mock)
python -m recording.record --camera picamera2 --output data/session_XXX --mock

# View session
python -m tools.view_session data/session_XXX
```

---

## Next Steps After Camera Test
1. Record 2-3 mock sessions (`session_001`, `session_002`, ...)
2. Copy `data/` folder to laptop for training
3. On laptop: run `python -m training.prepare_data --data data`
4. Train: `python -m training.train --data data --splits data/splits.json --epochs 30`
5. Evaluate: `python -m training.evaluate --data data --splits data/splits.json --model models/best.pt`
6. Copy `models/best.pt` back to Pi
7. **Calibrate & verify `car/car_adapter.py`** for the Waveshare car kit (see below)
8. Test autonomous (no motors): `python -m driving.drive --model models/best.pt --dry-run`
9. Motor test (wheels lifted): `python -m driving.drive --model models/best.pt --max-throttle 0.05`

---

## 7. Calibrate the car and gamepad

Pair the gamepad using Raspberry Pi OS Bluetooth settings or `bluetoothctl`. Then run the project's calibration page:

```bash
cd ~/self-driving-car
source .venv/bin/activate
python -m tools.calibrate_pwm
```

The service listens only on `127.0.0.1:8760`. To open it from your laptop, keep this SSH tunnel open:

```bash
ssh -L 8760:127.0.0.1:8760 pi@<PI_IP>
```

Open `http://127.0.0.1:8760` in the laptop browser. Use the live axis/button display to verify the gamepad; the reference defaults are steering axis 0, throttle axis 4 (inverted), emergency-stop button 0, and quit button 7. Save a corrected mapping from the page if your controller differs. To make the gamepad actually move the car during the bench test, confirm that the drive wheels are lifted and click **Enable Live Gamepad Test**. The mapped steering and throttle then control the car within configured limits; click the same button to stop. If browser polling stops, the hardware session automatically stops and disconnects.

For hardware testing, lift the drive wheels and confirm the page's safety prompt. This car has no ESC: its steering servo uses PCA9685 address `0x40`, while its two DC drive motors use the onboard TB6612FNG H-bridge via PCA9685 address `0x60`. Steering is calibrated in PCA9685 counts (displayed as pulse widths); forward/reverse tests use a capped motor duty cycle and stop automatically. Keep a physical way to disconnect power.