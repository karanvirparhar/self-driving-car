"""Autonomous driving with trained model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import torch
from PIL import Image
import torchvision.transforms as T
from training.model import DrivingCNN
from recording.camera import Camera
from car.mock_adapter import MockCar
from car.car_adapter import CarAdapter
from config import load_config


def parse_args():
    """Parse: [checkpoint] [--index 0] [--dry-run] [--enable-motors] [--max-throttle 0.10] [--timeout 0.35]"""
    args = sys.argv[1:]
    
    checkpoint = "models/best.pt"
    index = 0
    dry_run = True
    enable_motors = False
    max_throttle = 0.10
    timeout = 0.35
    
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--index" and i + 1 < len(args):
            index = int(args[i + 1])
            i += 2
        elif arg == "--dry-run":
            dry_run = True
            i += 1
        elif arg == "--enable-motors":
            enable_motors = True
            dry_run = False
            i += 1
        elif arg == "--max-throttle" and i + 1 < len(args):
            max_throttle = float(args[i + 1])
            i += 2
        elif arg == "--timeout" and i + 1 < len(args):
            timeout = float(args[i + 1])
            i += 2
        elif not arg.startswith("-"):
            if checkpoint == "models/best.pt":
                checkpoint = arg
            else:
                print(f"Unknown argument: {arg}")
                sys.exit(1)
            i += 1
        else:
            print(f"Unknown flag: {arg}")
            sys.exit(1)
    
    return checkpoint, index, dry_run, enable_motors, max_throttle, timeout


def main():
    checkpoint, index, dry_run, enable_motors, max_throttle, timeout = parse_args()
    
    if enable_motors:
        car = CarAdapter()
    else:
        car = MockCar()
    
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    model = DrivingCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    cfg = load_config()
    cam_cfg = cfg.camera
    
    transform = T.Compose([
        T.Resize((cam_cfg.height, cam_cfg.width)),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3),
    ])
    camera = Camera(
        width=cam_cfg.width,
        height=cam_cfg.height,
        fps=cam_cfg.fps,
        opencv_index=index,
    )
    
    last_update = time.monotonic()
    try:
        while True:
            frame = camera.read()
            image = Image.fromarray(frame)
            x = transform(image).unsqueeze(0)
            with torch.no_grad():
                steering, throttle = model(x).squeeze(0).tolist()
            steering = max(-0.65, min(0.65, steering))
            throttle = max(0.0, min(max_throttle, throttle))
            if time.monotonic() - last_update > timeout:
                car.stop()
                raise RuntimeError("Control watchdog timeout")
            car.set_controls(steering, throttle)
            last_update = time.monotonic()
            print(f"prediction steering={steering:+.3f} throttle={throttle:+.3f}")
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("Stopping.")
    finally:
        car.stop()
        car.close()
        camera.close()


if __name__ == "__main__":
    main()