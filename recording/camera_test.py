"""Quick camera test - capture one frame and save."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
from config import load_config
from recording.camera import Camera


def parse_args():
    """Parse: [--width 320] [--height 240] [--fps 15] [--index 0]"""
    args = sys.argv[1:]
    
    cfg = load_config()
    cam_cfg = cfg.camera
    
    width = cam_cfg.width
    height = cam_cfg.height
    fps = cam_cfg.fps
    index = cam_cfg.opencv_index
    
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--width" and i + 1 < len(args):
            width = int(args[i + 1])
            i += 2
        elif arg == "--height" and i + 1 < len(args):
            height = int(args[i + 1])
            i += 2
        elif arg == "--fps" and i + 1 < len(args):
            fps = int(args[i + 1])
            i += 2
        elif arg == "--index" and i + 1 < len(args):
            index = int(args[i + 1])
            i += 2
        elif arg == "--camera":
            i += 2  # skip camera type arg
        else:
            print(f"Unknown flag: {arg}")
            sys.exit(1)
    
    return width, height, fps, index, cam_cfg.rotate_180


def main():
    width, height, fps, index, rotate_180 = parse_args()
    
    with Camera(
        width=width,
        height=height,
        fps=fps,
        opencv_index=index,
        rotate_180=rotate_180,
    ) as cam:
        frame = cam.read()
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite("camera-test.jpg", bgr)
        print(f"Saved camera-test.jpg {frame.shape} (H, W, C)")


if __name__ == "__main__":
    main()