"""Record driving sessions with gamepad control."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import csv
from datetime import datetime
import cv2
from PIL import Image

from .camera import Camera
from .controller import create_controller
from config import load_config

# Default Recorded Data Structure
# data/
# └── session_20261106_113812/          # Auto-generated timestamped folder
#     ├── frames/
#     │   ├── 000000001.jpg
#     │   ├── 000000002.jpg
#     │   ├── 000000003.jpg
#     │   └── ...                       # One JPEG per frame
#     └── labels.csv                    # All labels in one file
# labels.csv Format (3 columns)
# frame,steering,throttle
# 000000001.jpg,0.00,0.08
# 000000002.jpg,0.04,0.08
# 000000003.jpg,-0.08,0.05

def parse_args():
    """Parse: [output_dir]
    
    If output_dir not provided, uses data/session_YYYYMMDD_HHMMSS
    """
    args = sys.argv[1:]
    
    output = None
    
    i = 0
    while i < len(args):
        arg = args[i]
        if not arg.startswith("-"):
            if output is None:
                output = arg
            else:
                print(f"Unknown argument: {arg}")
                sys.exit(1)
            i += 1
        else:
            print(f"Unknown flag: {arg}")
            sys.exit(1)
    
    # Default: timestamped session in data/
    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = f"data/session_{timestamp}"
    
    return output


def main():
    output = parse_args()
    
    cfg = load_config()
    rec_cfg = cfg.recording
    cam_cfg = cfg.camera
    
    # Setup output
    out = Path(output)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=False)
    
    csv_file = (out / "labels.csv").open("w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "frame", "steering", "throttle"
    ])
    writer.writeheader()
    
    # Create camera (auto-detects backend, uses config)
    camera = Camera(
        width=cam_cfg.width,
        height=cam_cfg.height,
        fps=cam_cfg.fps,
        opencv_index=cam_cfg.opencv_index,
    )
    
    # Create controller (gamepad required)
    try:
        controller = create_controller()
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # Pygame display for preview
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((640, 480))
    pygame.display.set_caption("Self-Driving Car Recorder — Gamepad (A=stop, Start=quit)")
    clock = pygame.time.Clock()
    
    index = 0
    print(f"Recording to {out} | Camera: {camera._backend} | FPS: {cam_cfg.fps}")
    print("Controls: Left stick=steer, Right trigger=forward, Left trigger=reverse, A=stop, Start=quit")
    
    try:
        while True:
            # Get input state
            state = controller.get_state()
            
            if state.quit:
                break
            
            # Apply config scaling
            steering = state.steering * rec_cfg.steering_step
            throttle = state.throttle * rec_cfg.throttle_step
            throttle = max(-rec_cfg.max_throttle, min(rec_cfg.max_throttle, throttle))
            
            # Capture frame
            frame = camera.read()
            filename = f"{index:09d}.jpg"
            
            # Save frame
            Image.fromarray(frame).save(frames_dir / filename, quality=rec_cfg.jpeg_quality)
            
            # Log labels
            writer.writerow({
                "frame": filename,
                "steering": round(steering, 3),
                "throttle": round(throttle, 3),
            })
            csv_file.flush()
            
            # Preview overlay
            preview = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (640, 480))
            cv2.putText(preview, f"steer {steering:+.2f} throttle {throttle:+.2f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            pygame.surfarray.blit_array(screen, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB).swapaxes(0, 1))
            pygame.display.flip()
            
            index += 1
            clock.tick(cam_cfg.fps)
            
    finally:
        camera.close()
        controller.close()
        csv_file.close()
        pygame.quit()
        print(f"Saved {index} frames to {out}")


if __name__ == "__main__":
    main()