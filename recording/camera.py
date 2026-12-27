"""Camera - single class, auto-detects backend."""
import cv2
import platform


class Camera:
    """
    Unified camera interface. Auto-selects backend:
    - Picamera2 on Raspberry Pi (CSI camera)
    - OpenCV on other platforms (USB/webcam)
    """
    
    def __init__(self, width=320, height=240, fps=15, opencv_index=0, rotate_180=False):
        self.width = width
        self.height = height
        self.fps = fps
        self.rotate_180 = bool(rotate_180)
        self._backend = None
        self._cap = None
        self._picam2 = None
        self._init_backend(opencv_index)
    
    def _init_backend(self, opencv_index):
        # Use Picamera2 on Raspberry Pi when installed. Only fall back when
        # the library is missing; a busy or misconfigured CSI camera is an error.
        if self._is_raspberry_pi():
            try:
                from picamera2 import Picamera2
            except ImportError as e:
                print(f"Picamera2 unavailable ({e}), trying OpenCV")
            else:
                try:
                    self._picam2 = Picamera2()
                    config = self._picam2.create_video_configuration(
                        main={"size": (self.width, self.height), "format": "RGB888"}
                    )
                    self._picam2.configure(config)
                    self._picam2.start()
                    self._backend = "picamera2"
                    print(f"Camera: Picamera2 ({self.width}x{self.height} @ {self.fps}fps)")
                    return
                except RuntimeError as e:
                    raise RuntimeError(
                        "Could not start the Raspberry Pi CSI camera. Another process "
                        "may already be using it. Stop any running camera test, recorder, "
                        "or camera preview, then try again."
                    ) from e
        
        # Fallback: OpenCV (USB/webcam)
        self._cap = cv2.VideoCapture(opencv_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open OpenCV camera index {opencv_index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._backend = "opencv"
        print(f"Camera: OpenCV index {opencv_index} ({self.width}x{self.height} @ {self.fps}fps)")
    
    @staticmethod
    def _is_raspberry_pi() -> bool:
        try:
            with open("/proc/cpuinfo") as f:
                cpuinfo = f.read()
                return "Raspberry Pi" in cpuinfo or "BCM" in cpuinfo
        except FileNotFoundError:
            return platform.machine().startswith("arm") or platform.machine().startswith("aarch64")
    
    def read(self):
        """Return RGB frame as numpy array (H, W, 3)."""
        if self._backend == "picamera2":
            frame = self._picam2.capture_array()
            # Picamera2's "RGB888" format follows the Linux V4L2 naming
            # convention: the array is actually B, G, R in memory. Swap
            # the channels so every consumer (PIL saves, previews, model
            # input) receives true RGB, matching the OpenCV backend.
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            ok, frame = self._cap.read()
            if not ok:
                raise RuntimeError("Camera frame capture failed")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        return frame
    
    def close(self):
        if self._backend == "picamera2" and self._picam2:
            self._picam2.stop()
        elif self._cap:
            self._cap.release()
        self._backend = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()