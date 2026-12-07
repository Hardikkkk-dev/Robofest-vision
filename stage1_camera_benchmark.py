#!/usr/bin/env python3
"""
Stage 1: Portable Camera-Only FPS & Colour Benchmark
- Home PC      : auto-selects OpenCV webcam (cv2.VideoCapture)
- Raspberry Pi : auto-selects Picamera2 (OV5647, RGB888 -> native OpenCV BGR)
Drop the exact same file onto the Raspberry Pi 3B tomorrow with zero edits.
"""

import argparse
import sys
import time
import cv2
import numpy as np

try:
    from picamera2 import Picamera2

    PICAMERA2_AVAILABLE = True
except ImportError:
    Picamera2 = None
    PICAMERA2_AVAILABLE = False


class CameraSource:
    """Unified camera wrapper returning native OpenCV BGR frames on PC and Pi."""

    def __init__(
        self,
        width=640,
        height=480,
        fps=30.0,
        buffers=3,
        backend="auto",
        device_index=0,
    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.buffers = buffers
        self.device_index = device_index
        self.picam2 = None
        self.cap = None

        if backend == "auto":
            self.backend = "picamera2" if PICAMERA2_AVAILABLE else "webcam"
        else:
            self.backend = backend

        if self.backend == "picamera2" and not PICAMERA2_AVAILABLE:
            raise RuntimeError(
                "Requested --backend picamera2, but python3-picamera2 is not installed."
            )

    def start(self):
        if self.backend == "picamera2":
            self.picam2 = Picamera2()
            # Picamera2 RGB888 is stored as [B, G, R] in memory (native OpenCV BGR).
            # No cv2.cvtColor() is required.
            config = self.picam2.create_video_configuration(
                main={"format": "RGB888", "size": (self.width, self.height)},
                buffer_count=self.buffers,
                queue=True,
                controls={"FrameRate": self.fps},
            )
            self.picam2.configure(config)
            active_cfg = self.picam2.camera_configuration()
            print("=== Active Camera Configuration (Picamera2) ===")
            print(f"Main stream         : {active_cfg.get('main')}")
            print(f"Sensor mode         : {active_cfg.get('sensor')}")
            print(f"Buffer count        : {active_cfg.get('buffer_count')}")
            print(f"Queue enabled       : {active_cfg.get('queue')}")
            self.picam2.start()

        elif self.backend == "webcam":
            self.cap = cv2.VideoCapture(self.device_index)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"Could not open webcam at index {self.device_index}. "
                    "Close other apps using the camera or try --device 1."
                )
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)

            actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            print("=== Active Camera Configuration (PC Webcam) ===")
            print(f"Device index        : {self.device_index}")
            print(f"Requested           : {self.width}x{self.height} @ {self.fps} FPS")
            print(f"Actual reported     : {actual_w}x{actual_h} @ {actual_fps:.1f} FPS")
            if (actual_w, actual_h) != (self.width, self.height):
                print(
                    "[WARN] Webcam ignored 640x480 request. "
                    "Frame dimensions will differ from Pi until tested on Pi."
                )
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def read(self):
        if self.backend == "picamera2":
            return self.picam2.capture_array()

        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from webcam.")
        return frame

    def close(self):
        if self.picam2 is not None:
            try:
                self.picam2.stop()
            except Exception:
                pass
            try:
                self.picam2.close()
            except Exception:
                pass
            self.picam2 = None

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 1 portable camera-only FPS and colour benchmark."
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "picamera2", "webcam"],
        default="auto",
        help="Camera backend (default: auto)",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Webcam device index for PC testing (default: 0)",
    )
    parser.add_argument("--width", type=int, default=640, help="Frame width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Frame height (default: 480)")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested FPS (default: 30.0)")
    parser.add_argument(
        "--buffers",
        type=int,
        default=3,
        help="Picamera2 buffer_count (default: 3)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=15.0,
        help="Test duration in seconds (default: 15.0; 0 = run until 'q')",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable cv2.imshow() to measure pure camera capture FPS",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    camera = None

    print("=== Environment Diagnostics ===")
    print(f"Python version      : {sys.version.split()[0]}")
    print(f"OpenCV version      : {cv2.__version__}")
    print(f"OpenCV threads      : {cv2.getNumThreads()}")
    print(f"OpenCV optimized    : {cv2.useOptimized()}")
    print(f"Picamera2 available : {PICAMERA2_AVAILABLE}")
    print(f"Display enabled     : {not args.no_display}")

    try:
        camera = CameraSource(
            width=args.width,
            height=args.height,
            fps=args.fps,
            buffers=args.buffers,
            backend=args.backend,
            device_index=args.device,
        )
        camera.start()

        print("\nWarming up camera (15 frames)...")
        warmup_frame = None
        for _ in range(15):
            warmup_frame = camera.read()

        print(
            f"Captured array info : shape={warmup_frame.shape}, "
            f"dtype={warmup_frame.dtype}, contiguous={warmup_frame.flags['C_CONTIGUOUS']}"
        )
        print(
            "Starting benchmark... "
            + (
                "Press 'q' in window to stop early."
                if not args.no_display
                else "Press Ctrl+C to stop early."
            )
        )

        capture_times_ms = []
        display_times_ms = []
        loop_times_ms = []

        interval_frames = 0
        interval_start = time.perf_counter()
        bench_start = interval_start
        window_name = f"Stage 1 - {camera.backend} (Press q to quit)"

        while True:
            t0 = time.perf_counter()
            frame = camera.read()
            t1 = time.perf_counter()

            if not args.no_display:
                cv2.imshow(window_name, frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            t2 = time.perf_counter()

            capture_times_ms.append((t1 - t0) * 1000.0)
            display_times_ms.append((t2 - t1) * 1000.0)
            loop_times_ms.append((t2 - t0) * 1000.0)
            interval_frames += 1

            if t2 - interval_start >= 1.0:
                inst_fps = interval_frames / (t2 - interval_start)
                recent_cap = np.mean(capture_times_ms[-interval_frames:])
                recent_disp = np.mean(display_times_ms[-interval_frames:])
                print(
                    f"[LIVE] FPS: {inst_fps:5.1f} | "
                    f"capture: {recent_cap:5.1f} ms | "
                    f"display: {recent_disp:5.1f} ms"
                )
                interval_frames = 0
                interval_start = t2

            if args.duration > 0 and (t2 - bench_start) >= args.duration:
                break

        total_time = time.perf_counter() - bench_start
        total_frames = len(loop_times_ms)

        if total_frames > 0:
            avg_fps = total_frames / total_time
            cap_arr = np.array(capture_times_ms)
            disp_arr = np.array(display_times_ms)
            loop_arr = np.array(loop_times_ms)

            print("\n=== Stage 1 Benchmark Summary ===")
            print(f"Backend used        : {camera.backend}")
            print(f"Total frames        : {total_frames} in {total_time:.2f} s")
            print(f"Average Loop FPS    : {avg_fps:.2f} FPS")
            print(
                f"Capture time (ms)   : mean={cap_arr.mean():.2f}, "
                f"p95={np.percentile(cap_arr, 95):.2f}, max={cap_arr.max():.2f}"
            )
            print(
                f"Display time (ms)   : mean={disp_arr.mean():.2f}, "
                f"p95={np.percentile(disp_arr, 95):.2f}, max={disp_arr.max():.2f}"
            )
            print(
                f"Total frame (ms)    : mean={loop_arr.mean():.2f}, "
                f"p95={np.percentile(loop_arr, 95):.2f}, max={loop_arr.max():.2f}"
            )

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as exc:
        print(f"\n[ERROR] Benchmark failed: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if camera is not None:
            camera.close()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("Camera and windows released cleanly.")


if __name__ == "__main__":
    main()