#!/usr/bin/env python3
"""
Integrated Robot Vision System (PC Testing Build -> Pi 3B Portable)
- Camera    : Auto-selects Picamera2 (Pi) or OpenCV Webcam (PC)
- QR Codes  : cv2.QRCodeDetector (multi-QR, preserves working method)
- AprilTags : cv2.aruco.ArucoDetector with explicit (family, ID) -> command mapping
- Arrows    : 5-gate geometric/topological verifier (LEFT / RIGHT / STRAIGHT only)
- Safety    : Separate STOP path overriding navigation commands
"""

import argparse
from collections import Counter, deque
import math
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


# ==============================================================================
# CONFIGURATION TABLES
# ==============================================================================

VALID_NAV_COMMANDS = ("LEFT", "RIGHT", "STRAIGHT")

# Proposed competition mapping — update IDs once official rules are confirmed.
APRILTAG_COMMANDS = {
    ("36h11", 0): "STOP",
    ("36h11", 1): "LEFT",
    ("36h11", 2): "RIGHT",
    ("36h11", 3): "STRAIGHT",
    # Example mappings if you test other families with --tag-families:
    ("25h9", 0): "STOP",
    ("36h10", 0): "STOP",
    ("16h5", 0): "STOP",
}

APRILTAG_DICT_NAMES = {
    "16h5": "DICT_APRILTAG_16h5",
    "25h9": "DICT_APRILTAG_25h9",
    "36h10": "DICT_APRILTAG_36h10",
    "36h11": "DICT_APRILTAG_36h11",
}


# ==============================================================================
# PORTABLE CAMERA SOURCE (Identical to Stage 1)
# ==============================================================================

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
            raise RuntimeError("Requested picamera2 backend, but python3-picamera2 is not installed.")

    def start(self):
        if self.backend == "picamera2":
            self.picam2 = Picamera2()
            # Picamera2 RGB888 is [B, G, R] in memory (native OpenCV BGR) — no cvtColor needed.
            config = self.picam2.create_video_configuration(
                main={"format": "RGB888", "size": (self.width, self.height)},
                buffer_count=self.buffers,
                queue=True,
                controls={"FrameRate": self.fps},
            )
            self.picam2.configure(config)
            self.picam2.start()
        elif self.backend == "webcam":
            api = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
            print(f"Opening webcam index {self.device_index} (Windows DirectShow={sys.platform.startswith('win')})...")
            self.cap = cv2.VideoCapture(self.device_index, api)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"Could not open webcam at index {self.device_index}. "
                    "Close other camera apps or try another --device index."
                )
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            print("Webcam opened. Warming up...")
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


# ==============================================================================
# DETECTOR 1: QR CODE (Preserves cv2.QRCodeDetector)
# ==============================================================================

class QRScanner:
    def __init__(self):
        self.detector = cv2.QRCodeDetector()

    @staticmethod
    def _parse_command(text):
        lower = text.lower()
        if "stop" in lower:
            return "STOP"
        for cmd in VALID_NAV_COMMANDS:
            if cmd.lower() in lower:
                return cmd
        return None

    def detect(self, frame):
        """Returns list of dicts: {text, command, points}."""
        results = []
        try:
            retval, decoded_info, points, _ = self.detector.detectAndDecodeMulti(frame)
            if retval and decoded_info is not None and points is not None:
                for text, pts in zip(decoded_info, points):
                    text = (text or "").strip()
                    if not text:
                        continue
                    results.append(
                        {
                            "text": text,
                            "command": self._parse_command(text),
                            "points": pts.astype(np.int32).reshape(-1, 2),
                        }
                    )
        except cv2.error:
            # Fallback to single-QR if a build has an edge-case bug in Multi
            data, pts, _ = self.detector.detectAndDecode(frame)
            if data and pts is not None:
                text = data.strip()
                results.append(
                    {
                        "text": text,
                        "command": self._parse_command(text),
                        "points": pts.astype(np.int32).reshape(-1, 2),
                    }
                )
        return results


# ==============================================================================
# DETECTOR 2: APRILTAG (OpenCV ArUco AprilTag Dictionaries)
# ==============================================================================

class AprilTagScanner:
    def __init__(self, families, command_map):
        if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "ArucoDetector"):
            raise RuntimeError(
                f"OpenCV {cv2.__version__} does not expose cv2.aruco.ArucoDetector. "
                "Install opencv-contrib-python or python3-opencv >= 4.7."
            )

        self.command_map = command_map
        self.detectors = []
        params = cv2.aruco.DetectorParameters()

        for fam in families:
            fam = fam.strip().lower()
            attr_name = APRILTAG_DICT_NAMES.get(fam)
            if not attr_name or not hasattr(cv2.aruco, attr_name):
                print(f"[WARN] AprilTag family '{fam}' not supported in this OpenCV build; skipping.")
                continue
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, attr_name))
            self.detectors.append((fam, cv2.aruco.ArucoDetector(dictionary, params)))

        if not self.detectors:
            raise RuntimeError("No valid AprilTag families were initialized.")

    def detect(self, gray):
        """Returns list of dicts: {family, id, command, corners}."""
        results = []
        for fam, detector in self.detectors:
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is None:
                continue
            for corner, tag_id in zip(corners, ids.flatten()):
                tag_id = int(tag_id)
                cmd = self.command_map.get((fam, tag_id))
                results.append(
                    {
                        "family": fam,
                        "id": tag_id,
                        "command": cmd,
                        "corners": corner.astype(np.int32).reshape(-1, 2),
                    }
                )
        return results


# ==============================================================================
# DETECTOR 3: 5-GATE GEOMETRIC ARROW VERIFIER (LEFT / RIGHT / STRAIGHT)
# ==============================================================================

class ArrowDetector:
    def __init__(self, min_area=900, max_area_ratio=0.30, confirm_window=4, confirm_min=3):
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.history = deque(maxlen=confirm_window)
        self.confirm_min = confirm_min
        self.last_mask = None

    @staticmethod
    def _signed_area(pts):
        x = pts[:, 0].astype(np.float64)
        y = pts[:, 1].astype(np.float64)
        return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)

    @staticmethod
    def _angle_deg(a, b, c):
        """Interior angle at vertex b formed by a-b-c in degrees."""
        v1 = a - b
        v2 = c - b
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cos_val = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        return math.degrees(math.acos(cos_val))

    def _verify_arrow_polygon(self, pts):
        """
        Verifies a 7-vertex polygon matches true arrow topology:
        - Exactly 2 concave (reflex) vertices separated by 2 vertices (tail) and 3 vertices (head).
        - Plausible tip angle, head wider than shaft, bilateral symmetry, forward alignment.
        Returns dict {direction, tip, tail_mid, polygon} or None.
        """
        if len(pts) != 7:
            return None

        pts = pts.astype(np.float64)
        # Ensure consistent winding so convex corners have cross > 0 and concave have cross < 0
        if self._signed_area(pts) < 0:
            pts = pts[::-1]

        concave_idx = []
        for i in range(7):
            p_prev = pts[(i - 1) % 7]
            p_curr = pts[i]
            p_next = pts[(i + 1) % 7]
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            if cross < 0:
                concave_idx.append(i)

        # Gate 3: Exactly 2 concave notches
        if len(concave_idx) != 2:
            return None

        c1, c2 = concave_idx
        d_fwd = (c2 - c1) % 7
        d_bwd = (c1 - c2) % 7
        if {d_fwd, d_bwd} != {3, 4}:
            return None

        # Side with step distance 4 holds (barb1, tip, barb2); step distance 3 holds (tail1, tail2)
        if d_fwd == 4:
            head_start, tail_start = c1, c2
        else:
            head_start, tail_start = c2, c1

        notch1 = pts[head_start]
        barb1 = pts[(head_start + 1) % 7]
        tip = pts[(head_start + 2) % 7]
        barb2 = pts[(head_start + 3) % 7]
        notch2 = pts[tail_start]
        tail1 = pts[(tail_start + 1) % 7]
        tail2 = pts[(tail_start + 2) % 7]

        # Gate 4a: Tip angle check
        tip_angle = self._angle_deg(barb1, tip, barb2)
        if not (25.0 <= tip_angle <= 115.0):
            return None

        # Gate 4b: Arrowhead wider than shaft
        head_width = np.linalg.norm(barb1 - barb2)
        shaft_width = np.linalg.norm(notch1 - notch2)
        tail_width = np.linalg.norm(tail1 - tail2)
        if shaft_width < 4.0 or head_width / shaft_width < 1.25:
            return None
        if tail_width < 3.0 or not (0.55 <= (tail_width / shaft_width) <= 1.65):
            return None

        # Gate 4c: Bilateral symmetry of arrowhead sides
        side1 = np.linalg.norm(tip - barb1)
        side2 = np.linalg.norm(tip - barb2)
        if min(side1, side2) < 6.0 or (max(side1, side2) / min(side1, side2)) > 1.55:
            return None

        # Gate 4d: Axis alignment from tail -> notch -> tip
        tail_mid = 0.5 * (tail1 + tail2)
        notch_mid = 0.5 * (notch1 + notch2)
        shaft_vec = notch_mid - tail_mid
        head_vec = tip - notch_mid
        shaft_len = np.linalg.norm(shaft_vec)
        head_len = np.linalg.norm(head_vec)
        if shaft_len < 6.0 or head_len < 6.0:
            return None

        cos_align = np.dot(shaft_vec, head_vec) / (shaft_len * head_len)
        if cos_align < 0.88:  # Must align within ~28 degrees
            return None

        # Gate 4e: Classify into 3 valid robot directions only
        axis = tip - tail_mid
        # Screen y grows downward, so negate dy for standard math angle:
        # RIGHT = 0 deg, STRAIGHT (UP) = +90 deg, LEFT = +/-180 deg, DOWN = -90 deg
        angle = math.degrees(math.atan2(-axis[1], axis[0]))

        direction = None
        if -35.0 <= angle <= 35.0:
            direction = "RIGHT"
        elif 55.0 <= angle <= 125.0:
            direction = "STRAIGHT"
        elif angle >= 145.0 or angle <= -145.0:
            direction = "LEFT"

        if direction is None:
            return None

        return {
            "direction": direction,
            "tip": tuple(tip.astype(int)),
            "tail_mid": tuple(tail_mid.astype(int)),
            "polygon": pts.astype(np.int32),
            "area": abs(self._signed_area(pts)),
        }

    def detect(self, gray):
        """
        Detects arrow candidates and applies temporal stability confirmation.
        Returns (confirmed_direction_or_None, best_candidate_dict_or_None).
        """
        h, w = gray.shape[:2]
        max_area = h * w * self.max_area_ratio

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, self.kernel, iterations=1)
        self.last_mask = closed

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            # Ignore shapes clipped by the frame edge (common source of wall false positives)
            if x <= 2 or y <= 2 or (x + bw) >= (w - 2) or (y + bh) >= (h - 2):
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0:
                continue
            solidity = area / hull_area
            # Gate 1: Arrows must be concave (rejects rectangles, circles, solid blocks)
            if not (0.42 <= solidity <= 0.85):
                continue

            peri = cv2.arcLength(cnt, True)
            # Gate 2: Try two tight approximation epsilons to find a clean 7-gon
            for eps_factor in (0.022, 0.032):
                approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
                if len(approx) == 7:
                    candidate = self._verify_arrow_polygon(approx.reshape(7, 2))
                    if candidate is not None:
                        if best is None or candidate["area"] > best["area"]:
                            best = candidate
                        break

        # Gate 5: Temporal confirmation (3 of last 4 frames must agree)
        raw_dir = best["direction"] if best is not None else None
        self.history.append(raw_dir)

        confirmed = None
        if raw_dir is not None:
            counts = Counter(d for d in self.history if d is not None)
            top_dir, top_count = counts.most_common(1)[0]
            if top_count >= self.confirm_min:
                confirmed = top_dir

        return confirmed, best


# ==============================================================================
# VISUAL OVERLAY & MAIN LOOP
# ==============================================================================

def draw_overlays(frame, qr_results, tag_results, arrow_candidate, arrow_confirmed, active_cmd, stop_source):
    # QR codes (Blue)
    for item in qr_results:
        pts = item["points"]
        cv2.polylines(frame, [pts], True, (255, 160, 0), 2)
        label = f"QR: {item['text']}"
        if item["command"]:
            label += f" [{item['command']}]"
        cv2.putText(frame, label, (pts[0][0], max(20, pts[0][1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 160, 0), 2)

    # AprilTags (Magenta)
    for item in tag_results:
        pts = item["corners"]
        cv2.polylines(frame, [pts], True, (255, 0, 255), 2)
        cmd_str = item["command"] if item["command"] else "UNMAPPED"
        label = f"AT {item['family']}:{item['id']} [{cmd_str}]"
        cv2.putText(frame, label, (pts[0][0], max(20, pts[0][1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)

    # Arrow candidate (Yellow = unconfirmed, Green = confirmed)
    if arrow_candidate is not None:
        is_confirmed = arrow_confirmed == arrow_candidate["direction"]
        color = (0, 220, 0) if is_confirmed else (0, 220, 255)
        cv2.polylines(frame, [arrow_candidate["polygon"]], True, color, 2)
        cv2.arrowedLine(frame, arrow_candidate["tail_mid"], arrow_candidate["tip"], color, 2)
        status = "CONFIRMED" if is_confirmed else "VERIFYING"
        cv2.putText(
            frame,
            f"ARROW: {arrow_candidate['direction']} ({status})",
            (arrow_candidate["tip"][0] - 40, max(25, arrow_candidate["tip"][1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    # Top status banner
    banner_color = (0, 0, 220) if stop_source else (35, 35, 35)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), banner_color, -1)
    if stop_source:
        banner_text = f"!!! STOP TRIGGERED ({stop_source}) !!!"
    else:
        banner_text = f"NAV CMD: {active_cmd if active_cmd else 'NONE'}"
    cv2.putText(frame, banner_text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def parse_args():
    parser = argparse.ArgumentParser(description="Integrated QR + AprilTag + Arrow Vision System")
    parser.add_argument("--backend", choices=["auto", "picamera2", "webcam"], default="auto")
    parser.add_argument("--device", type=int, default=0, help="Webcam index for PC testing")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--tag-families",
        type=str,
        default="36h11",
        help="Comma-separated AprilTag families (default: 36h11). Example: 36h11,25h9",
    )
    parser.add_argument("--qr-every", type=int, default=2, help="Run QR detector every N frames")
    parser.add_argument("--tag-every", type=int, default=2, help="Run AprilTag detector every N frames")
    parser.add_argument("--arrow-every", type=int, default=1, help="Run Arrow detector every N frames")
    parser.add_argument(
        "--keep-running-on-stop",
        action="store_true",
        help="Do not exit immediately when STOP is detected (useful while testing multiple signs)",
    )
    parser.add_argument(
        "--debug-arrow",
        action="store_true",
        help="Show the Canny/morphology edge mask used by the arrow detector",
    )
    parser.add_argument("--no-display", action="store_true", help="Headless mode (no cv2.imshow)")
    return parser.parse_args()


def main():
    args = parse_args()
    families = [f.strip() for f in args.tag_families.split(",") if f.strip()]

    print("=== Vision System Startup ===")
    print(f"Python / OpenCV     : {sys.version.split()[0]} / {cv2.__version__}")
    print(f"Picamera2 available : {PICAMERA2_AVAILABLE}")
    print(f"AprilTag families   : {families}")
    print(f"Cadence (frames)    : QR=1/{args.qr_every}, Tag=1/{args.tag_every}, Arrow=1/{args.arrow_every}")
    print(f"Exit on STOP        : {not args.keep_running_on_stop}")

    camera = None
    try:
        qr_scanner = QRScanner()
        tag_scanner = AprilTagScanner(families, APRILTAG_COMMANDS)
        arrow_detector = ArrowDetector()

        camera = CameraSource(
            width=args.width,
            height=args.height,
            fps=args.fps,
            backend=args.backend,
            device_index=args.device,
        )
        camera.start()

        # Warm up
        for _ in range(10):
            camera.read()

        frame_idx = 0
        qr_results = []
        tag_results = []
        arrow_confirmed = None
        arrow_candidate = None

        t_cap, t_qr, t_tag, t_arrow, t_disp = [], [], [], [], []
        interval_frames = 0
        interval_start = time.perf_counter()
        last_printed_cmd = None

        print("Running... Press 'q' in the video window (or Ctrl+C) to quit.")

        while True:
            t0 = time.perf_counter()
            frame = camera.read()
            t1 = time.perf_counter()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_idx += 1

            # 1. QR Detection
            qr_t0 = time.perf_counter()
            if frame_idx % max(1, args.qr_every) == 0:
                qr_results = qr_scanner.detect(frame)
            qr_t1 = time.perf_counter()

            # 2. AprilTag Detection
            tag_t0 = time.perf_counter()
            if frame_idx % max(1, args.tag_every) == 0:
                tag_results = tag_scanner.detect(gray)
            tag_t1 = time.perf_counter()

            # 3. Arrow Detection
            arr_t0 = time.perf_counter()
            if frame_idx % max(1, args.arrow_every) == 0:
                arrow_confirmed, arrow_candidate = arrow_detector.detect(gray)
            arr_t1 = time.perf_counter()

            # --- Separate STOP handling from Navigation commands ---
            stop_source = None
            for item in qr_results:
                if item["command"] == "STOP":
                    stop_source = f"QR '{item['text']}'"
                    break
            if stop_source is None:
                for item in tag_results:
                    if item["command"] == "STOP":
                        stop_source = f"AprilTag {item['family']}:{item['id']}"
                        break

            nav_cmd = None
            if stop_source is None:
                for item in qr_results:
                    if item["command"] in VALID_NAV_COMMANDS:
                        nav_cmd = f"{item['command']} (QR)"
                        break
                if nav_cmd is None:
                    for item in tag_results:
                        if item["command"] in VALID_NAV_COMMANDS:
                            nav_cmd = f"{item['command']} (AT {item['family']}:{item['id']})"
                            break
                if nav_cmd is None and arrow_confirmed is not None:
                    nav_cmd = f"{arrow_confirmed} (ARROW)"

            # Log state changes cleanly
            effective_state = f"STOP [{stop_source}]" if stop_source else nav_cmd
            if effective_state != last_printed_cmd and effective_state is not None:
                print(f"[EVENT] {effective_state}")
                last_printed_cmd = effective_state

            # Display
            disp_t0 = time.perf_counter()
            if not args.no_display:
                draw_overlays(
                    frame,
                    qr_results,
                    tag_results,
                    arrow_candidate,
                    arrow_confirmed,
                    nav_cmd,
                    stop_source,
                )
                cv2.imshow("Robot Vision System (Press q to quit)", frame)
                if args.debug_arrow and arrow_detector.last_mask is not None:
                    cv2.imshow("Arrow Debug Mask", arrow_detector.last_mask)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
            disp_t1 = time.perf_counter()

            t_cap.append((t1 - t0) * 1000.0)
            t_qr.append((qr_t1 - qr_t0) * 1000.0)
            t_tag.append((tag_t1 - tag_t0) * 1000.0)
            t_arrow.append((arr_t1 - arr_t0) * 1000.0)
            t_disp.append((disp_t1 - disp_t0) * 1000.0)
            interval_frames += 1

            # Trigger STOP exit if enabled (preserves your working STOP behaviour)
            if stop_source is not None and not args.keep_running_on_stop:
                print(f"[STOP] Halting vision loop due to {stop_source}.")
                if not args.no_display:
                    cv2.waitKey(800)  # Brief pause so you can see the red STOP banner
                break

            now = disp_t1
            if now - interval_start >= 2.0:
                fps = interval_frames / (now - interval_start)
                n = interval_frames
                print(
                    f"[PERF] FPS: {fps:5.1f} | "
                    f"cap: {np.mean(t_cap[-n:]):4.1f}ms | "
                    f"qr: {np.mean(t_qr[-n:]):4.1f}ms | "
                    f"tag: {np.mean(t_tag[-n:]):4.1f}ms | "
                    f"arrow: {np.mean(t_arrow[-n:]):4.1f}ms | "
                    f"disp: {np.mean(t_disp[-n:]):4.1f}ms"
                )
                interval_frames = 0
                interval_start = now

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if camera is not None:
            camera.close()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("Camera and windows released cleanly.")


if __name__ == "__main__":
    main()