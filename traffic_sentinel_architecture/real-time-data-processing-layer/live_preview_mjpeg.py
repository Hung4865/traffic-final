import argparse
import base64
import json
import threading
import time
from datetime import datetime, timedelta
from http import server
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from VehicleDetectionTracker.VehicleDetectionTracker import VehicleDetectionTracker


LATEST_JPEG = None
LATEST_META = {}
FRAME_LOCK = threading.Lock()
STOP_EVENT = threading.Event()


def decode_image_base64(image_base64: Optional[str]) -> Optional[np.ndarray]:
    if not image_base64:
        return None
    try:
        image_data = base64.b64decode(image_base64)
        image_np = np.frombuffer(image_data, dtype=np.uint8)
        return cv2.imdecode(image_np, flags=cv2.IMREAD_COLOR)
    except Exception:
        return None


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG")
    return buffer.tobytes()


def normalize_direction(direction_label: Optional[str]) -> str:
    if not direction_label:
        return "unknown"
    value = direction_label.strip().lower()
    mapping = {
        "right": "right",
        "left": "left",
        "top": "up",
        "bottom": "down",
        "top right": "up-right",
        "top left": "up-left",
        "bottom right": "down-right",
        "bottom left": "down-left",
    }
    return mapping.get(value, value.replace(" ", "-"))


def is_wrong_way(direction_label: Optional[str], wrong_way_direction: str) -> bool:
    direction = normalize_direction(direction_label)
    wrong = wrong_way_direction.strip().lower()
    return direction == wrong


def draw_violation_overlay(
    frame: np.ndarray,
    detected_vehicles: List[Dict[str, Any]],
    wrong_way_direction: str,
) -> Tuple[np.ndarray, int]:
    violation_count = 0

    for vehicle in detected_vehicles:
        coords = vehicle.get("vehicle_coordinates") or {}
        x = int(round(coords.get("x", 0)))
        y = int(round(coords.get("y", 0)))
        w = int(round(coords.get("width", 0)))
        h = int(round(coords.get("height", 0)))

        x1 = max(0, int(round(x - w / 2)))
        y1 = max(0, int(round(y - h / 2)))
        x2 = max(0, int(round(x + w / 2)))
        y2 = max(0, int(round(y + h / 2)))

        speed_info = vehicle.get("speed_info") or {}
        direction_label = speed_info.get("direction_label")
        wrong_way = is_wrong_way(direction_label, wrong_way_direction)

        vehicle_id = vehicle.get("vehicle_id")
        vehicle_type = vehicle.get("vehicle_type", "vehicle")

        if wrong_way:
            violation_count += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                frame,
                f"WRONG WAY | ID={vehicle_id} | {vehicle_type} | {direction_label}",
                (max(0, x1), max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                f"ID={vehicle_id} | {vehicle_type} | {direction_label}",
                (max(0, x1), max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    return frame, violation_count


def processing_loop(args: argparse.Namespace) -> None:
    global LATEST_JPEG, LATEST_META

    tracker = VehicleDetectionTracker(
        model_path=args.model_path,
        enable_classifiers=False,
        meter_per_pixel=None,
        max_track_history=30,
        max_speed_samples=10,
        track_classes=(2, 3, 5, 7),
    )

    video_path = Path(args.video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        source_fps = 20.0

    ratio = args.target_fps / source_fps
    acc = 0.0
    frame_index = 0
    emitted = 0

    try:
        while cap.isOpened() and not STOP_EVENT.is_set():
            success, frame = cap.read()
            if not success:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_index = 0
                    acc = 0.0
                    continue
                break

            frame_index += 1
            acc += ratio
            if acc < 1.0:
                continue
            acc -= 1.0

            if args.resize_width or args.resize_height:
                width = args.resize_width if args.resize_width else frame.shape[1]
                height = args.resize_height if args.resize_height else frame.shape[0]
                frame = cv2.resize(frame, (width, height))

            video_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            if video_msec and video_msec > 0:
                timestamp = datetime(1970, 1, 1) + timedelta(milliseconds=video_msec)
            else:
                timestamp = datetime(1970, 1, 1) + timedelta(seconds=frame_index / source_fps)

            response = tracker.process_frame(frame, timestamp)

            annotated = decode_image_base64(response.get("annotated_frame_base64"))
            if annotated is None:
                annotated = frame.copy()

            annotated, violation_count = draw_violation_overlay(
                annotated,
                response.get("detected_vehicles", []),
                args.wrong_way_direction,
            )

            cv2.putText(
                annotated,
                f"Vehicles: {response.get('number_of_vehicles_detected', 0)} | Violations: {violation_count} | Wrong-way target: {args.wrong_way_direction}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

            jpeg = encode_jpeg(annotated, quality=args.jpeg_quality)

            with FRAME_LOCK:
                LATEST_JPEG = jpeg
                LATEST_META = {
                    "frame_index": frame_index,
                    "emitted_frames": emitted,
                    "vehicles": response.get("number_of_vehicles_detected", 0),
                    "violations": violation_count,
                    "timestamp": timestamp.isoformat(),
                }

            emitted += 1
            time.sleep(args.sleep_sec)
    finally:
        cap.release()


class MJPEGHandler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = f"""
            <html>
              <head>
                <title>YOLO Live Preview</title>
                <style>
                  body {{ background:#111; color:#eee; font-family:Arial, sans-serif; text-align:center; }}
                  img {{ max-width:96vw; max-height:85vh; border:2px solid #444; }}
                  pre {{ color:#9f9; }}
                </style>
              </head>
              <body>
                <h2>YOLO Detection + Wrong-way Preview</h2>
                <p>Wrong-way target: <b>{self.server.wrong_way_direction}</b></p>
                <img src="/video.mjpg" />
                <p><a href="/meta" style="color:#6cf;">View meta JSON</a></p>
              </body>
            </html>
            """.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/meta":
            with FRAME_LOCK:
                payload = json.dumps(LATEST_META or {}, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path != "/video.mjpg":
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        try:
            while not STOP_EVENT.is_set():
                with FRAME_LOCK:
                    frame = LATEST_JPEG

                if frame is None:
                    time.sleep(0.05)
                    continue

                self.wfile.write(b"--frame\r\n")
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                time.sleep(1.0 / max(1, self.server.stream_fps))
        except (BrokenPipeError, ConnectionResetError):
            return

    def log_message(self, format, *args):
        return


class ThreadingHTTPServer(server.ThreadingHTTPServer):
    def __init__(self, server_address, handler_cls, wrong_way_direction: str, stream_fps: int):
        super().__init__(server_address, handler_cls)
        self.wrong_way_direction = wrong_way_direction
        self.stream_fps = stream_fps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live MJPEG preview for YOLO detect + wrong-way overlay")
    parser.add_argument("video_path", help="Path to input video inside container")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--model-path", default="yolov8n.pt")
    parser.add_argument("--target-fps", type=int, default=20)
    parser.add_argument("--stream-fps", type=int, default=10)
    parser.add_argument("--sleep-sec", type=float, default=0.02)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--wrong-way-direction", default="right", choices=["right", "left", "up", "down"])
    parser.add_argument("--resize-width", type=int, default=0)
    parser.add_argument("--resize-height", type=int, default=0)
    parser.add_argument("--loop", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    worker = threading.Thread(target=processing_loop, args=(args,), daemon=True)
    worker.start()

    httpd = ThreadingHTTPServer(
        (args.host, args.port),
        MJPEGHandler,
        wrong_way_direction=args.wrong_way_direction,
        stream_fps=args.stream_fps,
    )

    print(f"Open browser at http://127.0.0.1:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STOP_EVENT.set()
        httpd.server_close()


if __name__ == "__main__":
    main()