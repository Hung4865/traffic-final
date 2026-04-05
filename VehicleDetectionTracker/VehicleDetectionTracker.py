import base64
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.plotting import colors

# Optional classifiers
try:
    from VehicleDetectionTracker.color_classifier.classifier import (
        Classifier as ColorClassifier,
    )
except Exception:
    try:
        from .color_classifier.classifier import Classifier as ColorClassifier
    except Exception:
        ColorClassifier = None

try:
    from VehicleDetectionTracker.model_classifier.classifier import (
        Classifier as ModelClassifier,
    )
except Exception:
    try:
        from .model_classifier.classifier import Classifier as ModelClassifier
    except Exception:
        ModelClassifier = None


class VehicleDetectionTracker:
    def __init__(
        self,
        model_path: str = "yolov8l.pt",
        enable_classifiers: bool = False,
        meter_per_pixel: Optional[float] = None,
        max_track_history: int = 50,
        max_speed_samples: int = 14,
        direction_window: int = 8,
        min_direction_motion_pixels: float = 18.0,
        wrong_direction_angle_threshold_deg: float = 110.0,
        wrong_direction_persist_frames: int = 3,
        track_classes=(2, 3, 5, 7),  # car, motorcycle, bus, truck
        imgsz: int = 1280,
        conf: float = 0.10,
        iou: float = 0.50,
        max_det: int = 700,
        stale_track_frames: int = 150,
    ):
        """
        Bản này dùng:
        - 1 road ROI duy nhất
        - 1 allowed vector duy nhất
        - vector chuyển động của xe để phát hiện sai chiều

        Logic:
        - chỉ xét xe nằm trong road ROI
        - lấy anchor point ở đáy bbox
        - tính vector chuyển động từ lịch sử track
        - so góc giữa vector xe và allowed vector
        - nếu lệch quá lớn trong vài frame liên tiếp thì báo sai chiều
        """

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.use_half = self.device.startswith("cuda")

        self.model = YOLO(model_path)
        self.model.to(self.device)

        self.enable_classifiers = enable_classifiers
        self.meter_per_pixel = meter_per_pixel
        self.max_track_history = max_track_history
        self.max_speed_samples = max_speed_samples
        self.direction_window = direction_window
        self.min_direction_motion_pixels = min_direction_motion_pixels
        self.wrong_direction_angle_threshold_deg = wrong_direction_angle_threshold_deg
        self.wrong_direction_persist_frames = wrong_direction_persist_frames
        self.track_classes = list(track_classes)

        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.stale_track_frames = stale_track_frames

        self.track_history = defaultdict(list)  # anchor point history
        self.vehicle_motion = defaultdict(lambda: {"timestamps": [], "positions": []})
        self.detected_vehicles = set()
        self.last_seen_frame = {}
        self.frame_counter = 0

        self.color_classifier = None
        self.model_classifier = None
        self._classifiers_initialized = False

        # smoothing cho cảnh báo sai chiều
        self.vehicle_wrong_counter = defaultdict(int)

        # ==========================================================
        # CẤU HÌNH CHO VIDEO ĐÊM MỚI
        # frame tham chiếu theo ảnh bạn gửi: 1209 x 904
        # Code sẽ auto-scale nếu video thực có resolution khác.
        #
        # Đường một chiều:
        # - chỉ dùng 1 ROI
        # - chỉ dùng 1 vector hướng hợp lệ
        #
        # Tôi đang giả định xe đúng chiều đi từ trên xuống dưới ảnh.
        # Nếu test thực tế thấy ngược lại, đổi:
        # self.allowed_direction = (0.0, -1.0)
        # ==========================================================
        self.reference_width = 1209
        self.reference_height = 904

        self.reference_road_roi = [
            (95, 20),     # top-left
            (1115, 20),   # top-right
            (1209, 904),  # bottom-right
            (165, 904),   # bottom-left
        ]

        # Hướng hợp lệ: top -> bottom
        self.allowed_direction = (0.0, 1.0)

    # =========================
    # OPTIONAL CLASSIFIERS
    # =========================



    # =========================
    # BASIC UTILS
    # =========================
    def _encode_image_base64(self, image: Optional[np.ndarray]) -> Optional[str]:
        if image is None or image.size == 0:
            return None
        ok, buffer = cv2.imencode(".jpg", image)
        if not ok:
            return None
        return base64.b64encode(buffer).decode("utf-8")

    def _decode_image_base64(self, image_base64: str) -> Optional[np.ndarray]:
        try:
            image_data = base64.b64decode(image_base64)
            image_np = np.frombuffer(image_data, dtype=np.uint8)
            image = cv2.imdecode(image_np, flags=cv2.IMREAD_COLOR)
            return image
        except Exception:
            return None

    def _normalize_timestamp(self, frame_timestamp: Any) -> datetime:
        if isinstance(frame_timestamp, datetime):
            return frame_timestamp
        if isinstance(frame_timestamp, (int, float)):
            return datetime(1970, 1, 1) + timedelta(seconds=float(frame_timestamp))
        raise TypeError("frame_timestamp must be datetime, int, or float")

    def _safe_crop(
        self, frame: np.ndarray, x: float, y: float, w: float, h: float
    ) -> Optional[np.ndarray]:
        height, width = frame.shape[:2]

        x1 = max(0, int(round(x - w / 2)))
        y1 = max(0, int(round(y - h / 2)))
        x2 = min(width, int(round(x + w / 2)))
        y2 = min(height, int(round(y + h / 2)))

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop is None or crop.size == 0:
            return None
        return crop

    def _normalize_vector(self, vx: float, vy: float) -> Optional[Tuple[float, float]]:
        norm = math.sqrt(vx * vx + vy * vy)
        if norm == 0:
            return None
        return (vx / norm, vy / norm)

    def _dot(self, v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
        return v1[0] * v2[0] + v1[1] * v2[1]

    def _angle_between_vectors_deg(
        self, v1: Tuple[float, float], v2: Tuple[float, float]
    ) -> float:
        dot = self._dot(v1, v2)
        dot = max(-1.0, min(1.0, dot))
        return math.degrees(math.acos(dot))

    # =========================
    # SCALING
    # =========================
    def _scale_point(self, point: Tuple[int, int], frame_width: int, frame_height: int):
        ref_x, ref_y = point
        sx = frame_width / self.reference_width
        sy = frame_height / self.reference_height
        return int(round(ref_x * sx)), int(round(ref_y * sy))

    def _get_scaled_road_roi(self, frame: np.ndarray):
        frame_height, frame_width = frame.shape[:2]
        return [
            self._scale_point(p, frame_width, frame_height)
            for p in self.reference_road_roi
        ]

    # =========================
    # GEOMETRY
    # =========================
    def _point_in_polygon(self, point: Tuple[float, float], polygon) -> bool:
        x, y = point
        poly = np.array(polygon, dtype=np.int32)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    def _get_anchor_point(self, x: float, y: float, w: float, h: float) -> Tuple[float, float]:
        """
        Dùng đáy bbox để đại diện vị trí xe trên mặt đường.
        """
        return (x, y + h / 2.0)

    def _draw_overlay(self, frame: np.ndarray, road_roi) -> None:
        poly = np.array(road_roi, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [poly], isClosed=True, color=(0, 255, 255), thickness=2)

        xs = [p[0] for p in road_roi]
        ys = [p[1] for p in road_roi]
        cx = int(sum(xs) / len(xs))
        top_y = min(ys)
        bottom_y = max(ys)

        allowed_unit = self._normalize_vector(
            self.allowed_direction[0], self.allowed_direction[1]
        )

        if allowed_unit is not None:
            arrow_len = min(140, max(80, (bottom_y - top_y) // 4))
            start_pt = (cx, max(20, top_y + 90))
            end_pt = (
                int(start_pt[0] + allowed_unit[0] * arrow_len),
                int(start_pt[1] + allowed_unit[1] * arrow_len),
            )

            cv2.arrowedLine(
                frame,
                start_pt,
                end_pt,
                (255, 255, 0),
                4,
                tipLength=0.12,
            )

        cv2.putText(
            frame,
            "ROAD ROI",
            (road_roi[0][0] + 10, max(25, road_roi[0][1] + 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        if self.allowed_direction[1] >= 0:
            direction_text = "Allowed direction: top -> bottom"
        else:
            direction_text = "Allowed direction: bottom -> top"

        cv2.putText(
            frame,
            direction_text,
            (max(10, cx - 170), max(30, top_y + 60)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

    # =========================
    # MOTION / SPEED
    # =========================
    def _append_motion_sample(
        self, track_id: int, position: Tuple[float, float], frame_timestamp: datetime
    ) -> None:
        motion = self.vehicle_motion[track_id]
        motion["timestamps"].append(frame_timestamp)
        motion["positions"].append(position)

        if len(motion["timestamps"]) > self.max_speed_samples:
            motion["timestamps"].pop(0)
            motion["positions"].pop(0)

    def _estimate_motion(self, track_id: int) -> Dict[str, Any]:
        timestamps = self.vehicle_motion[track_id]["timestamps"]
        positions = self.vehicle_motion[track_id]["positions"]

        speed_kph = None
        pixels_per_second = None
        reliability = 0.0
        direction_label = None

        if len(timestamps) < 2:
            return {
                "kph": speed_kph,
                "pixels_per_second": pixels_per_second,
                "reliability": reliability,
                "direction_label": direction_label,
                "meter_per_pixel": self.meter_per_pixel,
            }

        delta_t_list = []
        distance_list = []

        for i in range(1, len(timestamps)):
            t1, t2 = timestamps[i - 1], timestamps[i]
            delta_t = (t2 - t1).total_seconds()

            if delta_t <= 0:
                continue

            x1, y1 = positions[i - 1]
            x2, y2 = positions[i]
            distance_px = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

            delta_t_list.append(delta_t)
            distance_list.append(distance_px)

        if delta_t_list:
            speeds_px = [
                distance / delta_t
                for distance, delta_t in zip(distance_list, delta_t_list)
            ]
            if speeds_px:
                pixels_per_second = sum(speeds_px) / len(speeds_px)

                if self.meter_per_pixel is not None:
                    meters_per_second = pixels_per_second * self.meter_per_pixel
                    speed_kph = meters_per_second * 3.6

        x1, y1 = positions[0]
        x2, y2 = positions[-1]
        dx, dy = x2 - x1, y2 - y1

        if abs(dx) > abs(dy):
            direction_label = "Right" if dx > 0 else "Left"
        else:
            direction_label = "Down" if dy > 0 else "Up"

        sample_count = len(delta_t_list)
        if sample_count < 2:
            reliability = 0.4
        elif sample_count < 5:
            reliability = 0.6
        elif sample_count < 8:
            reliability = 0.8
        else:
            reliability = 1.0

        return {
            "kph": round(speed_kph, 2) if speed_kph is not None else None,
            "pixels_per_second": round(pixels_per_second, 2)
            if pixels_per_second is not None
            else None,
            "reliability": reliability,
            "direction_label": direction_label,
            "meter_per_pixel": self.meter_per_pixel,
        }

    def _get_recent_motion_vector(
        self, track_id: int
    ) -> Tuple[Optional[Tuple[float, float]], float]:
        positions = self.vehicle_motion[track_id]["positions"]
        if len(positions) < 2:
            return None, 0.0

        recent = positions[-self.direction_window :]
        start_x, start_y = recent[0]
        end_x, end_y = recent[-1]

        vx = end_x - start_x
        vy = end_y - start_y
        mag = math.sqrt(vx * vx + vy * vy)

        if mag < self.min_direction_motion_pixels:
            return None, mag

        return self._normalize_vector(vx, vy), mag

    def _fallback_motion_vector_from_last_step(
        self, track_id: int
    ) -> Optional[Tuple[float, float]]:
        positions = self.vehicle_motion[track_id]["positions"]
        if len(positions) < 2:
            return None

        x1, y1 = positions[-2]
        x2, y2 = positions[-1]
        return self._normalize_vector(x2 - x1, y2 - y1)

    # =========================
    # WRONG DIRECTION DETECTION
    # =========================
    def _check_wrong_direction(
        self,
        track_id: int,
        anchor_point: Tuple[float, float],
        road_roi,
    ) -> Dict[str, Any]:
        if not self._point_in_polygon(anchor_point, road_roi):
            self.vehicle_wrong_counter[track_id] = 0
            return {
                "inside_road_roi": False,
                "wrong_direction": False,
                "angle_deg": None,
                "reason": "Vehicle anchor point is outside road ROI",
            }

        movement_unit, movement_mag = self._get_recent_motion_vector(track_id)
        if movement_unit is None:
            movement_unit = self._fallback_motion_vector_from_last_step(track_id)

        if movement_unit is None:
            self.vehicle_wrong_counter[track_id] = 0
            return {
                "inside_road_roi": True,
                "wrong_direction": False,
                "angle_deg": None,
                "reason": "Not enough motion history to classify direction",
            }

        allowed_unit = self._normalize_vector(
            self.allowed_direction[0],
            self.allowed_direction[1],
        )

        if allowed_unit is None:
            self.vehicle_wrong_counter[track_id] = 0
            return {
                "inside_road_roi": True,
                "wrong_direction": False,
                "angle_deg": None,
                "reason": "Allowed direction vector is invalid",
            }

        angle_deg = self._angle_between_vectors_deg(movement_unit, allowed_unit)

        if angle_deg > self.wrong_direction_angle_threshold_deg:
            self.vehicle_wrong_counter[track_id] += 1
        else:
            self.vehicle_wrong_counter[track_id] = max(
                0, self.vehicle_wrong_counter[track_id] - 1
            )

        wrong_direction = (
            self.vehicle_wrong_counter[track_id]
            >= self.wrong_direction_persist_frames
        )

        if wrong_direction:
            reason = (
                f"Vehicle direction is opposite to allowed flow "
                f"(angle={angle_deg:.1f} deg > threshold={self.wrong_direction_angle_threshold_deg:.1f} deg)"
            )
        else:
            reason = (
                f"Vehicle direction matches allowed flow "
                f"(angle={angle_deg:.1f} deg, threshold={self.wrong_direction_angle_threshold_deg:.1f} deg)"
            )

        return {
            "inside_road_roi": True,
            "wrong_direction": wrong_direction,
            "angle_deg": round(angle_deg, 2),
            "reason": reason,
        }

    # =========================
    # OPTIONAL METADATA PREDICTION
    # =========================
    def _predict_optional_metadata(
        self, vehicle_frame: Optional[np.ndarray]
    ) -> Tuple[str, str]:
        color_info_json = "[]"
        model_info_json = "[]"

        if vehicle_frame is None or vehicle_frame.size == 0:
            return color_info_json, model_info_json

        if self.color_classifier is not None:
            try:
                color_info = self.color_classifier.predict(vehicle_frame)
                color_info_json = json.dumps(color_info, ensure_ascii=False)
            except Exception as e:
                print(f"[WARN] Color prediction failed: {e}")

        if self.model_classifier is not None:
            try:
                model_info = self.model_classifier.predict(vehicle_frame)
                model_info_json = json.dumps(model_info, ensure_ascii=False)
            except Exception as e:
                print(f"[WARN] Model prediction failed: {e}")

        return color_info_json, model_info_json

    # =========================
    # HOUSEKEEPING
    # =========================
    def _cleanup_stale_tracks(self):
        stale_ids = [
            track_id
            for track_id, last_seen in self.last_seen_frame.items()
            if self.frame_counter - last_seen > self.stale_track_frames
        ]

        for track_id in stale_ids:
            if track_id in self.track_history:
                del self.track_history[track_id]
            if track_id in self.vehicle_motion:
                del self.vehicle_motion[track_id]
            if track_id in self.last_seen_frame:
                del self.last_seen_frame[track_id]
            if track_id in self.vehicle_wrong_counter:
                del self.vehicle_wrong_counter[track_id]

    # =========================
    # PUBLIC METHODS
    # =========================
    def process_frame_base64(self, frame_base64: str, frame_timestamp: Any):
        frame = self._decode_image_base64(frame_base64)
        if frame is None:
            return {"error": "Failed to decode the base64 image"}
        return self.process_frame(frame, frame_timestamp)

    def process_frame(self, frame: np.ndarray, frame_timestamp: Any) -> Dict[str, Any]:
        #self._initialize_classifiers()
        self.frame_counter += 1
        frame_timestamp = self._normalize_timestamp(frame_timestamp)

        response = {
            "number_of_vehicles_detected": 0,
            "detected_vehicles": [],
            "annotated_frame_base64": None,
            "original_frame_base64": None,
        }

        road_roi = self._get_scaled_road_roi(frame)

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=self.device,
            half=self.use_half,
            verbose=False,
            classes=self.track_classes,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
        )

        annotated_frame = frame.copy()
        if results and results[0] is not None:
            try:
                annotated_frame = results[0].plot()
            except Exception:
                annotated_frame = frame.copy()

        self._draw_overlay(annotated_frame, road_roi)
        response["original_frame_base64"] = self._encode_image_base64(frame)

        if (
            not results
            or results[0] is None
            or results[0].boxes is None
            or results[0].boxes.id is None
        ):
            self._cleanup_stale_tracks()
            response["annotated_frame_base64"] = self._encode_image_base64(
                annotated_frame
            )
            return response

        boxes = results[0].boxes.xywh.cpu()
        conf_list = results[0].boxes.conf.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        clss = results[0].boxes.cls.cpu().tolist()
        names = results[0].names

        for box, track_id, cls, conf_score in zip(boxes, track_ids, clss, conf_list):
            x, y, w, h = [float(v) for v in box.tolist()]
            cls = int(cls)
            label = str(names[cls])

            self.last_seen_frame[track_id] = self.frame_counter

            bbox_color = colors(cls, True)
            anchor_point = self._get_anchor_point(x, y, w, h)

            track = self.track_history[track_id]
            track.append(anchor_point)
            if len(track) > self.max_track_history:
                track.pop(0)

            if len(track) >= 2:
                points = np.array(track, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(
                    annotated_frame,
                    [points],
                    isClosed=False,
                    color=bbox_color,
                    thickness=2,
                )

            self._append_motion_sample(track_id, anchor_point, frame_timestamp)
            speed_info = self._estimate_motion(track_id)

            direction_info = self._check_wrong_direction(
                track_id=track_id,
                anchor_point=anchor_point,
                road_roi=road_roi,
            )

            vehicle_frame = self._safe_crop(frame, x, y, w, h)
            vehicle_frame_base64 = self._encode_image_base64(vehicle_frame)

            color_info_json, model_info_json = self._predict_optional_metadata(
                vehicle_frame
            )

            if direction_info["inside_road_roi"]:
                cv2.circle(
                    annotated_frame,
                    (int(anchor_point[0]), int(anchor_point[1])),
                    4,
                    (0, 255, 255),
                    -1,
                )

            if direction_info["wrong_direction"]:
                cv2.putText(
                    annotated_frame,
                    "WRONG WAY",
                    (int(x - w / 2), max(30, int(y - h / 2) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                )

            self.detected_vehicles.add(track_id)
            response["number_of_vehicles_detected"] += 1

            response["detected_vehicles"].append(
                {
                    "vehicle_id": track_id,
                    "vehicle_type": label,
                    "detection_confidence": float(conf_score.item()),
                    "vehicle_coordinates": {
                        "x": x,
                        "y": y,
                        "width": w,
                        "height": h,
                    },
                    "anchor_point": {
                        "x": anchor_point[0],
                        "y": anchor_point[1],
                    },
                    "vehicle_frame_base64": vehicle_frame_base64,
                    "vehicle_frame_timestamp": frame_timestamp.isoformat(),
                    "color_info": color_info_json,
                    "model_info": model_info_json,
                    "speed_info": speed_info,
                    "direction_info": direction_info,
                }
            )

        self._cleanup_stale_tracks()
        response["annotated_frame_base64"] = self._encode_image_base64(annotated_frame)
        return response

    def process_video(
        self,
        video_path: str,
        result_callback,
        target_fps: int = 20,
        show_window: bool = True,
    ) -> None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if source_fps <= 0:
            source_fps = 20.0

        print(f"Source video FPS: {source_fps:.2f}")
        print(f"Target processing FPS: {target_fps}")
        print(
            f"Detector config -> imgsz: {self.imgsz}, conf: {self.conf}, "
            f"iou: {self.iou}, max_det: {self.max_det}, device: {self.device}"
        )
        print(
            f"Direction config -> direction_window: {self.direction_window}, "
            f"min_motion_pixels: {self.min_direction_motion_pixels}, "
            f"wrong_direction_angle_threshold_deg: {self.wrong_direction_angle_threshold_deg}, "
            f"persist_frames: {self.wrong_direction_persist_frames}"
        )

        ratio = target_fps / source_fps
        acc = 0.0
        frame_index = 0

        try:
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    break

                frame_index += 1
                acc += ratio

                if acc < 1.0:
                    continue

                acc -= 1.0

                video_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                if video_msec and video_msec > 0:
                    timestamp = datetime(1970, 1, 1) + timedelta(
                        milliseconds=video_msec
                    )
                else:
                    timestamp = datetime(1970, 1, 1) + timedelta(
                        seconds=frame_index / source_fps
                    )

                response = self.process_frame(frame, timestamp)
                result_callback(response)

                if show_window and response.get("annotated_frame_base64"):
                    annotated_frame = self._decode_image_base64(
                        response["annotated_frame_base64"]
                    )
                    if annotated_frame is not None:
                        cv2.imshow(
                            "Vehicle Detection Tracker - One Way Direction Monitoring",
                            annotated_frame,
                        )

                if show_window and (cv2.waitKey(1) & 0xFF == ord("q")):
                    break
        finally:
            cap.release()
            if show_window:
                cv2.destroyAllWindows()