import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from VehicleDetectionTracker.VehicleDetectionTracker import VehicleDetectionTracker


VIDEO_PATH = PROJECT_DIR / "Advanced Traffic Insights Wrong-way Driving.mp4"
MODEL_PATH = PROJECT_DIR / "VehicleDetectionTracker" / "best.pt"


def on_result(response: dict):
    detected = response.get("detected_vehicles", [])
    wrong_way_count = 0

    short_items = []
    for v in detected:
        direction_info = v.get("direction_info") or {}
        speed_info = v.get("speed_info") or {}

        if direction_info.get("wrong_direction", False):
            wrong_way_count += 1

        short_items.append(
            {
                "vehicle_id": v.get("vehicle_id"),
                "vehicle_type": v.get("vehicle_type"),
                "confidence": round(float(v.get("detection_confidence", 0)), 3),
                "direction_label": speed_info.get("direction_label"),
                "wrong_direction": direction_info.get("wrong_direction"),
                "angle_deg": direction_info.get("angle_deg"),
            }
        )

    print(
        json.dumps(
            {
                "number_of_vehicles_detected": response.get(
                    "number_of_vehicles_detected", 0
                ),
                "wrong_way_count": wrong_way_count,
                "vehicles": short_items[:8],
            },
            ensure_ascii=False,
        )
    )


def main():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy video: {VIDEO_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy model: {MODEL_PATH}")

    tracker = VehicleDetectionTracker(
        model_path=str(MODEL_PATH),
        enable_classifiers=False,
        imgsz=1280,
        conf=0.10,
        iou=0.50,
        max_det=700,
        direction_window=8,
        min_direction_motion_pixels=18.0,
        wrong_direction_angle_threshold_deg=110.0,
        wrong_direction_persist_frames=3,
        stale_track_frames=150,
    )

    tracker.process_video(
        video_path=str(VIDEO_PATH),
        result_callback=on_result,
        target_fps=20,
        show_window=True,
    )


if __name__ == "__main__":
    main()