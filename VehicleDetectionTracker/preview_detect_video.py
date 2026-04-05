import json
from pathlib import Path

from VehicleDetectionTracker import VehicleDetectionTracker

VIDEO_PATH = r"C:\Users\PhamHung\Downloads\DA\Traffic-Moniter-System-main\traffic_sentinel_architecture\real-time-data-processing-layer\Advanced Traffic Insights Wrong-way Driving.mp4"

def on_result(response: dict):
    print(
        json.dumps(
            {
                "number_of_vehicles_detected": response.get("number_of_vehicles_detected", 0),
                "detected_vehicle_ids": [
                    v.get("vehicle_id") for v in response.get("detected_vehicles", [])
                ],
                "detected_vehicle_types": [
                    v.get("vehicle_type") for v in response.get("detected_vehicles", [])
                ],
                "directions": [
                    (v.get("speed_info") or {}).get("direction_label")
                    for v in response.get("detected_vehicles", [])
                ],
            },
            ensure_ascii=False,
        )
    )

def main():
    video_path = Path(VIDEO_PATH)
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    tracker = VehicleDetectionTracker(
        model_path="yolov8n.pt",
        enable_classifiers=False,
        meter_per_pixel=None,
        max_track_history=30,
        max_speed_samples=10,
        track_classes=(2, 3, 5, 7),
    )

    tracker.process_video(
        video_path=str(video_path),
        result_callback=on_result,
        target_fps=20,
        show_window=True,
    )

if __name__ == "__main__":
    main()