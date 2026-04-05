import json
import logging
import math
import os
import traceback
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from kafka import KafkaConsumer, KafkaProducer
from VehicleDetectionTracker.VehicleDetectionTracker import VehicleDetectionTracker


logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("frame-processor")


KAFKA_INPUT_TOPIC = os.getenv("KAFKA_INPUT_TOPIC", "iot-camera-frames")
KAFKA_OUTPUT_TOPIC = os.getenv("KAFKA_OUTPUT_TOPIC", "iot-camera-metrics")
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_GROUP_ID = os.getenv("KAFKA_GROUP_ID", "streaming-consumer-group")

SPEED_LIMIT_KMH = float(os.getenv("SPEED_LIMIT_KMH", "50"))
VIOLATION_COOLDOWN_SECONDS = float(os.getenv("VIOLATION_COOLDOWN_SECONDS", "5"))
WRONG_WAY_LABELS = {
    item.strip().lower()
    for item in os.getenv(
        "WRONG_WAY_LABELS",
        "wrong_way,wrong-way,opposite,reverse,against_traffic,against-traffic",
    ).split(",")
    if item.strip()
}


# key = f"{track_or_fallback}:{violation_type}" -> last emission timestamp float seconds
violation_cache: Dict[str, float] = {}


def is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def parse_timestamp(data: dict, message) -> Tuple[float, datetime]:
    raw_timestamp = data.get("frame_timestamp")
    if raw_timestamp is not None:
        timestamp_float = float(raw_timestamp)
    else:
        timestamp_float = float(getattr(message, "timestamp", 0) or 0)
        if timestamp_float > 1e11:
            timestamp_float /= 1000.0

    timestamp_dt = datetime.fromtimestamp(timestamp_float, tz=timezone.utc)
    return timestamp_float, timestamp_dt


def safe_float(value: Any) -> Optional[float]:
    if is_valid_number(value):
        return float(value)
    return None


def normalize_track_id(det: dict) -> Optional[str]:
    raw = det.get("vehicle_id") or det.get("track_id") or det.get("id")
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def normalize_vehicle_type(det: dict) -> str:
    value = det.get("vehicle_type") or det.get("class_name") or "unknown"
    return str(value).strip().lower() or "unknown"


def normalize_confidence(det: dict) -> Optional[float]:
    return safe_float(det.get("detection_confidence") or det.get("confidence"))


def normalize_bbox(det: dict) -> Optional[dict]:
    bbox = det.get("vehicle_coordinates") or det.get("bbox") or det.get("box")
    return bbox if isinstance(bbox, dict) else None


def normalize_speed_info(det: dict) -> dict:
    speed_info = det.get("speed_info")
    if isinstance(speed_info, dict):
        return speed_info
    return {}


def normalize_direction(det: dict, speed_info: dict) -> Optional[str]:
    label = speed_info.get("direction_label")
    if label is not None:
        return str(label).strip().lower() or None

    direction = speed_info.get("direction")
    if isinstance(direction, dict):
        label = direction.get("label") or direction.get("name")
        if label is not None:
            return str(label).strip().lower() or None

    raw = det.get("direction")
    if raw is not None:
        return str(raw).strip().lower() or None

    return None


def infer_wrong_way(det: dict, speed_info: dict, direction_label: Optional[str]) -> bool:
    if isinstance(det.get("is_wrong_way"), bool):
        return bool(det.get("is_wrong_way"))

    if direction_label and direction_label.lower() in WRONG_WAY_LABELS:
        return True

    direction = speed_info.get("direction")
    if isinstance(direction, dict):
        explicit = direction.get("is_wrong_way")
        if isinstance(explicit, bool):
            return explicit

    return False


def event_from_detection(det: dict, frame_timestamp: float, timestamp_dt: datetime) -> dict:
    speed_info = normalize_speed_info(det)
    speed_kmh = safe_float(speed_info.get("kph") or det.get("speed_kmh"))
    direction_label = normalize_direction(det, speed_info)
    is_wrong_way = infer_wrong_way(det, speed_info, direction_label)

    return {
        "time": timestamp_dt.isoformat(),
        "frame_timestamp": frame_timestamp,
        "track_id": normalize_track_id(det),
        "vehicle_type": normalize_vehicle_type(det),
        "confidence": normalize_confidence(det),
        "speed_kmh": speed_kmh,
        "direction": direction_label,
        "is_wrong_way": is_wrong_way,
        "bbox_json": normalize_bbox(det),
        "raw_json": det,
    }


def build_violation_key(track_id: Optional[str], violation_type: str, bbox: Optional[dict]) -> str:
    if track_id:
        return f"{track_id}:{violation_type}"
    return f"bbox:{json.dumps(bbox, sort_keys=True, ensure_ascii=False)}:{violation_type}"


def maybe_emit_violation(
    event: dict,
    violation_type: str,
    severity: str,
    timestamp_dt: datetime,
) -> Optional[dict]:
    cache_key = build_violation_key(event.get("track_id"), violation_type, event.get("bbox_json"))
    now_ts = timestamp_dt.timestamp()
    last_ts = violation_cache.get(cache_key)
    if last_ts is not None and (now_ts - last_ts) < VIOLATION_COOLDOWN_SECONDS:
        return None

    violation_cache[cache_key] = now_ts
    return {
        "event_time": timestamp_dt.isoformat(),
        "frame_timestamp": event.get("frame_timestamp"),
        "track_id": event.get("track_id"),
        "violation_type": violation_type,
        "vehicle_type": event.get("vehicle_type"),
        "speed_kmh": event.get("speed_kmh"),
        "direction": event.get("direction"),
        "confidence": event.get("confidence"),
        "start_time": timestamp_dt.isoformat(),
        "end_time": timestamp_dt.isoformat(),
        "severity": severity,
        "status": "new",
        "bbox_json": event.get("bbox_json"),
        "evidence_json": None,
        "raw_json": event.get("raw_json"),
    }


def violations_from_event(event: dict, timestamp_dt: datetime) -> List[dict]:
    violations: List[dict] = []

    if event.get("is_wrong_way"):
        item = maybe_emit_violation(
            event=event,
            violation_type="wrong_way",
            severity="high",
            timestamp_dt=timestamp_dt,
        )
        if item:
            violations.append(item)

    speed_kmh = event.get("speed_kmh")
    if is_valid_number(speed_kmh) and float(speed_kmh) > SPEED_LIMIT_KMH:
        item = maybe_emit_violation(
            event=event,
            violation_type="overspeed",
            severity="medium",
            timestamp_dt=timestamp_dt,
        )
        if item:
            violations.append(item)

    return violations


def extract_metrics_from_tracker_result(processed_result: dict) -> Tuple[List[dict], List[dict], dict]:
    detections = processed_result.get("detected_vehicles", [])
    if not isinstance(detections, list):
        detections = []

    total_vehicles = processed_result.get("number_of_vehicles_detected", len(detections))
    if not isinstance(total_vehicles, int):
        total_vehicles = len(detections)

    vehicle_counter = Counter()
    speeds: List[float] = []

    # Placeholder; timestamps are filled later in build_output_payload
    compact_events = []
    compact_violations = []

    for det in detections:
        if not isinstance(det, dict):
            continue
        vehicle_counter[normalize_vehicle_type(det)] += 1
        speed_info = normalize_speed_info(det)
        speed_kmh = safe_float(speed_info.get("kph") or det.get("speed_kmh"))
        if speed_kmh is not None:
            speeds.append(speed_kmh)
        compact_events.append(det)

    avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
    summary = {
        "total_vehicles": total_vehicles,
        "avg_speed_kmh": avg_speed,
        "vehicle_count_by_type": dict(vehicle_counter),
    }
    return compact_events, compact_violations, summary


def build_output_payload(input_data: dict, timestamp_float: float, timestamp_dt: datetime, tracker_result: dict) -> dict:
    raw_detections, _, summary = extract_metrics_from_tracker_result(tracker_result)

    vehicle_events: List[dict] = []
    traffic_violations: List[dict] = []

    for det in raw_detections:
        event = event_from_detection(det, frame_timestamp=timestamp_float, timestamp_dt=timestamp_dt)
        vehicle_events.append(event)
        traffic_violations.extend(violations_from_event(event, timestamp_dt=timestamp_dt))

    return {
        "frame_timestamp": timestamp_float,
        "source_topic": KAFKA_INPUT_TOPIC,
        "vehicle_events": vehicle_events,
        "traffic_violations": traffic_violations,
        "summary": {
            **summary,
            "violation_count": len(traffic_violations),
        },
    }


def main() -> None:
    logger.info("Starting standalone frame processor...")

    consumer = KafkaConsumer(
        KAFKA_INPUT_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        group_id=KAFKA_GROUP_ID,
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
        auto_offset_reset="earliest",
        max_poll_interval_ms=900000,
        max_poll_records=1,
        session_timeout_ms=120000,
        heartbeat_interval_ms=40000,
    )

    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda x: json.dumps(x, ensure_ascii=False).encode("utf-8"),
    )

    tracker = VehicleDetectionTracker()
    logger.info("Ready to process frames.")

    try:
        for message in consumer:
            try:
                data = message.value

                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except json.JSONDecodeError:
                        logger.warning("Skipping invalid JSON frame: %s", data)
                        continue

                if not isinstance(data, dict):
                    logger.warning("Skipping invalid payload type: %s", type(data))
                    continue

                frame_data = data.get("frame_data")
                if not frame_data:
                    logger.warning("Skipping frame without frame_data")
                    continue

                timestamp_float, timestamp_dt = parse_timestamp(data, message)
                tracker_result = tracker.process_frame_base64(frame_data, timestamp_dt)

                if not isinstance(tracker_result, dict):
                    logger.warning("Skipping frame because tracker result is not dict")
                    continue

                if tracker_result.get("error"):
                    logger.warning("Tracker error: %s", tracker_result.get("error"))
                    continue

                output_payload = build_output_payload(
                    input_data=data,
                    timestamp_float=timestamp_float,
                    timestamp_dt=timestamp_dt,
                    tracker_result=tracker_result,
                )

                future = producer.send(KAFKA_OUTPUT_TOPIC, value=output_payload)
                future.get(timeout=30)

                summary = output_payload["summary"]
                logger.info(
                    "Processed frame at %s | total_vehicles=%s | avg_speed=%.2f | violations=%s",
                    timestamp_float,
                    summary["total_vehicles"],
                    summary["avg_speed_kmh"],
                    summary["violation_count"],
                )

            except Exception as exc:
                logger.error("Error processing frame: %s", exc)
                logger.error(traceback.format_exc())

    finally:
        try:
            producer.flush()
            producer.close()
        except Exception:
            pass
        try:
            consumer.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()