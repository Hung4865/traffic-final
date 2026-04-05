import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import psycopg2
from psycopg2.extras import Json, execute_values
from pyflink.common.serialization import SimpleStringSchema
from pyflink.common.typeinfo import Types
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import FlinkKafkaConsumer


def get_env(name: str, default: str) -> str:
    value = os.getenv(name, default)
    return value.strip() if isinstance(value, str) else default


KAFKA_BOOTSTRAP_SERVERS = get_env("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_METRICS_TOPIC = get_env("KAFKA_OUTPUT_TOPIC", get_env("KAFKA_METRICS_TOPIC", "iot-camera-metrics"))
FLINK_GROUP_ID = get_env("FLINK_GROUP_ID", "flink-processor-metrics-v2")
TIMESCALEDB_URL = get_env(
    "TIMESCALEDB_URL",
    "postgresql://postgres:supersecretpostgres@timescaledb:5432/traffic_metrics",
)

LOG_FILE = "/tmp/flink_metrics_sink.log"

_db_conn = None
_schema_ready = False


def log_line(message: str) -> None:
    line = f"[FlinkPy] {datetime.now(timezone.utc).isoformat()} | {message}"
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass

    try:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def parse_dt(value: Any) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)

    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e11:
            ts /= 1000.0
        return datetime.fromtimestamp(ts, tz=timezone.utc)

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return datetime.now(timezone.utc)

        try:
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            try:
                ts = float(text)
                if ts > 1e11:
                    ts /= 1000.0
                return datetime.fromtimestamp(ts, tz=timezone.utc)
            except Exception:
                return datetime.now(timezone.utc)

    return datetime.now(timezone.utc)


def get_db_conn():
    global _db_conn
    if _db_conn is None or _db_conn.closed != 0:
        _db_conn = psycopg2.connect(TIMESCALEDB_URL)
        _db_conn.autocommit = False
    return _db_conn


SCHEMA_SQL = '''
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS vehicle_events_v2 (
    event_id BIGSERIAL,
    event_time TIMESTAMPTZ NOT NULL,
    camera_id TEXT,
    frame_timestamp DOUBLE PRECISION,
    track_id TEXT,
    vehicle_type TEXT,
    detection_confidence DOUBLE PRECISION,
    speed_kmh DOUBLE PRECISION,
    pixels_per_second DOUBLE PRECISION,
    direction_label TEXT,
    inside_road_roi BOOLEAN,
    wrong_direction BOOLEAN NOT NULL DEFAULT FALSE,
    direction_angle_deg DOUBLE PRECISION,
    direction_reason TEXT,
    anchor_x DOUBLE PRECISION,
    anchor_y DOUBLE PRECISION,
    bbox_json JSONB,
    raw_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (event_time, event_id)
);

SELECT create_hypertable('vehicle_events_v2', 'event_time', if_not_exists => TRUE, migrate_data => TRUE);

CREATE INDEX IF NOT EXISTS idx_vehicle_events_v2_track_time
    ON vehicle_events_v2 (track_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_vehicle_events_v2_camera_time
    ON vehicle_events_v2 (camera_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_vehicle_events_v2_wrong_direction_time
    ON vehicle_events_v2 (wrong_direction, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_vehicle_events_v2_vehicle_type_time
    ON vehicle_events_v2 (vehicle_type, event_time DESC);

CREATE TABLE IF NOT EXISTS traffic_violations_v2 (
    violation_id BIGSERIAL,
    event_time TIMESTAMPTZ NOT NULL,
    camera_id TEXT,
    frame_timestamp DOUBLE PRECISION,
    track_id TEXT,
    violation_type TEXT NOT NULL,
    vehicle_type TEXT,
    detection_confidence DOUBLE PRECISION,
    speed_kmh DOUBLE PRECISION,
    direction_label TEXT,
    direction_angle_deg DOUBLE PRECISION,
    severity TEXT NOT NULL DEFAULT 'high',
    status TEXT NOT NULL DEFAULT 'new',
    anchor_x DOUBLE PRECISION,
    anchor_y DOUBLE PRECISION,
    bbox_json JSONB,
    evidence_json JSONB,
    raw_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (event_time, violation_id)
);

SELECT create_hypertable('traffic_violations_v2', 'event_time', if_not_exists => TRUE, migrate_data => TRUE);

CREATE INDEX IF NOT EXISTS idx_traffic_violations_v2_track_time
    ON traffic_violations_v2 (track_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_traffic_violations_v2_camera_time
    ON traffic_violations_v2 (camera_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_traffic_violations_v2_type_time
    ON traffic_violations_v2 (violation_type, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_traffic_violations_v2_status_time
    ON traffic_violations_v2 (status, event_time DESC);
'''

VIEW_SQL = '''
CREATE MATERIALIZED VIEW traffic_stats_5p_v2
WITH (timescaledb.continuous) AS
SELECT
    time_bucket(INTERVAL '5 minutes', event_time) AS bucket,
    camera_id,
    COUNT(*) AS total_events,
    COUNT(DISTINCT track_id) FILTER (WHERE track_id IS NOT NULL AND track_id <> '') AS unique_tracks,
    AVG(speed_kmh) FILTER (WHERE speed_kmh IS NOT NULL) AS avg_speed_kmh,
    MAX(speed_kmh) FILTER (WHERE speed_kmh IS NOT NULL) AS max_speed_kmh,
    COUNT(*) FILTER (WHERE wrong_direction = TRUE) AS wrong_direction_event_count
FROM vehicle_events_v2
GROUP BY bucket, camera_id;
'''

POLICY_SQL = '''
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM timescaledb_information.jobs 
        WHERE hypertable_name = (SELECT materialization_hypertable_name 
                                 FROM timescaledb_information.continuous_aggregates 
                                 WHERE view_name = 'traffic_stats_5p_v2')
    ) THEN
        PERFORM add_continuous_aggregate_policy(
            'traffic_stats_5p_v2',
            start_offset => INTERVAL '1 day',
            end_offset => INTERVAL '1 minute',
            schedule_interval => INTERVAL '1 minute'
        );
    END IF;
END $$;
'''


def ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return

    conn = get_db_conn()
    with conn.cursor() as cursor:
        cursor.execute(SCHEMA_SQL)

        cursor.execute(
            '''
            SELECT 1
            FROM timescaledb_information.continuous_aggregates
            WHERE view_name = 'traffic_stats_5p_v2'
            LIMIT 1
            '''
        )
        view_exists = cursor.fetchone() is not None

        if not view_exists:
            cursor.execute(VIEW_SQL)
            log_line("created continuous aggregate traffic_stats_5p_v2")
        else:
            log_line("continuous aggregate traffic_stats_5p_v2 already exists; skip create")

        cursor.execute(
            '''
            SELECT 1
            FROM timescaledb_information.jobs j
            JOIN timescaledb_information.continuous_aggregates c
              ON j.hypertable_name = c.materialization_hypertable_name
            WHERE c.view_name = 'traffic_stats_5p_v2'
            LIMIT 1
            '''
        )
        policy_exists = cursor.fetchone() is not None

        if not policy_exists:
            cursor.execute(POLICY_SQL)
            log_line("created refresh policy for traffic_stats_5p_v2")
        else:
            log_line("refresh policy for traffic_stats_5p_v2 already exists; skip create")

    conn.commit()
    _schema_ready = True
    log_line("schema ensured")


def normalize_vehicle_event(item: Dict[str, Any], root_payload: Dict) -> Tuple[Any, ...]:
    # Đồng bộ tên trường từ AI sang Database
    return (
        parse_dt(item.get("time") or item.get("event_time")), # Ưu tiên 'time' từ AI
        item.get("camera_id") or root_payload.get("camera_id") or "cam_001",
        float(item.get("frame_timestamp")) if is_valid_number(item.get("frame_timestamp")) else None,
        str(item.get("track_id")) if item.get("track_id") is not None else None,
        item.get("vehicle_type"),
        float(item.get("confidence") or item.get("detection_confidence") or 0),
        float(item.get("speed_kmh")) if is_valid_number(item.get("speed_kmh")) else None,
        float(item.get("pixels_per_second")) if is_valid_number(item.get("pixels_per_second")) else None,
        item.get("direction_label"),
        bool(item.get("inside_road_roi")) if item.get("inside_road_roi") is not None else None,
        bool(item.get("is_wrong_way") or item.get("wrong_direction", False)),
        float(item.get("direction_angle_deg")) if is_valid_number(item.get("direction_angle_deg")) else None,
        item.get("direction_reason"),
        float(item.get("anchor_x")) if is_valid_number(item.get("anchor_x")) else None,
        float(item.get("anchor_y")) if is_valid_number(item.get("anchor_y")) else None,
        Json(item.get("bbox_json")) if item.get("bbox_json") is not None else None,
        Json(item.get("raw_json")) if item.get("raw_json") is not None else None,
    )


def normalize_violation_event(item: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        parse_dt(item.get("event_time")),
        item.get("camera_id"),
        float(item.get("frame_timestamp")) if is_valid_number(item.get("frame_timestamp")) else None,
        str(item.get("track_id")) if item.get("track_id") is not None else None,
        item.get("violation_type"),
        item.get("vehicle_type"),
        float(item.get("detection_confidence")) if is_valid_number(item.get("detection_confidence")) else None,
        float(item.get("speed_kmh")) if is_valid_number(item.get("speed_kmh")) else None,
        item.get("direction_label"),
        float(item.get("direction_angle_deg")) if is_valid_number(item.get("direction_angle_deg")) else None,
        item.get("severity") or "high",
        item.get("status") or "new",
        float(item.get("anchor_x")) if is_valid_number(item.get("anchor_x")) else None,
        float(item.get("anchor_y")) if is_valid_number(item.get("anchor_y")) else None,
        Json(item.get("bbox_json")) if item.get("bbox_json") is not None else None,
        Json(item.get("evidence_json")) if item.get("evidence_json") is not None else None,
        Json(item.get("raw_json")) if item.get("raw_json") is not None else None,
    )


from pyflink.datastream import MapFunction

class PostgresSinkFunction(MapFunction):
    def open(self, runtime_context):
        log_line("Opening database connection on TaskManager...")
        self.conn = psycopg2.connect(TIMESCALEDB_URL)
        self.conn.autocommit = False

    def map(self, value):
        try:
            payload = json.loads(value)
            if not isinstance(payload, dict): return "SKIP"

            vehicle_items = payload.get("vehicle_events") or []
            violation_items = payload.get("traffic_violations") or []

            vehicle_rows = [normalize_vehicle_event(item, payload) for item in vehicle_items if isinstance(item, dict)]
            violation_rows = [normalize_violation_event(item) for item in violation_items if isinstance(item, dict)]

            with self.conn.cursor() as cursor:
                if vehicle_rows:
                    execute_values(cursor, '''
                        INSERT INTO vehicle_events_v2 (
                            event_time, camera_id, frame_timestamp, track_id, vehicle_type,
                            detection_confidence, speed_kmh, pixels_per_second, direction_label,
                            inside_road_roi, wrong_direction, direction_angle_deg, direction_reason,
                            anchor_x, anchor_y, bbox_json, raw_json
                        ) VALUES %s
                    ''', vehicle_rows)

                if violation_rows:
                    execute_values(cursor, '''
                        INSERT INTO traffic_violations_v2 (
                            event_time, camera_id, frame_timestamp, track_id, violation_type,
                            vehicle_type, detection_confidence, speed_kmh, direction_label,
                            direction_angle_deg, severity, status, anchor_x, anchor_y,
                            bbox_json, evidence_json, raw_json
                        ) VALUES %s
                    ''', violation_rows)
            
            self.conn.commit()
            if vehicle_rows or violation_rows:
                log_line(f"Inserted {len(vehicle_rows)} events and {len(violation_rows)} violations.")
            return "OK"
        except Exception as e:
            if hasattr(self, 'conn') and self.conn: self.conn.rollback()
            log_line(f"Runtime Error: {e}")
            return "ERROR"

    def close(self):
        if hasattr(self, 'conn') and self.conn:
            self.conn.close()
            log_line("Closed DB connection.")

def main() -> None:
    try:
        ensure_schema()
        global _db_conn
        if _db_conn:
            _db_conn.close()
            _db_conn = None
    except Exception as e:
        log_line(f"Schema init warning: {e}")

    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)

    # ĐỊNH NGHĨA CONSUMER TẠI ĐÂY
    kafka_props = {
        "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
        "group.id": FLINK_GROUP_ID
    }
    consumer = FlinkKafkaConsumer(
        topics=KAFKA_METRICS_TOPIC,
        deserialization_schema=SimpleStringSchema(),
        properties=kafka_props
    )
    consumer.set_start_from_latest()

    stream = env.add_source(consumer)
    stream.map(PostgresSinkFunction(), output_type=Types.STRING()).print()

    env.execute("Traffic Data Pipeline")

if __name__ == "__main__":
    main()