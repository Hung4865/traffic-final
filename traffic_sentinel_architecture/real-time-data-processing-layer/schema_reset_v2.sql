-- Chỉ dùng extension mặc định
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- Xóa bảng và view cũ (để làm sạch các bảng đã tạo dang dở ở lần chạy trước)
DROP MATERIALIZED VIEW IF EXISTS traffic_stats_5p_v2 CASCADE;
DROP TABLE IF EXISTS traffic_violations_v2 CASCADE;
DROP TABLE IF EXISTS vehicle_events_v2 CASCADE;

-- Tạo bảng vehicle_events_v2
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
    minio_image_url TEXT,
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

-- Tạo bảng traffic_violations_v2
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

-- Tạo continuous aggregate view (Đã bỏ hàm hyperloglog gây lỗi)
CREATE MATERIALIZED VIEW traffic_stats_5p_v2
WITH (timescaledb.continuous) AS
SELECT
    time_bucket(INTERVAL '5 minutes', event_time) AS bucket,
    camera_id,
    COUNT(*) AS total_events,
    AVG(speed_kmh) FILTER (WHERE speed_kmh IS NOT NULL) AS avg_speed_kmh,
    MAX(speed_kmh) FILTER (WHERE speed_kmh IS NOT NULL) AS max_speed_kmh,
    COUNT(*) FILTER (WHERE wrong_direction = TRUE) AS wrong_direction_event_count
FROM vehicle_events_v2
GROUP BY bucket, camera_id;

-- Tạo refresh policy cho continuous aggregate
SELECT add_continuous_aggregate_policy(
    'traffic_stats_5p_v2',
    start_offset => INTERVAL '1 day',
    end_offset => INTERVAL '1 minute',
    schedule_interval => INTERVAL '1 minute'
);