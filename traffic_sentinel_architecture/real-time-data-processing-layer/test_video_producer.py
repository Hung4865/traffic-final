import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
from kafka import KafkaProducer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read a video, sample frames, and publish them to Kafka as base64 JPEG payloads."
    )
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument(
        "--bootstrap-server",
        default="localhost:9092",
        help="Kafka bootstrap server. Use localhost:9092 on host, kafka:9092 in container.",
    )
    parser.add_argument(
        "--topic",
        default="iot-camera-frames",
        help="Kafka input topic for frame processor",
    )
    parser.add_argument(
        "--camera-id",
        default="cam_wrong_way_001",
        help="Logical camera identifier sent in payload",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=5,
        help="Send 1 frame every N source frames",
    )
    parser.add_argument(
        "--sleep-sec",
        type=float,
        default=0.12,
        help="Delay between published frames to simulate streaming",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="JPEG quality for encoded frames (1-100)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum number of frames to publish. 0 means no limit.",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=0,
        help="Resize frame to this width before publishing. 0 keeps original size.",
    )
    parser.add_argument(
        "--resize-height",
        type=int,
        default=0,
        help="Resize frame to this height before publishing. 0 auto-scales from width or keeps original.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show live preview window while sending frames. Use only on host with GUI.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Start reading from this source-frame index",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=0,
        help="Stop when source-frame index exceeds this value. 0 means until end.",
    )
    return parser


def resize_frame(frame, width: int, height: int):
    if width <= 0 and height <= 0:
        return frame

    h, w = frame.shape[:2]
    if width > 0 and height > 0:
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    if width > 0:
        ratio = width / float(w)
        new_h = max(1, int(h * ratio))
        return cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)

    ratio = height / float(h)
    new_w = max(1, int(w * ratio))
    return cv2.resize(frame, (new_w, height), interpolation=cv2.INTER_AREA)


def encode_frame_to_base64(frame, jpeg_quality: int) -> str:
    ok, buffer = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def build_producer(bootstrap_server: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_server,
        value_serializer=lambda x: json.dumps(x).encode("utf-8"),
        linger_ms=0,
        retries=3,
        acks="all",
    )


def publish_video(args: argparse.Namespace) -> int:
    video_path = Path(args.video_path)
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return 1

    total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    print("=== Video Producer Config ===")
    print(f"video_path        : {video_path}")
    print(f"bootstrap_server  : {args.bootstrap_server}")
    print(f"topic             : {args.topic}")
    print(f"camera_id         : {args.camera_id}")
    print(f"frame_step        : {args.frame_step}")
    print(f"sleep_sec         : {args.sleep_sec}")
    print(f"jpeg_quality      : {args.jpeg_quality}")
    print(f"preview           : {args.preview}")
    print(f"source_fps        : {source_fps}")
    print(f"source_frames     : {total_source_frames}")
    print("=============================")

    producer = build_producer(args.bootstrap_server)

    if args.start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    sent_count = 0
    source_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if args.end_frame > 0 and source_index > args.end_frame:
                break

            if source_index % args.frame_step != 0:
                source_index += 1
                continue

            frame = resize_frame(frame, args.resize_width, args.resize_height)

            if args.preview:
                preview_frame = frame.copy()
                cv2.putText(
                    preview_frame,
                    f"src_frame={source_index} sent={sent_count + 1}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Wrong-way video preview", preview_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("Stopped by user (q).")
                    break

            frame_base64 = encode_frame_to_base64(frame, args.jpeg_quality)

            payload = {
                "camera_id": args.camera_id,
                "frame_timestamp": time.time(),
                "frame_data": frame_base64,
                "source_frame_index": source_index,
            }

            future = producer.send(args.topic, value=payload)
            future.get(timeout=30)

            sent_count += 1
            print(
                f"Sent frame #{sent_count} | source_frame_index={source_index} | payload_bytes={len(frame_base64)}"
            )

            if args.max_frames > 0 and sent_count >= args.max_frames:
                break

            source_index += 1
            time.sleep(args.sleep_sec)

    finally:
        producer.flush()
        producer.close()
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()

    print(f"Done. Total frames sent: {sent_count}")
    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.frame_step <= 0:
        print("--frame-step must be >= 1")
        sys.exit(1)

    if not (1 <= args.jpeg_quality <= 100):
        print("--jpeg-quality must be between 1 and 100")
        sys.exit(1)

    sys.exit(publish_video(args))


if __name__ == "__main__":
    main()
