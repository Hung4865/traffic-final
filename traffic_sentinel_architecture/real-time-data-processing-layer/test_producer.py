import base64
import json
import sys
import time
from pathlib import Path

from kafka import KafkaProducer

BOOTSTRAP_SERVERS = "kafka:9092"
TOPIC = "iot-camera-frames"


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_producer.py /path/to/test_frame.jpg")
        sys.exit(1)

    image_path = Path(sys.argv[1])
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    frame_base64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")

    payload = {
        "camera_id": "cam_001",
        "frame_timestamp": time.time(),
        "frame_data": frame_base64
    }

    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        value_serializer=lambda x: json.dumps(x).encode("utf-8"),
    )

    future = producer.send(TOPIC, value=payload)
    future.get(timeout=30)
    producer.flush()
    producer.close()

    print("Sent 1 test frame to Kafka topic:", TOPIC)


if __name__ == "__main__":
    main()