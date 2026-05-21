# Intelligent Transportation System

A real-time data engineering pipeline for wrong-way vehicle detection.

## System Architecture

![Architecture Diagram](Diagram%20(2).png)

## Vehicle Detection

![YOLOv8 Detection](image.png)

## Tech Stack

* **Ingestion:** MQTT, Apache NiFi
* **Message Broker:** Apache Kafka
* **Processing & Computer Vision:** Apache Flink, YOLOv8
* **Storage:** TimescaleDB, MinIO
* **DevOps & Visualization:** Docker, Grafana

## Data Flow

1. Edge devices send raw camera feeds via MQTT to Apache NiFi.
2. Apache NiFi routes the payloads into Kafka to decouple ingestion.
3. YOLOv8 operates centrally to detect vehicles in real-time.
4. Apache Flink executes stateful stream processing on detected events.
5. TimescaleDB persists time-series metrics, while MinIO archives image evidence.
6. Grafana visualizes live traffic metrics and triggers violation alerts.
