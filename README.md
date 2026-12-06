# TrafficVision AI – Intelligent Traffic Monitoring System

**AI-Powered Traffic Object Detection, Multi-Object ByteTrack Tracking, and Interactive Traffic Analytics Dashboard built with YOLOv8, OpenCV, Streamlit, and Plotly.**

---

## Overview

TrafficVision AI is a commercial-grade computer vision dashboard that accepts traffic video feeds (`MP4`, `AVI`, `MOV`), performs frame-by-frame object detection and multi-object tracking using Ultralytics **YOLOv8** + **ByteTrack**, exports browser-playable annotated H.264 video, and generates real-time traffic analytics, timelines, and downloadable reports.

---

## Key Features

- **Dark Navy Commercial UI**: Glassmorphic elevated cards, electric blue & cyan accents, collapsible icon-driven sidebar, responsive layout, and clear visual hierarchy.
- **YOLOv8 + ByteTrack Engine**: Automatically loads `models/best.pt` if present, or falls back to `yolov8n.pt`. Tracks **Person**, **Bicycle**, **Car**, **Motorcycle**, **Bus**, and **Truck** with persistent tracking IDs.
- **Memory-Efficient Video Pipeline**: Streams video frame by frame via OpenCV with smart resolution scaling, real-time progress bar & live telemetry preview, guaranteed resource cleanup, and FFmpeg H.264 (`yuv420p` + `faststart`) browser compatibility.
- **Side-by-Side & Spotlight Video Comparison**: Compare the original uploaded video against the annotated AI detection stream and download the processed MP4 directly.
- **Interactive Plotly Analytics**:
  - Vehicle Distribution (Donut chart)
  - Object Class Distribution (Bar chart)
  - Detection Timeline (Temporal line/area chart)
  - People vs Vehicles Comparison
  - Confidence Score by Class
- **Accurate Traffic Statistics**: Clearly separates **Unique Tracked Object IDs** from **Total Frame-by-Frame Detections**, alongside video duration, FPS, processed frame count, peak congestion, and average confidence.
- **Session History & Exportable Reports**: Download frame-by-frame CSV reports (`Object Class`, `Tracking ID`, `Confidence`, `Frame Number`, `Timestamp`) plus TXT/JSON traffic summaries stored in `reports/`.

---

## Project Structure

```text
object_trafficc detector/
├── app.py                  # Streamlit dashboard & commercial UI/UX layer
├── detector.py             # YOLOv8 model loader, ByteTrack pipeline & H.264 export
├── analytics.py            # Traffic metrics, Plotly charts & CSV/summary reports
├── requirements.txt        # Python dependencies
├── README.md               # Documentation
├── .streamlit/
│   └── config.toml         # Dark theme & upload server config
├── models/                 # Place optional custom best.pt weights here
├── uploads/                # Uploaded source videos
├── outputs/                # Browser-ready annotated MP4 videos
└── reports/                # Exported CSV & summary reports
```

---

## Installation & Running

1. **Create & activate a Python virtual environment (Python 3.11 / 3.12 recommended):**

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run TrafficVision AI:**

   ```bash
   streamlit run app.py
   ```

4. **Optional Custom Model:**
   Place your trained YOLOv8 weights file at `models/best.pt`. If omitted, TrafficVision AI automatically loads `yolov8n.pt`.


## 📚 Research & Documentation

- [IEEE Research Paper](docs/traffic_vision_IEEE.pdf)
- [Paper Submission](docs/Paper_submission.pdf)
