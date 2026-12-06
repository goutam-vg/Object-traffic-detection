"""
TrafficVision AI - YOLOv8 Object Detection & ByteTrack Video Processing Engine.

Handles model loading (preferring models/best.pt with fallback to yolov8n.pt),
video validation, frame-by-frame ByteTrack tracking, bounding-box rendering,
browser-compatible H.264 MP4 export, and robust error handling.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Project root & standard directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov"}

# Canonical traffic classes supported by TrafficVision AI
TARGET_CLASSES: Tuple[str, ...] = (
    "Person",
    "Bicycle",
    "Car",
    "Motorcycle",
    "Bus",
    "Truck",
)

VEHICLE_CLASSES: Tuple[str, ...] = (
    "Car",
    "Motorcycle",
    "Bus",
    "Truck",
    "Bicycle",
)

# COCO default class ID -> Display Name mapping
COCO_CLASS_MAP: Dict[int, str] = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

# BGR color palette per class for crisp bounding boxes on dark/daylight scenes
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Person": (238, 211, 34),      # Cyan (#22D3EE)
    "Bicycle": (129, 185, 16),     # Emerald (#10B981)
    "Car": (246, 130, 59),         # Electric Blue (#3B82F6)
    "Motorcycle": (246, 92, 139),  # Violet (#8B5CF6)
    "Bus": (11, 158, 245),         # Amber (#F59E0B)
    "Truck": (22, 115, 249),       # Coral Orange (#F97316)
}


def ensure_directories() -> None:
    """Create required workspace folders if they do not already exist."""
    for directory in (MODELS_DIR, UPLOADS_DIR, OUTPUTS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelStatus:
    """Represents the loading state and metadata of the YOLOv8 model."""

    loaded: bool
    model_name: str
    model_path: str
    device: str = "cpu"
    source: str = "yolov8n.pt"
    target_class_ids: List[int] = field(default_factory=list)
    class_id_to_name: Dict[int, str] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class VideoMetadata:
    """Validated metadata extracted from an input video file."""

    filename: str
    filepath: str
    width: int
    height: int
    output_width: int
    output_height: int
    fps: float
    total_frames: int
    duration_seconds: float
    file_size_mb: float


@dataclass
class DetectionResult:
    """Structured output returned after processing a traffic video."""

    success: bool
    input_video_path: str
    output_video_path: str
    video_metadata: Optional[VideoMetadata]
    detections_df: pd.DataFrame
    processed_frames: int
    processing_time_seconds: float
    confidence_threshold: float
    model_name: str
    warning_message: Optional[str] = None
    error_message: Optional[str] = None


def resolve_model_path() -> Tuple[str, str]:
    """
    Determine which YOLOv8 weights file to load.

    Priority:
      1. models/best.pt (if present and non-empty)
      2. models/yolov8n.pt (if locally cached in models/)
      3. yolov8n.pt (Ultralytics auto-download / cache)
    """
    ensure_directories()
    custom_weights = MODELS_DIR / "best.pt"
    if custom_weights.is_file() and custom_weights.stat().st_size > 0:
        return str(custom_weights), "models/best.pt (Custom)"

    local_nano = MODELS_DIR / "yolov8n.pt"
    if local_nano.is_file() and local_nano.stat().st_size > 0:
        return str(local_nano), "models/yolov8n.pt"

    return "yolov8n.pt", "yolov8n.pt (Pretrained COCO)"


def _map_model_classes(model: Any) -> Tuple[List[int], Dict[int, str]]:
    """
    Match model class names against supported TrafficVision classes.
    Falls back to standard COCO IDs if names match standard COCO conventions.
    """
    canonical_lookup = {name.lower(): name for name in TARGET_CLASSES}
    # Common label aliases in custom traffic datasets
    aliases = {
        "pedestrian": "Person",
        "people": "Person",
        "motorbike": "Motorcycle",
        "bike": "Bicycle",
        "cycle": "Bicycle",
    }

    names_dict = getattr(model, "names", None) or {}
    if isinstance(names_dict, (list, tuple)):
        names_dict = {idx: str(name) for idx, name in enumerate(names_dict)}

    matched_ids: List[int] = []
    id_to_name: Dict[int, str] = {}

    for cls_id, raw_name in names_dict.items():
        normalized = str(raw_name).strip().lower()
        if normalized in canonical_lookup:
            matched_ids.append(int(cls_id))
            id_to_name[int(cls_id)] = canonical_lookup[normalized]
        elif normalized in aliases:
            matched_ids.append(int(cls_id))
            id_to_name[int(cls_id)] = aliases[normalized]

    if not matched_ids:
        # Fallback if a custom model has completely custom labels or missing names
        matched_ids = list(COCO_CLASS_MAP.keys())
        id_to_name = dict(COCO_CLASS_MAP)

    return sorted(matched_ids), id_to_name


def load_yolo_model() -> Tuple[Optional[Any], ModelStatus]:
    """
    Load the YOLOv8 model and inspect available compute device and classes.

    Returns:
        Tuple of (YOLO model instance or None, ModelStatus object)
    """
    model_path, source_label = resolve_model_path()
    try:
        import torch
        from ultralytics import YOLO

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = YOLO(model_path)
        target_ids, id_to_name = _map_model_classes(model)

        status = ModelStatus(
            loaded=True,
            model_name=Path(model_path).name,
            model_path=model_path,
            device=device.upper(),
            source=source_label,
            target_class_ids=target_ids,
            class_id_to_name=id_to_name,
        )
        return model, status
    except Exception as exc:
        logger.exception("Failed to load YOLOv8 model from %s", model_path)
        status = ModelStatus(
            loaded=False,
            model_name=Path(model_path).name,
            model_path=model_path,
            source=source_label,
            error=f"Model initialization error ({model_path}): {exc}",
        )
        return None, status


def _compute_even_resize(width: int, height: int, max_width: int = 1280) -> Tuple[int, int]:
    """
    Scale dimensions proportionally to fit max_width while ensuring
    both width and height are positive even integers (required by H.264 yuv420p).
    """
    if width <= 0 or height <= 0:
        return 640, 360

    scale = min(1.0, max_width / float(width))
    new_w = max(2, int(round(width * scale)))
    new_h = max(2, int(round(height * scale)))

    # Force even dimensions
    if new_w % 2 != 0:
        new_w = max(2, new_w - 1)
    if new_h % 2 != 0:
        new_h = max(2, new_h - 1)
    return new_w, new_h


def validate_video_file(video_path: str | Path, max_width: int = 1280) -> Tuple[Optional[VideoMetadata], Optional[str]]:
    """
    Validate an uploaded/selected video file without loading frames into RAM.

    Checks file existence, extension, non-zero byte size, OpenCV container opening,
    and readability of the first video frame.
    """
    path = Path(video_path)
    if not path.is_file():
        return None, f"Video file not found: {path.name}"

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return None, (
            f"Unsupported video format '{path.suffix or 'unknown'}'. "
            "Please upload an MP4, AVI, or MOV file."
        )

    file_size = path.stat().st_size
    if file_size == 0:
        return None, f"The uploaded video '{path.name}' is empty (0 bytes)."

    cap: Optional[cv2.VideoCapture] = None
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None, (
                f"Unable to open '{path.name}'. The file may be corrupted or use an unsupported codec."
            )

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            return None, (
                f"Video '{path.name}' contains no readable frames. It may be corrupted or incomplete."
            )

        height, width = first_frame.shape[:2]
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if 1.0 <= raw_fps <= 240.0 else 25.0

        raw_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if raw_frame_count <= 0:
            # Estimate frame count cleanly if container header lacks it
            count = 1
            while True:
                grabbed = cap.grab()
                if not grabbed:
                    break
                count += 1
            total_frames = count
        else:
            total_frames = raw_frame_count

        duration = round(total_frames / fps, 2) if fps > 0 else 0.0
        out_w, out_h = _compute_even_resize(width, height, max_width=max_width)

        metadata = VideoMetadata(
            filename=path.name,
            filepath=str(path.resolve()),
            width=width,
            height=height,
            output_width=out_w,
            output_height=out_h,
            fps=round(fps, 2),
            total_frames=total_frames,
            duration_seconds=duration,
            file_size_mb=round(file_size / (1024 * 1024), 2),
        )
        return metadata, None
    except Exception as exc:
        logger.exception("Video validation failed for %s", path)
        return None, f"Failed to inspect video '{path.name}': {exc}"
    finally:
        if cap is not None:
            cap.release()


def _find_ffmpeg_candidates() -> List[str]:
    """Return deduplicated candidate FFmpeg executables (system PATH + imageio-ffmpeg)."""
    candidates: List[str] = []
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        candidates.append(system_ffmpeg)

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file() and exe not in candidates:
            candidates.append(exe)
    except Exception:
        pass

    return candidates


def convert_to_browser_mp4(raw_video_path: Path, final_output_path: Path) -> Tuple[bool, Optional[str]]:
    """
    Transcode OpenCV video output to H.264 (yuv420p + faststart) MP4
    for guaranteed playback across Chrome, Edge, Firefox, and Safari.
    """
    candidates = _find_ffmpeg_candidates()
    if not candidates:
        return False, (
            "FFmpeg executable not found for H.264 browser conversion. "
            "Install FFmpeg or imageio-ffmpeg to enable browser video playback."
        )

    last_error = "Unknown conversion error"
    for ffmpeg_exe in candidates:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(raw_video_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "baseline",
            "-level",
            "3.1",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            "-an",
            str(final_output_path),
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if proc.returncode == 0 and final_output_path.is_file() and final_output_path.stat().st_size > 0:
                return True, None
            err_tail = (proc.stderr or proc.stdout or "Unknown conversion error")[-400:]
            last_error = f"Browser video conversion failed: {err_tail}"
        except subprocess.TimeoutExpired:
            last_error = "Browser video conversion timed out while encoding MP4."
        except Exception as exc:
            last_error = f"Video conversion error: {exc}"

    return False, last_error


def _draw_detection_box(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    class_name: str,
    confidence: float,
    track_id: Optional[int],
) -> None:
    """Draw a high-contrast bounding box, corner accents, and label pill on a frame."""
    h, w = frame.shape[:2]
    color = CLASS_COLORS_BGR.get(class_name, (238, 211, 34))
    thickness = max(2, min(4, int(round(min(w, h) / 360))))
    font_scale = max(0.48, min(0.75, min(w, h) / 1000.0))
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Main bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

    # Subtle corner brackets for commercial CV aesthetic
    corner_len = max(8, min(20, (x2 - x1) // 4, (y2 - y1) // 4))
    accent_thickness = thickness + 1
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), color, accent_thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), color, accent_thickness, cv2.LINE_AA)

    # Construct label: Class Name + Track ID (when available) + Confidence %
    id_part = f" #{track_id}" if track_id is not None else ""
    label = f"{class_name}{id_part} {confidence * 100:.0f}%"

    (txt_w, txt_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
    pad_x = 6
    pad_y = 4
    box_h = txt_h + baseline + pad_y * 2
    box_w = txt_w + pad_x * 2

    label_y1 = max(0, y1 - box_h)
    label_y2 = label_y1 + box_h
    label_x1 = max(0, min(x1, w - box_w))
    label_x2 = min(w, label_x1 + box_w)

    cv2.rectangle(frame, (label_x1, label_y1), (label_x2, label_y2), color, -1)

    # Choose crisp dark or light text depending on background brightness
    luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (10, 15, 30) if luminance > 155 else (255, 255, 255)
    cv2.putText(
        frame,
        label,
        (label_x1 + pad_x, label_y2 - baseline - pad_y + 1),
        font,
        font_scale,
        text_color,
        1,
        lineType=cv2.LINE_AA,
    )


def _draw_hud_overlay(
    frame: np.ndarray,
    frame_idx: int,
    total_frames: int,
    active_counts: Dict[str, int],
) -> None:
    """Render a compact dark-navy HUD telemetry strip on the top-left of the frame."""
    active_total = sum(active_counts.values())
    hud_text = f"TrafficVision AI  |  Frame {frame_idx}/{total_frames}  |  Active: {active_total}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    (tw, th), _ = cv2.getTextSize(hud_text, font, scale, 1)

    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (28 + tw, 26 + th), (24, 15, 8), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (12, 12), (28 + tw, 26 + th), (238, 211, 34), 1)
    cv2.putText(frame, hud_text, (20, 20 + th - 2), font, scale, (245, 248, 255), 1, cv2.LINE_AA)


def _reset_model_tracker(model: Any) -> None:
    """Reset Ultralytics predictor/tracker state so IDs start cleanly per video."""
    try:
        if getattr(model, "predictor", None) is not None:
            model.predictor = None
    except Exception:
        pass


def process_video_with_yolo(
    video_path: str | Path,
    model: Any,
    model_status: ModelStatus,
    confidence_threshold: float = 0.35,
    max_width: int = 1280,
    show_hud: bool = True,
    progress_callback: Optional[Callable[[int, int, Optional[np.ndarray], Dict[str, int]], None]] = None,
) -> DetectionResult:
    """
    Process a traffic video frame-by-frame using YOLOv8 + ByteTrack.

    Streams frames from disk without loading the entire video into memory,
    saves a browser-compatible H.264 MP4 in outputs/, and returns structured
    frame-level detection records.
    """
    ensure_directories()
    start_time = time.perf_counter()

    if model is None or not model_status.loaded:
        return DetectionResult(
            success=False,
            input_video_path=str(video_path),
            output_video_path="",
            video_metadata=None,
            detections_df=pd.DataFrame(),
            processed_frames=0,
            processing_time_seconds=0.0,
            confidence_threshold=confidence_threshold,
            model_name=model_status.model_name,
            error_message=model_status.error or "YOLOv8 model is not loaded.",
        )

    metadata, validation_error = validate_video_file(video_path, max_width=max_width)
    if validation_error or metadata is None:
        return DetectionResult(
            success=False,
            input_video_path=str(video_path),
            output_video_path="",
            video_metadata=None,
            detections_df=pd.DataFrame(),
            processed_frames=0,
            processing_time_seconds=0.0,
            confidence_threshold=confidence_threshold,
            model_name=model_status.model_name,
            error_message=validation_error or "Invalid video file.",
        )

    in_path = Path(metadata.filepath)
    timestamp_tag = time.strftime("%Y%m%d_%H%M%S")
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in in_path.stem)
    final_output_path = OUTPUTS_DIR / f"{safe_stem}_{timestamp_tag}_annotated.mp4"

    temp_fd, temp_raw_str = tempfile.mkstemp(prefix="tv_raw_", suffix=".mp4", dir=str(OUTPUTS_DIR))
    os.close(temp_fd)
    temp_raw_path = Path(temp_raw_str)

    cap: Optional[cv2.VideoCapture] = None
    writer: Optional[cv2.VideoWriter] = None
    records: List[Dict[str, Any]] = []
    processed_frames = 0

    try:
        _reset_model_tracker(model)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video stream for '{in_path.name}'.")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(temp_raw_path),
            fourcc,
            metadata.fps,
            (metadata.output_width, metadata.output_height),
        )
        if not writer.isOpened():
            raise RuntimeError("Failed to initialize OpenCV VideoWriter for annotated output.")

        live_unique_ids: Dict[str, set] = {cls_name: set() for cls_name in TARGET_CLASSES}
        preview_interval = max(1, metadata.total_frames // 25)
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frame_idx += 1
            if (frame.shape[1], frame.shape[0]) != (metadata.output_width, metadata.output_height):
                frame = cv2.resize(
                    frame,
                    (metadata.output_width, metadata.output_height),
                    interpolation=cv2.INTER_AREA,
                )

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=float(confidence_threshold),
                classes=model_status.target_class_ids,
                verbose=False,
            )

            active_frame_counts: Dict[str, int] = {}
            timestamp_sec = round((frame_idx - 1) / metadata.fps, 3)

            if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                id_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

                for idx in range(len(xyxy_arr)):
                    cls_id = int(cls_arr[idx])
                    class_name = model_status.class_id_to_name.get(cls_id)
                    if not class_name:
                        continue

                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy_arr[idx]]
                    x1 = max(0, min(x1, metadata.output_width - 1))
                    y1 = max(0, min(y1, metadata.output_height - 1))
                    x2 = max(0, min(x2, metadata.output_width - 1))
                    y2 = max(0, min(y2, metadata.output_height - 1))

                    conf_val = float(conf_arr[idx])
                    track_id = int(id_arr[idx]) if id_arr is not None else None

                    _draw_detection_box(frame, x1, y1, x2, y2, class_name, conf_val, track_id)

                    active_frame_counts[class_name] = active_frame_counts.get(class_name, 0) + 1
                    if track_id is not None and class_name in live_unique_ids:
                        live_unique_ids[class_name].add(track_id)

                    records.append(
                        {
                            "object_class": class_name,
                            "tracking_id": track_id,
                            "confidence": round(conf_val, 4),
                            "frame_number": frame_idx,
                            "timestamp": timestamp_sec,
                        }
                    )

            if show_hud:
                _draw_hud_overlay(frame, frame_idx, max(metadata.total_frames, frame_idx), active_frame_counts)

            writer.write(frame)
            processed_frames += 1

            if progress_callback is not None:
                send_preview = (frame_idx == 1) or (frame_idx % preview_interval == 0)
                preview_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if send_preview else None
                live_summary = {k: len(v) for k, v in live_unique_ids.items()}
                progress_callback(processed_frames, max(metadata.total_frames, processed_frames), preview_rgb, live_summary)

        # Ensure buffers flush to disk before FFmpeg transcode
        writer.release()
        writer = None
        cap.release()
        cap = None

        if processed_frames == 0:
            raise RuntimeError("No frames were decoded from the input video.")

        # Update metadata with exact decoded frame count & duration
        metadata.total_frames = processed_frames
        metadata.duration_seconds = round(processed_frames / metadata.fps, 2)

        converted, conv_error = convert_to_browser_mp4(temp_raw_path, final_output_path)
        if not converted:
            # Clean up broken partial output if any
            if final_output_path.exists():
                final_output_path.unlink(missing_ok=True)
            return DetectionResult(
                success=False,
                input_video_path=str(in_path),
                output_video_path="",
                video_metadata=metadata,
                detections_df=pd.DataFrame(records),
                processed_frames=processed_frames,
                processing_time_seconds=round(time.perf_counter() - start_time, 2),
                confidence_threshold=confidence_threshold,
                model_name=model_status.model_name,
                error_message=conv_error or "Browser MP4 conversion failed.",
            )

        if records:
            df = pd.DataFrame(records)
            df["tracking_id"] = df["tracking_id"].astype("Int64")
        else:
            df = pd.DataFrame(
                columns=["object_class", "tracking_id", "confidence", "frame_number", "timestamp"]
            )

        warning_msg = None
        if df.empty:
            warning_msg = (
                "Video processing completed, but zero target objects were detected at "
                f"{confidence_threshold:.0%} confidence. Try lowering the confidence threshold."
            )

        return DetectionResult(
            success=True,
            input_video_path=str(in_path),
            output_video_path=str(final_output_path),
            video_metadata=metadata,
            detections_df=df,
            processed_frames=processed_frames,
            processing_time_seconds=round(time.perf_counter() - start_time, 2),
            confidence_threshold=confidence_threshold,
            model_name=model_status.model_name,
            warning_message=warning_msg,
        )
    except Exception as exc:
        logger.exception("Error during YOLOv8 video processing")
        return DetectionResult(
            success=False,
            input_video_path=str(in_path),
            output_video_path="",
            video_metadata=metadata,
            detections_df=pd.DataFrame(records) if records else pd.DataFrame(),
            processed_frames=processed_frames,
            processing_time_seconds=round(time.perf_counter() - start_time, 2),
            confidence_threshold=confidence_threshold,
            model_name=model_status.model_name,
            error_message=f"Detection pipeline error: {exc}",
        )
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if temp_raw_path.exists():
            try:
                temp_raw_path.unlink()
            except OSError:
                pass
