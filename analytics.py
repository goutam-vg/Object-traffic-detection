"""
TrafficVision AI - Traffic Analytics, Plotly Visualizations & Report Generator.

Computes unique tracked object counts (via canonical mode-class assignment per
tracking ID) separately from frame-by-frame detections, builds dark-navy Plotly
visualizations, and exports detailed CSV & summary reports to reports/.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from detector import REPORTS_DIR, TARGET_CLASSES, VEHICLE_CLASSES, VideoMetadata, ensure_directories

# Hex palette matched to OpenCV bounding boxes & dark-navy UI theme
CLASS_COLORS_HEX: Dict[str, str] = {
    "Person": "#22D3EE",      # Cyan
    "Bicycle": "#10B981",     # Emerald
    "Car": "#3B82F6",         # Electric Blue
    "Motorcycle": "#8B5CF6",  # Violet
    "Bus": "#F59E0B",         # Amber
    "Truck": "#F97316",       # Coral Orange
}

PLOT_BG = "rgba(13, 21, 41, 0.55)"
PAPER_BG = "rgba(0, 0, 0, 0)"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"


@dataclass
class TrafficAnalytics:
    """Aggregated traffic metrics distinguishing unique tracked IDs from frame detections."""

    filename: str
    resolution: str
    video_fps: float
    video_duration: float
    processed_frames: int
    confidence_threshold: float
    model_name: str
    processing_time_seconds: float

    total_tracked_objects: int = 0
    total_frame_detections: int = 0
    untracked_detections: int = 0
    avg_confidence: float = 0.0

    unique_counts_by_class: Dict[str, int] = field(default_factory=dict)
    frame_counts_by_class: Dict[str, int] = field(default_factory=dict)
    avg_confidence_by_class: Dict[str, float] = field(default_factory=dict)

    people_unique: int = 0
    vehicles_unique: int = 0
    people_frame_detections: int = 0
    vehicles_frame_detections: int = 0

    peak_simultaneous_objects: int = 0
    peak_frame_number: int = 0
    peak_timestamp: float = 0.0


def compute_traffic_analytics(
    detections_df: pd.DataFrame,
    video_metadata: Optional[VideoMetadata],
    processed_frames: int,
    model_name: str,
    confidence_threshold: float,
    processing_time_seconds: float,
) -> TrafficAnalytics:
    """
    Compute comprehensive traffic analytics from raw frame-level detection rows.

    Unique tracked objects are determined by assigning each non-null tracking_id
    to its dominant (most frequent) predicted class across frames, preventing
    class-flicker double counting.
    """
    unique_by_class = {cls: 0 for cls in TARGET_CLASSES}
    frame_by_class = {cls: 0 for cls in TARGET_CLASSES}
    avg_conf_by_class = {cls: 0.0 for cls in TARGET_CLASSES}

    filename = video_metadata.filename if video_metadata else "Unknown"
    resolution = (
        f"{video_metadata.output_width} × {video_metadata.output_height}"
        if video_metadata
        else "N/A"
    )
    fps = video_metadata.fps if video_metadata else 0.0
    duration = video_metadata.duration_seconds if video_metadata else 0.0

    if detections_df is None or detections_df.empty:
        return TrafficAnalytics(
            filename=filename,
            resolution=resolution,
            video_fps=fps,
            video_duration=duration,
            processed_frames=processed_frames,
            confidence_threshold=confidence_threshold,
            model_name=model_name,
            processing_time_seconds=processing_time_seconds,
            unique_counts_by_class=unique_by_class,
            frame_counts_by_class=frame_by_class,
            avg_confidence_by_class=avg_conf_by_class,
        )

    df = detections_df.copy()
    total_frame_detections = int(len(df))
    avg_confidence = float(df["confidence"].mean()) if total_frame_detections > 0 else 0.0

    # Frame-by-frame detections per class & mean confidence per class
    for cls_name in TARGET_CLASSES:
        cls_slice = df[df["object_class"] == cls_name]
        frame_by_class[cls_name] = int(len(cls_slice))
        avg_conf_by_class[cls_name] = (
            float(cls_slice["confidence"].mean()) if len(cls_slice) > 0 else 0.0
        )

    # Unique tracked objects per class using dominant class per tracking_id
    tracked_df = df.dropna(subset=["tracking_id"])
    untracked_detections = int(total_frame_detections - len(tracked_df))

    if not tracked_df.empty:
        # Rank class counts & average confidence per tracking ID
        id_class_stats = (
            tracked_df.groupby(["tracking_id", "object_class"], as_index=False)
            .agg(occurrences=("frame_number", "count"), mean_conf=("confidence", "mean"))
            .sort_values(
                by=["tracking_id", "occurrences", "mean_conf"],
                ascending=[True, False, False],
            )
        )
        dominant_per_id = id_class_stats.drop_duplicates(subset=["tracking_id"], keep="first")
        for cls_name, count in dominant_per_id["object_class"].value_counts().items():
            if cls_name in unique_by_class:
                unique_by_class[cls_name] = int(count)

    total_tracked_objects = int(sum(unique_by_class.values()))
    people_unique = unique_by_class.get("Person", 0)
    vehicles_unique = sum(unique_by_class.get(v, 0) for v in VEHICLE_CLASSES)
    people_frame = frame_by_class.get("Person", 0)
    vehicles_frame = sum(frame_by_class.get(v, 0) for v in VEHICLE_CLASSES)

    # Peak simultaneous frame congestion
    frame_counts = df.groupby(["frame_number", "timestamp"], as_index=False).size()
    if not frame_counts.empty:
        peak_row = frame_counts.sort_values(by="size", ascending=False).iloc[0]
        peak_objects = int(peak_row["size"])
        peak_frame = int(peak_row["frame_number"])
        peak_ts = float(peak_row["timestamp"])
    else:
        peak_objects, peak_frame, peak_ts = 0, 0, 0.0

    return TrafficAnalytics(
        filename=filename,
        resolution=resolution,
        video_fps=fps,
        video_duration=duration,
        processed_frames=processed_frames,
        confidence_threshold=confidence_threshold,
        model_name=model_name,
        processing_time_seconds=processing_time_seconds,
        total_tracked_objects=total_tracked_objects,
        total_frame_detections=total_frame_detections,
        untracked_detections=untracked_detections,
        avg_confidence=round(avg_confidence, 4),
        unique_counts_by_class=unique_by_class,
        frame_counts_by_class=frame_by_class,
        avg_confidence_by_class=avg_conf_by_class,
        people_unique=people_unique,
        vehicles_unique=vehicles_unique,
        people_frame_detections=people_frame,
        vehicles_frame_detections=vehicles_frame,
        peak_simultaneous_objects=peak_objects,
        peak_frame_number=peak_frame,
        peak_timestamp=peak_ts,
    )


def _apply_dark_navy_layout(fig: go.Figure, title: str, height: int = 370) -> go.Figure:
    """Apply consistent commercial dark-charcoal & navy styling to any Plotly figure."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=TEXT_PRIMARY, family="Inter, Segoe UI, sans-serif"),
            x=0.02,
            y=0.95,
        ),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color=TEXT_MUTED, family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=22, r=22, t=54, b=28),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.72)",
            bordercolor="rgba(56, 189, 248, 0.18)",
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY, size=11),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#00D4FF",
            font=dict(color="#F8FAFC", size=12),
        ),
    )
    return fig


def build_recent_detection_events(detections_df: pd.DataFrame, limit: int = 16) -> pd.DataFrame:
    """
    Build a concise event feed of tracked object appearances from actual detection rows.
    Returns one representative entry per unique tracking ID (or top-confidence frame detections
    if tracking IDs are absent), ordered chronologically by first appearance.
    """
    columns = ["object_class", "tracking_id", "confidence", "frame_number", "timestamp"]
    if detections_df is None or detections_df.empty:
        return pd.DataFrame(columns=columns)

    tracked = detections_df.dropna(subset=["tracking_id"]).copy()
    if not tracked.empty:
        # Earliest appearance per tracking_id paired with peak confidence observed for that ID
        first_seen = (
            tracked.sort_values(by=["frame_number", "confidence"], ascending=[True, False])
            .drop_duplicates(subset=["tracking_id"], keep="first")
        )
        peak_conf = (
            tracked.groupby("tracking_id", as_index=False)["confidence"]
            .max()
            .rename(columns={"confidence": "peak_confidence"})
        )
        merged = first_seen.merge(peak_conf, on="tracking_id", how="left")
        merged["confidence"] = merged["peak_confidence"].fillna(merged["confidence"])
        return merged[columns].sort_values(by=["frame_number", "confidence"], ascending=[True, False])

    return detections_df[columns].sort_values(by=["frame_number", "confidence"], ascending=[True, False])


def _empty_chart(title: str, message: str, height: int = 380) -> go.Figure:
    """Return a clean empty-state Plotly figure when no detections exist."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=TEXT_MUTED),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _apply_dark_navy_layout(fig, title, height=height)


def create_vehicle_distribution_chart(
    analytics: TrafficAnalytics,
    use_frame_counts_if_untracked: bool = True,
) -> go.Figure:
    """
    A. Vehicle Distribution Donut/Pie Chart:
    Cars, Motorcycles, Buses, Trucks, and Bicycles.
    """
    use_unique = analytics.total_tracked_objects > 0 or not use_frame_counts_if_untracked
    source_dict = analytics.unique_counts_by_class if use_unique else analytics.frame_counts_by_class
    metric_label = "Unique Tracked" if use_unique else "Frame Detections"

    labels = [cls for cls in VEHICLE_CLASSES if source_dict.get(cls, 0) > 0]
    values = [source_dict[cls] for cls in labels]

    if not values:
        return _empty_chart(
            "Vehicle Distribution",
            "No vehicle detections recorded for this video.",
        )

    colors = [CLASS_COLORS_HEX[cls] for cls in labels]
    total_vehicles = sum(values)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.56,
                marker=dict(colors=colors, line=dict(color="#060B18", width=2.5)),
                textinfo="label+percent",
                textfont=dict(color="#F8FAFC", size=12),
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    f"{metric_label}: %{{value}}<br>"
                    "Share: %{percent}<extra></extra>"
                ),
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total_vehicles}</b><br><span style='font-size:11px;color:#94A3B8'>Vehicles</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=20, color=TEXT_PRIMARY),
    )
    return _apply_dark_navy_layout(fig, f"Vehicle Distribution ({metric_label})")


def create_object_distribution_chart(analytics: TrafficAnalytics) -> go.Figure:
    """
    B. Object Distribution Bar Chart:
    Displays all detected object classes comparing Unique Tracked Objects and Frame Detections.
    """
    if analytics.total_frame_detections == 0:
        return _empty_chart(
            "Object Class Distribution",
            "No object detections recorded yet.",
        )

    classes = list(TARGET_CLASSES)
    unique_vals = [analytics.unique_counts_by_class.get(c, 0) for c in classes]
    frame_vals = [analytics.frame_counts_by_class.get(c, 0) for c in classes]
    conf_vals = [analytics.avg_confidence_by_class.get(c, 0.0) * 100 for c in classes]
    colors = [CLASS_COLORS_HEX[c] for c in classes]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Unique Tracked IDs",
            x=classes,
            y=unique_vals,
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.22)", width=1)),
            text=unique_vals,
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=12),
            customdata=list(zip(frame_vals, conf_vals)),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Unique Tracked IDs: %{y}<br>"
                "Frame Detections: %{customdata[0]}<br>"
                "Avg Confidence: %{customdata[1]:.1f}%<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(showgrid=False, tickfont=dict(color=TEXT_PRIMARY))
    fig.update_yaxes(
        title="Unique Tracked Objects",
        gridcolor=GRID_COLOR,
        zeroline=False,
        rangemode="tozero",
    )
    max_y = max(unique_vals) if unique_vals else 1
    fig.update_yaxes(range=[0, max(2, int(max_y * 1.22))])
    return _apply_dark_navy_layout(fig, "Object Class Distribution (Unique Tracked IDs)")


def create_detection_timeline_chart(
    detections_df: pd.DataFrame,
    video_duration: float,
) -> go.Figure:
    """
    C. Detection Timeline Line Chart:
    Shows active object detections over video timestamp (Total, Vehicles, People).
    """
    if detections_df is None or detections_df.empty:
        return _empty_chart(
            "Detection Timeline Over Time",
            "Run detection on a video to inspect temporal traffic density.",
        )

    df = detections_df.copy()
    # Choose clean temporal granularity based on clip length
    if video_duration <= 12:
        step = 0.25
    elif video_duration <= 45:
        step = 0.5
    elif video_duration <= 180:
        step = 1.0
    else:
        step = max(2.0, round(video_duration / 80.0, 1))

    df["time_bin"] = (np.floor(df["timestamp"] / step) * step).round(2)
    df["category"] = np.where(df["object_class"] == "Person", "People", "Vehicles")

    # Compute mean concurrent objects per frame within each time bin
    per_frame_total = (
        df.groupby(["time_bin", "frame_number"], as_index=False)
        .size()
        .groupby("time_bin", as_index=False)["size"]
        .mean()
        .rename(columns={"size": "Total"})
    )

    per_frame_cat = (
        df.groupby(["time_bin", "frame_number", "category"], as_index=False)
        .size()
        .groupby(["time_bin", "category"], as_index=False)["size"]
        .mean()
    )

    pivot_cat = per_frame_cat.pivot(index="time_bin", columns="category", values="size").fillna(0.0)
    timeline = per_frame_total.set_index("time_bin").join(pivot_cat, how="left").fillna(0.0).reset_index()
    if "Vehicles" not in timeline.columns:
        timeline["Vehicles"] = 0.0
    if "People" not in timeline.columns:
        timeline["People"] = 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name="Total Active Objects",
            x=timeline["time_bin"],
            y=timeline["Total"].round(2),
            mode="lines+markers",
            line=dict(color="#00D4FF", width=3, shape="spline"),
            marker=dict(size=5, color="#00D4FF"),
            fill="tozeroy",
            fillcolor="rgba(0, 212, 255, 0.14)",
            hovertemplate="t = %{x:.2f}s<br>Total Active: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Vehicles",
            x=timeline["time_bin"],
            y=timeline["Vehicles"].round(2),
            mode="lines",
            line=dict(color="#3B82F6", width=2.2, shape="spline"),
            hovertemplate="t = %{x:.2f}s<br>Vehicles: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="People",
            x=timeline["time_bin"],
            y=timeline["People"].round(2),
            mode="lines",
            line=dict(color="#10B981", width=2.2, dash="dot", shape="spline"),
            hovertemplate="t = %{x:.2f}s<br>People: %{y:.1f}<extra></extra>",
        )
    )

    fig.update_xaxes(
        title="Video Timestamp (seconds)",
        gridcolor=GRID_COLOR,
        zeroline=False,
    )
    fig.update_yaxes(
        title="Avg Concurrent Detections / Frame",
        gridcolor=GRID_COLOR,
        zeroline=False,
        rangemode="tozero",
    )
    return _apply_dark_navy_layout(fig, "Detection Timeline (Objects Over Time)")


def create_people_vs_vehicles_chart(analytics: TrafficAnalytics) -> go.Figure:
    """
    D. People vs Vehicles Comparison Chart:
    Side-by-side comparison across Unique Tracked Objects and Total Frame Detections.
    """
    if analytics.total_frame_detections == 0:
        return _empty_chart(
            "People vs Vehicles Comparison",
            "No people or vehicle detections recorded yet.",
        )

    categories = ["People", "Vehicles"]
    unique_vals = [analytics.people_unique, analytics.vehicles_unique]
    frame_vals = [analytics.people_frame_detections, analytics.vehicles_frame_detections]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Unique Tracked Objects",
            x=categories,
            y=unique_vals,
            marker_color=["#22D3EE", "#3B82F6"],
            text=unique_vals,
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=12),
            hovertemplate="<b>%{x}</b><br>Unique Tracked: %{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Total Frame Detections",
            x=categories,
            y=frame_vals,
            marker_color=["rgba(34, 211, 238, 0.35)", "rgba(59, 130, 246, 0.35)"],
            marker_line=dict(color=["#22D3EE", "#3B82F6"], width=1.5),
            text=frame_vals,
            textposition="outside",
            textfont=dict(color=TEXT_MUTED, size=12),
            hovertemplate="<b>%{x}</b><br>Frame Detections: %{y}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(showgrid=False, tickfont=dict(color=TEXT_PRIMARY, size=13))
    fig.update_yaxes(
        title="Count",
        gridcolor=GRID_COLOR,
        zeroline=False,
        rangemode="tozero",
        range=[0, max(2, int(max(unique_vals + frame_vals) * 1.22))],
    )
    return _apply_dark_navy_layout(fig, "People vs Vehicles Comparison")


def create_confidence_by_class_chart(analytics: TrafficAnalytics) -> go.Figure:
    """Horizontal bar chart of average model confidence (%) per detected class."""
    detected = [c for c in TARGET_CLASSES if analytics.frame_counts_by_class.get(c, 0) > 0]
    if not detected:
        return _empty_chart(
            "Confidence Score by Class",
            "No detections available to measure class confidence.",
            height=340,
        )

    values = [round(analytics.avg_confidence_by_class[c] * 100, 1) for c in detected]
    colors = [CLASS_COLORS_HEX[c] for c in detected]

    fig = go.Figure(
        data=[
            go.Bar(
                y=detected,
                x=values,
                orientation="h",
                marker=dict(color=colors),
                text=[f"{v:.1f}%" for v in values],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=12),
                hovertemplate="<b>%{y}</b><br>Avg Confidence: %{x:.1f}%<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(range=[0, 108], title="Average Confidence (%)", gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=TEXT_PRIMARY))
    return _apply_dark_navy_layout(fig, "Average Detection Confidence by Class", height=340)


def format_csv_dataframe(detections_df: pd.DataFrame) -> pd.DataFrame:
    """Format raw detections into a clean, report-ready CSV DataFrame."""
    columns = ["Object Class", "Tracking ID", "Confidence", "Frame Number", "Timestamp (s)"]
    if detections_df is None or detections_df.empty:
        return pd.DataFrame(columns=columns)

    export_df = pd.DataFrame(
        {
            "Object Class": detections_df["object_class"],
            "Tracking ID": detections_df["tracking_id"].astype("object").where(
                detections_df["tracking_id"].notna(), "N/A"
            ),
            "Confidence": detections_df["confidence"].round(4),
            "Frame Number": detections_df["frame_number"].astype(int),
            "Timestamp (s)": detections_df["timestamp"].round(3),
        }
    )
    return export_df


def build_summary_report_dict(analytics: TrafficAnalytics) -> Dict[str, Any]:
    """Build structured summary dictionary for JSON export and UI display."""
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video_information": {
            "filename": analytics.filename,
            "resolution": analytics.resolution,
            "fps": analytics.video_fps,
            "duration_seconds": analytics.video_duration,
            "processed_frames": analytics.processed_frames,
            "processing_time_seconds": analytics.processing_time_seconds,
            "model_used": analytics.model_name,
            "confidence_threshold": analytics.confidence_threshold,
        },
        "detection_totals": {
            "unique_tracked_objects": analytics.total_tracked_objects,
            "total_frame_detections": analytics.total_frame_detections,
            "untracked_frame_detections": analytics.untracked_detections,
            "average_confidence": round(analytics.avg_confidence, 4),
            "people_unique": analytics.people_unique,
            "vehicles_unique": analytics.vehicles_unique,
            "peak_simultaneous_objects": analytics.peak_simultaneous_objects,
            "peak_frame_number": analytics.peak_frame_number,
            "peak_timestamp_seconds": analytics.peak_timestamp,
        },
        "object_wise_counts": {
            cls: {
                "unique_tracked": analytics.unique_counts_by_class.get(cls, 0),
                "frame_detections": analytics.frame_counts_by_class.get(cls, 0),
                "average_confidence": round(analytics.avg_confidence_by_class.get(cls, 0.0), 4),
            }
            for cls in TARGET_CLASSES
        },
    }


def build_summary_text(analytics: TrafficAnalytics) -> str:
    """Create a human-readable traffic summary report."""
    lines = [
        "============================================================",
        "       TrafficVision AI - Traffic Detection Summary Report   ",
        "============================================================",
        f"Generated At          : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "VIDEO INFORMATION",
        "------------------------------------------------------------",
        f"Filename              : {analytics.filename}",
        f"Output Resolution     : {analytics.resolution}",
        f"Video FPS             : {analytics.video_fps:.2f}",
        f"Video Duration        : {analytics.video_duration:.2f} s",
        f"Processed Frames      : {analytics.processed_frames}",
        f"Processing Time       : {analytics.processing_time_seconds:.2f} s",
        f"Model Used            : {analytics.model_name}",
        f"Confidence Threshold  : {analytics.confidence_threshold:.0%}",
        "",
        "TRAFFIC TOTALS",
        "------------------------------------------------------------",
        f"Unique Tracked Objects: {analytics.total_tracked_objects}",
        f"Total Frame Detections: {analytics.total_frame_detections}",
        f"Untracked Detections  : {analytics.untracked_detections}",
        f"Overall Avg Confidence: {analytics.avg_confidence * 100:.2f}%",
        f"People (Unique/Frame) : {analytics.people_unique} / {analytics.people_frame_detections}",
        f"Vehicles (Unq/Frame)  : {analytics.vehicles_unique} / {analytics.vehicles_frame_detections}",
        f"Peak Frame Density    : {analytics.peak_simultaneous_objects} objects "
        f"(Frame #{analytics.peak_frame_number} at {analytics.peak_timestamp:.2f}s)",
        "",
        "OBJECT-WISE BREAKDOWN",
        "------------------------------------------------------------",
        f"{'Class':<14} {'Unique IDs':>12} {'Frame Detections':>18} {'Avg Conf':>12}",
    ]
    for cls in TARGET_CLASSES:
        u = analytics.unique_counts_by_class.get(cls, 0)
        f_cnt = analytics.frame_counts_by_class.get(cls, 0)
        c = analytics.avg_confidence_by_class.get(cls, 0.0) * 100
        lines.append(f"{cls:<14} {u:>12} {f_cnt:>18} {c:>11.1f}%")
    lines.append("============================================================")
    return "\n".join(lines)


def save_reports_to_disk(
    detections_df: pd.DataFrame,
    analytics: TrafficAnalytics,
) -> Tuple[Path, Path, Path]:
    """
    Persist detailed CSV, summary TXT, and summary JSON reports inside reports/.

    Returns:
        Tuple of (csv_path, txt_summary_path, json_summary_path)
    """
    ensure_directories()
    stem = Path(analytics.filename).stem
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)
    tag = time.strftime("%Y%m%d_%H%M%S")

    csv_path = REPORTS_DIR / f"{safe_stem}_{tag}_detections.csv"
    txt_path = REPORTS_DIR / f"{safe_stem}_{tag}_summary.txt"
    json_path = REPORTS_DIR / f"{safe_stem}_{tag}_summary.json"

    export_df = format_csv_dataframe(detections_df)
    export_df.to_csv(csv_path, index=False, encoding="utf-8")

    txt_path.write_text(build_summary_text(analytics), encoding="utf-8")
    json_path.write_text(
        json.dumps(build_summary_report_dict(analytics), indent=2),
        encoding="utf-8",
    )
    return csv_path, txt_path, json_path
