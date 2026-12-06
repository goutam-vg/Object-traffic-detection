"""
TrafficVision AI - Intelligent Traffic Monitoring System
Modern, presentation-ready dark dashboard built with Streamlit, YOLOv8, ByteTrack, OpenCV, and Plotly.
"""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from analytics import (
    CLASS_COLORS_HEX,
    TrafficAnalytics,
    build_summary_report_dict,
    build_summary_text,
    compute_traffic_analytics,
    create_object_distribution_chart,
    create_people_vs_vehicles_chart,
    create_vehicle_distribution_chart,
    format_csv_dataframe,
    save_reports_to_disk,
)
from detector import (
    BASE_DIR,
    SUPPORTED_EXTENSIONS,
    TARGET_CLASSES,
    UPLOADS_DIR,
    DetectionResult,
    ModelStatus,
    VideoMetadata,
    ensure_directories,
    load_yolo_model,
    process_video_with_yolo,
    validate_video_file,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TrafficVision AI | Intelligent Traffic Monitoring System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_directories()

NAV_ITEMS = [
    ("Dashboard", ":material/space_dashboard:"),
    ("Video Detection", ":material/videocam:"),
    ("Analytics", ":material/bar_chart:"),
    ("About Project", ":material/info:"),
]

DEMO_VIDEO_PATH = BASE_DIR / "solutions_ci_demo.mp4"


# ---------------------------------------------------------------------------
# Cached YOLOv8 Model Loader
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_yolo_model():
    """Load YOLOv8 model once and cache it across Streamlit reruns."""
    return load_yolo_model()


# ---------------------------------------------------------------------------
# Modern Dark-Navy & Charcoal CSS System
# ---------------------------------------------------------------------------
def _render_html(markup: str) -> None:
    """Render HTML/CSS via st.markdown with zero indentation and no blank lines."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_custom_css() -> None:
    """Apply deep-navy background, dark charcoal cards, blue/cyan glow, and smooth animations."""
    _render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

        :root {
            --bg-navy: #060B18;
            --bg-navy-soft: #091124;
            --card-charcoal: #111827;
            --card-charcoal-2: #0F172A;
            --accent-cyan: #00D4FF;
            --accent-blue: #3B82F6;
            --text-white: #F8FAFC;
            --text-muted: #94A3B8;
            --border-subtle: rgba(56, 189, 248, 0.16);
            --border-glow: rgba(0, 212, 255, 0.45);
        }

        @keyframes tvFadeUp {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes tvPulse {
            0%, 100% {
                box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65);
            }
            50% {
                box-shadow: 0 0 0 6px rgba(16, 185, 129, 0);
            }
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(ellipse 75% 40% at 18% -5%, rgba(0, 212, 255, 0.10) 0%, transparent 60%),
                radial-gradient(ellipse 65% 38% at 88% 0%, rgba(59, 130, 246, 0.13) 0%, transparent 58%),
                linear-gradient(180deg, #060B18 0%, #081022 65%, #050914 100%);
            color: var(--text-white);
        }

        [data-testid="stHeader"] {
            background: rgba(6, 11, 24, 0.58);
            backdrop-filter: blur(10px);
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.8rem;
            max-width: 1420px;
        }

        /* Elegant Bordered Charcoal Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, rgba(17, 24, 39, 0.92) 0%, rgba(15, 23, 42, 0.95) 100%);
            border: 1px solid var(--border-subtle) !important;
            border-radius: 18px !important;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
            padding: 0.35rem;
            animation: tvFadeUp 0.35s ease-out;
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(56, 189, 248, 0.32) !important;
        }

        /* Minimal Collapsible Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #080E1E 0%, #050914 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.14);
        }

        .tv-sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.78rem;
            padding: 0.45rem 0.2rem 1.15rem 0.2rem;
            margin-bottom: 1.1rem;
            border-bottom: 1px solid rgba(56, 189, 248, 0.14);
        }
        .tv-logo-mark {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: linear-gradient(135deg, #00D4FF 0%, #2563EB 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 22px rgba(0, 212, 255, 0.35);
            flex-shrink: 0;
        }
        .tv-brand-name {
            font-size: 1.1rem;
            font-weight: 800;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .tv-brand-tag {
            font-size: 0.72rem;
            color: #38BDF8;
            font-weight: 600;
            letter-spacing: 0.04em;
        }

        [data-testid="stSidebar"] .stButton > button {
            border-radius: 11px;
            font-weight: 500;
            font-size: 0.92rem;
            justify-content: flex-start;
            padding: 0.65rem 0.95rem;
            margin-bottom: 0.25rem;
            border: 1px solid transparent;
            transition: all 0.2s ease;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background: transparent;
            color: #94A3B8;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background: rgba(56, 189, 248, 0.09);
            color: #F8FAFC;
            border-color: rgba(56, 189, 248, 0.20);
            transform: translateX(3px);
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, rgba(0, 212, 255, 0.20) 0%, rgba(59, 130, 246, 0.24) 100%);
            border: 1px solid rgba(0, 212, 255, 0.55);
            border-left: 4px solid #00D4FF;
            color: #FFFFFF;
            font-weight: 600;
            box-shadow: 0 6px 20px rgba(0, 212, 255, 0.14);
        }

        .tv-sidebar-footer {
            margin-top: 2rem;
            padding-top: 0.9rem;
            border-top: 1px solid rgba(148, 163, 184, 0.12);
            font-size: 0.76rem;
            color: #64748B;
            line-height: 1.5;
        }

        /* Clean Top Header */
        .tv-header {
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.92) 0%, rgba(15, 23, 42, 0.88) 100%);
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-radius: 18px;
            padding: 1.35rem 1.65rem;
            margin-bottom: 1.35rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            box-shadow: 0 14px 36px rgba(2, 6, 23, 0.45);
            position: relative;
            overflow: hidden;
            animation: tvFadeUp 0.3s ease-out;
        }
        .tv-header::after {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: linear-gradient(90deg, #00D4FF, #3B82F6, transparent);
        }
        .tv-header-title {
            font-size: clamp(1.65rem, 2.6vw, 2.25rem);
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.1;
        }
        .tv-header-title span {
            background: linear-gradient(90deg, #38BDF8, #00D4FF);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .tv-header-sub {
            font-size: 0.95rem;
            color: #94A3B8;
            margin-top: 0.3rem;
            font-weight: 400;
        }

        .tv-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.55rem;
            padding: 0.46rem 0.95rem;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.88);
            border: 1px solid rgba(56, 189, 248, 0.28);
            font-size: 0.82rem;
            font-weight: 600;
            color: #E2E8F0;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        }
        .tv-dot-live {
            width: 9px;
            height: 9px;
            border-radius: 999px;
            background: #10B981;
            animation: tvPulse 2.1s infinite;
        }
        .tv-dot-err {
            width: 9px;
            height: 9px;
            border-radius: 999px;
            background: #EF4444;
            box-shadow: 0 0 10px #EF4444;
        }

        /* 6 KPI Cards */
        .tv-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
            animation: tvFadeUp 0.4s ease-out;
        }
        .tv-kpi-card {
            background: linear-gradient(180deg, #131C2E 0%, #0F172A 100%);
            border: 1px solid rgba(56, 189, 248, 0.16);
            border-radius: 16px;
            padding: 1.15rem 1.2rem;
            box-shadow: 0 10px 26px rgba(2, 6, 23, 0.40);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
            position: relative;
            overflow: hidden;
        }
        .tv-kpi-card:hover {
            transform: translateY(-4px);
            border-color: var(--border-glow);
            box-shadow: 0 14px 34px rgba(0, 212, 255, 0.14);
        }
        .tv-kpi-top-bar {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
        }
        .tv-kpi-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.75rem;
        }
        .tv-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .tv-kpi-icon {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .tv-kpi-number {
            font-family: 'JetBrains Mono', 'Inter', monospace;
            font-size: 2.05rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.05;
            margin-bottom: 0.32rem;
        }
        .tv-kpi-caption {
            font-size: 0.76rem;
            color: #64748B;
            font-weight: 500;
        }

        /* Section Titles */
        .tv-section-head {
            margin: 1.35rem 0 0.85rem 0;
        }
        .tv-section-title {
            font-size: 1.22rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.015em;
        }
        .tv-section-sub {
            font-size: 0.86rem;
            color: #94A3B8;
            margin-top: 0.15rem;
        }

        /* Attractive Upload Dropzone Hero Hint & File Chip */
        .tv-upload-hero {
            display: flex;
            align-items: center;
            gap: 1rem;
            padding: 0.85rem 1.1rem;
            border-radius: 14px;
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(56, 189, 248, 0.18);
            margin-bottom: 0.75rem;
        }
        .tv-upload-icon-box {
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(0, 212, 255, 0.18), rgba(59, 130, 246, 0.22));
            border: 1px solid rgba(0, 212, 255, 0.35);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #00D4FF;
            flex-shrink: 0;
        }
        .tv-file-badge {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.6rem;
            padding: 0.78rem 1.05rem;
            border-radius: 12px;
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(16, 185, 129, 0.35);
            margin: 0.65rem 0 0.9rem 0;
        }
        .tv-file-name {
            font-weight: 700;
            color: #F8FAFC;
            font-size: 0.94rem;
        }
        .tv-file-meta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            color: #34D399;
        }

        /* Drag & Drop File Uploader Visual Upgrade */
        [data-testid="stFileUploader"] section {
            background: linear-gradient(180deg, rgba(17, 24, 39, 0.78), rgba(15, 23, 42, 0.88));
            border: 2px dashed rgba(0, 212, 255, 0.38);
            border-radius: 16px;
            padding: 1.55rem 1.25rem;
            transition: border-color 0.22s ease, box-shadow 0.22s ease, background 0.22s ease;
        }
        [data-testid="stFileUploader"] section:hover {
            border-color: #00D4FF;
            box-shadow: 0 0 26px rgba(0, 212, 255, 0.14);
            background: rgba(15, 23, 42, 0.96);
        }

        /* Prominent Electric Blue Start Detection CTA */
        div[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #00B4D8 100%);
            border: 1px solid rgba(56, 189, 248, 0.65);
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.98rem;
            border-radius: 12px;
            padding: 0.72rem 1.4rem;
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.38);
            transition: all 0.22s ease;
        }
        div[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 30px rgba(0, 212, 255, 0.42);
        }

        div[data-testid="stMainBlockContainer"] .stDownloadButton > button {
            background: rgba(17, 24, 39, 0.95);
            border: 1px solid rgba(0, 212, 255, 0.45);
            color: #38BDF8;
            font-weight: 600;
            border-radius: 11px;
            padding: 0.62rem 1.15rem;
            transition: all 0.2s ease;
        }
        div[data-testid="stMainBlockContainer"] .stDownloadButton > button:hover {
            background: rgba(0, 212, 255, 0.14);
            border-color: #00D4FF;
            color: #FFFFFF;
            transform: translateY(-1px);
        }

        /* Attractive Empty State */
        .tv-empty-state {
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.85), rgba(15, 23, 42, 0.82));
            border: 1px dashed rgba(56, 189, 248, 0.28);
            border-radius: 18px;
            padding: 2.3rem 1.5rem;
            text-align: center;
            margin: 0.8rem 0 1.2rem 0;
            animation: tvFadeUp 0.35s ease-out;
        }
        .tv-empty-icon {
            width: 56px;
            height: 56px;
            margin: 0 auto 0.9rem auto;
            border-radius: 14px;
            background: rgba(0, 212, 255, 0.10);
            border: 1px solid rgba(0, 212, 255, 0.28);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #00D4FF;
        }
        .tv-empty-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.4rem;
        }
        .tv-empty-desc {
            font-size: 0.90rem;
            color: #94A3B8;
            max-width: 560px;
            margin: 0 auto;
            line-height: 1.6;
        }

        /* Large Crisp Video Player */
        [data-testid="stVideo"] video {
            border-radius: 14px;
            border: 1px solid rgba(56, 189, 248, 0.28);
            background: #020617;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.50);
        }

        /* Compact Summary Stats Row */
        .tv-mini-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 0.85rem;
            margin: 0.85rem 0 1.25rem 0;
        }
        .tv-mini-card {
            background: rgba(17, 24, 39, 0.88);
            border: 1px solid rgba(56, 189, 248, 0.16);
            border-radius: 13px;
            padding: 0.82rem 1rem;
        }
        .tv-mini-label {
            font-size: 0.72rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }
        .tv-mini-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.18rem;
            font-weight: 700;
            color: #F8FAFC;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .tv-header {
                padding: 1.05rem 1.15rem;
            }
            .tv-kpi-grid {
                grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
            }
        }
        </style>
        """
    )


# ---------------------------------------------------------------------------
# Crisp SVG Icons
# ---------------------------------------------------------------------------
KPI_SVGS: Dict[str, str] = {
    "objects": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>',
    "person": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "car": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2"/><circle cx="7" cy="17" r="2"/><path d="M9 17h6"/><circle cx="17" cy="17" r="2"/></svg>',
    "motorcycle": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="5.5" cy="17.5" r="3.5"/><circle cx="18.5" cy="17.5" r="3.5"/><path d="M15 6h2l3 5.5"/><path d="M9 17.5h4.5l2.5-6h-5l-2.5 3.5H5.5"/></svg>',
    "bus": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M8 6v6"/><path d="M15 6v6"/><path d="M2 12h19.6"/><path d="M18 18h3s.5-1.7.8-2.8c.1-.4.2-.8.2-1.2 0-.4-.1-.8-.2-1.2l-1.4-5C20.1 6.8 19.1 6 18 6H4a2 2 0 0 0-2 2v10h3"/><circle cx="7" cy="18" r="2"/><path d="M9 18h5"/><circle cx="16" cy="18" r="2"/></svg>',
    "truck": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M14 18V6a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v11a1 1 0 0 0 1 1h2"/><path d="M15 18H9"/><path d="M19 18h2a1 1 0 0 0 1-1v-3.65a1 1 0 0 0-.22-.624l-3.48-4.35A1 1 0 0 0 17.52 8H14"/><circle cx="17" cy="18" r="2"/><circle cx="7" cy="18" r="2"/></svg>',
}


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize session state keys safely."""
    defaults: Dict[str, Any] = {
        "current_page": "Dashboard",
        "active_run": None,
        "selected_input_path": None,
        "selected_input_meta": None,
        "upload_signature": None,
        "last_notification": None,
    }
    for key, default_val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


def _sanitize_filename(name: str) -> str:
    """Create a filesystem-safe filename preserving extension."""
    p = Path(name)
    stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in p.stem) or "video"
    return f"{stem}{p.suffix.lower()}"


# ---------------------------------------------------------------------------
# Layout Components: Sidebar, Header, KPI Cards
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    """Render clean, minimal sidebar with logo and highlighted page navigation."""
    with st.sidebar:
        _render_html(
            """
            <div class="tv-sidebar-brand">
                <div class="tv-logo-mark">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#060B18" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/>
                        <circle cx="12" cy="12" r="3"/>
                    </svg>
                </div>
                <div>
                    <div class="tv-brand-name">TrafficVision AI</div>
                    <div class="tv-brand-tag">Vision Analytics</div>
                </div>
            </div>
            """
        )

        current_page = st.session_state["current_page"]
        for label, icon in NAV_ITEMS:
            btn_type = "primary" if current_page == label else "secondary"
            if st.button(label, icon=icon, key=f"nav_{label}", type=btn_type, width="stretch"):
                st.session_state["current_page"] = label
                st.rerun()

        _render_html(
            """
            <div class="tv-sidebar-footer">
                Powered by <b>YOLOv8</b> &amp; <b>ByteTrack</b><br>
                Multi-Class Traffic Monitoring
            </div>
            """
        )


def render_top_header(model_status: ModelStatus) -> None:
    """Render clean top header with TrafficVision AI title, subtitle, and YOLOv8 status pill."""
    if model_status.loaded:
        status_html = (
            f'<div class="tv-status-pill">'
            f'<span class="tv-dot-live"></span>'
            f'<span>YOLOv8 Ready · {html.escape(model_status.model_name)}</span>'
            f'</div>'
        )
    else:
        status_html = (
            '<div class="tv-status-pill" style="border-color:rgba(239,68,68,0.5);color:#FCA5A5">'
            '<span class="tv-dot-err"></span>'
            '<span>YOLOv8 Unavailable</span>'
            '</div>'
        )

    _render_html(
        f"""
        <div class="tv-header">
            <div>
                <h1 class="tv-header-title">Traffic<span>Vision</span> AI</h1>
                <div class="tv-header-sub">Intelligent Traffic Monitoring System</div>
            </div>
            {status_html}
        </div>
        """
    )


def render_kpi_cards(analytics: Optional[TrafficAnalytics]) -> None:
    """
    Render the 6 statistics cards with actual detection results.
    Displays 0 before a video is processed (never fake statistics).
    """
    if analytics is None:
        cards = [
            ("Total Objects", 0, "Awaiting video", "#00D4FF", "rgba(0,212,255,0.12)", KPI_SVGS["objects"]),
            ("People", 0, "Awaiting video", "#22D3EE", "rgba(34,211,238,0.12)", KPI_SVGS["person"]),
            ("Cars", 0, "Awaiting video", "#3B82F6", "rgba(59,130,246,0.12)", KPI_SVGS["car"]),
            ("Motorcycles", 0, "Awaiting video", "#8B5CF6", "rgba(139,92,246,0.12)", KPI_SVGS["motorcycle"]),
            ("Buses", 0, "Awaiting video", "#F59E0B", "rgba(245,158,11,0.12)", KPI_SVGS["bus"]),
            ("Trucks", 0, "Awaiting video", "#F97316", "rgba(249,115,22,0.12)", KPI_SVGS["truck"]),
        ]
    else:
        u = analytics.unique_counts_by_class
        f = analytics.frame_counts_by_class
        cards = [
            ("Total Objects", analytics.total_tracked_objects, f"{analytics.total_frame_detections:,} frame detections", "#00D4FF", "rgba(0,212,255,0.12)", KPI_SVGS["objects"]),
            ("People", u.get("Person", 0), f"{f.get('Person', 0):,} frame detections", CLASS_COLORS_HEX["Person"], "rgba(34,211,238,0.12)", KPI_SVGS["person"]),
            ("Cars", u.get("Car", 0), f"{f.get('Car', 0):,} frame detections", CLASS_COLORS_HEX["Car"], "rgba(59,130,246,0.12)", KPI_SVGS["car"]),
            ("Motorcycles", u.get("Motorcycle", 0), f"{f.get('Motorcycle', 0):,} frame detections", CLASS_COLORS_HEX["Motorcycle"], "rgba(139,92,246,0.12)", KPI_SVGS["motorcycle"]),
            ("Buses", u.get("Bus", 0), f"{f.get('Bus', 0):,} frame detections", CLASS_COLORS_HEX["Bus"], "rgba(245,158,11,0.12)", KPI_SVGS["bus"]),
            ("Trucks", u.get("Truck", 0), f"{f.get('Truck', 0):,} frame detections", CLASS_COLORS_HEX["Truck"], "rgba(249,115,22,0.12)", KPI_SVGS["truck"]),
        ]

    html_parts: List[str] = ['<div class="tv-kpi-grid">']
    for label, val, sub, accent, icon_bg, svg in cards:
        html_parts.append(
            f'<div class="tv-kpi-card">'
            f'<div class="tv-kpi-top-bar" style="background:linear-gradient(90deg,{accent},transparent);"></div>'
            f'<div class="tv-kpi-head">'
            f'<span class="tv-kpi-label">{html.escape(label)}</span>'
            f'<div class="tv-kpi-icon" style="background:{icon_bg};color:{accent};">{svg}</div>'
            f'</div>'
            f'<div class="tv-kpi-number">{val:,}</div>'
            f'<div class="tv-kpi-caption">{html.escape(sub)}</div>'
            f'</div>'
        )
    html_parts.append("</div>")
    _render_html("".join(html_parts))


# ---------------------------------------------------------------------------
# Video Detection & Preview Section
# ---------------------------------------------------------------------------
def _stage_uploaded_or_demo_video(key_prefix: str) -> None:
    """Render large drag-and-drop upload card + optional demo quick-load + validation."""
    _render_html(
        """
        <div class="tv-upload-hero">
            <div class="tv-upload-icon-box">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                    <polyline points="17 8 12 3 7 8"/>
                    <line x1="12" y1="3" x2="12" y2="15"/>
                </svg>
            </div>
            <div>
                <div style="font-weight:700;color:#F8FAFC;font-size:0.98rem;">Upload Traffic Video for AI Detection</div>
                <div style="color:#94A3B8;font-size:0.83rem;">Drag and drop an MP4, AVI, or MOV clip below to detect and track people &amp; vehicles</div>
            </div>
        </div>
        """
    )

    col_up, col_demo = st.columns([3.4, 1.15], gap="medium")
    with col_up:
        uploaded_file = st.file_uploader(
            "Select traffic video (MP4, AVI, MOV)",
            type=["mp4", "avi", "mov"],
            key=f"{key_prefix}_uploader",
            label_visibility="collapsed",
        )
    with col_demo:
        demo_ready = DEMO_VIDEO_PATH.is_file()
        if st.button(
            "Load Demo Video",
            icon=":material/smart_display:",
            disabled=not demo_ready,
            key=f"{key_prefix}_demo_btn",
            width="stretch",
            help="Load solutions_ci_demo.mp4 for quick demonstration" if demo_ready else "Demo file missing",
        ):
            meta, err = validate_video_file(DEMO_VIDEO_PATH)
            if err or meta is None:
                st.error(err or "Failed to load demo video.")
                st.toast("Failed to load demo video.", icon="❌")
            else:
                st.session_state["selected_input_path"] = str(DEMO_VIDEO_PATH)
                st.session_state["selected_input_meta"] = meta
                st.session_state["upload_signature"] = f"demo::{DEMO_VIDEO_PATH.stat().st_mtime}"
                st.toast(f"Loaded {meta.filename}", icon="🎬")
                st.rerun()

    if uploaded_file is not None:
        signature = f"{uploaded_file.name}::{uploaded_file.size}"
        if st.session_state.get("upload_signature") != signature:
            ext = Path(uploaded_file.name).suffix.lower()
            if f".{ext.lstrip('.')}" not in SUPPORTED_EXTENSIONS:
                st.error(f"Unsupported format `{ext}`. Please upload an MP4, AVI, or MOV file.")
                return
            if uploaded_file.size == 0:
                st.error(f"Uploaded file `{uploaded_file.name}` is empty (0 bytes).")
                return

            safe_name = _sanitize_filename(uploaded_file.name)
            dest_path = UPLOADS_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{safe_name}"
            try:
                with open(dest_path, "wb") as out_f:
                    out_f.write(uploaded_file.getbuffer())
            except Exception as exc:
                st.error(f"Could not save uploaded file: {exc}")
                return

            meta, err = validate_video_file(dest_path)
            if err or meta is None:
                dest_path.unlink(missing_ok=True)
                st.session_state["selected_input_path"] = None
                st.session_state["selected_input_meta"] = None
                st.session_state["upload_signature"] = signature
                st.error(err or "Uploaded video is corrupted or unreadable.")
                st.toast("Invalid video file.", icon="⚠️")
                return

            st.session_state["selected_input_path"] = str(dest_path)
            st.session_state["selected_input_meta"] = meta
            st.session_state["upload_signature"] = signature
            st.toast(f"Ready: {meta.filename}", icon="✅")


def _run_yolo_detection(
    input_path: str,
    model: Any,
    model_status: ModelStatus,
    conf_threshold: float,
) -> None:
    """Execute YOLOv8 + ByteTrack video processing with loading animation & progress bar."""
    if not model_status.loaded or model is None:
        st.error(model_status.error or "YOLOv8 model is not loaded.")
        return

    with st.status("Running YOLOv8 Object Detection & ByteTrack...", expanded=True) as status_box:
        progress_bar = st.progress(0, text="Preparing video frames...")
        live_preview = st.empty()

        def _on_progress(done: int, total: int, preview_rgb: Any, live_counts: Dict[str, int]) -> None:
            pct = min(98, int((done / max(1, total)) * 95))
            active_total = sum(live_counts.values())
            progress_bar.progress(
                pct,
                text=f"Analyzing frame {done} of {total} · {active_total} tracked objects found",
            )
            if preview_rgb is not None:
                live_preview.image(
                    preview_rgb,
                    caption=f"Live Detection Preview (Frame {done}/{total})",
                    width="stretch",
                )

        result: DetectionResult = process_video_with_yolo(
            video_path=input_path,
            model=model,
            model_status=model_status,
            confidence_threshold=conf_threshold,
            max_width=1280,
            show_hud=True,
            progress_callback=_on_progress,
        )

        if not result.success:
            status_box.update(label="Detection failed", state="error", expanded=True)
            st.error(result.error_message or "Video processing encountered an error.")
            st.toast("Detection failed.", icon="❌")
            return

        progress_bar.progress(100, text="Encoding browser-playable video & computing analytics...")
        analytics = compute_traffic_analytics(
            detections_df=result.detections_df,
            video_metadata=result.video_metadata,
            processed_frames=result.processed_frames,
            model_name=result.model_name,
            confidence_threshold=result.confidence_threshold,
            processing_time_seconds=result.processing_time_seconds,
        )
        csv_path, txt_path, json_path = save_reports_to_disk(result.detections_df, analytics)

        st.session_state["active_run"] = {
            "input_video_path": result.input_video_path,
            "output_video_path": result.output_video_path,
            "detections_df": result.detections_df,
            "analytics": analytics,
            "csv_report_path": str(csv_path),
            "txt_report_path": str(txt_path),
            "json_report_path": str(json_path),
            "warning_message": result.warning_message,
        }
        status_box.update(label="Detection complete!", state="complete", expanded=False)

    if result.warning_message:
        st.session_state["last_notification"] = ("warning", result.warning_message)
        st.toast("Completed with 0 detections.", icon="⚠️")
    else:
        st.session_state["last_notification"] = (
            "success",
            f"Processed {analytics.filename} in {result.processing_time_seconds:.2f}s — "
            f"Detected {analytics.total_tracked_objects} unique objects "
            f"({analytics.total_frame_detections:,} frame detections).",
        )
        st.toast(f"Completed: {analytics.total_tracked_objects} tracked objects", icon="✅")
    st.rerun()


def render_video_detection_section(
    model: Any,
    model_status: ModelStatus,
    key_prefix: str = "vd",
    show_empty_hero: bool = True,
    output_first_when_ready: bool = False,
) -> None:
    """Render the main Video Detection upload, controls, progress, and large video player."""
    active_run = st.session_state["active_run"]

    if active_run is None and show_empty_hero:
        _render_html(
            """
            <div class="tv-empty-state">
                <div class="tv-empty-icon">
                    <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <polygon points="23 7 16 12 23 17 23 7"/>
                        <rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>
                    </svg>
                </div>
                <div class="tv-empty-title">Ready to Analyze Traffic Footage</div>
                <div class="tv-empty-desc">
                    Upload an MP4, AVI, or MOV traffic video below—or load the sample demonstration video—to
                    run YOLOv8 object detection and generate live traffic analytics.
                </div>
            </div>
            """
        )

    def _render_upload_card() -> None:
        with st.container(border=True):
            _stage_uploaded_or_demo_video(key_prefix=key_prefix)

            staged_path = st.session_state.get("selected_input_path")
            staged_meta: Optional[VideoMetadata] = st.session_state.get("selected_input_meta")

            if staged_path and staged_meta and Path(staged_path).is_file():
                _render_html(
                    f"""
                    <div class="tv-file-badge">
                        <span class="tv-file-name">📄 Uploaded Video: {html.escape(staged_meta.filename)}</span>
                        <span class="tv-file-meta">{staged_meta.width}×{staged_meta.height} · {staged_meta.fps:.1f} FPS · {staged_meta.duration_seconds:.2f}s · {staged_meta.file_size_mb:.2f} MB</span>
                    </div>
                    """
                )

                c_conf, c_btn = st.columns([2.2, 1.3], gap="medium")
                with c_conf:
                    conf_threshold = st.slider(
                        "Detection Confidence Threshold",
                        min_value=0.10,
                        max_value=0.90,
                        value=0.35,
                        step=0.05,
                        format="%.2f",
                        key=f"{key_prefix}_conf_slider",
                    )
                with c_btn:
                    _render_html("<div style='height:1.15rem'></div>")
                    start_btn = st.button(
                        "Start Detection",
                        icon=":material/play_arrow:",
                        type="primary",
                        key=f"{key_prefix}_start_btn",
                        width="stretch",
                        disabled=not model_status.loaded,
                    )

                if start_btn:
                    _run_yolo_detection(staged_path, model, model_status, conf_threshold)

    def _render_output_player() -> None:
        if active_run is None:
            return
        analytics: TrafficAnalytics = active_run["analytics"]
        input_path = Path(active_run["input_video_path"])
        output_path = Path(active_run["output_video_path"])

        with st.container(border=True):
            head_c1, head_c2, head_c3 = st.columns([2.1, 1.5, 1.1], gap="medium")
            with head_c1:
                st.markdown("#### Processed Detection Output")
                st.caption(
                    f"`{analytics.filename}` · {analytics.resolution} · "
                    f"{analytics.processed_frames} frames · Conf ≥ {analytics.confidence_threshold:.0%}"
                )
            with head_c2:
                view_mode = st.radio(
                    "Display Mode",
                    ["Large Player", "Side-by-Side Comparison"],
                    horizontal=True,
                    key=f"{key_prefix}_view_mode",
                    label_visibility="collapsed",
                )
            with head_c3:
                if output_path.is_file():
                    with open(output_path, "rb") as vid_f:
                        st.download_button(
                            label="Download Video",
                            data=vid_f,
                            file_name=output_path.name,
                            mime="video/mp4",
                            icon=":material/download:",
                            key=f"{key_prefix}_download_video",
                            width="stretch",
                        )

            if view_mode == "Large Player":
                if output_path.is_file():
                    st.video(str(output_path))
                else:
                    st.error("Processed video file is missing from outputs/.")
            else:
                col_o, col_p = st.columns(2, gap="medium")
                with col_o:
                    st.markdown("**Original Video**")
                    if input_path.is_file():
                        st.video(str(input_path))
                    else:
                        st.warning("Original video unavailable.")
                with col_p:
                    st.markdown("**YOLOv8 Annotated Video**")
                    if output_path.is_file():
                        st.video(str(output_path))
                    else:
                        st.error("Processed video unavailable.")

    if output_first_when_ready and active_run is not None:
        _render_output_player()
        with st.expander("Upload or Analyze Another Video", expanded=False):
            _render_upload_card()
    else:
        _render_upload_card()
        if active_run is not None:
            _render_html("<div style='height:0.6rem'></div>")
            _render_output_player()


# ---------------------------------------------------------------------------
# Analytics Section (Clean 3 Core Charts + Export)
# ---------------------------------------------------------------------------
def render_analytics_section(active_run: Optional[Dict[str, Any]], key_prefix: str = "an") -> None:
    """Render Vehicle Doughnut, Object Bar, and People vs Vehicles comparison charts."""
    if active_run is None:
        _render_html(
            """
            <div class="tv-empty-state">
                <div class="tv-empty-icon">
                    <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <line x1="18" y1="20" x2="18" y2="10"/>
                        <line x1="12" y1="20" x2="12" y2="4"/>
                        <line x1="6" y1="20" x2="6" y2="14"/>
                    </svg>
                </div>
                <div class="tv-empty-title">No Analytics Data Yet</div>
                <div class="tv-empty-desc">
                    Process a video in <b>Video Detection</b> or on the <b>Dashboard</b> to view real-time
                    vehicle distribution, object counts, and people vs vehicles charts.
                </div>
            </div>
            """
        )
        return

    analytics: TrafficAnalytics = active_run["analytics"]
    detections_df: pd.DataFrame = active_run["detections_df"]

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.plotly_chart(
                create_vehicle_distribution_chart(analytics),
                width="stretch",
                theme=None,
                key=f"{key_prefix}_veh_doughnut",
            )
    with c2:
        with st.container(border=True):
            st.plotly_chart(
                create_object_distribution_chart(analytics),
                width="stretch",
                theme=None,
                key=f"{key_prefix}_obj_bar",
            )

    with st.container(border=True):
        st.plotly_chart(
            create_people_vs_vehicles_chart(analytics),
            width="stretch",
            theme=None,
            key=f"{key_prefix}_p_vs_v",
        )

    # Concise video & tracking statistics row
    _render_html(
        f"""
        <div class="tv-mini-grid">
            <div class="tv-mini-card"><div class="tv-mini-label">Unique Tracked</div><div class="tv-mini-value">{analytics.total_tracked_objects:,}</div></div>
            <div class="tv-mini-card"><div class="tv-mini-label">Frame Detections</div><div class="tv-mini-value">{analytics.total_frame_detections:,}</div></div>
            <div class="tv-mini-card"><div class="tv-mini-label">Avg Confidence</div><div class="tv-mini-value">{analytics.avg_confidence * 100:.1f}%</div></div>
            <div class="tv-mini-card"><div class="tv-mini-label">Duration</div><div class="tv-mini-value">{analytics.video_duration:.2f}s</div></div>
            <div class="tv-mini-card"><div class="tv-mini-label">Video FPS</div><div class="tv-mini-value">{analytics.video_fps:.1f}</div></div>
            <div class="tv-mini-card"><div class="tv-mini-label">Frames Processed</div><div class="tv-mini-value">{analytics.processed_frames:,}</div></div>
        </div>
        """
    )

    # Clean report download row
    stem = _sanitize_filename(analytics.filename).rsplit(".", 1)[0]
    export_df = format_csv_dataframe(detections_df)
    summary_text = build_summary_text(analytics)
    summary_json = json.dumps(build_summary_report_dict(analytics), indent=2)

    dl1, dl2, dl3 = st.columns(3, gap="medium")
    with dl1:
        st.download_button(
            "Download CSV Report",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{stem}_detections.csv",
            mime="text/csv",
            icon=":material/table_view:",
            key=f"{key_prefix}_dl_csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Download Summary (TXT)",
            data=summary_text.encode("utf-8"),
            file_name=f"{stem}_summary.txt",
            mime="text/plain",
            icon=":material/article:",
            key=f"{key_prefix}_dl_txt",
            width="stretch",
        )
    with dl3:
        st.download_button(
            "Download Summary (JSON)",
            data=summary_json.encode("utf-8"),
            file_name=f"{stem}_summary.json",
            mime="application/json",
            icon=":material/data_object:",
            key=f"{key_prefix}_dl_json",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_dashboard(model: Any, model_status: ModelStatus) -> None:
    """Main Dashboard: 6 KPI Cards + Highlighted Video Detection + Analytics."""
    active_run = st.session_state["active_run"]
    analytics: Optional[TrafficAnalytics] = active_run["analytics"] if active_run else None

    render_kpi_cards(analytics)

    _render_html(
        """
        <div class="tv-section-head">
            <div class="tv-section-title">Video Detection Workspace</div>
            <div class="tv-section-sub">Upload traffic footage, execute YOLOv8 + ByteTrack detection, and inspect annotated output</div>
        </div>
        """
    )
    render_video_detection_section(
        model,
        model_status,
        key_prefix="dash",
        show_empty_hero=True,
        output_first_when_ready=True,
    )

    if active_run is not None:
        _render_html(
            """
            <div class="tv-section-head">
                <div class="tv-section-title">Traffic Analytics Overview</div>
                <div class="tv-section-sub">Live breakdown derived from processed video detections</div>
            </div>
            """
        )
        render_analytics_section(active_run, key_prefix="dash_an")


def page_video_detection(model: Any, model_status: ModelStatus) -> None:
    """Dedicated Video Detection view focused cleanly on upload, detection, and playback."""
    _render_html(
        """
        <div class="tv-section-head" style="margin-top:0.2rem">
            <div class="tv-section-title">Video Detection Studio</div>
            <div class="tv-section-sub">Upload a traffic video, configure detection confidence, and download the annotated MP4</div>
        </div>
        """
    )
    render_video_detection_section(model, model_status, key_prefix="vd", show_empty_hero=True)


def page_analytics() -> None:
    """Dedicated Analytics view featuring Plotly charts, statistics, and CSV export."""
    _render_html(
        """
        <div class="tv-section-head" style="margin-top:0.2rem">
            <div class="tv-section-title">Traffic Analytics &amp; Reports</div>
            <div class="tv-section-sub">Interactive visualizations and exportable statistics from YOLOv8 detections</div>
        </div>
        """
    )
    active_run = st.session_state["active_run"]
    render_analytics_section(active_run, key_prefix="an_page")
    if active_run is None:
        if st.button("Go to Video Detection", icon=":material/videocam:", type="primary"):
            st.session_state["current_page"] = "Video Detection"
            st.rerun()


def page_about(model_status: ModelStatus) -> None:
    """Clean final-year presentation overview of TrafficVision AI."""
    _render_html(
        """
        <div class="tv-section-head" style="margin-top:0.2rem">
            <div class="tv-section-title">About TrafficVision AI</div>
            <div class="tv-section-sub">Intelligent Traffic Monitoring System powered by YOLOv8 &amp; Computer Vision</div>
        </div>
        """
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("##### System Pipeline")
            st.markdown(
                "1. **Video Ingestion:** Accepts `MP4`, `AVI`, and `MOV` files with automatic container & frame validation.\n"
                "2. **YOLOv8 Detection:** Runs Ultralytics YOLOv8 (`models/best.pt` if available, else `yolov8n.pt`) across 6 COCO traffic classes.\n"
                "3. **ByteTrack Tracking:** Assigns persistent tracking IDs so objects are counted accurately across frames.\n"
                "4. **Browser Video Export:** Renders annotated bounding boxes and converts output to H.264 MP4 for smooth playback.\n"
                "5. **Traffic Analytics:** Builds interactive Plotly charts and exportable CSV/summary reports."
            )
    with c2:
        with st.container(border=True):
            st.markdown("##### Supported Object Classes")
            rows_html = "".join(
                f'<div style="display:flex;align-items:center;justify-content:space-between;padding:0.45rem 0.75rem;margin-bottom:0.45rem;background:rgba(15,23,42,0.75);border-radius:9px;border-left:4px solid {CLASS_COLORS_HEX[cls]};">'
                f'<span style="color:#F8FAFC;font-weight:600;">{cls}</span>'
                f'<span style="font-family:JetBrains Mono,monospace;font-size:0.8rem;color:{CLASS_COLORS_HEX[cls]};">{CLASS_COLORS_HEX[cls]}</span>'
                f'</div>'
                for cls in TARGET_CLASSES
            )
            _render_html(rows_html)

    with st.container(border=True):
        st.markdown("##### Active Runtime Status")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Status", "Ready" if model_status.loaded else "Unavailable")
        m2.metric("Weights", model_status.model_name)
        m3.metric("Device", model_status.device)
        m4.metric("Tracker", "ByteTrack")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    init_session_state()

    model, model_status = get_cached_yolo_model()
    render_sidebar()
    render_top_header(model_status)

    if not model_status.loaded:
        st.error(
            f"YOLOv8 model failed to load: {model_status.error}. "
            "Check your weights file or place a valid model at `models/best.pt`."
        )

    flash = st.session_state.pop("last_notification", None)
    if flash:
        kind, msg = flash
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        elif kind == "error":
            st.error(msg)

    page = st.session_state["current_page"]
    if page == "Dashboard":
        page_dashboard(model, model_status)
    elif page == "Video Detection":
        page_video_detection(model, model_status)
    elif page == "Analytics":
        page_analytics()
    elif page == "About Project":
        page_about(model_status)
    else:
        page_dashboard(model, model_status)


if __name__ == "__main__":
    main()
