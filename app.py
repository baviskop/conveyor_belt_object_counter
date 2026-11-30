"""
AI Conveyor Belt Object Counter — Gradio Web Application
Polygon zone counting with custom YOLO11 detection and ByteTrack tracking.
"""
import argparse
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.yolo11 import YOLO11Detector
from tracker import BYTETracker
from counter import ObjectCounter, PolygonZone

CLASS_NAMES = {
    0: "Blue Basket",
    1: "Blue Panel",
    2: "Brown Table",
    3: "Brown Tray",
    4: "Orange Cone",
    5: "Part",
}

# BGR neon colors matching futuristic dark theme & Viêt Nguyên AI style polygons
ZONE_COLORS = [
    (60, 230, 80),     # Neon Green
    (230, 140, 50),    # Electric Blue
    (220, 70, 200),    # Vivid Purple / Magenta
    (220, 210, 40),    # Bright Cyan
    (60, 150, 255),    # Amber Orange
    (110, 90, 255),    # Coral Red
]

_DETECTOR_CACHE = {}


def resolve_default_weights():
    """Locate default trained checkpoint if available in workspace."""
    candidates = [
        os.path.join("runs", "best.pt"),
        os.path.join("runs", "last.pt"),
        os.path.join("weights", "best.pt"),
        "best.pt",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def get_detector(weights_path, conf_thres, iou_thres, img_size=640):
    """Return cached YOLO11Detector instance or create one if weights changed."""
    resolved = weights_path.strip() if isinstance(weights_path, str) and weights_path.strip() else None
    if resolved and not os.path.isfile(resolved):
        raise FileNotFoundError(f"Weights file not found: {resolved}")

    key = (resolved, int(img_size))
    if key not in _DETECTOR_CACHE:
        _DETECTOR_CACHE[key] = YOLO11Detector(
            weights_path=resolved,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            img_size=int(img_size),
            nc=len(CLASS_NAMES),
        )
    detector = _DETECTOR_CACHE[key]
    detector.conf_thres = conf_thres
    detector.iou_thres = iou_thres
    return detector, resolved


def parse_zones(zone_str, frame_w, frame_h, allow_default=True):
    """Parse zone coordinate string into PolygonZone list, optionally adding default center zone."""
    zones = []
    if zone_str and zone_str.strip():
        zone_strs = zone_str.strip().split("|")
        for i, zs in enumerate(zone_strs):
            pts = []
            for pt in zs.strip().split(";"):
                pt = pt.strip()
                if not pt:
                    continue
                coords = pt.split(",")
                if len(coords) == 2:
                    try:
                        x = int(round(float(coords[0].strip())))
                        y = int(round(float(coords[1].strip())))
                        x = max(0, min(frame_w - 1, x))
                        y = max(0, min(frame_h - 1, y))
                        pts.append([x, y])
                    except ValueError:
                        continue
            if len(pts) >= 3:
                color = ZONE_COLORS[i % len(ZONE_COLORS)]
                zones.append(PolygonZone(np.array(pts), color=color, name=f"Zone {len(zones) + 1}"))

    if not zones and allow_default:
        margin_x = int(frame_w * 0.18)
        margin_y = int(frame_h * 0.15)
        pts = np.array([
            [margin_x, margin_y],
            [frame_w - margin_x, margin_y],
            [frame_w - margin_x, frame_h - margin_y],
            [margin_x, frame_h - margin_y],
        ])
        zones.append(PolygonZone(pts, color=ZONE_COLORS[0], name="Zone 1"))
    return zones


def draw_stats_panel(frame, counter, fps, frame_num, total_frames, class_names):
    """Draw semi-transparent futuristic stats column overlay on the right side of the frame."""
    h, w = frame.shape[:2]
    panel_w = min(245, max(195, int(w * 0.28)))
    x_start = w - panel_w
    footer_y = h - 54

    overlay = frame.copy()
    cv2.rectangle(overlay, (x_start, 0), (w, h), (10, 14, 24), -1)
    cv2.line(overlay, (x_start, 0), (x_start, h), (0, 200, 240), 1)
    frame = cv2.addWeighted(overlay, 0.74, frame, 0.26, 0)

    y = 28
    cv2.putText(frame, "CONVEYOR TELEMETRY", (x_start + 12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)
    y += 8
    cv2.line(frame, (x_start + 12, y), (w - 12, y), (0, 120, 160), 1)

    # Zone telemetry: Live occupancy | Unique cumulative count
    y += 22
    cv2.putText(frame, "ZONES (LIVE / TOTAL)", (x_start + 12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 155, 180), 1, cv2.LINE_AA)
    for zone in counter.zones:
        if y + 22 >= footer_y:
            break
        y += 22
        cv2.circle(frame, (x_start + 18, y - 4), 4, zone.color, -1, cv2.LINE_AA)
        cv2.putText(frame, f"{zone.name}: {zone.current_count} / {zone.total_count}",
                    (x_start + 28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (225, 232, 242), 1, cv2.LINE_AA)

    summary = counter.get_summary()

    # Totals
    if y + 48 < footer_y:
        y += 14
        cv2.line(frame, (x_start + 12, y), (w - 12, y), (0, 100, 140), 1)
        y += 22
        cv2.putText(frame, f"IN ZONES: {summary['current_count']}", (x_start + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 240, 210), 1, cv2.LINE_AA)
        y += 22
        cv2.putText(frame, f"TOTAL SEEN: {summary['total_count']}", (x_start + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)

    # Per-class unique counts (counter.class_counts is keyed by class name string)
    if y + 40 < footer_y:
        y += 24
        cv2.putText(frame, "BY CLASS", (x_start + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 155, 180), 1, cv2.LINE_AA)
        for cls_id, name in class_names.items():
            if y + 20 >= footer_y:
                break
            count = counter.class_counts.get(name, counter.class_counts.get(cls_id, 0))
            if count > 0:
                y += 19
                short_name = name if len(name) <= 15 else name[:13] + ".."
                cv2.putText(frame, f"{short_name}: {count}",
                            (x_start + 16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39,
                            (205, 215, 228), 1, cv2.LINE_AA)

    # Bottom FPS and Progress readout
    cv2.line(frame, (x_start + 12, footer_y), (w - 12, footer_y), (0, 100, 140), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (x_start + 12, footer_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 210, 190), 1, cv2.LINE_AA)
    pct = int(frame_num / max(total_frames, 1) * 100)
    cv2.putText(frame, f"Progress: {pct}% ({frame_num}/{total_frames})",
                (x_start + 12, footer_y + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 175, 200), 1, cv2.LINE_AA)

    return frame


def draw_detection(frame, bbox, score, cls_id, track_id, class_names, in_zone_color=None):
    """Draw bounding box, compact track label, and zone center marker."""
    x1, y1, x2, y2 = map(int, bbox)
    name = class_names.get(int(cls_id), f"cls{int(cls_id)}")

    box_color = (0, 200, 230) if in_zone_color is None else in_zone_color
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

    label = f"#{track_id} {name} {score:.0%}" if track_id else f"{name} {score:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.38, 1)
    lbl_y1 = max(0, y1 - th - 7)
    lbl_y2 = lbl_y1 + th + 7
    cv2.rectangle(frame, (x1, lbl_y1), (x1 + tw + 6, lbl_y2), box_color, -1)
    cv2.putText(frame, label, (x1 + 3, lbl_y2 - 4),
                font, 0.38, (8, 12, 20), 1, cv2.LINE_AA)

    return frame


def transcode_to_h264(raw_path):
    """Convert raw mp4v video to browser-compatible H.264 MP4 using ffmpeg when available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return raw_path

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    h264_path = tmp.name
    tmp.close()

    cmd = [
        ffmpeg_bin, "-y", "-i", raw_path,
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        h264_path,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
        if res.returncode == 0 and os.path.isfile(h264_path) and os.path.getsize(h264_path) > 0:
            try:
                os.remove(raw_path)
            except OSError:
                pass
            return h264_path
    except Exception:
        pass

    try:
        os.remove(h264_path)
    except OSError:
        pass
    return raw_path


def render_zone_preview(video_path, zone_str):
    """Extract first video frame and overlay defined/partial polygon zones for visual calibration."""
    if not video_path or not os.path.exists(video_path):
        return None, "Upload a video to preview and draw polygon zones."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not read uploaded video."

    ret, frame = cap.read()
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    if not ret or frame is None:
        return None, "Failed to decode first frame."

    h, w = frame.shape[:2]
    has_custom = bool(zone_str and zone_str.strip())
    zones = parse_zones(zone_str, w, h, allow_default=not has_custom)

    # Render finalized polygons (>= 3 vertices)
    counter = ObjectCounter(class_names=CLASS_NAMES)
    for z in zones:
        counter.add_zone(z.polygon, color=z.color, name=z.name)
    preview = counter.draw(frame, alpha=0.22, show_total=False)

    # Render in-progress partial points (< 3 points in the last segment)
    if zone_str and zone_str.strip():
        last_seg = zone_str.strip().split("|")[-1].strip()
        partial_pts = []
        for pt in last_seg.split(";"):
            coords = pt.strip().split(",")
            if len(coords) == 2:
                try:
                    partial_pts.append([
                        max(0, min(w - 1, int(round(float(coords[0].strip()))))),
                        max(0, min(h - 1, int(round(float(coords[1].strip()))))),
                    ])
                except ValueError:
                    pass
        if 1 <= len(partial_pts) < 3:
            pts_arr = np.array(partial_pts, dtype=np.int32)
            color = ZONE_COLORS[(len(zones)) % len(ZONE_COLORS)] if zones else ZONE_COLORS[0]
            if len(partial_pts) == 2:
                cv2.line(preview, tuple(pts_arr[0]), tuple(pts_arr[1]), color, 2, cv2.LINE_AA)
            for p in pts_arr:
                cv2.circle(preview, tuple(p), 5, (0, 255, 255), -1, cv2.LINE_AA)
        # Also mark vertices of complete polygons
        for z in zones:
            for p in z._contour_i32:
                cv2.circle(preview, (int(p[0]), int(p[1])), 4, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.putText(preview, f"Frame 1 | {w}x{h} | {total_frames} frames @ {fps:.1f}fps | Click image to place zone points",
                (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1, cv2.LINE_AA)

    preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    status = f"Video: {w}x{h}, {total_frames} frames ({fps:.1f} fps). Active zones: {len(zones)}."
    return preview_rgb, status


def on_preview_select(video_path, current_zone_str, evt):
    """Handle mouse click on Zone Preview image to append polygon vertex (x, y)."""
    if not video_path or evt is None or evt.index is None:
        return current_zone_str, None, "Upload a video first."

    x, y = int(evt.index[0]), int(evt.index[1])
    pt_str = f"{x},{y}"
    cur = (current_zone_str or "").strip()

    if not cur:
        new_str = pt_str
    elif cur.endswith("|"):
        new_str = f"{cur} {pt_str}"
    else:
        segments = cur.split("|")
        last_seg = segments[-1].strip()
        segments[-1] = f"{last_seg}; {pt_str}" if last_seg else pt_str
        new_str = " | ".join(segments)

    preview_img, status = render_zone_preview(video_path, new_str)
    return new_str, preview_img, status


def on_new_zone(video_path, current_zone_str):
    """Start a new polygon zone separated by pipe."""
    cur = (current_zone_str or "").strip()
    if cur and not cur.endswith("|"):
        new_str = cur + " | "
    else:
        new_str = cur
    preview_img, status = render_zone_preview(video_path, new_str)
    return new_str, preview_img, status


def on_undo_point(video_path, current_zone_str):
    """Remove the most recently added polygon vertex."""
    cur = (current_zone_str or "").strip()
    if not cur:
        preview_img, status = render_zone_preview(video_path, "")
        return "", preview_img, status

    if cur.endswith("|"):
        new_str = cur[:-1].strip()
    else:
        segments = [s.strip() for s in cur.split("|")]
        pts = [p.strip() for p in segments[-1].split(";") if p.strip()]
        if pts:
            pts.pop()
        if pts:
            segments[-1] = "; ".join(pts)
        else:
            segments.pop()
        new_str = " | ".join(s for s in segments if s)

    preview_img, status = render_zone_preview(video_path, new_str)
    return new_str, preview_img, status


def on_clear_zones(video_path):
    """Reset custom zones back to default center polygon."""
    preview_img, status = render_zone_preview(video_path, "")
    return "", preview_img, status


def process_video(video_path, weights_path, conf_thres, iou_thres, zone_points_str, max_frames=0, progress=None):
    """Main video detection, tracking, and polygon zone counting pipeline."""
    if not video_path:
        return None, "No video provided. Upload a video file or select one to begin."

    try:
        detector, resolved_weights = get_detector(weights_path, conf_thres, iou_thres, img_size=640)
    except Exception as exc:
        return None, f"Failed to load model weights: {exc}"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Failed to open video file."

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit_frames = int(max_frames) if max_frames and int(max_frames) > 0 else total_video_frames
    target_total = min(total_video_frames, limit_frames) if total_video_frames > 0 else limit_frames

    class_names = detector.class_names or CLASS_NAMES
    tracker = BYTETracker(track_thresh=conf_thres, track_buffer=30, match_thresh=0.8)
    tracker.reset()
    counter = ObjectCounter(class_names=class_names)

    for zone in parse_zones(zone_points_str, frame_w, frame_h):
        counter.add_zone(zone.polygon, color=zone.color, name=zone.name)

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    raw_path = tmp.name
    tmp.close()
    out = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (frame_w, frame_h))

    frame_num = 0
    fps_calc = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1
        if max_frames and int(max_frames) > 0 and frame_num > int(max_frames):
            frame_num -= 1
            break

        t0 = time.time()

        # 1. Detect
        detections = detector.predict(frame, conf_thres=conf_thres, iou_thres=iou_thres)

        # 2. Track
        tracks = tracker.update(detections if len(detections) > 0 else np.zeros((0, 6), dtype=np.float32))

        # 3. Format tracks for ObjectCounter
        det_list = [
            {
                "bbox": t.tlbr.tolist(),
                "track_id": t.track_id,
                "class_id": int(t.class_id),
                "score": float(t.score),
            }
            for t in tracks
        ]

        # 4. Update polygon zone counter
        counter.update(det_list)

        # 5. Render zones, center dots, and count numbers above each polygon
        frame = counter.draw(frame, alpha=0.20, show_total=False)

        # 6. Render bounding boxes & track labels
        for det in det_list:
            cx = (det["bbox"][0] + det["bbox"][2]) / 2.0
            cy = (det["bbox"][1] + det["bbox"][3]) / 2.0
            in_color = None
            for zone in counter.zones:
                if zone.contains((cx, cy)):
                    in_color = zone.color
                    break
            frame = draw_detection(
                frame, det["bbox"], det["score"],
                det["class_id"], det["track_id"],
                class_names, in_zone_color=in_color,
            )

        # 7. Running FPS
        dt = time.time() - t0
        inst_fps = 1.0 / max(dt, 1e-6)
        fps_calc = inst_fps if frame_num == 1 else (0.9 * fps_calc + 0.1 * inst_fps)

        # 8. Right-side semi-transparent telemetry column
        frame = draw_stats_panel(frame, counter, fps_calc, frame_num, target_total, class_names)
        out.write(frame)

        if progress is not None and (frame_num % 10 == 0 or frame_num == target_total):
            progress(frame_num / max(target_total, 1), desc=f"Processing frame {frame_num}/{target_total}")

    cap.release()
    out.release()

    final_video_path = transcode_to_h264(raw_path)

    summary = counter.get_summary()
    weights_msg = resolved_weights if resolved_weights else "NONE (untrained random weights)"

    lines = [
        "DETECTION & COUNTING TELEMETRY",
        "=" * 42,
        f"Model:            {detector.model_name} ({detector.device})",
        f"Weights:          {weights_msg}",
        f"Resolution:       {frame_w}x{frame_h}",
        f"Frames Processed: {frame_num}",
        f"Average FPS:      {fps_calc:.1f}",
        "",
        "POLYGON ZONES",
        "-" * 42,
    ]
    for zone in counter.zones:
        lines.append(f"{zone.name:<12} Live: {zone.current_count:<5} | Unique Total: {zone.total_count}")

    lines.extend(["", "PER-CLASS UNIQUE COUNTS", "-" * 42])
    if summary["class_counts"]:
        for cls_name, count in summary["class_counts"].items():
            lines.append(f"{cls_name:<18} {count}")
    else:
        lines.append("No tracked objects entered any counting zone.")

    lines.extend([
        "",
        f"Total Unique Objects Seen: {summary['total_count']}",
    ])

    return final_video_path, "\n".join(lines)


# ══════════════════════════════════════════════════════
# Futuristic Dark Interface (No Icons / No Emojis)
# ══════════════════════════════════════════════════════

CUSTOM_CSS = """
.gradio-container {
    background: radial-gradient(circle at 20% 0%, #0d1b2a 0%, #070b14 55%, #04070e 100%) !important;
    color: #d4dce8 !important;
    font-family: 'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif !important;
    max-width: 1320px !important;
}
.app-header {
    border-bottom: 1px solid rgba(0, 212, 255, 0.18);
    padding-bottom: 14px;
    margin-bottom: 18px;
}
.app-title {
    text-align: center;
    color: #00e0ff !important;
    font-size: 1.75em !important;
    font-weight: 700 !important;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin-bottom: 4px !important;
    text-shadow: 0 0 28px rgba(0, 224, 255, 0.30);
}
.app-subtitle {
    text-align: center;
    color: #6b7d94 !important;
    font-size: 0.85em !important;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}
.gr-panel, .gr-box, .gr-form, .gr-group {
    background: rgba(11, 17, 30, 0.86) !important;
    border: 1px solid rgba(0, 196, 235, 0.14) !important;
    border-radius: 10px !important;
    backdrop-filter: blur(10px) !important;
}
input, textarea, .gr-input, .gr-textbox textarea {
    background: rgba(14, 22, 38, 0.92) !important;
    border: 1px solid rgba(0, 180, 220, 0.20) !important;
    color: #dce4ef !important;
    border-radius: 7px !important;
}
input:focus, textarea:focus {
    border-color: rgba(0, 224, 255, 0.55) !important;
    box-shadow: 0 0 12px rgba(0, 224, 255, 0.18) !important;
}
button.primary, .gr-button-primary {
    background: linear-gradient(135deg, #0077b6 0%, #00c4eb 100%) !important;
    border: none !important;
    color: #040914 !important;
    font-weight: 700 !important;
    letter-spacing: 1px;
    text-transform: uppercase;
    border-radius: 8px !important;
    transition: all 0.25s ease !important;
}
button.primary:hover, .gr-button-primary:hover {
    background: linear-gradient(135deg, #0096c7 0%, #26e6ff 100%) !important;
    box-shadow: 0 0 24px rgba(0, 212, 255, 0.38) !important;
}
button.secondary {
    background: rgba(18, 28, 46, 0.95) !important;
    border: 1px solid rgba(0, 196, 235, 0.24) !important;
    color: #9ecae0 !important;
    font-size: 0.85em !important;
    letter-spacing: 0.5px;
    border-radius: 7px !important;
}
button.secondary:hover {
    border-color: rgba(0, 224, 255, 0.60) !important;
    color: #ffffff !important;
}
label, .gr-label {
    color: #7c90a8 !important;
    font-weight: 600 !important;
    font-size: 0.80em !important;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}
.summary-box textarea {
    background: rgba(7, 12, 22, 0.96) !important;
    color: #00e5c8 !important;
    font-family: 'Consolas', 'Courier New', monospace !important;
    font-size: 0.85em !important;
    border: 1px solid rgba(0, 229, 200, 0.18) !important;
}
footer { display: none !important; }
"""


def _blocks_accepts_theme_and_css():
    import gradio as gr
    params = inspect.signature(gr.Blocks.__init__).parameters
    return "theme" in params and "css" in params


def build_app():
    """Build and return the Gradio interface."""
    import gradio as gr

    default_weights = resolve_default_weights() or ""
    theme = gr.themes.Base()

    blocks_kwargs = {"title": "AI Conveyor Belt Counter"}
    if _blocks_accepts_theme_and_css():
        blocks_kwargs["theme"] = theme
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            "<div class='app-header'>"
            "<div class='app-title'>AI Conveyor Belt Object Counter</div>"
            "<div class='app-subtitle'>YOLO11 From-Scratch &middot; ByteTrack MOT &middot; Polygon Zone Counting</div>"
            "</div>"
        )

        with gr.Row(equal_height=False):
            # Left column: input & controls
            with gr.Column(scale=1, min_width=310):
                video_input = gr.Video(label="Input Conveyor Video")

                weights_input = gr.Textbox(
                    label="Model Checkpoint (.pt)",
                    value=default_weights,
                    placeholder="runs/best.pt",
                    info="Leave blank only for architecture smoke tests; point to trained .pt weights for detection.",
                )

                with gr.Group():
                    conf_slider = gr.Slider(
                        0.05, 0.95, value=0.25, step=0.05,
                        label="Confidence Threshold",
                    )
                    iou_slider = gr.Slider(
                        0.10, 0.95, value=0.45, step=0.05,
                        label="NMS IoU Threshold",
                    )
                    max_frames_input = gr.Number(
                        value=0, precision=0, minimum=0,
                        label="Max Frames (0 = Full Video)",
                    )

                with gr.Group():
                    zone_input = gr.Textbox(
                        label="Polygon Zones (x,y; ... | ...)",
                        placeholder="Click points on Frame Preview or type: 150,120;700,120;700,400;150,400",
                        value="",
                        lines=2,
                    )
                    with gr.Row():
                        new_zone_btn = gr.Button("New Zone", variant="secondary", size="sm")
                        undo_pt_btn = gr.Button("Undo Point", variant="secondary", size="sm")
                        clear_zones_btn = gr.Button("Reset Zones", variant="secondary", size="sm")

                preview_status = gr.Textbox(
                    label="Stream Info",
                    value="Upload a video to preview Frame 1 and define polygon zones.",
                    interactive=False,
                    lines=1,
                )

                process_btn = gr.Button("Run Conveyor Analysis", variant="primary", size="lg")

            # Right column: visual zone setup + processed video + telemetry summary
            with gr.Column(scale=2, min_width=520):
                with gr.Tabs() as right_tabs:
                    with gr.Tab("Zone Calibration (Click Frame)", id="tab_calibrate"):
                        zone_preview = gr.Image(
                            label="Frame 1 Preview (Click to Place Polygon Vertices)",
                            type="numpy",
                            interactive=False,
                        )
                    with gr.Tab("Processed Output", id="tab_output"):
                        video_output = gr.Video(label="Annotated Conveyor Stream")

                summary_output = gr.Textbox(
                    label="Telemetry & Counting Summary",
                    lines=13,
                    interactive=False,
                    elem_classes=["summary-box"],
                )

        def _handle_select(video_path, current_zone_str, evt: gr.SelectData):
            return on_preview_select(video_path, current_zone_str, evt)

        def _handle_process(
            video_path, weights_path, conf_thres, iou_thres,
            zone_points_str, max_frames, progress=gr.Progress()
        ):
            vid_out, summary = process_video(
                video_path, weights_path, conf_thres, iou_thres,
                zone_points_str, max_frames, progress=progress
            )
            return vid_out, summary, gr.Tabs(selected="tab_output")

        # Interactive bindings
        video_input.change(
            fn=render_zone_preview,
            inputs=[video_input, zone_input],
            outputs=[zone_preview, preview_status],
        )
        zone_input.input(
            fn=render_zone_preview,
            inputs=[video_input, zone_input],
            outputs=[zone_preview, preview_status],
        )
        zone_preview.select(
            fn=_handle_select,
            inputs=[video_input, zone_input],
            outputs=[zone_input, zone_preview, preview_status],
        )
        new_zone_btn.click(
            fn=on_new_zone,
            inputs=[video_input, zone_input],
            outputs=[zone_input, zone_preview, preview_status],
        )
        undo_pt_btn.click(
            fn=on_undo_point,
            inputs=[video_input, zone_input],
            outputs=[zone_input, zone_preview, preview_status],
        )
        clear_zones_btn.click(
            fn=on_clear_zones,
            inputs=[video_input],
            outputs=[zone_input, zone_preview, preview_status],
        )
        process_btn.click(
            fn=_handle_process,
            inputs=[
                video_input, weights_input, conf_slider,
                iou_slider, zone_input, max_frames_input,
            ],
            outputs=[video_output, summary_output, right_tabs],
            show_progress="full",
        )

    return demo


def launch_app(share=None, server_name="0.0.0.0", server_port=7860):
    """Launch Gradio server with automatic Colab share and Gradio 4/5/6 compatibility."""
    import gradio as gr

    if share is None:
        share = ("google.colab" in sys.modules) or bool(os.environ.get("COLAB_RELEASE_TAG"))

    demo = build_app()
    launch_kwargs = {
        "share": share,
        "server_name": server_name,
        "server_port": server_port,
    }
    if not _blocks_accepts_theme_and_css():
        launch_kwargs["theme"] = gr.themes.Base()
        launch_kwargs["css"] = CUSTOM_CSS

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Conveyor Belt Counter Gradio App")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link (auto-enabled on Colab)")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    args = parser.parse_args()
    launch_app(share=True if args.share else None, server_port=args.port)
