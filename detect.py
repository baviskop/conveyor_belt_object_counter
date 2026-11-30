"""
YOLO11 Object Detection, Tracking, and Polygon Zone Counting — CLI Script.

Usage:
    python detect.py --source data/videos/v1.mov --save output.mp4 --no-show
    python detect.py --source 0  (webcam)
    python detect.py --weights runs/best.pt --source video.mp4 --zones "150,100;700,100;700,400;150,400"
"""

import os
import sys
import time
import argparse

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.yolo11 import YOLO11Detector
from tracker import BYTETracker
from counter import ObjectCounter
from app import parse_zones, draw_detection, draw_stats_panel, resolve_default_weights

CLASS_NAMES = {
    0: "Blue Basket", 1: "Blue Panel", 2: "Brown Table",
    3: "Brown Tray", 4: "Orange Cone", 5: "Part"
}


def run_detection(source, weights=None, conf=0.25, iou=0.45,
                  img_size=640, zones_str="", max_frames=0,
                  save_path=None, show=True):
    """Run detection, ByteTrack tracking, and polygon zone counting on a video source."""

    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: cannot open source '{source}'")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not weights:
        weights = resolve_default_weights()

    detector = YOLO11Detector(
        weights_path=weights, conf_thres=conf, iou_thres=iou,
        img_size=img_size, nc=len(CLASS_NAMES),
    )
    tracker = BYTETracker(track_thresh=conf, track_buffer=30, match_thresh=0.8)
    tracker.reset()

    class_names = detector.class_names or CLASS_NAMES
    counter = ObjectCounter(class_names=class_names)

    for zone in parse_zones(zones_str, w, h):
        counter.add_zone(zone.polygon, color=zone.color, name=zone.name)

    writer = None
    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps_vid, (w, h))

    fps_calc = 0.0
    frame_num = 0

    weights_label = weights if weights else "None (untrained)"
    print(f"Running on '{source}' | {w}x{h} @ {fps_vid:.1f}fps")
    print(f"Model: {detector.model_name} | Weights: {weights_label} | Conf: {conf} | IoU: {iou}")
    if show:
        print("Press 'q' to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1
        if max_frames > 0 and frame_num > max_frames:
            frame_num -= 1
            break

        t0 = time.time()

        dets = detector.predict(frame, conf_thres=conf, iou_thres=iou, imgsz=img_size)
        tracks = tracker.update(dets if len(dets) > 0 else np.zeros((0, 6), dtype=np.float32))

        det_list = [
            {
                "bbox": t.tlbr.tolist(),
                "track_id": t.track_id,
                "class_id": int(t.class_id),
                "score": float(t.score),
            }
            for t in tracks
        ]

        counter.update(det_list)

        # Render polygon zones + inside object dot markers + bold count labels
        frame = counter.draw(frame, alpha=0.20, show_total=False)

        # Render bounding boxes and track IDs
        for det in det_list:
            dcx = (det["bbox"][0] + det["bbox"][2]) / 2.0
            dcy = (det["bbox"][1] + det["bbox"][3]) / 2.0
            in_color = None
            for zone in counter.zones:
                if zone.contains((dcx, dcy)):
                    in_color = zone.color
                    break
            frame = draw_detection(
                frame, det["bbox"], det["score"],
                det["class_id"], det["track_id"],
                class_names, in_zone_color=in_color,
            )

        dt = time.time() - t0
        inst_fps = 1.0 / max(dt, 1e-6)
        fps_calc = inst_fps if frame_num == 1 else (0.9 * fps_calc + 0.1 * inst_fps)

        frame = draw_stats_panel(frame, counter, fps_calc, frame_num, total_frames, class_names)

        if writer:
            writer.write(frame)
        if show:
            cv2.imshow("YOLO11 Conveyor Counter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"\nSaved output video to: {save_path}")
    if show:
        cv2.destroyAllWindows()

    summary = counter.get_summary()
    print(f"\nProcessed {frame_num} frames | Average FPS: {fps_calc:.1f}")
    for zone in counter.zones:
        print(f"  {zone.name}: {zone.current_count} live | {zone.total_count} unique total")
    print(f"Total unique objects seen across zones: {summary['total_count']}")
    if summary["class_counts"]:
        print("Per-class counts:")
        for cls_name, cnt in summary["class_counts"].items():
            print(f"  {cls_name}: {cnt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO11 Conveyor Belt Object Counter")
    parser.add_argument("--source", type=str, default="0", help="Video file or webcam index")
    parser.add_argument("--weights", type=str, default=None, help="Model weights path (.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--img-size", type=int, default=640, help="Inference image size")
    parser.add_argument("--zones", type=str, default="", help="Polygon zones: 'x1,y1;x2,y2;... | ...'")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames to process (0 = all)")
    parser.add_argument("--save", type=str, default=None, help="Save output video path")
    parser.add_argument("--no-show", action="store_true", help="Don't display window")
    args = parser.parse_args()

    run_detection(
        source=args.source, weights=args.weights,
        conf=args.conf, iou=args.iou, img_size=args.img_size,
        zones_str=args.zones, max_frames=args.max_frames,
        save_path=args.save, show=not args.no_show,
    )
