"""
people_counter_deepsort.py

Requirements:
- ultralytics (YOLOv8)
- deep-sort-realtime
- opencv-python
- numpy

Usage examples:
python people_counter_deepsort.py --source 0                # webcam
python people_counter_deepsort.py --source video.mp4        # video file
python people_counter_deepsort.py --source "rtsp://..."     # RTSP stream
"""

import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
from collections import defaultdict

# ---------------------------
# Helper: parse arguments
# ---------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=str, default="Normal_Videos001_x264.mp4",
                   help="video source: 0 (webcam) | path to file | rtsp url")
    p.add_argument("--yolo", type=str, default="yolov8n.pt",
                   help="YOLOv8 model (yolov8n.pt/yolov8s.pt etc.)")
    p.add_argument("--conf", type=float, default=0.45, help="detection confidence")
    p.add_argument("--display", action="store_true", help="show display window")
    p.add_argument("--save", type=str, default=None, help="path to save output video")
    return p.parse_args()

# ---------------------------
# Utility: midpoint
# ---------------------------
def midpoint(box):
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

# ---------------------------
# Main
# ---------------------------
def main():
    args = parse_args()

    # Resolve source
    source = args.source
    if source.isdigit():
        source = int(source)

    # Load YOLOv8
    model = YOLO(args.yolo)

    # Initialize DeepSort
    tracker = DeepSort(max_age=30, n_init=3, max_iou_distance=0.7)

    # Open video
    cap = cv2.VideoCapture(source)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # Video writer (optional)
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))

    # Define counting line (horizontal) - adjust as needed
    line_y = int(height * 0.6)  # line at 60% of frame height
    line_thickness = 2

    # Define polygon zone (ROI) for zone entry detection (list of (x,y))
    # Example: a polygon near bottom-right. Adjust coordinates to your frame.
    polygon = np.array([
        (int(width*0.6), int(height*0.65)),
        (int(width*0.95), int(height*0.65)),
        (int(width*0.95), int(height*0.95)),
        (int(width*0.6), int(height*0.95))
    ], dtype=np.int32)

    # Counters & state
    enter_count = 0
    exit_count = 0
    zone_entry_count = 0

    # Keep last centroid per track to determine crossing direction
    last_centroid = dict()            # track_id -> (cx, cy)
    counted_tracks_for_line = set()   # track ids already counted for line crossing
    counted_tracks_for_zone = set()   # track ids already counted for zone entry

    # For FPS display
    t0 = time.time()
    frame_idx = 0
    fps_disp=0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # YOLO prediction (returns list-like)
        # Using model(frame, imgsz=640) is optional; keep default
        results = model(frame, conf=args.conf)[0]

        detections_for_tracker = []  # list of [x1, y1, x2, y2, confidence, class_id]

        # results.boxes contains xyxy, conf, cls
        if hasattr(results, "boxes"):
            for box in results.boxes:
                cls_id = int(box.cls.item())
                if cls_id != 0:
                    continue

                xyxy = box.xyxy[0].cpu().numpy()

                # FIX #1 — ensure correct length
                if xyxy.shape[0] != 4:
                    continue

                x1, y1, x2, y2 = map(float, xyxy.tolist())

                # FIX #2 — ensure all elements are numbers
                if any([not isinstance(v, (float, int, np.float32, np.float64)) for v in [x1, y1, x2, y2]]):
                    continue

                score = float(box.conf.item())

                # FIX #3 — ensure score is valid
                if not (0 < score <= 1):
                    continue

                detections_for_tracker.append([[x1, y1, x2, y2],score])


        # If no detections, pass an empty list
        # DeepSort requires a list of detections
        tracks = tracker.update_tracks(detections_for_tracker, frame=frame)

        # Draw line & polygon
        cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), line_thickness)
        cv2.polylines(frame, [polygon], isClosed=True, color=(255, 0, 255), thickness=2)

        # Process tracks
        for track in tracks:
            # track is a Track object from deep-sort-realtime
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()  # left, top, right, bottom
            x1, y1, x2, y2 = [int(v) for v in ltrb]
            cx, cy = midpoint((x1, y1, x2, y2))

            # Draw bbox and ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
            cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)

            # LINE crossing logic (count only once per track)
            prev = last_centroid.get(track_id, None)
            if prev is not None:
                prev_x, prev_y = prev
                # If previously above line and now below => exit (or vice versa)
                if prev_y < line_y and cy >= line_y:
                    # moved downwards across line -> consider as "entered" area below line
                    if track_id not in counted_tracks_for_line:
                        enter_count += 1
                        counted_tracks_for_line.add(track_id)
                elif prev_y >= line_y and cy < line_y:
                    # moved upwards across line -> consider as "exited"
                    if track_id not in counted_tracks_for_line:
                        exit_count += 1
                        counted_tracks_for_line.add(track_id)
            # update last centroid
            last_centroid[track_id] = (cx, cy)

            # ZONE (polygon) entry detection using pointPolygonTest
            # If centroid is inside polygon (value > 0), count it once per track
            inside = cv2.pointPolygonTest(polygon, (cx, cy), measureDist=False)
            if inside >= 0:
                if track_id not in counted_tracks_for_zone:
                    zone_entry_count += 1
                    counted_tracks_for_zone.add(track_id)

        # Display counts
        cv2.putText(frame, f"Enter: {enter_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(frame, f"Exit: {exit_count}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(frame, f"Zone Entries: {zone_entry_count}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)

        # FPS
        if frame_idx % 10 == 0:
            t1 = time.time()
            fps_disp = 10.0 / (t1 - t0) if (t1 - t0) > 0 else 0.0
            t0 = t1
        cv2.putText(frame, f"FPS: {fps_disp:.1f}", (width - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 200), 2)

        # Show
        if args.display:
            cv2.imshow("DeepSORT People Counter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # Save
        if writer:
            writer.write(frame)

    cap.release()
    if writer:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
