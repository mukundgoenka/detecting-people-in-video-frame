"""
threat_detection_system.py
All-in-one people + multi-weapon detection, tracking, linking and alerting.

Usage:
python threat_detection_system.py --source 0 --weapon-model weapons_yolov8m.pt --display
python threat_detection_system.py --source "rtsp://user:pass@ip:port/..." --weapon-model path/to/weapons.pt
"""

import argparse
import time
import math
import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import defaultdict
import logging

# optional sound alert
# try:
#     from playsound import playsound
#     SOUND_AVAILABLE = True
# except Exception:
#     SOUND_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------- utilities ----------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=str, default="Shooting011_x264.mp4",
                   help="0 for webcam, path to video file or RTSP URL")
    p.add_argument("--people_model", type=str, default="yolov8n.pt",
                   help="YOLO model for people (COCO)")
    p.add_argument("--weapon_model", type=str,default="best.pt")
    p.add_argument("--conf", type=float, default=0.45, help="confidence threshold")
    p.add_argument("--display", action="store_true", help="show GUI")
    p.add_argument("--save", type=str, default=None, help="path to save output video")
    p.add_argument("--alert-sound", type=str, default=None, help="path to wav/mp3 for alert (optional)")
    p.add_argument("--distance-threshold", type=float, default=120.0,
                   help="pixel distance threshold to link weapon to person (adjust by camera)")
    return p.parse_args()

def midpoint(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

# ---------- main ----------
def main():
    args = parse_args()

    source = args.source
    if source.isdigit():
        source = int(source)

    # load YOLO models
    logging.info("Loading people model: %s", args.people_model)
    people_model = YOLO(args.people_model)

    logging.info("Loading weapon model: %s", args.weapon_model)
    weapon_model = YOLO(args.weapon_model)

    # Two trackers: one for people, one for weapons (keeps IDs separate)
    people_tracker = DeepSort(max_age=30, n_init=3, max_iou_distance=0.7)
    weapon_tracker = DeepSort(max_age=30, n_init=1, max_iou_distance=0.9)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logging.error("Cannot open source: %s", source)
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))

    # For counts and mapping
    person_weapon_map = defaultdict(set)  # person_track_id -> set of weapon_track_ids (current associations)
    last_seen = {}  # track_id -> last seen timestamp or frame

    # optional labels for weapon model (if custom model has names)
    # If your weapon model has .names built-in, we will use it. Otherwise, replace with your class list.
    weapon_class_names = None
    try:
        weapon_class_names = weapon_model.model.names
    except Exception:
        weapon_class_names = None

    # Basic threat scoring rules (customize)
    WEAPON_THREAT_SCORE = {
        # map weapon label -> base threat
        # customize names to your weapon model's class names
        "gun": 3,
        "pistol": 3,
        "rifle": 4,
        "knife": 3,
        "bat": 2,
        "rod": 2,
        "axe": 3,
        "hammer": 2,
    }

    frame_idx = 0
    t0 = time.time()
    fps_disp = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Run people detection
        people_res = people_model(frame, conf=args.conf)[0]

        people_detections = []
        # build person detection list for tracker
        if hasattr(people_res, "boxes"):
            for box in people_res.boxes:
                # robust extraction
                try:
                    cls_id = int(box.cls.item())
                except Exception:
                    cls_id = int(np.asarray(box.cls).item())
                if cls_id != 0:
                    continue
                xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], "cpu") else box.xyxy[0].numpy()
                if xyxy.shape[0] != 4:
                    continue
                x1, y1, x2, y2 = map(float, xyxy.tolist())
                score = float(box.conf.item())
                if not (0 < score <= 1):
                    continue
                # deep_sort expects [[x1,y1,x2,y2], score]
                people_detections.append([[x1, y1, x2, y2], score])

        # Run weapon detection
        weapon_res = weapon_model(frame, conf=args.conf)[0]

        weapon_detections = []
        weapon_labels = []  # keep label per detection (to map later)
        if hasattr(weapon_res, "boxes"):
            for box in weapon_res.boxes:
                try:
                    cls_id = int(box.cls.item())
                except Exception:
                    cls_id = int(np.asarray(box.cls).item())
                # get label text (if available)
                label = None
                if weapon_class_names and cls_id in weapon_class_names:
                    label = weapon_class_names[cls_id]
                else:
                    label = str(cls_id)
                xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], "cpu") else box.xyxy[0].numpy()
                if xyxy.shape[0] != 4:
                    continue
                x1, y1, x2, y2 = map(float, xyxy.tolist())
                score = float(box.conf.item())
                if not (0 < score <= 1):
                    continue
                weapon_detections.append([[x1, y1, x2, y2], score])
                weapon_labels.append(label)

        # update trackers
        people_tracks = people_tracker.update_tracks(people_detections, frame=frame)
        weapon_tracks = weapon_tracker.update_tracks(weapon_detections, frame=frame)

        # Build dictionaries of current tracks: id -> centroid and bbox
        people_current = {}
        for tr in people_tracks:
            if not tr.is_confirmed():
                continue
            tid = tr.track_id
            ltrb = tr.to_ltrb()  # left, top, right, bottom
            x1, y1, x2, y2 = [int(v) for v in ltrb]
            cx, cy = midpoint((x1, y1, x2, y2))
            people_current[tid] = {"bbox": (x1, y1, x2, y2), "centroid": (cx, cy), "last_seen": frame_idx}

        weapons_current = {}
        # weapon_labels list aligns with weapon_detections order. But after tracking, we need mapping of detection->track_id.
        # deep-sort-realtime Track object has .det_conf, .to_ltrb()
        # We'll gather a list to map track id -> label by comparing bbox centers (approx)
        weapon_detection_centroids = []
        for det in weapon_detections:
            bbox = det[0]
            x1, y1, x2, y2 = bbox
            weapon_detection_centroids.append(((x1 + x2) / 2, (y1 + y2) / 2))

        # Build a list of weapon track ids with centroids
        weapon_track_centroids = []
        for tr in weapon_tracks:
            if not tr.is_confirmed():
                continue
            tid = tr.track_id
            ltrb = tr.to_ltrb()
            x1, y1, x2, y2 = [int(v) for v in ltrb]
            cx, cy = midpoint((x1, y1, x2, y2))
            weapons_current[tid] = {"bbox": (x1, y1, x2, y2), "centroid": (cx, cy), "last_seen": frame_idx, "label": None}
            weapon_track_centroids.append((tid, (cx, cy)))

        # Try to assign labels to weapon tracks by nearest detection centroid (best-effort)
        # Note: this step is heuristic because deep-sort may change ordering.
        # We'll match weapon detection centroids to weapon track centroids by nearest distance.
        if weapon_detection_centroids and weapon_track_centroids:
            used_det_idx = set()
            for tid, tcent in weapon_track_centroids:
                best_i = None
                best_d = float("inf")
                for i, dcent in enumerate(weapon_detection_centroids):
                    if i in used_det_idx:
                        continue
                    d = euclidean(tcent, dcent)
                    if d < best_d:
                        best_d = d
                        best_i = i
                if best_i is not None:
                    # assign label from weapon_labels[best_i]
                    weapons_current[tid]["label"] = weapon_labels[best_i]
                    used_det_idx.add(best_i)

        # Associate weapons to nearest person (distance threshold)
        associations = []  # tuples (person_id, weapon_id, dist)
        for w_id, w_info in weapons_current.items():
            w_cent = w_info["centroid"]
            # find nearest person
            best_p = None
            best_d = float("inf")
            for p_id, p_info in people_current.items():
                d = euclidean(w_cent, p_info["centroid"])
                if d < best_d:
                    best_d = d
                    best_p = p_id
            # if within threshold, link
            if best_p is not None and best_d <= args.distance_threshold:
                associations.append((best_p, w_id, best_d))
                person_weapon_map[best_p].add(w_id)
                # update last seen
                last_seen[(best_p, w_id)] = frame_idx

        # Threat scoring: for each person that has associated weapons compute score
        threats = []  # list of dicts
        for p_id, w_set in person_weapon_map.items():
            # remove stale weapon links not seen recently
            to_remove = set()
            for wid in list(w_set):
                # remove if last_seen older than X frames
                last = last_seen.get((p_id, wid), 0)
                if frame_idx - last > 50:  # if not seen for 50 frames, remove association
                    to_remove.add(wid)
            w_set -= to_remove

            if not w_set:
                continue

            # compute threat
            score = 0
            weapon_list = []
            for wid in w_set:
                label = weapons_current.get(wid, {}).get("label", None)
                weapon_list.append((wid, label))
                # base threat
                if label:
                    label_low = str(label).lower()
                    base = WEAPON_THREAT_SCORE.get(label_low, 2)  # default 2 if unknown
                else:
                    base = 2
                score += base

            # threat level mapping
            if score >= 6:
                level = "HIGH"
            elif score >= 3:
                level = "MEDIUM"
            else:
                level = "LOW"

            threats.append({"person_id": p_id, "weapons": weapon_list, "score": score, "level": level})

            # ALERT: print and optional sound
            logging.warning("Threat detected → Person ID %s, Level: %s, Score: %s, Weapons: %s",
                            p_id, level, score, weapon_list)
            if args.alert_sound and SOUND_AVAILABLE:
                try:
                    playsound(args.alert_sound, block=False)
                except Exception:
                    pass

        # Visualization: draw people and weapons and associations
        vis = frame.copy()
        # draw people
        for p_id, p_info in people_current.items():
            x1, y1, x2, y2 = p_info["bbox"]
            cx, cy = p_info["centroid"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(vis, f"P{p_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2)
            cv2.circle(vis, (cx, cy), 3, (0, 255, 0), -1)

        # draw weapons
        for w_id, w_info in weapons_current.items():
            x1, y1, x2, y2 = w_info["bbox"]
            cx, cy = w_info["centroid"]
            label = w_info.get("label", "")
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"W{w_id}:{label}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            cv2.circle(vis, (cx, cy), 3, (0, 0, 255), -1)

        # draw associations
        for p_id, w_id, dist in associations:
            p_cent = people_current[p_id]["centroid"]
            w_cent = weapons_current[w_id]["centroid"]
            cv2.line(vis, p_cent, w_cent, (0, 255, 255), 2)
            cv2.putText(vis, f"{int(dist)}px", ((p_cent[0]+w_cent[0])//2, (p_cent[1]+w_cent[1])//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

        # draw threats summary
        y_off = 20
        for t in threats:
            txt = f"Person {t['person_id']} THREAT {t['level']} ({t['score']}) weapons: {t['weapons']}"
            cv2.putText(vis, txt, (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
            y_off += 20

        # FPS calc
        if frame_idx % 10 == 0:
            t1 = time.time()
            fps_disp = 10.0 / (t1 - t0) if (t1 - t0) > 0 else 0.0
            t0 = t1
        cv2.putText(vis, f"FPS: {fps_disp:.1f}", (width - 140, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,200), 2)

        if args.display:
            cv2.imshow("Threat Detection", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if writer:
            writer.write(vis)

    cap.release()
    if writer:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

