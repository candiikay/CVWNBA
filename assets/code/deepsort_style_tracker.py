from ultralytics import YOLO
import cv2
import numpy as np
import math

model = YOLO("yolov8n.pt")

video_path = "exports/last_shot_cinematic.mp4"
output_path = "exports/persistent_caitlin_tracking.mp4"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

tracked_id = None
next_id = 1
tracks = {}

def center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def jersey_red_score(frame, box):
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0
    b, g, r = np.mean(crop, axis=(0,1))
    return r - max(g, b)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    detections = []

    for result in results:
        for b in result.boxes:
            cls = int(b.cls[0])
            label = model.names[cls]

            if label == "person":
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                area = (x2 - x1) * (y2 - y1)
                if area > 2500:
                    detections.append((x1, y1, x2, y2))

    updated_tracks = {}

    for det in detections:
        dc = center(det)

        best_id = None
        best_dist = 999999

        for tid, info in tracks.items():
            tc = info["center"]
            dist = math.dist(dc, tc)
            if dist < best_dist and dist < 160:
                best_dist = dist
                best_id = tid

        if best_id is None:
            best_id = next_id
            next_id += 1

        updated_tracks[best_id] = {
            "box": det,
            "center": dc,
            "red_score": jersey_red_score(frame, det)
        }

    tracks = updated_tracks

    if tracked_id is None and len(tracks) > 0:
        # Start by choosing the strongest red/Fever-looking player
        tracked_id = max(tracks, key=lambda tid: tracks[tid]["red_score"])

    if tracked_id not in tracks and len(tracks) > 0:
        # If lost, relock to strongest red player
        tracked_id = max(tracks, key=lambda tid: tracks[tid]["red_score"])

    if tracked_id in tracks:
        caitlin = tracks[tracked_id]
        cx, cy = caitlin["center"]

        defender = None
        closest = 999999

        for tid, info in tracks.items():
            if tid == tracked_id:
                continue
            dist = math.dist(caitlin["center"], info["center"])
            if dist < closest:
                closest = dist
                defender = info

        dark = frame.copy()
        cv2.rectangle(dark, (0,0), (width,height), (0,0,0), -1)
        frame = cv2.addWeighted(dark, 0.28, frame, 0.72, 0)

        overlay = frame.copy()
        cv2.circle(overlay, (cx, cy), 190, (0,215,255), -1)
        frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)

        x1, y1, x2, y2 = caitlin["box"]
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,215,255), 4)
        cv2.putText(frame, "CAITLIN CLARK", (x1, y1 - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,215,255), 2)

        if defender:
            dx1, dy1, dx2, dy2 = defender["box"]
            dcx, dcy = defender["center"]

            cv2.rectangle(frame, (dx1,dy1), (dx2,dy2), (255,120,120), 3)
            cv2.putText(frame, "PRESSURE", (dx1, dy1 - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,120,120), 2)
            cv2.line(frame, (cx,cy), (dcx,dcy), (255,255,255), 2)

    out.write(frame)

cap.release()
out.release()
print("DONE.")
