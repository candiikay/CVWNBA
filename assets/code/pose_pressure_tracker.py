from ultralytics import YOLO
import cv2
import numpy as np
import math

# LIGHTWEIGHT pose model
model = YOLO("yolov8n-pose.pt")

video_path = "exports/last_shot_cinematic.mp4"
output_path = "exports/pose_pressure_tracking.mp4"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # SKIP FRAMES FOR SPEED
    if frame_count % 2 != 0:
        out.write(frame)
        continue

    # smaller frame for AI speed
    small = cv2.resize(frame, (960, 540))

    results = model(small, verbose=False)

    players = []

    for result in results:

        boxes = result.boxes

        for box in boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # scale back to original size
            x1 = int(x1 * width / 960)
            y1 = int(y1 * height / 540)
            x2 = int(x2 * width / 960)
            y2 = int(y2 * height / 540)

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            # COLOR DETECTION
            avg = np.mean(crop, axis=(0,1))

            b, g, r = avg

            team = None

            if r > b + 25:
                team = "fever"

            elif b > r + 25:
                team = "dallas"

            area = (x2 - x1) * (y2 - y1)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            players.append({
                "team": team,
                "box": (x1,y1,x2,y2),
                "center": (cx,cy),
                "area": area
            })

    # FIND CAITLIN
    fever_players = [p for p in players if p["team"] == "fever"]

    if len(fever_players) > 0:

        # biggest Fever player
        caitlin = max(fever_players, key=lambda p: p["area"])

        cx, cy = caitlin["center"]

        # FIND CLOSEST DALLAS PLAYER
        defenders = [p for p in players if p["team"] == "dallas"]

        defender = None
        closest_dist = 999999

        for d in defenders:

            dist = math.dist(caitlin["center"], d["center"])

            if dist < closest_dist:

                closest_dist = dist
                defender = d

        # CINEMATIC DARKEN
        dark = frame.copy()

        cv2.rectangle(
            dark,
            (0,0),
            (width,height),
            (0,0,0),
            -1
        )

        frame = cv2.addWeighted(
            dark,
            0.32,
            frame,
            0.68,
            0
        )

        # GLOW
        overlay = frame.copy()

        cv2.circle(
            overlay,
            caitlin["center"],
            200,
            (0,215,255),
            -1
        )

        frame = cv2.addWeighted(
            overlay,
            0.13,
            frame,
            0.87,
            0
        )

        # CAITLIN BOX
        x1,y1,x2,y2 = caitlin["box"]

        cv2.rectangle(
            frame,
            (x1,y1),
            (x2,y2),
            (0,215,255),
            4
        )

        cv2.putText(
            frame,
            "CAITLIN CLARK",
            (x1, y1 - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,215,255),
            2
        )

        # PRESSURE
        if defender:

            dx1,dy1,dx2,dy2 = defender["box"]

            cv2.rectangle(
                frame,
                (dx1,dy1),
                (dx2,dy2),
                (255,120,120),
                3
            )

            cv2.putText(
                frame,
                "PRESSURE",
                (dx1, dy1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255,120,120),
                2
            )

            cv2.line(
                frame,
                caitlin["center"],
                defender["center"],
                (255,255,255),
                2
            )

    out.write(frame)

cap.release()
out.release()

print("DONE.")
