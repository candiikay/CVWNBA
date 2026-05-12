from ultralytics import YOLO
import cv2
import math

model = YOLO("yolov8n.pt")

video_path = "exports/last_shot_cinematic.mp4"
output_path = "exports/manual_lock_tracking.mp4"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

ret, frame = cap.read()

# LOCK ON CAITLIN
bbox = (650, 350, 250, 400)

tracker = cv2.TrackerCSRT_create()
tracker.init(frame, bbox)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

while True:

    ret, frame = cap.read()

    if not ret:
        break

    success, box = tracker.update(frame)

    if success:

        x, y, w, h = [int(v) for v in box]

        cx = x + w // 2
        cy = y + h // 2

        results = model(frame, verbose=False)

        defender = None
        closest_dist = 999999

        for result in results:

            boxes = result.boxes

            for b in boxes:

                cls = int(b.cls[0])

                label = model.names[cls]

                if label == "person":

                    x1, y1, x2, y2 = map(int, b.xyxy[0])

                    px = (x1 + x2) // 2
                    py = (y1 + y2) // 2

                    dist = math.dist((cx, cy), (px, py))

                    if dist > 120 and dist < closest_dist:

                        closest_dist = dist
                        defender = (x1, y1, x2, y2, px, py)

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
            0.35,
            frame,
            0.65,
            0
        )

        overlay = frame.copy()

        cv2.circle(
            overlay,
            (cx, cy),
            180,
            (35,190,255),
            -1
        )

        frame = cv2.addWeighted(
            overlay,
            0.14,
            frame,
            0.86,
            0
        )

        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (35,190,255),
            4
        )

        cv2.putText(
            frame,
            "CAITLIN CLARK",
            (x, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (35,190,255),
            2
        )

        if defender:

            x1, y1, x2, y2, px, py = defender

            cv2.rectangle(
                frame,
                (x1,y1),
                (x2,y2),
                (255,120,120),
                3
            )

            cv2.putText(
                frame,
                "PRESSURE",
                (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255,120,120),
                2
            )

            cv2.line(
                frame,
                (cx, cy),
                (px, py),
                (255,255,255),
                2
            )

    out.write(frame)

cap.release()
out.release()

print("DONE.")
