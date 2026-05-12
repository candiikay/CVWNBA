from ultralytics import YOLO
import cv2
import math

model = YOLO("yolov8n.pt")

video_path = "exports/last_shot_cinematic.mp4"
output_path = "exports/pressure_system.mp4"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    players = []

    for result in results:

        boxes = result.boxes

        for box in boxes:

            cls = int(box.cls[0])

            label = model.names[cls]

            if label == "person":

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                area = (x2 - x1) * (y2 - y1)

                players.append({
                    "box": (x1, y1, x2, y2),
                    "center": (cx, cy),
                    "area": area
                })

    if len(players) >= 2:

        players.sort(key=lambda p: p["area"], reverse=True)

        caitlin = players[0]

        cx, cy = caitlin["center"]

        closest_dist = 999999
        defender = None

        for p in players[1:]:

            px, py = p["center"]

            dist = math.dist((cx, cy), (px, py))

            if dist < closest_dist:

                closest_dist = dist
                defender = p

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
            caitlin["center"],
            180,
            (35,190,255),
            -1
        )

        frame = cv2.addWeighted(
            overlay,
            0.12,
            frame,
            0.88,
            0
        )

        x1, y1, x2, y2 = caitlin["box"]

        cv2.rectangle(
            frame,
            (x1,y1),
            (x2,y2),
            (35,190,255),
            3
        )

        cv2.putText(
            frame,
            "CAITLIN CLARK",
            (x1, y1 - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (35,190,255),
            2
        )

        if defender:

            px1, py1, px2, py2 = defender["box"]

            cv2.rectangle(
                frame,
                (px1,py1),
                (px2,py2),
                (255,120,120),
                3
            )

            cv2.putText(
                frame,
                "PRESSURE",
                (px1, py1 - 15),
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
