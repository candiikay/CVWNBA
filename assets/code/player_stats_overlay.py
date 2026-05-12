from ultralytics import YOLO
import easyocr
import cv2

# AI models
model = YOLO("yolov8n.pt")
reader = easyocr.Reader(['en'])

video_path = "exports/last_shot_cinematic.mp4"
output_path = "exports/player_tracking_fast.mp4"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_count = 0

# store detected players
tracked_players = {}

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    results = model(frame, verbose=False)

    for result in results:

        boxes = result.boxes

        for box in boxes:

            cls = int(box.cls[0])

            label = model.names[cls]

            if label == "person":

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                player_crop = frame[y1:y2, x1:x2]

                player_id = f"{x1}_{y1}"

                # only OCR every 30 frames
                if frame_count % 30 == 0:

                    ocr_results = reader.readtext(player_crop)

                    detected_number = None

                    for r in ocr_results:

                        text = r[1]

                        if "22" in text:
                            detected_number = "22"

                    if detected_number:

                        tracked_players[player_id] = {
                            "number": "22",
                            "name": "Caitlin Clark",
                            "pts": "28 PTS",
                            "ast": "9 AST"
                        }

                # draw player box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (35,190,255),
                    2
                )

                # render overlay if player known
                if player_id in tracked_players:

                    player = tracked_players[player_id]

                    overlay_text = (
                        f"{player['name']} | "
                        f"{player['pts']} | "
                        f"{player['ast']}"
                    )

                    # glowing overlay box
                    overlay = frame.copy()

                    cv2.rectangle(
                        overlay,
                        (x1 - 10, y1 - 45),
                        (x1 + 320, y1 - 5),
                        (20,20,20),
                        -1
                    )

                    frame = cv2.addWeighted(
                        overlay,
                        0.45,
                        frame,
                        0.55,
                        0
                    )

                    cv2.putText(
                        frame,
                        overlay_text,
                        (x1, y1 - 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (35,190,255),
                        2
                    )

    out.write(frame)

cap.release()
out.release()

print("DONE.")
