v
import cv2
import numpy as np

input_video = "exports/last_shot_cinematic.mp4"
output_video = "exports/ball_tracked.mp4"

cap = cv2.VideoCapture(input_video)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

trail_points = []

# Fever-inspired colors (OpenCV uses BGR)
fever_gold = (35, 190, 255)
fever_red = (40, 40, 210)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Restrict detection area to the court
    search_frame = frame[200:800, 300:1400]

    hsv = cv2.cvtColor(search_frame, cv2.COLOR_BGR2HSV)

    # Basketball-ish orange range
    lower_ball = np.array([5, 100, 100])
    upper_ball = np.array([20, 255, 255])

    mask = cv2.inRange(hsv, lower_ball, upper_ball)

    # Clean noise
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    ball_center = None

    if contours:

        candidates = []

        for c in contours:

            area = cv2.contourArea(c)

            # Smaller range helps avoid shoes/crowd
            if 80 < area < 700:
                candidates.append(c)

        if candidates:

            largest = max(candidates, key=cv2.contourArea)

            ((x, y), radius) = cv2.minEnclosingCircle(largest)

            if radius > 5:

                # Offset back to full frame coordinates
                ball_center = (int(x) + 300, int(y) + 200)

                trail_points.append(ball_center)

    # Keep trail short
    trail_points = trail_points[-25:]

    # Draw glowing trail
    for i, point in enumerate(trail_points):

        alpha = i / len(trail_points)

        overlay = frame.copy()

        cv2.circle(
            overlay,
            point,
            int(4 + alpha * 10),
            fever_gold,
            -1
        )

        frame = cv2.addWeighted(
            overlay,
            0.12 * alpha,
            frame,
            1 - (0.12 * alpha),
            0
        )

    # Draw current ball position
    if ball_center:

        glow = frame.copy()

        cv2.circle(glow, ball_center, 24, fever_gold, -1)

        frame = cv2.addWeighted(glow, 0.12, frame, 0.88, 0)

        cv2.circle(frame, ball_center, 10, fever_gold, 2)

        cv2.circle(frame, ball_center, 4, fever_red, -1)

    out.write(frame)

cap.release()
out.release()

print("Done. Exported:", output_video)
