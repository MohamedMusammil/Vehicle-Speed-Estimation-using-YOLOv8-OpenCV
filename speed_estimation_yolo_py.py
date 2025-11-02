# -*- coding: utf-8 -*-
"""speed_estimation_yolo_local.py
Runs YOLOv8 vehicle-speed estimation locally (no Google Colab needed)
"""

import cv2
import math
import numpy as np
import cvzone
from ultralytics import YOLO

# ------------------------------------------------------------
# 1️⃣  Load YOLOv8 model (make sure yolov8n.pt is downloaded)
# ------------------------------------------------------------
model = YOLO('yolov8n.pt')

# ------------------------------------------------------------
# 2️⃣  Set your local input/output file paths
# ------------------------------------------------------------
# Example: put your video in the same folder as this script
source_path = r"C:\Users\DELL\Desktop\object detection\speed_estimation_yolo-main\video.mp4"
output_path = r"C:\Users\DELL\Desktop\object detection\speed_estimation_yolo-main\output_vehicle_speed.mp4"

# ------------------------------------------------------------
# 3️⃣  Prepare video reader/writer
# ------------------------------------------------------------
cap = cv2.VideoCapture(source_path)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS) or 30

out = cv2.VideoWriter(
    output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height)
)

# ------------------------------------------------------------
# 4️⃣  Constants for distance → speed conversion
# ------------------------------------------------------------
METERS_PER_PIXEL = 0.05   # Adjust for your camera view
last_positions = {}
frame_id = 0

# ------------------------------------------------------------
# 5️⃣  Main processing loop
# ------------------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("✅ Processing complete.")
        break

    frame_id += 1
    results = model(frame, stream=True)

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            if label in ["car", "truck", "bus", "motorbike"] and conf > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2)//2, (y1 + y2)//2
                track_id = hash((x1, y1, x2, y2)) % 10000

                if track_id in last_positions:
                    prev_cx, prev_cy, prev_frame = last_positions[track_id]
                    pixel_distance = math.hypot(cx - prev_cx, cy - prev_cy)
                    time_elapsed = (frame_id - prev_frame) / fps
                    distance_m = pixel_distance * METERS_PER_PIXEL
                    speed_m_s = distance_m / time_elapsed if time_elapsed > 0 else 0
                    speed_km_h = speed_m_s * 3.6
                else:
                    speed_km_h = 0.0

                last_positions[track_id] = (cx, cy, frame_id)
                color = (0, 255, 0) if speed_km_h < 80 else (0, 0, 255)
                cvzone.cornerRect(frame, (x1, y1, x2 - x1, y2 - y1), colorC=color)
                cvzone.putTextRect(
                    frame, f'{label} | {speed_km_h:.1f} km/h',
                    (x1, y1 - 10), scale=1, thickness=1, colorR=color
                )

    out.write(frame)

    # Optional: show every few frames for preview
    if frame_id % 30 == 0:
        cv2.imshow("YOLO Speed Estimation", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"🎉 Output video saved successfully:\n{output_path}")
