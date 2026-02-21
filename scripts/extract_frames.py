import cv2
import os

VIDEO_ID = "VID_0001"
VIDEO_PATH = f"data/raw_videos/{VIDEO_ID}.mp4"
OUTPUT_FOLDER = f"data/frames/{VIDEO_ID}"

# Create output folder
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Video FPS: {fps}")

frame_count = 0
saved_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Save every 3rd frame
    if frame_count % 3 == 0:
        frame_path = os.path.join(OUTPUT_FOLDER, f"frame_{saved_count}.jpg")
        cv2.imwrite(frame_path, frame)
        saved_count += 1

    frame_count += 1

cap.release()

print(f"Total frames processed: {frame_count}")
print(f"Frames saved: {saved_count}")
print("Frame extraction complete.")