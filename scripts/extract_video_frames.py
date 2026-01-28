import cv2
import os
from tqdm import tqdm

RAW_ROOT = "data/raw/OEP database"
OUT_ROOT = "data/processed/video_frames"

FRAME_RATE = 1        # 1 frame per second
MAX_DURATION = 600    # max 10 minutes per video

os.makedirs(OUT_ROOT, exist_ok=True)

for subject in os.listdir(RAW_ROOT):
    subject_path = os.path.join(RAW_ROOT, subject)
    if not os.path.isdir(subject_path):
        continue

    for file in os.listdir(subject_path):
        if not file.endswith(".avi"):
            continue

        video_path = os.path.join(subject_path, file)
        video_name = file.replace(".avi", "")

        out_dir = os.path.join(OUT_ROOT, subject, video_name)
        os.makedirs(out_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            cap.release()
            continue

        frame_interval = int(fps * FRAME_RATE)
        max_frames = int(fps * MAX_DURATION)

        frame_count = 0
        saved_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame_count > max_frames:
                break

            if frame_count % frame_interval == 0:
                frame_name = f"frame_{saved_count:04d}.jpg"
                frame_path = os.path.join(out_dir, frame_name)
                cv2.imwrite(frame_path, frame)
                saved_count += 1

            frame_count += 1

        cap.release()

        print(f"[OK] {subject}/{file} → {saved_count} frames")
