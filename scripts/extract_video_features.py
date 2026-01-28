import cv2
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

FRAMES_ROOT = "data/processed/video_frames"
OUT_CSV = "features/video_features.csv"

rows = []

for subject in os.listdir(FRAMES_ROOT):
    subject_path = os.path.join(FRAMES_ROOT, subject)
    if not os.path.isdir(subject_path):
        continue

    for video in os.listdir(subject_path):
        video_path = os.path.join(subject_path, video)
        if not os.path.isdir(video_path):
            continue

        motion_vals = []
        edge_vals = []
        brightness_vals = []
        face_counts = []

        prev_gray = None
        face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        for frame_file in sorted(os.listdir(video_path)):
            frame = cv2.imread(os.path.join(video_path, frame_file))
            if frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            brightness_vals.append(np.mean(gray))

            edges = cv2.Canny(gray, 100, 200)
            edge_vals.append(np.mean(edges))

            faces = face_detector.detectMultiScale(gray, 1.3, 5)
            face_counts.append(len(faces))

            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                motion_vals.append(np.mean(diff))

            prev_gray = gray

        if len(motion_vals) == 0:
            continue

        rows.append({
            "subject": subject,
            "video": video,
            "motion_mean": np.mean(motion_vals),
            "motion_var": np.var(motion_vals),
            "edge_density": np.mean(edge_vals),
            "face_count_avg": np.mean(face_counts),
            "brightness_var": np.var(brightness_vals)
        })

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print("Saved:", OUT_CSV)
