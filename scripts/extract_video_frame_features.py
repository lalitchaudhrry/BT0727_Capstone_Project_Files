import cv2
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

FRAMES_ROOT = "data/processed/video_frames"
OUT = "features/video_frame_features.csv"

rows = []

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

for subject in os.listdir(FRAMES_ROOT):
    subject_path = os.path.join(FRAMES_ROOT, subject)
    if not os.path.isdir(subject_path):
        continue

    for video in os.listdir(subject_path):
        video_path = os.path.join(subject_path, video)
        if not os.path.isdir(video_path):
            continue

        for frame in os.listdir(video_path):
            if not frame.endswith(".jpg"):
                continue

            frame_path = os.path.join(video_path, frame)
            img = cv2.imread(frame_path)
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            brightness = np.mean(gray)
            edges = cv2.Canny(gray, 100, 200)
            edge_density = np.mean(edges)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)

            rows.append({
                "subject": subject,
                "video": video,
                "frame": frame,
                "brightness": brightness,
                "edge_density": edge_density,
                "face_count": len(faces)
            })

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print("Saved:", OUT)
