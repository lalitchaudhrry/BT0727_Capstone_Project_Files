import os
import csv
from load_gt_segments import load_gt_segments

FRAMES_ROOT = "data/processed/video_frames"
RAW_ROOT = "data/raw/OEP database"
OUT = "data/processed/video_frame_labels.csv"

SUSPICIOUS = {"1", "2", "3", "6"}

rows = []

for subject in os.listdir(FRAMES_ROOT):
    subject_frames = os.path.join(FRAMES_ROOT, subject)
    subject_raw = os.path.join(RAW_ROOT, subject)

    # 🔒 FIX: skip files like .DS_Store
    if not os.path.isdir(subject_frames):
        continue
    if not os.path.isdir(subject_raw):
        continue

    gt_path = os.path.join(subject_raw, "gt.txt")
    if not os.path.exists(gt_path):
        continue

    segments = load_gt_segments(gt_path)

    for video in os.listdir(subject_frames):
        video_path = os.path.join(subject_frames, video)
        if not os.path.isdir(video_path):
            continue

        for frame in os.listdir(video_path):
            if not frame.endswith(".jpg"):
                continue

            frame_id = int(frame.replace("frame_", "").replace(".jpg", ""))
            label = 0

            for s, e, code in segments:
                if s <= frame_id <= e and code in SUSPICIOUS:
                    label = 1
                    break

            rows.append([subject, video, frame, label])

with open(OUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["subject", "video", "frame", "label"])
    writer.writerows(rows)

print("Saved:", OUT)
