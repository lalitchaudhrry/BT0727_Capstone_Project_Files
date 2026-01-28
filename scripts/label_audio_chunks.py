import os
import csv
from load_gt_segments import load_gt_segments

AUDIO_ROOT = "data/processed/audio_chunks"
RAW_ROOT = "data/raw/OEP database"
OUT = "data/processed/audio_chunk_labels.csv"

SUSPICIOUS = {"1", "2", "3", "6"}
CHUNK_DURATION = 3

rows = []

for subject in os.listdir(AUDIO_ROOT):
    subject_audio = os.path.join(AUDIO_ROOT, subject)
    subject_raw = os.path.join(RAW_ROOT, subject)

    # 🔒 FIX: skip .DS_Store
    if not os.path.isdir(subject_audio):
        continue
    if not os.path.isdir(subject_raw):
        continue

    gt_path = os.path.join(subject_raw, "gt.txt")
    if not os.path.exists(gt_path):
        continue

    segments = load_gt_segments(gt_path)

    for audio in os.listdir(subject_audio):
        audio_path = os.path.join(subject_audio, audio)
        if not os.path.isdir(audio_path):
            continue

        for chunk in os.listdir(audio_path):
            if not chunk.endswith(".wav"):
                continue

            chunk_id = int(chunk.replace("chunk_", "").replace(".wav", ""))
            start_t = chunk_id * CHUNK_DURATION
            end_t = start_t + CHUNK_DURATION

            label = 0
            for s, e, code in segments:
                if not (end_t < s or start_t > e):
                    if code in SUSPICIOUS:
                        label = 1
                        break

            rows.append([subject, audio, chunk, label])

with open(OUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["subject", "audio", "chunk", "label"])
    writer.writerows(rows)

print("Saved:", OUT)
