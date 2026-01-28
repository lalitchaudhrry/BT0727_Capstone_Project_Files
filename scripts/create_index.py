import os
import csv
from parse_gt import parse_gt_file

ROOT = "data/raw/OEP database"
OUT = "data/processed/dataset_index.csv"

rows = []

for subject in os.listdir(ROOT):
    sp = os.path.join(ROOT, subject)
    if not os.path.isdir(sp):
        continue

    gt_path = os.path.join(sp, "gt.txt")
    if not os.path.exists(gt_path):
        continue

    label = parse_gt_file(gt_path)

    for f in os.listdir(sp):
        if f.endswith(".avi"):
            rows.append([subject, "video", f, label])
        if f.endswith(".wav"):
            rows.append([subject, "audio", f, label])

with open(OUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["subject", "modality", "file", "label"])
    writer.writerows(rows)

print("Dataset index created:", OUT)
