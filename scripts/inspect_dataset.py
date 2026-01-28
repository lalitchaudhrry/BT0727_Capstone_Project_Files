import os

DATASET_PATH = "data/raw/OEP database"

subjects = sorted([
    s for s in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, s))
])

print("Total subjects:", len(subjects))

for s in subjects[:3]:
    sp = os.path.join(DATASET_PATH, s)
    print(f"\n{s}:")
    for f in os.listdir(sp):
        print("  ", f)
