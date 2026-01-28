import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

AUDIO_ROOT = "data/processed/audio_chunks"
OUT_CSV = "features/audio_features.csv"

rows = []

for subject in os.listdir(AUDIO_ROOT):
    subject_path = os.path.join(AUDIO_ROOT, subject)
    if not os.path.isdir(subject_path):
        continue

    for audio_name in os.listdir(subject_path):
        audio_path = os.path.join(subject_path, audio_name)
        if not os.path.isdir(audio_path):
            continue

        mfcc_vals = []
        zcr_vals = []
        energy_vals = []
        centroid_vals = []

        for chunk in os.listdir(audio_path):
            y, sr = librosa.load(os.path.join(audio_path, chunk), sr=16000)

            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            zcr = librosa.feature.zero_crossing_rate(y)
            centroid = librosa.feature.spectral_centroid(y=y, sr=sr)

            mfcc_vals.append(np.mean(mfcc))
            zcr_vals.append(np.mean(zcr))
            energy_vals.append(np.mean(y ** 2))
            centroid_vals.append(np.mean(centroid))

        if len(mfcc_vals) == 0:
            continue

        rows.append({
            "subject": subject,
            "audio": audio_name,
            "mfcc_mean": np.mean(mfcc_vals),
            "mfcc_std": np.std(mfcc_vals),
            "zcr_mean": np.mean(zcr_vals),
            "energy_mean": np.mean(energy_vals),
            "centroid_mean": np.mean(centroid_vals)
        })

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print("Saved:", OUT_CSV)
