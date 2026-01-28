import os
import librosa
import numpy as np
import pandas as pd

AUDIO_ROOT = "data/processed/audio_chunks"
OUT = "features/audio_chunk_features.csv"

rows = []

for subject in os.listdir(AUDIO_ROOT):
    subject_path = os.path.join(AUDIO_ROOT, subject)
    if not os.path.isdir(subject_path):
        continue

    for audio in os.listdir(subject_path):
        audio_path = os.path.join(subject_path, audio)
        if not os.path.isdir(audio_path):
            continue

        for chunk in os.listdir(audio_path):
            if not chunk.endswith(".wav"):
                continue

            y, sr = librosa.load(os.path.join(audio_path, chunk), sr=16000)

            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            zcr = librosa.feature.zero_crossing_rate(y)
            energy = np.mean(y ** 2)

            rows.append({
                "subject": subject,
                "audio": audio,
                "chunk": chunk,
                "mfcc_mean": np.mean(mfcc),
                "mfcc_std": np.std(mfcc),
                "zcr": np.mean(zcr),
                "energy": energy
            })

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print("Saved:", OUT)
