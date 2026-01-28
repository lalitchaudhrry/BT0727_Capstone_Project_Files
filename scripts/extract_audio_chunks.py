import os
import librosa
import soundfile as sf
from tqdm import tqdm

RAW_ROOT = "data/raw/OEP database"
OUT_ROOT = "data/processed/audio_chunks"

SAMPLE_RATE = 16000
CHUNK_DURATION = 3  # seconds
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_DURATION

os.makedirs(OUT_ROOT, exist_ok=True)

for subject in os.listdir(RAW_ROOT):
    subject_path = os.path.join(RAW_ROOT, subject)
    if not os.path.isdir(subject_path):
        continue

    for file in os.listdir(subject_path):
        if not file.endswith(".wav"):
            continue

        audio_path = os.path.join(subject_path, file)
        audio_name = file.replace(".wav", "")

        out_dir = os.path.join(OUT_ROOT, subject, audio_name)
        os.makedirs(out_dir, exist_ok=True)

        # Load audio
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

        total_chunks = len(y) // CHUNK_SAMPLES

        for i in range(total_chunks):
            start = i * CHUNK_SAMPLES
            end = start + CHUNK_SAMPLES
            chunk = y[start:end]

            chunk_name = f"chunk_{i:04d}.wav"
            chunk_path = os.path.join(out_dir, chunk_name)

            sf.write(chunk_path, chunk, SAMPLE_RATE)

        print(f"[OK] {subject}/{file} → {total_chunks} chunks")
