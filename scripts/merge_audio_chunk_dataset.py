import pandas as pd

features = pd.read_csv("features/audio_chunk_features.csv")
labels = pd.read_csv("data/processed/audio_chunk_labels.csv")

df = pd.merge(
    features,
    labels,
    on=["subject", "audio", "chunk"],
    how="inner"
)

df.to_csv("data/final/audio_chunk_dataset.csv", index=False)
print("Saved: data/final/audio_chunk_dataset.csv")
