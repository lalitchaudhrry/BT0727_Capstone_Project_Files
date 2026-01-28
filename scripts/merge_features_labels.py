import pandas as pd

# Load feature files
video_feat = pd.read_csv("features/video_features.csv")
audio_feat = pd.read_csv("features/audio_features.csv")

# Load labels
labels = pd.read_csv("data/processed/dataset_index.csv")

# ---------------- VIDEO DATASET ----------------
video_labels = labels[labels["modality"] == "video"][["subject", "file", "label"]]
video_labels["video"] = video_labels["file"].str.replace(".avi", "", regex=False)

video_final = pd.merge(
    video_feat,
    video_labels[["subject", "video", "label"]],
    on=["subject", "video"],
    how="inner"
)

video_final.to_csv("data/final/video_dataset.csv", index=False)

# ---------------- AUDIO DATASET ----------------
audio_labels = labels[labels["modality"] == "audio"][["subject", "file", "label"]]
audio_labels["audio"] = audio_labels["file"].str.replace(".wav", "", regex=False)

audio_final = pd.merge(
    audio_feat,
    audio_labels[["subject", "audio", "label"]],
    on=["subject", "audio"],
    how="inner"
)

audio_final.to_csv("data/final/audio_dataset.csv", index=False)

print("Saved:")
print(" - data/final/video_dataset.csv")
print(" - data/final/audio_dataset.csv")
