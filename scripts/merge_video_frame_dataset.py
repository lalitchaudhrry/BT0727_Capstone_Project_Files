import pandas as pd

features = pd.read_csv("features/video_frame_features.csv")
labels = pd.read_csv("data/processed/video_frame_labels.csv")

df = pd.merge(
    features,
    labels,
    on=["subject", "video", "frame"],
    how="inner"
)

df.to_csv("data/final/video_frame_dataset.csv", index=False)
print("Saved: data/final/video_frame_dataset.csv")
