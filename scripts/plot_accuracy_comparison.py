import pandas as pd
import matplotlib.pyplot as plt

video = pd.read_csv("evaluation/video_frame_results.csv")
audio = pd.read_csv("evaluation/audio_chunk_results.csv")

models = video["Model"]
video_acc = video["Accuracy"]
audio_acc = audio["Accuracy"]

x = range(len(models))

plt.figure(figsize=(8,5))
plt.bar(x, video_acc, width=0.4, label="Video", align="center")
plt.bar(x, audio_acc, width=0.4, label="Audio", align="edge")

plt.xticks(x, models, rotation=20)
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison: Video vs Audio")
plt.legend()
plt.tight_layout()
plt.show()
