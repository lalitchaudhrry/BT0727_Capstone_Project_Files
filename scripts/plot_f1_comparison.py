import pandas as pd
import matplotlib.pyplot as plt

video = pd.read_csv("evaluation/video_frame_results.csv")
audio = pd.read_csv("evaluation/audio_chunk_results.csv")

models = video["Model"]

plt.figure(figsize=(8,5))
plt.plot(models, video["F1"], marker="o", label="Video")
plt.plot(models, audio["F1"], marker="o", label="Audio")

plt.ylabel("F1-Score")
plt.title("F1-Score Comparison Across Modalities")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
