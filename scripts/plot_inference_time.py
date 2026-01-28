import pandas as pd
import matplotlib.pyplot as plt

video = pd.read_csv("evaluation/video_frame_results.csv")

plt.figure(figsize=(7,4))
plt.bar(video["Model"], video["Time(s)"])
plt.yscale("log")   # ✅ KEY FIX
plt.ylabel("Inference Time (seconds) [log scale]")
plt.title("Inference Time per Model (Video)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()
