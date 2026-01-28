import pandas as pd
import matplotlib.pyplot as plt

video = pd.read_csv("evaluation/video_frame_results.csv")

plt.figure(figsize=(7,4))
plt.bar(video["Model"], video["Memory(MB)"])
plt.ylabel("Memory Usage (MB)")
plt.title("Memory Consumption per Model")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()
