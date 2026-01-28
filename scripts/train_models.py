import pandas as pd
import time
import psutil
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

def train_and_evaluate(df, dataset_name):
    X = df.drop(columns=["subject", dataset_name, "label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = []

    for name, model in models.items():
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        start_mem = psutil.Process().memory_info().rss / (1024 * 1024)
        start_time = time.time()

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        end_time = time.time()
        end_mem = psutil.Process().memory_info().rss / (1024 * 1024)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "Inference Time (s)": end_time - start_time,
            "Memory Usage (MB)": end_mem - start_mem
        })

    return pd.DataFrame(results)

# ---------------- VIDEO ----------------
video_df = pd.read_csv("data/final/video_dataset.csv")
video_results = train_and_evaluate(video_df, "video")
video_results.to_csv("evaluation/video_results.csv", index=False)

print("\nVIDEO RESULTS")
print(video_results)

# ---------------- AUDIO ----------------
audio_df = pd.read_csv("data/final/audio_dataset.csv")
audio_results = train_and_evaluate(audio_df, "audio")
audio_results.to_csv("evaluation/audio_results.csv", index=False)

print("\nAUDIO RESULTS")
print(audio_results)
