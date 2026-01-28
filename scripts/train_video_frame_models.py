import pandas as pd
import joblib
import time
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/final/video_frame_dataset.csv")

# ✅ KEEP ONLY NUMERIC FEATURES
X = df.select_dtypes(include=["int64", "float64"]).drop(columns=["label"])
y = df["label"]

# ---------------- TRAIN-TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------- MODELS ----------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

os.makedirs("models", exist_ok=True)
results = []

# ---------------- TRAIN LOOP ----------------
for name, model in models.items():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])

    start = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - start

    # ✅ SAVE MODEL
    joblib.dump(
        pipeline,
        f"models/video_{name.replace(' ', '_')}.pkl"
    )

    preds = pipeline.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "F1": f1_score(y_test, preds),
        "Time(s)": train_time,
        "Memory(MB)": model.__sizeof__() / (1024 * 1024)
    })

# ---------------- SAVE RESULTS ----------------
pd.DataFrame(results).to_csv(
    "evaluation/video_frame_results.csv",
    index=False
)

print("✅ Video models trained and saved successfully")
