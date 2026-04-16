import pandas as pd
import numpy as np
import time
import datetime

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    xgb_available = True
except:
    xgb_available = False


def train_classical_models(file_path):
    print("\n🚀 Running Classical ML Pipeline...\n")

    # =========================
    # 🔹 Overall Timing Start
    # =========================
    overall_start = datetime.datetime.now()
    print(f"🕒 Pipeline Start Time: {overall_start}\n")

    # =========================
    # 🔹 Load Data
    # =========================
    df = pd.read_csv(file_path)

    X = df.drop(columns=["Sample_ID", "target"])
    y = df["target"]

    # =========================
    # 🔹 Train-Test Split
    # =========================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # =========================
    # 🔹 Models
    # =========================
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(),
        "SVM": SVC(probability=True)
    }

    if xgb_available:
        models["XGBoost"] = XGBClassifier(eval_metric='logloss')

    # =========================
    # 🔹 Parameter Grids
    # =========================
    param_grids = {
        "LogisticRegression": {
            "C": [0.1, 1, 10]
        },
        "RandomForest": {
            "n_estimators": [100, 200],
            "max_depth": [5, 10]
        },
        "SVM": {
            "C": [1, 10],
            "kernel": ["linear", "rbf"]
        },
        "XGBoost": {
            "n_estimators": [100],
            "max_depth": [3, 6],
            "learning_rate": [0.01, 0.1]
        }
    }

    results = []

    # 🔥 Simulated Epochs
    EPOCHS = 5

    # =========================
    # 🔹 Training Loop
    # =========================
    for name, model in models.items():
        print(f"\n🔹 Training {name}...")

        model_start = datetime.datetime.now()
        print(f"🕒 {name} Start Time: {model_start}")

        best_score = 0
        best_model = None

        start = time.time()

        for epoch in range(EPOCHS):
            print(f"   Epoch {epoch+1}/{EPOCHS}...")

            grid = GridSearchCV(
                model,
                param_grids.get(name, {}),
                cv=StratifiedKFold(n_splits=3),
                scoring="f1",
                n_jobs=2
            )

            grid.fit(X_train, y_train)

            score = grid.best_score_
            print(f"      CV F1 Score: {score:.4f}")

            if score > best_score:
                best_score = score
                best_model = grid.best_estimator_

        end = time.time()

        model_end = datetime.datetime.now()
        model_duration = model_end - model_start

        # =========================
        # 🔹 Final Evaluation
        # =========================
        y_pred = best_model.predict(X_test)

        metrics = {
            "model": name,
            "best_cv_f1": best_score,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "training_time_sec": round(end - start, 2),
            "start_time": str(model_start),
            "end_time": str(model_end),
            "duration": str(model_duration),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
        }

        print(f"✅ {name} Accuracy: {metrics['accuracy']:.4f}")
        print(f"⏱️ {name} Duration: {model_duration}")
        print("-" * 50)

        results.append(metrics)

    # =========================
    # 🔹 Overall Timing End
    # =========================
    overall_end = datetime.datetime.now()
    overall_duration = overall_end - overall_start

    print("\n==============================")
    print(f"🕒 Pipeline End Time: {overall_end}")
    print(f"⏱️ Total Pipeline Time: {overall_duration}")
    print("==============================\n")

    return results