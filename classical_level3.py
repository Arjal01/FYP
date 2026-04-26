# level3_classical_optimized.py

import pandas as pd
import time
from datetime import datetime

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

print("\n LEVEL 3 CLASSICAL\n")

pipeline_start = datetime.now()
print("Start Time:", pipeline_start)

df = pd.read_csv("ALS_level3.csv")
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

models = {
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),
    "RandomForest": RandomForestClassifier(),
    "GB": GradientBoostingClassifier()
}

param_grids = {
    "SVM": {"model__C": [1, 10, 50]},
    "RandomForest": {"n_estimators": [200, 300]},
    "GB": {"n_estimators": [200, 300]}
}

for name, model in models.items():
    print(f"\n🔹 {name}")

    start = time.time()

    grid = GridSearchCV(model, param_grids[name], cv=5, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    end = time.time()

    y_pred = grid.predict(X_test)

    print("Best:", grid.best_params_)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("Time:", round(end - start, 2), "sec")

pipeline_end = datetime.now()
print("\nEnd Time:", pipeline_end)
print("Total Time:", pipeline_end - pipeline_start)