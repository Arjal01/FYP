# level1_classical_optimized.py

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Load
df = pd.read_csv("ALS_level1.csv")
X = df.drop(columns=["target"])
y = df["target"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Models
models = {
    "Logistic": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),
    "RandomForest": RandomForestClassifier()
}

param_grids = {
    "Logistic": {
        "model__C": [0.1, 1, 10, 50]
    },
    "RandomForest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20]
    }
}

# Train
for name, model in models.items():
    print(f"\n🔹 {name}")

    grid = GridSearchCV(
        model,
        param_grids[name],
        cv=StratifiedKFold(5),
        scoring="f1",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)
    y_pred = grid.predict(X_test)

    print("Best:", grid.best_params_)
    print("Acc:", accuracy_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))