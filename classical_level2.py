# level2_classical_optimized.py

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

df = pd.read_csv("ALS_level2.csv")
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

models = {
    "Logistic": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),
    "RandomForest": RandomForestClassifier(class_weight="balanced"),
    "GB": GradientBoostingClassifier()
}

param_grids = {
    "Logistic": {"model__C": [0.1, 1, 10]},
    "SVM": {"model__C": [1, 10], "model__kernel": ["rbf"]},
    "RandomForest": {"n_estimators": [100, 200], "max_depth": [10, None]},
    "GB": {"n_estimators": [100, 200]}
}

for name, model in models.items():
    print(f"\n🔹 {name}")

    grid = GridSearchCV(model, param_grids[name], cv=5, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    y_pred = grid.predict(X_test)

    print("Best:", grid.best_params_)
    print("Acc:", accuracy_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))