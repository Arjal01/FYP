# src/models/classical_models.py
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_rf():
    return Pipeline([('scaler', StandardScaler()), ('rf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))])

def build_svm():
    return Pipeline([('scaler', StandardScaler()), ('svc', SVC(kernel='rbf', probability=True))])

def train_and_save(model, X, y, path_out):
    model.fit(X, y)
    joblib.dump(model, path_out)
    return model
