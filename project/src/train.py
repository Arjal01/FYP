# src/train.py
import os
import joblib
import numpy as np
from src.data_loaders.eeg_loader import load_bonn
from src.features.feature_extraction import scale_and_pca
from src.models.classical_models import build_rf, build_svm, train_and_save
from src.models.vqc_pennylane import VQCClassifier

def train_bonn_demo(bonn_path, out_dir='models'):
    os.makedirs(out_dir, exist_ok=True)
    print("Loading Bonn EEG...")
    X, y, meta = load_bonn(bonn_path, label_mapping='A_vs_E')
    print("Reducing features for models...")
    X_small, saved = scale_and_pca(X, n_components=4)  # keep 4 for VQC
    # Classical
    rf = build_rf()
    rf = train_and_save(rf, X_small, y, os.path.join(out_dir, 'rf_bonn.joblib'))
    print("Saved RandomForest.")
    svm = build_svm()
    svm = train_and_save(svm, X_small, y, os.path.join(out_dir, 'svm_bonn.joblib'))
    print("Saved SVM.")
    # VQC (small dataset)
    vqc = VQCClassifier(n_qubits=4, n_layers=2, lr=0.2, epochs=150)
    vqc.fit(X_small, y)
    joblib.dump(vqc, os.path.join(out_dir, 'vqc_bonn.joblib'))
    print("Saved VQC model.")
    return out_dir

if __name__ == "__main__":
    # example: python src/train.py data/eeg/bonn_txts
    import sys
    if len(sys.argv) < 2:
        print("Usage: python src/train.py <path_to_bonn_txts>")
    else:
        train_bonn_demo(sys.argv[1])
