# src/features/feature_extraction.py
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

def scale_and_pca(X, n_components=8):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=n_components, random_state=42)
    Xr = pca.fit_transform(Xs)
    return Xr, {'scaler': scaler, 'pca': pca}

def select_k(X, y, k=8):
    selector = SelectKBest(score_func=f_classif, k=k)
    Xs = selector.fit_transform(X, y)
    return Xs, {'selector': selector}
