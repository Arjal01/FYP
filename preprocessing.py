import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import normalize


def load_data(file_path):
    df = pd.read_csv(file_path)

    # Drop non-useful columns
    drop_cols = ['Species', 'Source', 'Search_Key', 'Transcript',
                 'Probe_Id', 'Array_Address_Id', 'Definition']

    df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors='ignore')

    # 🔥 IMPORTANT: You must define target manually
    # Example (you modify this):
    # df['target'] = ...

    df = df.dropna()

    y = df['target'].values
    X = df.drop(columns=['target']).select_dtypes(include=[np.number]).values

    return X, y


def feature_engineering(X, y):
    # Step 1: Select top genes
    k = min(50, X.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k)
    X_selected = selector.fit_transform(X, y)

    # Step 2: Nonlinear expansion
    X_nl = np.hstack([
        X_selected,
        np.square(X_selected),
        np.sin(X_selected)
    ])

    # Step 3: PCA → 4 qubits
    pca = PCA(n_components=4)
    X_reduced = pca.fit_transform(X_nl)

    # Step 4: Scale to [0, π]
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X_reduced)

    # Step 5: Normalize
    X_final = normalize(X_scaled)

    return X_final