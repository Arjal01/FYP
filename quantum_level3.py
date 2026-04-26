import pandas as pd
import numpy as np
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

print("\n⚛️ QUANTUM LEVEL 3 (FINAL FIXED)\n")

start_time = datetime.now()

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("ALS_level3.csv")

X = df.drop(columns=["target"])
y = df["target"]

# =========================
# PREPROCESS
# =========================
X = StandardScaler().fit_transform(X)
X = PCA(n_components=4).fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# 🔥 Ensure float32 everywhere
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)

# =========================
# QUANTUM MODEL
# =========================
n_qubits = 4
n_layers = 3

dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def circuit(x, w):
    # 🔹 Encoding
    for i in range(n_qubits):
        qml.RY(x[i], wires=i)
        qml.RZ(x[i], wires=i)

    # 🔹 Variational layers
    for l in range(n_layers):
        for i in range(n_qubits):
            qml.RY(w[l][i], wires=i)

        # full entanglement
        for i in range(n_qubits):
            for j in range(i+1, n_qubits):
                qml.CNOT(wires=[i, j])

    # ⚠️ IMPORTANT: no math here
    return qml.expval(qml.PauliZ(0))


class QuantumModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(0.01 * torch.randn(n_layers, n_qubits))

    def forward(self, x):
        outputs = torch.stack([circuit(i, self.w) for i in x])
        return outputs.float()   # 🔥 FIX dtype


model = QuantumModel()

optimizer = optim.Adam(model.parameters(), lr=0.005)
loss_fn = nn.BCELoss()

# =========================
# TRAIN
# =========================
t0 = time.time()

for epoch in range(40):
    optimizer.zero_grad()

    outputs = model(X_train)

    # 🔥 Convert [-1,1] → [0,1]
    outputs = (outputs + 1) / 2
    outputs = outputs.float()

    loss = loss_fn(outputs, y_train)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/40, Loss: {loss.item():.4f}")

t1 = time.time()

# =========================
# TEST
# =========================
with torch.no_grad():
    outputs = model(X_test)

    outputs = (outputs + 1) / 2
    outputs = outputs.float()

    preds = (outputs > 0.5).float()

acc = accuracy_score(y_test, preds.numpy())

# =========================
# RESULTS
# =========================
print("\nAccuracy:", acc)
print("Training Time:", round(t1 - t0, 2), "sec")
print("Total Time:", datetime.now() - start_time)