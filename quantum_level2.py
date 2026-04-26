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
print("\n⚛️ QUANTUM LEVEL 2\n")

start_time = datetime.now()

df = pd.read_csv("ALS_level2.csv")
X = df.drop(columns=["target"])
y = df["target"].values

X = StandardScaler().fit_transform(X)
X = PCA(n_components=4).fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

n_qubits = 4
n_layers = 3

dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def circuit(x, weights):
    for i in range(n_qubits):
        qml.RY(x[i], wires=i)
        qml.RZ(x[i], wires=i)

    for l in range(n_layers):
        for i in range(n_qubits):
            qml.RY(weights[l][i], wires=i)

        for i in range(n_qubits):
            for j in range(i+1, n_qubits):
                qml.CNOT(wires=[i, j])

    return qml.expval(qml.PauliZ(0))

class QuantumModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(0.01 * torch.randn(n_layers, n_qubits))

    def forward(self, x):
        return torch.stack([circuit(i, self.weights) for i in x])

model = QuantumModel()
optimizer = optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss()

t0 = time.time()

for epoch in range(30):
    optimizer.zero_grad()
    loss = loss_fn(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}/30, Loss: {loss.item():.4f}")

t1 = time.time()

with torch.no_grad():
    preds = torch.sigmoid(model(X_test))
    preds = (preds > 0.5).float()

acc = accuracy_score(y_test, preds.numpy())

print("\nAccuracy:", acc)
print("Training Time:", round(t1 - t0, 2))
print("Total Time:", datetime.now() - start_time)