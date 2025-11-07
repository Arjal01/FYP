# src/models/vqc_pennylane.py
import pennylane as qml
from pennylane import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

class VQCClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_qubits=4, n_layers=2, lr=0.1, epochs=100, backend='default.qubit'):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.lr = lr
        self.epochs = epochs
        self.dev = qml.device(backend, wires=n_qubits)
        self.params = np.random.normal(0, 0.1, (n_layers, n_qubits))

    def _angle_embed(self, x):
        for i in range(self.n_qubits):
            qml.RY(x[i] if i < len(x) else 0.0, wires=i)

    def _ansatz(self, params):
        for i in range(self.n_qubits):
            qml.RY(params[i], wires=i)
        for i in range(self.n_qubits):
            qml.CNOT(wires=[i, (i+1)%self.n_qubits])

    def _circuit(self, x, params):
        self._angle_embed(x)
        for l in range(self.n_layers):
            self._ansatz(params[l])
        return qml.expval(qml.PauliZ(0))

    def fit(self, X, y):
        qnode = qml.QNode(self._circuit, self.dev, interface='autograd')
        params = self.params.copy()
        opt = qml.AdamOptimizer(self.lr)
        def cost(p):
            preds = [expit(qnode(xi, p)) for xi in X]
            preds = np.array(preds)
            eps = 1e-8
            return -np.mean(y * np.log(preds + eps) + (1-y) * np.log(1-preds + eps))
        for _ in range(self.epochs):
            params = opt.step(cost, params)
        self.params = params
        self._qnode = qnode
        return self

    def predict_proba(self, X):
        probs = [expit(self._qnode(xi, self.params)) for xi in X]
        probs = np.vstack([1-np.array(probs), np.array(probs)]).T
        return probs

    def predict(self, X):
        return (self.predict_proba(X)[:,1] > 0.5).astype(int)
