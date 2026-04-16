import pennylane as qml
import torch
import torch.nn as nn

n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)


@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # 🔥 Better Encoding (IMPORTANT)
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
        qml.RZ(inputs[i], wires=i)

    # 🔥 Stronger Variational Layers
    for layer in range(weights.shape[0]):
        for i in range(n_qubits):
            qml.RY(weights[layer][i], wires=i)
            qml.RZ(weights[layer][i], wires=i)

        # 🔥 Full Entanglement (VERY IMPORTANT)
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                qml.CNOT(wires=[i, j])

    # 🔥 FIX OUTPUT RANGE
    return (qml.expval(qml.PauliZ(0)) + 1) / 2


class QuantumModel(nn.Module):
    def __init__(self, n_layers=5):  # 🔥 increased layers
        super().__init__()
        self.n_layers = n_layers

        # Better initialization
        self.weights = nn.Parameter(0.01 * torch.randn(n_layers, n_qubits))

    def forward(self, x):
        outputs = []

        for i in range(x.shape[0]):
            outputs.append(quantum_circuit(x[i], self.weights))

        outputs = torch.stack(outputs)

        # 🔥 Ensure proper type
        return outputs.float()