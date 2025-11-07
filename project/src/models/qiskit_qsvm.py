# src/models/qiskit_qsvm.py
from qiskit import Aer
from qiskit.utils import QuantumInstance
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import QuantumKernel
from sklearn.svm import SVC

def train_qiskit_qsvm(X_train, y_train, backend_name='aer_simulator_statevector'):
    n_features = X_train.shape[1]
    feature_map = ZZFeatureMap(feature_dimension=n_features, reps=1)
    backend = Aer.get_backend(backend_name)
    qi = QuantumInstance(backend, shots=1024)
    qkernel = QuantumKernel(feature_map=feature_map, quantum_instance=qi)
    K_train = qkernel.evaluate(x_vec=X_train)
    clf = SVC(kernel='precomputed', probability=True)
    clf.fit(K_train, y_train)
    return clf, qkernel
