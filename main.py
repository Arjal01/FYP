from preprocessing import load_data, feature_engineering
from quantum_model import QuantumModel
from training import train_model
from utils import print_info
from classical_model import train_classical_models

def main():
    print_info()

    file_path = "4.csv"

    # 🔹 Classical Models
    classical_results = train_classical_models(file_path)

    print("\n📊 Classical Results:")
    for r in classical_results:
        print(r)

    # 🔹 Quantum Pipeline
    X, y = load_data(file_path)

    print("Performing feature engineering...")
    X = feature_engineering(X, y)

    print("Training Quantum Model...")
    model = QuantumModel(n_layers=3)

    train_model(X, y, model)

if __name__ == "__main__":
    main()