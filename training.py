import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset


def train_model(X, y, model, epochs=50, batch_size=32):
    # =========================
    # 🔹 Train-Test Split
    # =========================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # =========================
    # 🔹 Normalize Data (VERY IMPORTANT)
    # =========================
    X_train = (X_train - X_train.mean()) / (X_train.std() + 1e-8)
    X_test = (X_test - X_test.mean()) / (X_test.std() + 1e-8)

    # =========================
    # 🔹 Convert to Tensor
    # =========================
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    # =========================
    # 🔹 DataLoader (Mini-batch)
    # =========================
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    # =========================
    # 🔹 Optimizer & Loss
    # =========================
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.BCELoss()

    # =========================
    # 🔹 Training Loop
    # =========================
    for epoch in range(epochs):
        epoch_loss = 0

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()

            outputs = model(batch_X).float()  # ❗ NO sigmoid here

            loss = loss_fn(outputs, batch_y)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)

        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

    # =========================
    # 🔹 Evaluation
    # =========================
    with torch.no_grad():
        outputs = model(X_test).float()

        preds = (outputs > 0.5).float()

    acc = accuracy_score(y_test.numpy(), preds.numpy())

    print(f"\nQuantum Model Accuracy: {acc:.4f}")

    return acc