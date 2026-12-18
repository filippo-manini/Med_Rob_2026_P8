#!/usr/bin/env python3
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from train_hybrid_nn import HybridCatheterNN, load_and_prepare_data

def run_experiment(name, X, y, val_mask, epochs=300, batch_size=64, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_mask = ~val_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    y_train_s = scaler_y.fit_transform(y_train)
    y_val_s = scaler_y.transform(y_val)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_s, dtype=torch.float32),
                      torch.tensor(y_train_s, dtype=torch.float32)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val_s, dtype=torch.float32),
                      torch.tensor(y_val_s, dtype=torch.float32)),
        batch_size=batch_size, shuffle=False
    )

    torch.manual_seed(42)
    model = HybridCatheterNN(input_dim=X.shape[1], output_dim=3).to(device)
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    best_val_loss = float('inf')
    best_rmse = float('inf')
    final_train_loss = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        final_train_loss = train_loss / len(X_train)

        model.eval()
        val_loss = 0.0
        val_preds = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                val_loss += criterion(pred, by).item() * len(bx)
                val_preds.append(pred.cpu().numpy())
        val_loss /= len(X_val)
        scheduler.step(val_loss)

        val_preds_mm = scaler_y.inverse_transform(np.vstack(val_preds))
        rmse_mm = np.sqrt(np.mean((val_preds_mm - y_val) ** 2))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_rmse = rmse_mm

    print(f"{name:<32} | dim={X.shape[1]:2d} | Train Loss: {final_train_loss:.4f} | Best Val Loss: {best_val_loss:.4f} | Best Val RMSE: {best_rmse:.3f} mm")

if __name__ == "__main__":
    # Assumes train_hybrid_nn.py currently builds the full 21-dim X:
    # [p_start (0:3), J_flat (3:12), dq_steps (12:15), current_q (15:18), dq_prev_steps (18:21)]
    X_full, y, _ = load_and_prepare_data(
        csv_pattern="data_logs/nn_timed_dataset_*.csv",
        steps_per_mm=(100.0, -40.0, 40.0),
        use_all_modes=True
    )

    p_start = X_full[:, :3]
    CENTER = np.array([56.0, -28.0, -20.0])
    RADIUS_MM = 5.0
    val_mask = np.linalg.norm(p_start - CENTER, axis=1) < RADIUS_MM
    print(f"[SPLIT] Sphere r={RADIUS_MM}mm at {CENTER} -> Train: {np.sum(~val_mask)} | Val: {np.sum(val_mask)}\n")

    configs = [
        ("Full (baseline)",              list(range(0, 21))),
        ("No prev steps",                list(range(0, 18))),
        ("No motor state (current_q)",   list(range(0, 15)) + list(range(18, 21))),
        ("No prev steps & no motor",     list(range(0, 15))),
    ]

    for name, cols in configs:
        run_experiment(name, X_full[:, cols], y, val_mask)