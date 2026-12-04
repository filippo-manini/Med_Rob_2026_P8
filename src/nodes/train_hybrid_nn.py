#!/usr/bin/env python3

import glob
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 1. NEURAL NETWORK ARCHITECTURE (MLP for Residual / Hysteresis Compensation)
class HybridCatheterNN(nn.Module):
    def __init__(self, input_dim=18, output_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),

            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.SiLU(),

            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)


# 2. DATA LOADING & TARGET COMPUTATION: NN_target = p_reached - J * dq
def load_and_prepare_data(csv_pattern="data_logs/nn_timed_dataset_*.csv", use_all_modes=True):
    files = sorted(glob.glob(csv_pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files found matching: {csv_pattern}")

    # Load and concatenate all recorded sessionsp_reached
    df_list = [pd.read_csv(f) for f in files]
    df = pd.concat(df_list, ignore_index=True)

    # Optional: filter only EXPLORE or keep both TRAVEL + EXPLORE (recommended)
    if not use_all_modes and 'mode' in df.columns:
        df = df[df['mode'] == 'EXPLORE'].reset_index(drop=True)

    # Drop any rows with NaNs or infinities (e.g., Jacobian singularities)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    print(f"[DATA] Loaded {len(df)} valid samples from {len(files)} file(s).")
    if 'mode' in df.columns:
        print(f"[DATA] Mode distribution:\n{df['mode'].value_counts().to_dict()}")

    # Extract inputs
    p_start = df[['p_start_x', 'p_start_y', 'p_start_z']].values          # (N, 3)
    J_flat = df[['J11', 'J12', 'J13',
                 'J21', 'J22', 'J23',
                 'J31', 'J32', 'J33']].values                             # (N, 9)
    dq = df[['delta_ins', 'delta_ml', 'delta_ap']].values                 # (N, 3)
    p_reached = df[['p_reached_x', 'p_reached_y', 'p_reached_z']].values  # (N, 3)
    current_q = df[['current_ins', 'current_ml', 'current_ap']].values    # (N, 3)

    # Reshape J to (N, 3, 3)
    J_matrices = J_flat.reshape(-1, 3, 3)
    inv_J_matrices = np.linalg.pinv(J_matrices)  # (N, 3, 3)

    # Compute target from: dq = J^-1 * (p_reached - NN)  ==>  NN = p_reached - J @ dq
    # (If your analytical J maps dx -> dq directly, swap J_matrices with np.linalg.pinv(J_matrices))
    inv_J_dq = np.einsum('nij,nj->ni', inv_J_matrices, dq)
    nn_target = p_reached - inv_J_dq  # (N, 3)

    # Feature vector X (18 dims): [p_start (3), J_flat (9), p_reached (3), current_q (3)]
    X = np.hstack([p_start, J_flat, p_reached, current_q])
    y = nn_target

    stratify_labels = df['mode'].values if ('mode' in df.columns and use_all_modes) else None
    return X, y, stratify_labels


# 3. TRAINING LOOP
def train_model(
    csv_pattern="data_logs/nn_timed_dataset_*.csv",
    save_dir="trained_models",
    epochs=250,
    batch_size=64,
    lr=1e-3,
    use_all_modes=True
):
    # Hardware selection and directory setup
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Using device: {device}")

    X, y, stratify_labels = load_and_prepare_data(csv_pattern, use_all_modes=use_all_modes)

    # Train / Validation split (80% / 20%)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_labels
    )

    # Normalize inputs and targets (essential because current_q is ~10^4 while p is ~10^1)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)

    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)

    # Shuffle and batch the data for training (to prevent overfitting and improve generalization)
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32),
                      torch.tensor(y_train_scaled, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32),
                      torch.tensor(y_val_scaled, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False
    )

    model = HybridCatheterNN(input_dim=X.shape[1], output_dim=3).to(device)
    criterion = nn.HuberLoss(delta=1.0)  # Measures the difference between predicted and target values, robust to outliers
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4) # AdamW optimizer with weight decay for regularization
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15) # Reduce learning rate when a metric has stopped improving

    best_val_loss = float('inf')
    best_model_path = os.path.join(save_dir, "hybrid_nn_best.pt")

    # Training loop
    # Each epoch is a full loop over the dataset, consisting on a training phase and a validation phase. 
    # The model is trained on the training data and evaluated on the validation data to monitor its performance.
    for epoch in range(1, epochs + 1):
        model.train() # Activate drpout (to prevent overfitting) and batch normalization layers for training.
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by) # Compute the loss between the predicted and target values using Huber loss
            loss.backward()
            optimizer.step() # Update the model weights of the neural network based on the computed gradients to minimize the loss function
            train_loss += loss.item() * len(bx)
        train_loss /= len(X_train)

        # Validation
        model.eval() # Deactivate dropout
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

        # Compute real physical error in mm on validation set
        val_preds_mm = scaler_y.inverse_transform(np.vstack(val_preds)) # val_loss is computed on scaled values, but we want to report RMSE in physical units (mm)
        rmse_mm = np.sqrt(np.mean((val_preds_mm - y_val) ** 2))

        # Save the best model based on validation loss
        # If in the current epoch, the validation loss is lower than the best validation loss seen so far, 
        # we update the best validation loss and save the model's state dictionary to a file. 
        # This allows us to keep track of the best performing model during training.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)

        if epoch % 25 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val RMSE: {rmse_mm:.3f} mm")

    # Save scalers for real-time inference in ROS
    joblib.dump(scaler_X, os.path.join(save_dir, "scaler_X.pkl"))
    joblib.dump(scaler_y, os.path.join(save_dir, "scaler_y.pkl"))
    print(f"\n[DONE] Best model saved to '{best_model_path}' with scalers in '{save_dir}/'.")


if __name__ == '__main__':
    train_model(
        csv_pattern="data_logs/nn_timed_dataset_*.csv",
        save_dir="trained_models",
        epochs=250,
        batch_size=64,
        lr=1e-3,
        use_all_modes=True  # Uses both TRAVEL and EXPLORE data
    )
