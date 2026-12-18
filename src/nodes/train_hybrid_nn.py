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


# 1. NEURAL NETWORK ARCHITECTURE (MLP for Residual Displacement Compensation)
class HybridCatheterNN(nn.Module):
    def __init__(self, input_dim=21, output_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),

            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),

            nn.Linear(256, 64),
            nn.SiLU(),

            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)


# 2. DATA LOADING & TARGET COMPUTATION:
#    NN_target = p_reached - p_start - J^-1 * dq_mm
def load_and_prepare_data(
    csv_pattern="data_logs/nn_timed_dataset_*.csv",
    steps_per_mm=(100.0, -40.0, 40.0),
    use_all_modes=True
):
    files = sorted([
        f for f in glob.glob(csv_pattern)
        if not os.path.basename(f).startswith(".") and not f.endswith("#")
    ])
    if not files:
        raise FileNotFoundError(f"No valid CSV files found matching: {csv_pattern}")

    # Compute previous step increment (dq_{t-1}) per file before concatenating
    # so transitions across separate recording sessions are not mixed.
    df_list = []
    for f in files:
        df_file = pd.read_csv(f)
        df_file[['prev_delta_ins', 'prev_delta_ml', 'prev_delta_ap']] = (
            df_file[['delta_ins', 'delta_ml', 'delta_ap']].shift(1).fillna(0.0)
        )
        df_list.append(df_file)

    df = pd.concat(df_list, ignore_index=True)

    if not use_all_modes and 'mode' in df.columns:
        df = df[df['mode'] == 'EXPLORE'].reset_index(drop=True)

    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    print(f"[DATA] Loaded {len(df)} valid samples from {len(files)} file(s).")
    if 'mode' in df.columns:
        print(f"[DATA] Mode distribution: {df['mode'].value_counts().to_dict()}")

    # Extract columns
    p_start = df[['p_start_x', 'p_start_y', 'p_start_z']].values                # (N, 3) [mm]
    J_flat = df[['J11', 'J12', 'J13',
                 'J21', 'J22', 'J23',
                 'J31', 'J32', 'J33']].values                                   # (N, 9)
    dq_steps = df[['delta_ins', 'delta_ml', 'delta_ap']].values                 # (N, 3) [steps]
    dq_prev_steps = df[['prev_delta_ins', 'prev_delta_ml', 'prev_delta_ap']].values  # (N, 3) [steps]
    p_reached = df[['p_reached_x', 'p_reached_y', 'p_reached_z']].values        # (N, 3) [mm]
    current_q = df[['current_ins', 'current_ml', 'current_ap']].values          # (N, 3) [steps]

    # Convert motor steps to tendon displacement in mm
    steps_arr = np.array(steps_per_mm, dtype=np.float64)
    dq_mm = dq_steps / steps_arr                                                # (N, 3) [mm]

    # Invert analytical Jacobian (which maps mm_tip -> mm_tendon)
    J_matrices = J_flat.reshape(-1, 3, 3)
    inv_J_matrices = np.linalg.pinv(J_matrices)                                 # (N, 3, 3)

    # Incremental linear model prediction: J^-1 @ dq_mm
    inv_J_dq_mm = np.einsum('nij,nj->ni', inv_J_matrices, dq_mm)                # (N, 3) [mm]

    # Real Cartesian displacement
    dp_real = p_reached - p_start                                               # (N, 3) [mm]

    # Target residual: NN_target = p_reached - p_start - J^-1 @ dq_mm
    nn_target = dp_real - inv_J_dq_mm                                           # (N, 3) [mm]

    # Filter extreme singular outliers from J^-1 if tip passed very close to (0, 0, z)
    # valid_mask = np.linalg.norm(nn_target, axis=1) < 100.0
    valid_mask = np.linalg.norm(nn_target, axis=1) < 45.0
    if not np.all(valid_mask):
        removed = np.sum(~valid_mask)
        print(f"[DATA] Filtered {removed} outlier sample(s) near Jacobian singularity.")
        p_start = p_start[valid_mask]
        J_flat = J_flat[valid_mask]
        dq_steps = dq_steps[valid_mask]
        dp_real = dp_real[valid_mask]
        current_q = current_q[valid_mask]
        dq_prev_steps = dq_prev_steps[valid_mask]
        nn_target = nn_target[valid_mask]
        df = df[valid_mask].reset_index(drop=True)

    # Feature vector X (21 dims):
    # [p_start (3), J_flat (9), dp (3), current_q (3), dq_prev_steps (3)]
    X = np.hstack([p_start, J_flat, dq_steps, current_q, dq_prev_steps])
    y = nn_target

    stratify_labels = df['mode'].values if ('mode' in df.columns and use_all_modes) else None
    return X, y, stratify_labels


# 3. TRAINING LOOP
def train_model(
    csv_pattern="data_logs/nn_timed_dataset_*.csv",
    save_dir="trained_models",
    steps_per_mm=(100.0, -40.0, 40.0),
    epochs=300,
    batch_size=64,
    lr=1e-3,
    use_all_modes=True
):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Using device: {device}")

    X, y, stratify_labels = load_and_prepare_data(
        csv_pattern, steps_per_mm=steps_per_mm, use_all_modes=use_all_modes
    )

    # X_train, X_val, y_train, y_val = train_test_split(
    #    X, y, test_size=0.2, random_state=42, stratify=stratify_labels
    # )
   
    # Stress test: exclude a small spherical region in the workspace for validation to test generalization.
    p_start = X[:, :3]
    CENTER = np.array([56.0, -28.0, -20.0])  # point in mm around which to exclude validation samples
    RADIUS_MM = 5.0                          # exclude a sphere of radius 5 mm around this point for validation

    dists = np.linalg.norm(p_start - CENTER, axis=1)
    val_mask = dists < RADIUS_MM
    train_mask = ~val_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    print(f"[SPLIT] Spatial stress test (sphere r={RADIUS_MM}mm at {CENTER}) -> Train: {len(X_train)} | Val (excluded): {len(X_val)}")

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)

    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)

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
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    best_val_loss = float('inf')
    best_model_path = os.path.join(save_dir, "hybrid_nn_best.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        train_loss /= len(X_train)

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
            torch.save(model.state_dict(), best_model_path)

        if epoch % 25 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val RMSE: {rmse_mm:.3f} mm")

    # Save scalers and conversion metadata for deployment
    joblib.dump(scaler_X, os.path.join(save_dir, "scaler_X.pkl"))
    joblib.dump(scaler_y, os.path.join(save_dir, "scaler_y.pkl"))
    np.save(os.path.join(save_dir, "steps_per_mm.npy"), np.array(steps_per_mm, dtype=np.float64))
    print(f"\n[DONE] Best model saved to '{best_model_path}' with scalers in '{save_dir}/'.")


if __name__ == '__main__':
    # Exact values from config.yaml (dl_to_steps)
    STEPS_PER_MM = (100.0, -40.0, 40.0)

    train_model(
        csv_pattern="data_logs/nn_timed_dataset_*.csv",
        save_dir="trained_models",
        steps_per_mm=STEPS_PER_MM,
        epochs=300,
        batch_size=64,
        lr=1e-3,
        use_all_modes= True
    )