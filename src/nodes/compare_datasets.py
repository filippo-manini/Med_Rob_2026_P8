import numpy as np
import pandas as pd

STEPS_PER_MM = np.array([100.0, -40.0, 40.0], dtype=np.float64)

files = {
    "Dataset 1 (160220)": "data_logs/raw/nn_timed_dataset_20261217_160220.csv",
    "Dataset 2 (165028)": "data_logs/raw/nn_timed_dataset_20261217_165028.csv",
}

for name, path in files.items():
    df = pd.read_csv(path).replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["mode"] == "EXPLORE"].reset_index(drop=True)

    p_start = df[["p_start_x", "p_start_y", "p_start_z"]].values
    p_reached = df[["p_reached_x", "p_reached_y", "p_reached_z"]].values
    dq_steps = df[["delta_ins", "delta_ml", "delta_ap"]].values
    J_flat = df[["J11", "J12", "J13", "J21", "J22", "J23", "J31", "J32", "J33"]].values

    dq_mm = dq_steps / STEPS_PER_MM
    J_inv = np.linalg.pinv(J_flat.reshape(-1, 3, 3))
    inv_J_dq = np.einsum("nij,nj->ni", J_inv, dq_mm)

    dp_real = p_reached - p_start
    res = dp_real - inv_J_dq

    dp_norm = np.linalg.norm(dp_real, axis=1)
    dq_step_norm = np.linalg.norm(dq_steps, axis=1)
    inv_J_norm = np.linalg.norm(inv_J_dq, axis=1)
    res_norm = np.linalg.norm(res, axis=1)

    # Evitar división por cero
    valid = dq_step_norm > 1e-6
    scale_mm_per_step = dp_norm[valid] / dq_step_norm[valid]
    ratio_real_vs_lin = dp_norm[valid] / np.maximum(inv_J_norm[valid], 1e-6)

    print(f"\n=== {name} (EXPLORE: {len(df)} muestras) ===")
    print(f"  Posición Z media (mm):      {p_start[:, 2].mean():.2f}  [min {p_start[:, 2].min():.2f}, max {p_start[:, 2].max():.2f}]")
    print(f"  dp_real medio (mm):         {dp_norm.mean():.3f}  (mediana {np.median(dp_norm):.3f})")
    print(f"  inv_J_dq medio (mm):        {inv_J_norm.mean():.3f}  (mediana {np.median(inv_J_norm):.3f})")
    print(f"  Residuo medio (mm):         {res_norm.mean():.3f}  (mediana {np.median(res_norm):.3f}, max {res_norm.max():.3f})")
    print(f"  Escala dp_real / |dq_step|: {scale_mm_per_step.mean():.5f} mm/step (mediana {np.median(scale_mm_per_step):.5f})")
    print(f"  Ratio |dp_real|/|inv_J_dq|: {ratio_real_vs_lin.mean():.4f}  (mediana {np.median(ratio_real_vs_lin):.4f})")