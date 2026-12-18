import numpy as np
import pandas as pd

csv_path = "data_logs/nn_timed_dataset_20261217_165028.csv"
STEPS_PER_MM = np.array([100.0, -40.0, 40.0], dtype=np.float64)

df = pd.read_csv(csv_path).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

p_start = df[['p_start_x', 'p_start_y', 'p_start_z']].values
p_reached = df[['p_reached_x', 'p_reached_y', 'p_reached_z']].values
dq_steps = df[['delta_ins', 'delta_ml', 'delta_ap']].values
J_flat = df[['J11', 'J12', 'J13', 'J21', 'J22', 'J23', 'J31', 'J32', 'J33']].values

dq_mm = dq_steps / STEPS_PER_MM
J_inv = np.linalg.pinv(J_flat.reshape(-1, 3, 3))
inv_J_dq = np.einsum('nij,nj->ni', J_inv, dq_mm)

dp_real = p_reached - p_start
nn_target = dp_real - inv_J_dq
norms = np.linalg.norm(nn_target, axis=1)

df['res_norm_mm'] = norms
df['dp_real_norm_mm'] = np.linalg.norm(dp_real, axis=1)
df['inv_J_dq_norm_mm'] = np.linalg.norm(inv_J_dq, axis=1)

print("=== ESTADÍSTICAS DEL RESIDUO (mm) ===")
print(df['res_norm_mm'].describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]))

print("\n=== POR MODO (Media y Máximo) ===")
print(df.groupby('mode')['res_norm_mm'].agg(['count', 'mean', 'median', 'max']))

print("\n=== TOP 10 PEORES MUESTRAS ===")
cols = ['mode', 'delta_ins', 'delta_ml', 'delta_ap', 'dp_real_norm_mm', 'inv_J_dq_norm_mm', 'res_norm_mm']
print(df.sort_values('res_norm_mm', ascending=False)[cols].head(10).to_string())