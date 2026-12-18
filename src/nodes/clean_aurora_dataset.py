import numpy as np
import pandas as pd

# Ajusta el nombre exacto del CSV que descargaste
input_csv = "data_logs/nn_timed_dataset_20261218_clean.csv"
output_csv = "data_logs/nn_timed_dataset_20261218_clean.csv"

BAD_POS = np.array([-93.9881148603036, 79.9773431406448, 198.251335148568])
TOL_MM = 5.0  # margen por si hay ligeras variaciones

df = pd.read_csv(input_csv)
n_before = len(df)

p_start = df[['p_start_x', 'p_start_y', 'p_start_z']].values
p_reached = df[['p_reached_x', 'p_reached_y', 'p_reached_z']].values

bad_start = np.linalg.norm(p_start - BAD_POS, axis=1) < TOL_MM
bad_reached = np.linalg.norm(p_reached - BAD_POS, axis=1) < TOL_MM

# Descartar también puntos sueltos que siguen fuera de la nube principal (X < 0 o Z > 10 mm)
in_workspace = (
    (p_start[:, 0] > 0) & (p_reached[:, 0] > 0) &
    (p_start[:, 2] < 10) & (p_reached[:, 2] < 10)
)
df_clean = df[~(bad_start | bad_reached) & in_workspace].reset_index(drop=True)

n_removed = n_before - len(df_clean)

df_clean.to_csv(output_csv, index=False)

print(f"[CLEAN] Filas originales: {n_before}")
print(f"[CLEAN] Filas eliminadas (sensor Aurora ilegible): {n_removed}")
print(f"[CLEAN] Filas válidas guardadas en '{output_csv}': {len(df_clean)}")