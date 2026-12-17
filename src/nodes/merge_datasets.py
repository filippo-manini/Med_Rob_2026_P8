import pandas as pd
import os

data_dir = "data_logs"
file_1 = os.path.join(data_dir, "nn_timed_dataset_20261217_160220.csv")
file_2 = os.path.join(data_dir, "nn_timed_dataset_20261217_165028.csv")        
output_file = os.path.join(data_dir, "nn_timed_dataset_merged.csv")

df1 = pd.read_csv(file_1)
df2 = pd.read_csv(file_2)

# Continuar el tiempo transcurrido del segundo dataset a partir del primero
if not df1.empty and "elapsed_time_s" in df1.columns and "elapsed_time_s" in df2.columns:
    df2["elapsed_time_s"] = df2["elapsed_time_s"] + df1["elapsed_time_s"].iloc[-1]

df_merged = pd.concat([df1, df2], ignore_index=True)
df_merged.to_csv(output_file, index=False)

print(f"[MERGE] Guardado '{output_file}' con {len(df_merged)} muestras totales "
      f"({len(df1)} + {len(df2)}).")