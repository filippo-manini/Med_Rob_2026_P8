#!/usr/bin/env python3

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_workspace_exploration(
    csv_path=None,
    limits_min=(0, -900, -850),
    limits_max=(5000, 0, 0),
    grid_bins=(6, 4, 4)
):
    # If no path is provided, automatically pick the latest valid CSV in data_logs
    if csv_path is None:
        files = sorted([
            f for f in glob.glob("data_logs/nn_timed_dataset_*.csv")
            if not os.path.basename(f).startswith(".") and not f.endswith("#")
        ])
        if not files:
            raise FileNotFoundError("No valid dataset CSV files found in data_logs/.")
        csv_path = files[-1]

    print(f"[PLOT] Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)

    # Compute voxel coverage (ALL vs EXPLORE)
    cols = ['current_ins', 'current_ml', 'current_ap']
    voxel_df = pd.DataFrame()
    for col, l_min, l_max, n_bins in zip(cols, limits_min, limits_max, grid_bins):
        voxel_df[col] = pd.cut(
            df[col],
            bins=np.linspace(l_min, l_max, n_bins + 1),
            labels=False,
            include_lowest=True
        )
    voxel_df['mode'] = df['mode'] if 'mode' in df.columns else 'EXPLORE'

    valid_voxels = voxel_df.dropna()
    visited_all = len(valid_voxels[cols].drop_duplicates())
    visited_exp = len(valid_voxels[valid_voxels['mode'] == 'EXPLORE'][cols].drop_duplicates())
    total_voxels = int(np.prod(grid_bins))

    cov_all = (visited_all / total_voxels) * 100.0
    cov_exp = (visited_exp / total_voxels) * 100.0

    # Separate modes for plotting
    df_travel = df[df['mode'] == 'TRAVEL'] if 'mode' in df.columns else pd.DataFrame()
    df_explore = df[df['mode'] == 'EXPLORE'] if 'mode' in df.columns else df

    fig = plt.figure(figsize=(15, 6.5))
    fig.suptitle(
        f"Hybrid Workspace Exploration ({os.path.basename(csv_path)})\n"
        f"Total Samples: {len(df)} | Coverage ALL: {cov_all:.1f}% ({visited_all}/{total_voxels}) | "
        f"Coverage EXPLORE: {cov_exp:.1f}% ({visited_exp}/{total_voxels})",
        fontsize=12, fontweight='bold'
    )

    # =========================================================================
    # SUBPLOT 1: MOTOR STEP SPACE [INS, ML, AP] + VOXEL GRID
    # =========================================================================
    ax1 = fig.add_subplot(121, projection='3d')

    # Draw trajectory line
    ax1.plot(
        df['current_ins'], df['current_ml'], df['current_ap'],
        color='lightgray', alpha=0.5, linewidth=0.8, label='Trajectory'
    )

    if not df_travel.empty:
        ax1.scatter(
            df_travel['current_ins'], df_travel['current_ml'], df_travel['current_ap'],
            c='orange', s=18, alpha=0.65, label=f'TRAVEL ({len(df_travel)})'
        )

    if not df_explore.empty:
        ax1.scatter(
            df_explore['current_ins'], df_explore['current_ml'], df_explore['current_ap'],
            c='royalblue', s=24, alpha=0.85, label=f'EXPLORE ({len(df_explore)})'
        )

    # Mark Home [0, 0, 0]
    ax1.scatter([0], [0], [0], c='red', s=80, marker='^', label='Home [0,0,0]')

    # Draw light grid lines for the discretization bins
    ins_edges = np.linspace(limits_min[0], limits_max[0], grid_bins[0] + 1)
    ml_edges = np.linspace(limits_min[1], limits_max[1], grid_bins[1] + 1)
    ap_edges = np.linspace(limits_min[2], limits_max[2], grid_bins[2] + 1)
    ax1.set_xticks(ins_edges)
    ax1.set_yticks(ml_edges)
    ax1.set_zticks(ap_edges)

    ax1.set_xlim(limits_min[0], limits_max[0])
    ax1.set_ylim(limits_min[1], limits_max[1])
    ax1.set_zlim(limits_min[2], limits_max[2])
    ax1.set_xlabel('INS (steps)')
    ax1.set_ylabel('ML (steps)')
    ax1.set_zlabel('AP (steps)')
    ax1.set_title('Actuation Space (Motor Steps)')
    ax1.legend(loc='upper left', fontsize=8)

    # =========================================================================
    # SUBPLOT 2: CARTESIAN TIP SPACE [X, Y, Z] IN BASE FRAME (mm)
    # =========================================================================
    ax2 = fig.add_subplot(122, projection='3d')

    ax2.plot(
        df['p_reached_x'], df['p_reached_y'], df['p_reached_z'],
        color='lightgray', alpha=0.5, linewidth=0.8
    )

    if not df_travel.empty:
        ax2.scatter(
            df_travel['p_reached_x'], df_travel['p_reached_y'], df_travel['p_reached_z'],
            c='orange', s=18, alpha=0.65, label='TRAVEL'
        )

    if not df_explore.empty:
        ax2.scatter(
            df_explore['p_reached_x'], df_explore['p_reached_y'], df_explore['p_reached_z'],
            c='seagreen', s=24, alpha=0.85, label='EXPLORE'
        )

    ax2.set_xlabel('X (mm)')
    ax2.set_ylabel('Y (mm)')
    ax2.set_zlabel('Z (mm)')
    ax2.set_title('Cartesian Tip Workspace (Base Frame, mm)')
    ax2.legend(loc='upper left', fontsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    plot_workspace_exploration(
        csv_path="data_logs/nn_timed_dataset_20261203_174104.csv",
        limits_min=(0, -900, -850),
        limits_max=(5000, 0, 0),
        grid_bins=(6, 4, 4)
    )