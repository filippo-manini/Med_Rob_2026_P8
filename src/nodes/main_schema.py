#!/usr/bin/env python3

import rospy as rp
import os
import csv
import time
import math
import numpy as np
import sympy as sp
import pandas as pd

from aurora_processing import AuroraProcessing
from arduino_communicator import ArduinoCommunicator


def compute_analytical_jacobian(x_meas, y_meas, z_meas, catheter_diameter=3.0):
    """
    Computes the analytical 3x3 Jacobian matrix evaluated at the measured position
    (x_meas, y_meas, z_meas) based on the Constant Curvature (CC) kinematic model.
    """
    x, y, z = sp.symbols('x y z')
    d = catheter_diameter  # catheter diameter (mm)

    phi = sp.atan2(y, x)
    k = 2 * sp.sqrt(x ** 2 + y ** 2) / (x ** 2 + y ** 2 + z ** 2)
    theta = sp.acos(1 - k * sp.sqrt(x ** 2 + y ** 2))
    l = theta / k  # arc length (mm)

    q_inv = sp.zeros(3, 1)
    q_inv[0] = l                                             # Insertion (INS)
    q_inv[1] = -d / 2 * theta * sp.cos(math.pi / 2 - phi)    # ML
    q_inv[2] = -d / 2 * theta * sp.cos(-phi)                 # AP

    J = sp.Matrix(q_inv).jacobian([x, y, z])

    if abs(x_meas) < 1e-6 and abs(y_meas) < 1e-6:
        x_meas = 1e-6

    J_numeric = J.subs({x: x_meas, y: y_meas, z: z_meas})
    return np.array(J_numeric).astype(np.float64)


def is_too_close(candidate_q, visited_list, radii):
    """
    Returns True if candidate_q falls inside the normalized exclusion radius
    of any previously visited point in visited_list.
    """
    if not visited_list:
        return False
    visited_arr = np.array(visited_list)
    normalized_dists = np.linalg.norm((visited_arr - candidate_q) / radii, axis=1)
    return np.any(normalized_dists < 1.0)


def pick_least_visited_target(visited_list, limits_min, limits_max, grid_bins=(6, 4, 4)):
    """
    Selects a global target inside one of the least-explored 3D workspace voxels
    to maximize coverage uniformly without wasting travel time.
    """
    edges = [
        np.linspace(l_min, l_max, n_bins + 1)
        for l_min, l_max, n_bins in zip(limits_min, limits_max, grid_bins)
    ]
    counts = np.zeros(grid_bins, dtype=int)

    if visited_list:
        pts = np.array(visited_list)
        idx_0 = np.clip(np.digitize(pts[:, 0], edges[0]) - 1, 0, grid_bins[0] - 1)
        idx_1 = np.clip(np.digitize(pts[:, 1], edges[1]) - 1, 0, grid_bins[1] - 1)
        idx_2 = np.clip(np.digitize(pts[:, 2], edges[2]) - 1, 0, grid_bins[2] - 1)
        np.add.at(counts, (idx_0, idx_1, idx_2), 1)

    min_count = counts.min()
    candidate_voxels = np.argwhere(counts == min_count)
    chosen_voxel = candidate_voxels[np.random.randint(len(candidate_voxels))]

    target_q = np.array([
        np.random.randint(int(np.ceil(edges[ax][chosen_voxel[ax]])),
                          int(np.floor(edges[ax][chosen_voxel[ax] + 1])) + 1)
        for ax in range(3)
    ], dtype=int)

    return np.clip(target_q, limits_min, limits_max)


def compute_coverage_from_csv(
    csv_path,
    limits_min=(0, -900, -850),
    limits_max=(5000, 0, 0),
    grid_bins=(6, 4, 4),
    only_explore=False
):
    df = pd.read_csv(csv_path)

    if only_explore and 'mode' in df.columns:
        df = df[df['mode'] == 'EXPLORE']

    if df.empty:
        return 0.0, 0, int(np.prod(grid_bins))

    cols = ['current_ins', 'current_ml', 'current_ap']
    voxel_df = pd.DataFrame()

    for col, l_min, l_max, n_bins in zip(cols, limits_min, limits_max, grid_bins):
        voxel_df[col] = pd.cut(
            df[col],
            bins=np.linspace(l_min, l_max, n_bins + 1),
            labels=False,
            include_lowest=True
        )

    unique_voxels = voxel_df.dropna().drop_duplicates()
    total_voxels = int(np.prod(grid_bins))
    coverage_pct = (len(unique_voxels) / total_voxels) * 100.0

    return coverage_pct, len(unique_voxels), total_voxels


def main():
    # =========================================================================
    # 1. INITIALIZE ROS NODES & MODULES + CALIBRATION FLAG
    # =========================================================================
    # rp.init_node('timed_random_dataset_acquisition', anonymous=True)

    communicator = ArduinoCommunicator()

    calib_dir = os.path.join(os.path.dirname(__file__), 'calibration')
    os.makedirs(calib_dir, exist_ok=True)
    calib_file = os.path.join(calib_dir, 'base_calibration.npz')

    use_saved_calib = False
    if os.path.exists(calib_file):
        choice = input(f"\n[CALIBRATION] Saved calibration found at '{calib_file}'. Use it? (y/n): ").strip().lower()
        if choice == 'y':
            use_saved_calib = True

    if use_saved_calib:
        data = np.load(calib_file)
        processor = AuroraProcessing(calibrated=True)
        processor.T_ndi_base = data['T_ndi_base']
        processor.T_base_ndi_inv = data['T_base_ndi_inv']
        processor.flag_calibration_done = True
        print(f"[CALIBRATION] Loaded saved T_ndi_base:\n{processor.T_ndi_base}")
    else:
        print("[CALIBRATION] Starting new base calibration...")
        processor = AuroraProcessing(calibrated=False)
        if not processor.flag_calibration_done:
            print("[ERROR] Base calibration was not completed.")
            return
        np.savez(
            calib_file,
            T_ndi_base=processor.T_ndi_base,
            T_base_ndi_inv=processor.T_base_ndi_inv
        )
        print(f"[CALIBRATION] New calibration saved to '{calib_file}':\n{processor.T_ndi_base}")

    # =========================================================================
    # 2. CREATE CSV
    # =========================================================================
    log_dir = os.path.join(os.path.dirname(__file__), 'data_logs')
    os.makedirs(log_dir, exist_ok=True)
    csv_file = os.path.join(log_dir, f"nn_timed_dataset_{time.strftime('%Y%m%d_%H%M%S')}.csv")

    DURATION_SECONDS = 1800.0

    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "elapsed_time_s",
            "mode",
            "p_start_x", "p_start_y", "p_start_z",
            "J11", "J12", "J13",
            "J21", "J22", "J23",
            "J31", "J32", "J33",
            "delta_ins", "delta_ml", "delta_ap",
            "p_reached_x", "p_reached_y", "p_reached_z",
            "current_ins", "current_ml", "current_ap"
        ])

        input(f"\n[READY] Press ENTER to start hybrid acquisition for {DURATION_SECONDS} s...")

        # Cumulative motor step tracker [INS, ML, AP]
        current_q = np.array([0, 0, 0], dtype=int)
        visited_q = []  # Only stores points from EXPLORE mode

        # Hysteresis compensation constants [INS, ML, AP]
        HYSTERESIS_STEPS = np.array([0, 192, 65], dtype=int)
        # Track last nonzero movement direction (-1 or +1) for ML (idx 1) and AP (idx 2)
        last_dir = np.array([0, 0, 0], dtype=int)

        # Physical workspace limits in motor steps
        LIMITS_MIN = np.array([0, -900, -850])
        LIMITS_MAX = np.array([5000, 0, 0])
        GRID_BINS = (6, 4, 4)

        # Exclusion radius per axis [INS, ML, AP] to force local spatial variability
        EXCLUSION_RADII = np.array([90.0, 15.0, 15.0])
        MAX_RETRIES = 50

        # Larger travel step so fewer samples are spent in transit
        MAX_TRAVEL_STEP = np.array([750, 80, 80])

        # Local exploration ranges aligned with closed-loop control regime
        INSERTION_RANGE = np.concatenate([
            np.arange(-400, -199),
            np.arange(200, 401)
        ])

        ML_AP_RANGE = np.concatenate([
            np.arange(-40, -19),
            np.arange(20, 41)
        ])

        # Hybrid state machine variables ("TRAVEL" -> "EXPLORE")
        mode = "TRAVEL"
        target_q = pick_least_visited_target(visited_q, LIMITS_MIN, LIMITS_MAX, GRID_BINS)
        local_steps_left = 0
        LOCAL_BURST_MIN = 20
        LOCAL_BURST_MAX = 35

        start_time = time.time()
        valid_samples = 0

        # =====================================================================
        # 3. START HYBRID ACQUISITION LOOP
        # =====================================================================
        while (time.time() - start_time) < DURATION_SECONDS and not rp.is_shutdown():

            if processor.tip_pose is None:
                rp.sleep(0.05)
                continue

            # 1) ACQUIRE STARTING POSE (P_hat)
            p_hat = processor.tip_pose[:3, 3].copy()

            # 2) COMPUTE J(P_hat) using the symbolic analytical Jacobian function
            J_hat = compute_analytical_jacobian(p_hat[0], p_hat[1], p_hat[2], catheter_diameter=3.0)

            # 3) SELECT ACTUATION ACCORDING TO CURRENT MODE
            if mode == "TRAVEL":
                diff = target_q - current_q

                if np.all(np.abs(diff) <= 15):
                    mode = "EXPLORE"
                    local_steps_left = np.random.randint(LOCAL_BURST_MIN, LOCAL_BURST_MAX + 1)
                    print(f"\n[MODE SWITCH] Reached target region {current_q}. Starting {local_steps_left} local moves...")
                    continue

                delta_q = np.clip(diff, -MAX_TRAVEL_STEP, MAX_TRAVEL_STEP)
                proposed_q = current_q + delta_q

            elif mode == "EXPLORE":
                if local_steps_left <= 0:
                    mode = "TRAVEL"
                    target_q = pick_least_visited_target(visited_q, LIMITS_MIN, LIMITS_MAX, GRID_BINS)
                    print(f"\n[MODE SWITCH] Local burst finished. Traveling to least-visited target: {target_q}...")
                    continue

                def compute_hyst_delta(dq):
                    h_delta = np.array([0, 0, 0], dtype=int)
                    for axis in (1, 2):
                        new_dir = int(np.sign(dq[axis]))
                        if new_dir != 0 and last_dir[axis] != 0 and new_dir != last_dir[axis]:
                            h_delta[axis] = new_dir * HYSTERESIS_STEPS[axis]
                    return h_delta

                # Sample random local actuations within limits (including hysteresis) and outside exclusion radius
                found_valid = False
                hyst_delta = np.array([0, 0, 0], dtype=int)
                for _ in range(MAX_RETRIES):
                    delta_q = np.array([
                        np.random.choice(INSERTION_RANGE),
                        np.random.choice(ML_AP_RANGE),
                        np.random.choice(ML_AP_RANGE)
                    ])
                    cand_hyst = compute_hyst_delta(delta_q)
                    after_hyst_q = current_q + cand_hyst
                    proposed_q = after_hyst_q + delta_q

                    if (np.all(after_hyst_q >= LIMITS_MIN) and np.all(after_hyst_q <= LIMITS_MAX) and
                            np.all(proposed_q >= LIMITS_MIN) and np.all(proposed_q <= LIMITS_MAX)):
                        if not is_too_close(proposed_q, visited_q, EXCLUSION_RADII):
                            hyst_delta = cand_hyst
                            found_valid = True
                            break

                # Fallback if local area is saturated: clamp hysteresis and move safely to limits
                if not found_valid:
                    for _ in range(MAX_RETRIES):
                        delta_q = np.array([
                            np.random.choice(INSERTION_RANGE),
                            np.random.choice(ML_AP_RANGE),
                            np.random.choice(ML_AP_RANGE)
                        ])
                        cand_hyst = compute_hyst_delta(delta_q)
                        after_hyst_q = np.clip(current_q + cand_hyst, LIMITS_MIN, LIMITS_MAX)
                        cand_hyst = after_hyst_q - current_q
                        proposed_q = np.clip(after_hyst_q + delta_q, LIMITS_MIN, LIMITS_MAX)
                        delta_q = proposed_q - after_hyst_q

                        if np.any(delta_q != 0):
                            hyst_delta = cand_hyst
                            break

                if np.any(hyst_delta != 0):
                    communicator.send_steps(hyst_delta)
                    current_q = current_q + hyst_delta
                    rp.sleep(0.3)

                local_steps_left -= 1

            # =================================================================
            # ACTUATIONS ARE IN LIMITS -> EXECUTE MOTION & SAMPLE P_bar
            # =================================================================
            valid_samples += 1
            elapsed = time.time() - start_time
            remaining = max(0.0, DURATION_SECONDS - elapsed)
            print(f"[{elapsed:.1f}s / {DURATION_SECONDS:.0f}s | Remaining: {remaining:.1f}s | {mode}] Sample #{valid_samples} -> delta_q: {delta_q}")

            # 1) MOVE ROBOT
            communicator.send_steps(delta_q)
            current_q = current_q + delta_q

            # Update last nonzero direction for ML and AP
            for axis in (1, 2):
                if delta_q[axis] != 0:
                    last_dir[axis] = int(np.sign(delta_q[axis]))

            if mode == "EXPLORE":
                visited_q.append(current_q.copy())

            # Brief mechanical stabilization pause (settle time)
            rp.sleep(0.5)

            # 2) SAMPLE P_bar (New reached tip pose in base_frame)
            p_bar = processor.tip_pose[:3, 3].copy()

            # Write full data row to CSV
            writer.writerow([
                rp.get_time(),
                round(elapsed, 3),
                mode,
                p_hat[0], p_hat[1], p_hat[2],
                J_hat[0, 0], J_hat[0, 1], J_hat[0, 2],
                J_hat[1, 0], J_hat[1, 1], J_hat[1, 2],
                J_hat[2, 0], J_hat[2, 1], J_hat[2, 2],
                delta_q[0], delta_q[1], delta_q[2],
                p_bar[0], p_bar[1], p_bar[2],
                current_q[0], current_q[1], current_q[2]
            ])
            f.flush()

    print(f"\n[DONE] Time elapsed ({DURATION_SECONDS}s). Total valid samples collected: {valid_samples}.")

    cov_all, visited_all, total = compute_coverage_from_csv(
        csv_file, limits_min=LIMITS_MIN, limits_max=LIMITS_MAX, grid_bins=GRID_BINS, only_explore=False
    )
    cov_exp, visited_exp, _ = compute_coverage_from_csv(
        csv_file, limits_min=LIMITS_MIN, limits_max=LIMITS_MAX, grid_bins=GRID_BINS, only_explore=True
    )
    print(f"[STATS] Workspace coverage (ALL):     {cov_all:.2f}% ({visited_all}/{total} regions)")
    print(f"[STATS] Workspace coverage (EXPLORE): {cov_exp:.2f}% ({visited_exp}/{total} regions)")

    print("[DONE] Resetting motors to home position...")
    communicator.send_reset_command()


if __name__ == '__main__':
    try:
        main()
    except rp.ROSInterruptException:
        pass