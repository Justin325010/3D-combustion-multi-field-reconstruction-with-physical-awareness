"""Utility helpers for data generation."""

import numpy as np
import pandas as pd


def load_experimental_data(excel_path, n_interp=80, train_frac=0.8, seed=42):
    """Load real experimental data from Excel, interpolate, and split.

    Excel format (no header row, 4 columns):
        Row 0:  description
        Row 1:  excess air coefficient
        Row 2:  column headers (HAB, E_lambda, T, fv)
        Row 3+:  data rows

    Returns:
        train_data: (y, E, V, T, fv) -- normalised, shape (N,1)
        test_data:  (y, E, V, T, fv) -- normalised
        scales:     dict of denormalisation factors
    """
    df = pd.read_excel(excel_path, header=None)
    data = df.iloc[3:].copy()
    data.columns = ["HAB", "E_lambda", "T", "fv"]
    for col in data.columns:
        data[col] = pd.to_numeric(data[col])

    # --- unit conversion ---
    y_raw = data["HAB"].values / 1000.0          # mm -> m
    E_raw = data["E_lambda"].values               # W/m^2/sr
    T_raw = data["T"].values                      # K
    fv_raw = data["fv"].values * 1e-6             # ppm -> volume fraction

    # --- interpolate to finer grid ---
    y_fine = np.linspace(y_raw.min(), y_raw.max(), n_interp)

    E_interp = np.interp(y_fine, y_raw, E_raw)
    T_interp = np.interp(y_fine, y_raw, T_raw)
    fv_interp = np.interp(y_fine, y_raw, fv_raw)

    # --- compute V = integral(k * Ib) dy ---
    h, c, kB = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    lam = 632.8e-9
    Em = 0.3

    k_raw = 6.0 * np.pi * Em * fv_interp / lam
    exponent = np.clip(h * c / (lam * kB * T_interp), 0, 50)
    Ib = 2.0 * h * c**2 / (lam**5 * (np.exp(exponent) - 1.0))
    dy = (y_fine[-1] - y_fine[0]) / (n_interp - 1)
    V_raw = np.cumsum(k_raw * Ib) * dy

    # --- normalise ---
    y_norm = y_fine.reshape(-1, 1)
    E_scale = np.max(np.abs(E_interp)) + 1e-8
    E_norm = (E_interp / E_scale).reshape(-1, 1)
    T_scale = np.max(np.abs(T_interp)) + 1e-8
    T_norm = (T_interp / T_scale).reshape(-1, 1)
    fv_scale = np.max(np.abs(fv_interp)) + 1e-8
    fv_norm = (fv_interp / fv_scale).reshape(-1, 1)
    V_scale = np.max(np.abs(V_raw)) + 1e-8
    V_norm = (V_raw / V_scale).reshape(-1, 1)

    scales = {"T": T_scale, "fv": fv_scale, "V": V_scale, "E": E_scale}

    # --- train / test split ---
    rng = np.random.default_rng(seed)
    n_total = n_interp
    idx = np.arange(n_total)
    rng.shuffle(idx)
    n_train = int(train_frac * n_total)

    train_idx = idx[:n_train]
    test_idx = idx[n_train:]

    train_data = (y_norm[train_idx], E_norm[train_idx], V_norm[train_idx],
                  T_norm[train_idx], fv_norm[train_idx])
    test_data = (y_norm[test_idx], E_norm[test_idx], V_norm[test_idx],
                 T_norm[test_idx], fv_norm[test_idx])

    return train_data, test_data, scales


def generate_synthetic_data(n_points=500, y_min=0.0, y_max=0.01, seed=42):
    """Generate synthetic data resembling a laminar sooting flame profile."""
    rng = np.random.default_rng(seed)
    y = np.linspace(y_min, y_max, n_points).reshape(-1, 1)

    T_raw = 1400.0 + 400.0 * np.exp(-((y - 0.005) * 400) ** 2)
    T_scale = 1500.0
    T_ref = T_raw / T_scale

    fv_raw = 1e-7 * np.exp(-((y - 0.004) * 500) ** 2) + 1e-8
    fv_scale = 1e-7
    fv_ref = fv_raw / fv_scale

    h, c, kB = 6.626e-34, 3.0e8, 1.381e-23
    lam = 632.8e-9
    exponent = np.clip(h * c / (lam * kB * T_raw), 0, 50)
    Ib = 2 * h * c**2 / (lam**5 * (np.exp(exponent) - 1))
    E_raw = 0.01 * fv_raw * Ib + rng.normal(0, 0.05 * np.mean(fv_raw * Ib), y.shape)
    E_scale = np.max(np.abs(E_raw)) + 1e-8
    E_lambda = E_raw / E_scale

    k = 6 * np.pi * 0.3 * fv_raw / lam
    V_raw = np.cumsum(k * Ib, axis=0) * (y_max - y_min) / n_points
    V_scale = np.max(np.abs(V_raw)) + 1e-8
    V_ref = V_raw / V_scale

    scales = {"T": T_scale, "fv": fv_scale, "V": V_scale, "E": E_scale}

    return (y.astype(np.float32), E_lambda.astype(np.float32),
            V_ref.astype(np.float32), T_ref.astype(np.float32),
            fv_ref.astype(np.float32), scales)
