"""Evaluation utilities for the soot PINN."""

import torch
import numpy as np


def compute_metrics(V_pred, T_pred, fv_pred, V_ref, T_ref, fv_ref):
    """Compute MSE and relative L2 error for each field."""
    metrics = {}
    for name, pred, ref in [("V", V_pred, V_ref), ("T", T_pred, T_ref),
                             ("fv", fv_pred, fv_ref)]:
        mse_val = torch.mean((pred - ref) ** 2).item()
        ref_norm = torch.mean(ref ** 2).item()
        rel_l2 = float(np.sqrt(mse_val / (ref_norm + 1e-8)))
        metrics[f"MSE_{name}"] = mse_val
        metrics[f"RelL2_{name}"] = rel_l2
    return metrics


@torch.no_grad()
def evaluate(model, y, E_lambda, V_ref, T_ref, fv_ref):
    """Run evaluation and print metrics."""
    model.eval()
    V_pred, T_pred, fv_pred = model(y, E_lambda)
    metrics = compute_metrics(V_pred, T_pred, fv_pred, V_ref, T_ref, fv_ref)

    print("\n--- Evaluation Metrics ---")
    for k, v in metrics.items():
        print(f"  {k:>12s}: {v:.6e}")

    return V_pred, T_pred, fv_pred, metrics
