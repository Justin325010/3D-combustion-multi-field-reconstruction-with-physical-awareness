"""Loss functions for the soot PINN — optimised v3."""

import torch
import torch.nn as nn

_mse = nn.MSELoss()


def compute_data_loss(V_pred, T_pred, fv_pred, V_ref, T_ref, fv_ref,
                      adaptive_weights=False):
    """MSE between predictions and reference values."""
    lV = _mse(V_pred, V_ref)
    lT = _mse(T_pred, T_ref)
    lf = _mse(fv_pred, fv_ref)

    if adaptive_weights:
        w = [1.0 / (v.detach() + 1e-8) for v in (lV, lT, lf)]
        w[2] = w[2] * 15.0     # v2-proven
        w_sum = sum(w)
        return (w[0] * lV + w[1] * lT + w[2] * lf) / w_sum

    return (lV + lT + lf) / 3.0


def compute_residual_loss(residual):
    """MSE of physics residual vs zero."""
    return _mse(residual, torch.zeros_like(residual))


def total_loss(V_pred, T_pred, fv_pred, V_ref, T_ref, fv_ref, residual,
               lambda_data=1.0, lambda_res=1.0, adaptive_weights=False):
    """Combined loss = lambda_data * loss_data + lambda_res * loss_res."""
    loss_data = compute_data_loss(
        V_pred, T_pred, fv_pred, V_ref, T_ref, fv_ref,
        adaptive_weights=adaptive_weights,
    )
    loss_res = compute_residual_loss(residual)
    return lambda_data * loss_data + lambda_res * loss_res, loss_data, loss_res
