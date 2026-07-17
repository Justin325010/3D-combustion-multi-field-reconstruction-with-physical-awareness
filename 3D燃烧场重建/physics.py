"""Physics residual: dV/dy - k_lambda * Ib_lambda = 0.

Operates in float64.  Residual is normalised by 1e8 for stable loss scaling.
"""

import torch
from config import CONSTANTS, LAMBDA, E_M_LAMBDA

RESIDUAL_NORM = 1.0e8          # brings residual to O(1) for balanced loss


def compute_residual(y, V_pred, T_pred, fv_pred,
                     V_scale=1.0, T_scale=1.0, fv_scale=1.0):
    """d[dV/dy - k_lambda * Ib_lambda] / RESIDUAL_NORM.

    Args:
        y:         spatial coordinate (N, 1), requires_grad=True
        V_pred:    normalised V (N, 1)
        T_pred:    normalised T (N, 1), already positive via softplus
        fv_pred:   normalised fv (N, 1), already positive via softplus
        V_scale, T_scale, fv_scale: denormalisation factors

    Returns:
        residual (N, 1), normalised
    """
    dV_dy = torch.autograd.grad(
        outputs=V_pred, inputs=y,
        grad_outputs=torch.ones_like(V_pred),
        create_graph=True, retain_graph=True,
    )[0]

    T_phys = T_pred * T_scale
    fv_phys = fv_pred * fv_scale

    h, c, kB, pi_val = (
        CONSTANTS["h"], CONSTANTS["c"], CONSTANTS["kB"], CONSTANTS["pi"]
    )

    k_lambda = 6.0 * pi_val * E_M_LAMBDA * fv_phys / LAMBDA

    exponent = (h * c) / (LAMBDA * kB * T_phys)
    exponent = exponent.clamp(max=50.0)
    Ib_lambda = (2.0 * h * c * c) / (
        LAMBDA**5 * (torch.exp(exponent) - 1.0)
    )

    return (dV_dy * V_scale - k_lambda * Ib_lambda) / RESIDUAL_NORM
