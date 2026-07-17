"""Neural network model for soot PINN — optimised v2.

Input:  [y, E_lambda]         (spatial coordinate + spectral intensity)
Output: [V_pred, T_pred, fv_pred]

T and fv pass through softplus for positivity.
Runs in float64.  Wider architecture with SiLU activation.
"""

import torch
import torch.nn as nn


ACT_MAP = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "swish": nn.SiLU,
}


class SootPINN(nn.Module):
    """NN mapping [y, E_lambda] -> [V, T, fv] with positivity constraints."""

    def __init__(self, input_dim=2, output_dim=3, hidden_layers=None,
                 activation="silu", T_init=1.0, fv_init=-1.5):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = [128, 256, 256, 128, 64]

        act_fn = ACT_MAP.get(activation, nn.Tanh)

        layers = []
        prev = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(act_fn())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

        self._init_weights(T_init=T_init, fv_init=fv_init)

    def _init_weights(self, T_init=1.0, fv_init=-1.5):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        last_linear = self.net[-1]
        if isinstance(last_linear, nn.Linear):
            with torch.no_grad():
                last_linear.bias[0] = 0.0
                last_linear.bias[1] = T_init
                # fv_init = -1.5 → softplus(-1.5) ≈ 0.2 (good for lower fv range)
                last_linear.bias[2] = fv_init

    def forward(self, y, E_lambda):
        """Forward pass.

        Args:
            y:         spatial coordinate (N, 1), requires_grad=True
            E_lambda:  spectral intensity (N, 1)

        Returns:
            V_pred:  auxiliary variable         (N, 1), unconstrained
            T_pred:  normalised temperature     (N, 1), positive via softplus
            fv_pred: normalised volume fraction (N, 1), positive via softplus
        """
        x = torch.cat([y, E_lambda], dim=-1)
        out = self.net(x)
        V = out[:, 0:1]
        T = nn.functional.softplus(out[:, 1:2])
        fv = nn.functional.softplus(out[:, 2:3])
        return V, T, fv
