"""PINN configuration -- optimised v3: gentle physics ramp.

Experimental data mode: 80 interpolated points from 16 measurements.
"""

CONSTANTS = {
    "h": 6.62607015e-34,
    "c": 2.99792458e8,
    "kB": 1.380649e-23,
    "pi": 3.141592653589793,
}

LAMBDA = 632.8e-9
E_M_LAMBDA = 0.3

TRAIN = {
    "epochs": 20000,
    "lr": 1e-3,
    "batch_size": 80,
    "lambda_data": 1.0,
    "lambda_res": 1e-2,
    "lambda_res_warmup": 6000,
    "adaptive_weights": True,
    "lr_warmup": 500,
    "weight_decay": 1e-5,
    "grad_clip": 50.0,
    "lbfgs_epochs": 400,
    "lbfgs_lr": 0.1,
}

MODEL = {
    "input_dim": 2,
    "output_dim": 3,
    "hidden_layers": [64, 128, 256, 128, 64],
    "activation": "silu",
}

PATHS = {
    "train_data": "data/train.csv",
    "test_data": "data/test.csv",
    "save_model": "checkpoints/best_model.pth",
}
