"""Entry point: train and evaluate the soot PINN -- optimised v3.

Supports both synthetic and experimental data.
Usage:
    python main.py                        # synthetic data (default)
    python main.py --data experimental    # experimental Excel data
"""

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import random
import argparse

from model import SootPINN
from trainer import Trainer
from evaluate import evaluate
from utils import generate_synthetic_data, load_experimental_data
from config import TRAIN, MODEL, PATHS

# ---- Reproducibility ----
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

EXCEL_PATH = r"C:\Users\Lenovo\Desktop\代码复现\Soot temperature and volume fraction field predictions vialine-of-sight soot integral radiation equation informed neuralnetworks in laminar sooting flames\火焰中心线轴向扫描 过量空气系数1.3.xlsx"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["synthetic", "experimental"],
                        default="experimental")
    args = parser.parse_args()

    device = torch.device("cpu")
    dtype = torch.float64
    print(f"Using device: {device}, dtype: {dtype}, seed: {SEED}")
    print(f"Data source: {args.data}")

    # ---- data ----
    if args.data == "experimental":
        print(f"Loading experimental data from:\n  {EXCEL_PATH}")
        (y_np, E_np, V_np, T_np, fv_np), (y_test, E_test, V_test, T_test, fv_test), scales = \
            load_experimental_data(EXCEL_PATH, n_interp=80, train_frac=0.8, seed=SEED)
        print(f"Train points: {len(y_np)}, Test points: {len(y_test)}")
        train_batch_size = min(TRAIN["batch_size"], len(y_np))
    else:
        y_np, E_np, V_np, T_np, fv_np, scales = generate_synthetic_data(n_points=500)
        y_test = E_test = V_test = T_test = fv_test = None
        train_batch_size = TRAIN["batch_size"]

    print(f"Scales: V={scales['V']:.2e}, T={scales['T']:.1f}, "
          f"fv={scales['fv']:.2e}, E={scales['E']:.2e}")

    # ---- tensors (training) ----
    y = torch.tensor(y_np, dtype=dtype, requires_grad=True).to(device)
    E = torch.tensor(E_np, dtype=dtype).to(device)
    V_ref = torch.tensor(V_np, dtype=dtype).to(device)
    T_ref = torch.tensor(T_np, dtype=dtype).to(device)
    fv_ref = torch.tensor(fv_np, dtype=dtype).to(device)

    print(f"Data shapes: y {tuple(y.shape)}, E {tuple(E.shape)}")
    print(f"T_norm range: [{T_np.min():.3f}, {T_np.max():.3f}]")
    print(f"fv_norm range: [{fv_np.min():.3f}, {fv_np.max():.3f}]")

    # ---- model ----
    model = SootPINN(
        input_dim=MODEL["input_dim"],
        output_dim=MODEL["output_dim"],
        hidden_layers=MODEL["hidden_layers"],
        activation=MODEL["activation"],
        T_init=1.0,
        fv_init=-1.5,
    ).to(device).to(dtype)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params}")

    # ---- AdamW + CosineAnnealingLR ----
    adam_epochs = TRAIN["epochs"] - TRAIN.get("lbfgs_epochs", 0)
    warmup = TRAIN.get("lr_warmup", 0)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN["lr"],
        weight_decay=TRAIN.get("weight_decay", 1e-6),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=adam_epochs - warmup,
        eta_min=1e-7,
    )

    # ---- trainer ----
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        lambda_data=TRAIN["lambda_data"],
        lambda_res=TRAIN["lambda_res"],
        adaptive_weights=TRAIN["adaptive_weights"],
        scales=scales,
        lambda_res_warmup=TRAIN.get("lambda_res_warmup", 0),
        lr_warmup=warmup,
        base_lr=TRAIN["lr"],
        grad_clip=TRAIN.get("grad_clip", 50.0),
    )

    # ---- Phase 1: Adam ----
    print(f"\nPhase 1: AdamW training ({adam_epochs} epochs)...")
    history = trainer.train(
        y, E, V_ref, T_ref, fv_ref,
        epochs=adam_epochs,
        log_every=500,
    )

    # ---- Phase 2: LBFGS ----
    lbfgs_epochs = TRAIN.get("lbfgs_epochs", 0)
    if lbfgs_epochs > 0:
        print(f"\nPhase 2: LBFGS fine-tuning ({lbfgs_epochs} steps)...")
        trainer.lbfgs_finetune(
            y, E, V_ref, T_ref, fv_ref,
            max_iter=lbfgs_epochs,
            lr=TRAIN.get("lbfgs_lr", 0.05),
            log_every=400,
        )

    # ---- evaluate on train + test ----
    print("\n=== Training Set Evaluation ===")
    V_pred, T_pred, fv_pred, metrics = evaluate(
        model, y, E, V_ref, T_ref, fv_ref
    )

    if y_test is not None:
        print("\n=== Test Set Evaluation ===")
        y_t = torch.tensor(y_test, dtype=dtype).to(device)
        E_t = torch.tensor(E_test, dtype=dtype).to(device)
        V_t = torch.tensor(V_test, dtype=dtype).to(device)
        T_t = torch.tensor(T_test, dtype=dtype).to(device)
        fv_t = torch.tensor(fv_test, dtype=dtype).to(device)
        evaluate(model, y_t, E_t, V_t, T_t, fv_t)

    # ---- de-normalise for plotting (full curve on fine grid) ----
    y_full_np = np.linspace(y_np.min(), y_np.max(), 200).reshape(-1, 1)
    E_full_np = np.interp(y_full_np.squeeze(), y_np.squeeze(), E_np.squeeze()).reshape(-1, 1)
    y_full = torch.tensor(y_full_np, dtype=dtype).to(device)
    E_full = torch.tensor(E_full_np, dtype=dtype).to(device)

    with torch.no_grad():
        Vp_full, Tp_full, fvp_full = model(y_full, E_full)

    y_cpu = y_full_np.squeeze()
    T_p = Tp_full.cpu().numpy().squeeze() * scales["T"]
    fv_p = fvp_full.cpu().numpy().squeeze() * scales["fv"]

    # Reference on original (non-interpolated) grid for scatter
    y_ref = y_np.squeeze()
    T_ref_phys = T_np.squeeze() * scales["T"]
    fv_ref_phys = fv_np.squeeze() * scales["fv"]

    # ---- plot ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    ax = axes[0, 0]
    ax.semilogy(history["epoch"], history["loss"], lw=0.8, label="Total")
    ax.semilogy(history["epoch"], history["loss_data"], lw=0.8, label="Data")
    ax.semilogy(history["epoch"], history["loss_res"], lw=0.8, label="Residual")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.set_title("Loss History")

    ax = axes[0, 1]
    ax.plot(y_cpu * 1000, T_p, "r-", lw=1.5, label="PINN Pred")
    ax.scatter(y_ref.squeeze() * 1000, T_ref_phys, c="k", s=20, zorder=5, label="Exp Data")
    ax.set_xlabel("HAB (mm)"); ax.set_ylabel("T (K)")
    ax.legend(); ax.set_title("Temperature")

    ax = axes[0, 2]
    ax.plot(y_cpu * 1000, fv_p * 1e6, "r-", lw=1.5, label="PINN Pred")
    ax.scatter(y_ref.squeeze() * 1000, fv_ref_phys * 1e6, c="k", s=20, zorder=5, label="Exp Data")
    ax.set_xlabel("HAB (mm)"); ax.set_ylabel("fv (ppm)")
    ax.legend(); ax.set_title("Soot Volume Fraction")

    ax = axes[1, 0]
    T_ref_on_fine = np.interp(y_full_np.squeeze(), y_ref.squeeze(), T_ref_phys)
    ax.plot(y_cpu * 1000, np.abs(T_p - T_ref_on_fine), "b-", lw=0.8)
    ax.set_xlabel("HAB (mm)"); ax.set_ylabel("|T_err| (K)")
    ax.set_title("T Absolute Error")

    ax = axes[1, 1]
    fv_ref_on_fine = np.interp(y_full_np.squeeze(), y_ref.squeeze(), fv_ref_phys)
    ax.plot(y_cpu * 1000, np.abs(fv_p - fv_ref_on_fine) * 1e6, "b-", lw=0.8)
    ax.set_xlabel("HAB (mm)"); ax.set_ylabel("|fv_err| (ppm)")
    ax.set_title("fv Absolute Error")

    ax = axes[1, 2]
    ax.plot(history["epoch"], history["lr"], "g-", lw=0.8, label="LR")
    ax2 = ax.twinx()
    ax2.plot(history["epoch"], history["lambda_res_hist"], "m-", lw=0.8, label="lambda_res")
    ax.set_xlabel("Epoch"); ax.set_ylabel("LR", color="g")
    ax2.set_ylabel("lambda_res", color="m")
    ax.set_title("LR & Physics Weight Schedule")

    fig.tight_layout()
    fig.savefig("soot_pinn_results_experimental.png", dpi=150)
    print("\nPlot saved to soot_pinn_results_experimental.png")

    os.makedirs(os.path.dirname(PATHS["save_model"]), exist_ok=True)
    torch.save(model.state_dict(), PATHS["save_model"])
    print(f"Model saved to {PATHS['save_model']}")

    return metrics


if __name__ == "__main__":
    main()
