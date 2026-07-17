import torch, numpy as np, pandas as pd, os, random, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from model import SootPINN
from trainer import Trainer
from config import TRAIN, MODEL, CONSTANTS, LAMBDA, E_M_LAMBDA

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PATH = r"C:\Users\Lenovo\Desktop\代码复现\Soot temperature and volume fraction field predictions vialine-of-sight soot integral radiation equation informed neuralnetworks in laminar sooting flames\火焰中心线轴向扫描 过量空气系数1.3.xlsx"

def load_raw():
    df = pd.read_excel(PATH, header=None)
    d = df.iloc[3:].copy()
    d.columns = ["HAB", "E_lambda", "T", "fv"]
    for c in d.columns:
        d[c] = pd.to_numeric(d[c])
    return d["HAB"].values / 1000.0, d["E_lambda"].values, d["T"].values, d["fv"].values * 1e-6

def norm(y, E, T, fv, V):
    return (y.reshape(-1, 1),
            E.reshape(-1, 1) / (np.max(np.abs(E)) + 1e-8),
            V.reshape(-1, 1) / (np.max(np.abs(V)) + 1e-8),
            T.reshape(-1, 1) / (np.max(np.abs(T)) + 1e-8),
            fv.reshape(-1, 1) / (np.max(np.abs(fv)) + 1e-8),
            dict(T=np.max(np.abs(T)) + 1e-8, fv=np.max(np.abs(fv)) + 1e-8,
                 V=np.max(np.abs(V)) + 1e-8, E=np.max(np.abs(E)) + 1e-8))

def compV(y, T, fv):
    h, c, kB = CONSTANTS["h"], CONSTANTS["c"], CONSTANTS["kB"]
    lam, Em = LAMBDA, E_M_LAMBDA
    k = 6.0 * np.pi * Em * fv / lam
    ex = np.clip(h * c / (lam * kB * T), 0, 50)
    Ib = 2.0 * h * c**2 / (lam**5 * (np.exp(ex) - 1.0))
    dy = (y[-1] - y[0]) / (len(y) - 1)
    return np.cumsum(k * Ib) * dy

yr, Er, Tr, fr = load_raw()
n = len(yr)
nf = 5
idx = np.arange(n)
np.random.default_rng(SEED).shuffle(idx)
folds = np.array_split(idx, nf)
print("=== %d-Fold CV (%d raw pts) ===" % (nf, n))

allTp = []
allTt = []
allfp = []
allft = []
fms = []

for fi in range(nf):
    te = folds[fi]
    tr = np.concatenate([folds[i] for i in range(nf) if i != fi])
    tr_s = np.sort(tr)
    te_s = np.sort(te)
    ys, Es, Ts, fs = yr[tr_s], Er[tr_s], Tr[tr_s], fr[tr_s]
    ni = max(len(tr_s) * 4, 32)
    yf = np.linspace(ys.min(), ys.max(), ni)
    Ei = np.interp(yf, ys, Es)
    Ti = np.interp(yf, ys, Ts)
    fi_ = np.interp(yf, ys, fs)
    Vi = compV(yf, Ti, fi_)
    yn, En, Vn, Tn, fn_, sc = norm(yf, Ei, Ti, fi_, Vi)
    dev = torch.device("cpu")
    dt = torch.float64
    yt = torch.tensor(yn, dtype=dt, requires_grad=True).to(dev)
    Et = torch.tensor(En, dtype=dt).to(dev)
    Vt = torch.tensor(Vn, dtype=dt).to(dev)
    Tt = torch.tensor(Tn, dtype=dt).to(dev)
    ft = torch.tensor(fn_, dtype=dt).to(dev)

    model = SootPINN(MODEL["input_dim"], MODEL["output_dim"],
                     MODEL["hidden_layers"], MODEL["activation"],
                     T_init=1.0, fv_init=-1.5).to(dev).to(dt)
    ae = TRAIN["epochs"] - TRAIN.get("lbfgs_epochs", 0)
    wu = TRAIN.get("lr_warmup", 0)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr"],
                            weight_decay=TRAIN.get("weight_decay", 1e-6))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ae - wu, eta_min=1e-7)
    trainer = Trainer(model, opt, sch, TRAIN["lambda_data"], TRAIN["lambda_res"],
                      TRAIN["adaptive_weights"], sc,
                      TRAIN.get("lambda_res_warmup", 0), wu, TRAIN["lr"],
                      TRAIN.get("grad_clip", 50.0))
    trainer.train(yt, Et, Vt, Tt, ft, epochs=ae, log_every=5000)
    if TRAIN.get("lbfgs_epochs", 0) > 0:
        trainer.lbfgs_finetune(yt, Et, Vt, Tt, ft,
                               max_iter=TRAIN["lbfgs_epochs"],
                               lr=TRAIN.get("lbfgs_lr", 0.05), log_every=5000)

    yte = torch.tensor(yr[te_s].reshape(-1, 1), dtype=dt).to(dev)
    Ete = torch.tensor(Er[te_s].reshape(-1, 1), dtype=dt).to(dev)
    model.eval()
    with torch.no_grad():
        _, Tp, fp = model(yte, Ete)
    Tp = Tp.cpu().numpy().squeeze() * sc["T"]
    fp = fp.cpu().numpy().squeeze() * sc["fv"]
    Ttru = Tr[te_s]
    ftru = fr[te_s]
    rT = np.sqrt(np.mean((Tp - Ttru)**2) / (np.mean(Ttru**2) + 1e-8))
    rf = np.sqrt(np.mean((fp - ftru)**2) / (np.mean(ftru**2) + 1e-8))
    allTp.extend(Tp)
    allTt.extend(Ttru)
    allfp.extend(fp)
    allft.extend(ftru)
    fms.append((rT, rf))
    print("Fold %d: RelL2_T=%.2f%%, RelL2_fv=%.2f%%" % (fi + 1, rT * 100, rf * 100))

aT = np.array(allTt)
aTp = np.array(allTp)
af = np.array(allft)
afp = np.array(allfp)
oT = np.sqrt(np.mean((aTp - aT)**2) / (np.mean(aT**2) + 1e-8))
of_ = np.sqrt(np.mean((afp - af)**2) / (np.mean(af**2) + 1e-8))
print("=" * 50)
print("Overall RelL2_T: %.2f%%" % (oT * 100))
print("Overall RelL2_fv: %.2f%%" % (of_ * 100))
print("T  Mean+-Std: %.2f+-%.2f%%" % (
    np.mean([m[0] for m in fms]) * 100,
    np.std([m[0] for m in fms]) * 100))
print("fv Mean+-Std: %.2f+-%.2f%%" % (
    np.mean([m[1] for m in fms]) * 100,
    np.std([m[1] for m in fms]) * 100))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(aT, aTp, c="r", s=15)
ax[0].plot([400, 1400], [400, 1400], "k--")
ax[0].set_xlabel("True T (K)")
ax[0].set_ylabel("Pred T (K)")
ax[0].set_title("T: RelL2=%.1f%%" % (oT * 100))
ax[1].scatter(af * 1e6, afp * 1e6, c="b", s=15)
ax[1].plot([0, 0.7], [0, 0.7], "k--")
ax[1].set_xlabel("True fv (ppm)")
ax[1].set_ylabel("Pred fv (ppm)")
ax[1].set_title("fv: RelL2=%.1f%%" % (of_ * 100))
fig.tight_layout()
fig.savefig("soot_pinn_cv_results.png", dpi=150)
print("CV plot saved to soot_pinn_cv_results.png")
