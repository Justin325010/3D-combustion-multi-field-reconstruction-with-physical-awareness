"""Training loop — v3: sigmoid lambda_res ramp for stable physics integration."""

import torch
import time
from physics import compute_residual
from loss import total_loss


class Trainer:
    def __init__(self, model, optimizer, scheduler=None,
                 lambda_data=1.0, lambda_res=1e-3, adaptive_weights=False,
                 scales=None, lambda_res_warmup=0, lr_warmup=0, base_lr=1e-3,
                 grad_clip=50.0):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.lambda_data = lambda_data
        self.lambda_res_target = lambda_res
        self.lambda_res = lambda_res
        self.adaptive_weights = adaptive_weights
        self.scales = scales or {"V": 1.0, "T": 1.0, "fv": 1.0, "E": 1.0}
        self.history = {"epoch": [], "loss": [], "loss_data": [], "loss_res": [],
                         "lr": [], "lambda_res_hist": []}
        self.grad_clip = grad_clip

        self.lambda_res_warmup = lambda_res_warmup
        self.lambda_res_start = 1e-5
        self.lr_warmup = lr_warmup
        self.base_lr = base_lr

    def _get_lambda_res(self, epoch):
        """Gentle sigmoid ramp: stays low longer, then smoothly transitions."""
        if self.lambda_res_warmup <= 0 or epoch >= self.lambda_res_warmup:
            return self.lambda_res_target
        frac = epoch / self.lambda_res_warmup
        # sigmoid centred at 0.45: stays low until ~halfway, then rises
        smoothed = 1.0 / (1.0 + torch.exp(torch.tensor(12.0 * (0.5 - frac))).item())
        return self.lambda_res_start + (self.lambda_res_target - self.lambda_res_start) * smoothed

    def _apply_lr_warmup(self, epoch):
        if self.lr_warmup <= 0 or epoch > self.lr_warmup:
            return
        frac = epoch / self.lr_warmup
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.base_lr * frac

    def train_epoch(self, y, E_lambda, V_ref, T_ref, fv_ref, epoch=0):
        self.model.train()
        self.optimizer.zero_grad()
        y.requires_grad_(True)

        V_pred, T_pred, fv_pred = self.model(y, E_lambda)

        residual = compute_residual(
            y, V_pred, T_pred, fv_pred,
            V_scale=self.scales["V"],
            T_scale=self.scales["T"],
            fv_scale=self.scales["fv"],
        )

        self.lambda_res = self._get_lambda_res(epoch)

        loss, loss_data, loss_res = total_loss(
            V_pred, T_pred, fv_pred,
            V_ref, T_ref, fv_ref,
            residual,
            lambda_data=self.lambda_data,
            lambda_res=self.lambda_res,
            adaptive_weights=self.adaptive_weights,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        return loss.item(), loss_data.item(), loss_res.item()

    def train(self, y, E_lambda, V_ref, T_ref, fv_ref,
              epochs=5000, log_every=200):
        print("=" * 65)
        print(f'{"Epoch":>8}  {"Loss":>12}  {"Data":>12}  {"Res":>12}  {"lam_res":>8}  {"LR":>10}')
        print("-" * 65)

        t0 = time.time()
        for ep in range(1, epochs + 1):
            self._apply_lr_warmup(ep)

            l, ld, lr_loss = self.train_epoch(y, E_lambda, V_ref, T_ref, fv_ref,
                                              epoch=ep)

            if self.scheduler is not None and ep > self.lr_warmup:
                if isinstance(self.scheduler,
                              torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(l)
                else:
                    self.scheduler.step()

            if ep % log_every == 0 or ep == 1:
                current_lr = self.optimizer.param_groups[0]["lr"]
                print(f"{ep:8d}  {l:12.6e}  {ld:12.6e}  {lr_loss:12.6e}  "
                      f"{self.lambda_res:8.1e}  {current_lr:10.2e}")

            self.history["epoch"].append(ep)
            self.history["loss"].append(l)
            self.history["loss_data"].append(ld)
            self.history["loss_res"].append(lr_loss)
            self.history["lr"].append(self.optimizer.param_groups[0]["lr"])
            self.history["lambda_res_hist"].append(self.lambda_res)

        print("=" * 65)
        print(f"Training complete. Time: {time.time() - t0:.1f} s")
        return self.history

    def lbfgs_finetune(self, y, E_lambda, V_ref, T_ref, fv_ref,
                       max_iter=800, lr=0.1, log_every=200):
        print("\n--- LBFGS Fine-Tuning ---")
        lbfgs = torch.optim.LBFGS(
            self.model.parameters(),
            lr=lr, max_iter=20, max_eval=25,
            tolerance_grad=1e-11, tolerance_change=1e-13,
            history_size=50, line_search_fn="strong_wolfe",
        )
        self.lambda_res = self.lambda_res_target
        n_batches = max_iter // 20
        global_step = 0
        t0 = time.time()

        def closure():
            nonlocal global_step
            global_step += 1
            lbfgs.zero_grad()
            y.requires_grad_(True)
            V_pred, T_pred, fv_pred = self.model(y, E_lambda)
            residual = compute_residual(
                y, V_pred, T_pred, fv_pred,
                V_scale=self.scales["V"], T_scale=self.scales["T"],
                fv_scale=self.scales["fv"],
            )
            loss, ld, lr_val = total_loss(
                V_pred, T_pred, fv_pred,
                V_ref, T_ref, fv_ref,
                residual,
                lambda_data=self.lambda_data,
                lambda_res=self.lambda_res,
                adaptive_weights=self.adaptive_weights,
            )
            loss.backward()
            return loss

        for batch_idx in range(n_batches):
            loss_val = lbfgs.step(closure)
            if (batch_idx + 1) % (log_every // 20) == 0 or batch_idx == 0:
                print(f"  LBFGS iter {global_step:6d}  Loss: {loss_val.item():12.6e}")

        print(f"LBFGS complete. Time: {time.time() - t0:.1f} s")
        return self.history

    @torch.no_grad()
    def predict(self, y, E_lambda):
        self.model.eval()
        y.requires_grad_(False)
        return self.model(y, E_lambda)
