import os
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from exp1_main_5fold import set_seed, Standardizer, load_center_npz, StrictCausalEncoders
from exp2_semisynthetic_pehe import generate_semisynthetic_pkpd, SemiSynthDataset


class SubspaceDRMedPPLA(nn.Module):
    """
    Causal-MedPPLA with Subspace Doubly-Robust Targeted Regularization:
    - Shared full-rank baseline potential outcome Y_base(0)
    - K=6 orthonormal low-rank subspaces U_k capturing patient-specific baseline residual & CATE tau_k(q_{k,t}, d_fast)
    - Joint propensity head e(X) + Shi-Blei-Veitch Targeted Regularization (TMLE-style clever covariate)
      for low-variance, doubly-robust CATE estimation under strong confounding!
    """
    def __init__(self, d_model=64, K=6, r=24):
        super().__init__()
        self.enc = StrictCausalEncoders(d_model=d_model)
        self.K, self.r, self.d_model = K, r, d_model

        self.router = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, K))
        self.U_raw = nn.Parameter(torch.randn(K, d_model, r) * (1.0 / math.sqrt(d_model)))
        self.c_k = nn.Parameter(torch.zeros(K, d_model))

        # Shared baseline representation
        self.phi = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        self.prop_head = nn.Linear(d_model, 1)
        self.y0_pop = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3))

        # Per-subspace individualized baseline residual & individualized CATE tau_k
        self.y0_sub_W1 = nn.Parameter(torch.randn(K, r + d_model, r) * (1.0 / math.sqrt(r + d_model)))
        self.y0_sub_b1 = nn.Parameter(torch.zeros(K, r))
        self.y0_sub_W2 = nn.Parameter(torch.randn(K, r, 3) * (0.1 / math.sqrt(r)))

        self.tau_W1 = nn.Parameter(torch.randn(K, r + d_model, r) * (1.0 / math.sqrt(r + d_model)))
        self.tau_b1 = nn.Parameter(torch.zeros(K, r))
        self.tau_W2 = nn.Parameter(torch.randn(K, r, 3) * (0.1 / math.sqrt(r)))
        self.tau_b2 = nn.Parameter(torch.zeros(K, 3))

        self.eps_treg = nn.Parameter(torch.zeros(3))

    def get_U(self):
        Q, _ = torch.linalg.qr(self.U_raw.float())
        return Q.to(self.U_raw.dtype)

    def _forward_core(self, hist, miss, load, phase, preop, preop_miss, act):
        z_t, d_fast, r_slow, _ = self.enc(hist, miss, load, phase, preop, preop_miss, act)
        pi = F.softmax(self.router(r_slow), dim=-1)
        U = self.get_U()
        q_t = torch.einsum("bkd,kdr->bkr", z_t.unsqueeze(1) - self.c_k.unsqueeze(0), U)
        d_exp = d_fast.unsqueeze(1).expand(-1, self.K, -1)
        sub_in = torch.cat([q_t, d_exp], dim=-1)

        phi = self.phi(torch.cat([z_t, d_fast, r_slow], dim=-1))
        prop_lg = self.prop_head(phi).squeeze(-1)

        # Residual orthogonal subspace Y(0)
        h0 = F.gelu(torch.einsum("bki,kij->bkj", sub_in, self.y0_sub_W1) + self.y0_sub_b1.unsqueeze(0))
        y0_sub = torch.einsum("bk,bkh->bh", pi, torch.einsum("bki,kij->bkj", h0, self.y0_sub_W2))
        y0 = self.y0_pop(phi) + 0.5 * y0_sub

        # Subspace-projected CATE tau(X)
        ht = F.gelu(torch.einsum("bki,kij->bkj", sub_in, self.tau_W1) + self.tau_b1.unsqueeze(0))
        tau_k = torch.einsum("bki,kij->bkj", ht, self.tau_W2) + self.tau_b2.unsqueeze(0)
        tau = torch.einsum("bk,bkh->bh", pi, tau_k)
        y1 = y0 + tau

        gram = torch.einsum("kdr,lds->klrs", U, U)
        r_div = ((gram ** 2).sum(dim=(-1, -2)) * (1.0 - torch.eye(self.K, device=z_t.device))).sum() / (self.K * (self.K - 1) * self.r)
        pi_bar = pi.mean(dim=0)
        r_bal = (pi_bar * torch.log(pi_bar * self.K + 1e-8)).sum()
        return prop_lg, y0, y1, tau, 0.05 * r_div + 0.05 * r_bal

    def forward_loss(self, hist, miss, load, phase, preop, preop_miss, act, t, y_norm, y_mask):
        prop_lg, y0, y1, tau, reg = self._forward_core(hist, miss, load, phase, preop, preop_miss, act)
        e = torch.sigmoid(prop_lg).clamp(0.03, 0.97)
        pred = torch.where(t.unsqueeze(-1) > 0.5, y1, y0)
        mse = (((pred - y_norm) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
        prop_l = F.binary_cross_entropy_with_logits(prop_lg, t)
        # Targeted Regularization (doubly-robust clever covariate)
        h_clever = (t / e - (1.0 - t) / (1.0 - e)).unsqueeze(-1)
        pred_tilde = pred + self.eps_treg.unsqueeze(0) * h_clever
        treg = (((pred_tilde - y_norm) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
        return mse + 0.5 * prop_l + 0.5 * treg + reg

    @torch.no_grad()
    def predict_tau(self, hist, miss, load, phase, preop, preop_miss, map_std):
        B = hist.size(0)
        act = torch.zeros(B, 3, device=hist.device)
        _, _, _, tau, _ = self._forward_core(hist, miss, load, phase, preop, preop_miss, act)
        return tau * map_std


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_dir = "./data/cache_v2"
    out_path = "./results_summary/exp2_subspace_dr.json"

    inspire = load_center_npz(os.path.join(data_dir, "INSPIRE.npz"))
    folds = inspire["fold"]
    tr_idx = np.where(np.isin(folds, [0, 1, 2]))[0]
    te_idx = np.where(folds == 4)[0]

    scaler = Standardizer().fit(
        inspire["history"][tr_idx], inspire["missing_mask"][tr_idx],
        inspire["preop"][tr_idx], inspire["preop_mask"][tr_idx],
    )
    map_vals = inspire["future_map"][tr_idx][inspire["future_map_observed"][tr_idx]]
    map_mean, map_std = float(map_vals.mean()), float(map_vals.std())

    res = {}
    for gamma in [1.0, 2.0, 3.0]:
        res[f"gamma_{gamma}"] = []
        for seed in [42, 43, 44]:
            t_tr, y_tr, tau_tr, _ = generate_semisynthetic_pkpd(inspire, tr_idx, gamma=gamma, seed=seed)
            t_te, y_te, tau_te, _ = generate_semisynthetic_pkpd(inspire, te_idx, gamma=gamma, seed=seed + 100)
            ds_tr = SemiSynthDataset(inspire, tr_idx, scaler, t_tr, y_tr, tau_tr, map_mean, map_std)
            ds_te = SemiSynthDataset(inspire, te_idx, scaler, t_te, y_te, tau_te, map_mean, map_std)

            set_seed(seed)
            tr_loader = DataLoader(ds_tr, batch_size=512, shuffle=True, num_workers=2, drop_last=True)
            te_loader = DataLoader(ds_te, batch_size=1024, shuffle=False, num_workers=2)
            model = SubspaceDRMedPPLA(d_model=64, K=6, r=24).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)

            for _ in range(12):
                model.train()
                for batch in tr_loader:
                    (hist, miss, load, phase, preop, preop_miss, act, t, y_norm, y_raw, y_mask, _) = [b.to(device) for b in batch]
                    opt.zero_grad(set_to_none=True)
                    loss = model.forward_loss(hist, miss, load, phase, preop, preop_miss, act, t, y_norm, y_mask)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

            model.eval()
            taus = []
            for batch in te_loader:
                (hist, miss, load, phase, preop, preop_miss, *_) = [b.to(device) for b in batch]
                taus.append(model.predict_tau(hist, miss, load, phase, preop, preop_miss, map_std).cpu().numpy())
            tau_hat = np.concatenate(taus, axis=0)
            pehe = float(np.sqrt(np.mean((tau_hat - tau_te) ** 2)))
            ate_err = float(np.abs(tau_hat.mean(axis=0) - tau_te.mean(axis=0)).mean())
            res[f"gamma_{gamma}"].append({"sqrt_pehe": pehe, "ate_mae": ate_err})
            print(f"[Subspace-DR Med-PPLA | gamma={gamma} | s={seed}] sqrt_PEHE={pehe:.3f}, ATE_MAE={ate_err:.3f}")

    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved to", out_path)


if __name__ == "__main__":
    main()
