import os
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import lightgbm as lgb

from exp1_main_5fold import set_seed, Standardizer, load_center_npz, StrictCausalEncoders, GradReverse


def generate_semisynthetic_pkpd(inspire, idx, gamma=2.0, seed=42):
    """
    Clinically grounded semi-synthetic vasopressor PK-PD benchmark built on REAL INSPIRE patient trajectories:
    - Preserves 100% real physiological dynamics, missingness, noise, and comorbidities.
    - Injects known heterogeneous pharmacological MAP response tau*(X) across +5, +10, +15 min:
        * Elderly / high-ASA / vasoplegic (low MAP, high SI) -> strong pressor sensitivity
        * Severe bradycardia / low preload -> blunted response
        * Nonlinear interaction between baseline MAP, Shock Index (SI), Age, ASA, and Lactate (LAC)
    - Simulates strong confounding by indication T ~ Bernoulli(sigmoid(gamma * conf_score - bias)),
      where physicians treat patients with falling MAP / high SI much more frequently.
    """
    rng = np.random.default_rng(seed)
    hist = inspire["history"][idx]  # (N, 16, 40): 0=MAP, 3=HR, 8=SI, 10=LAC, 16=MAP_slope
    preop = inspire["preop"][idx]   # (N, 16): 0=Age, 3=ASA
    fmap_base = inspire["future_map"][idx].astype(np.float32)  # (N, 3)

    cur_map = np.clip(hist[:, -1, 0], 40.0, 130.0)
    cur_hr = np.clip(hist[:, -1, 3], 35.0, 140.0)
    cur_si = np.clip(hist[:, -1, 8], 0.2, 2.0)
    cur_lac = np.clip(hist[:, -1, 10], 0.3, 10.0)
    map_slope = np.clip(hist[:, -1, 16], -10.0, 10.0)
    age = np.clip(preop[:, 0], 18.0, 95.0)
    asa = np.clip(preop[:, 3], 1.0, 5.0)

    # True heterogeneous pharmacological sensitivity (mmHg at peak +5/+10m, decaying at +15m)
    # Standardized physiological drivers
    z_age = (age - 61.0) / 15.0
    z_asa = (asa - 2.7) / 0.7
    z_map = (70.0 - cur_map) / 12.0       # lower MAP -> stronger pressor gain
    z_si = (cur_si - 0.65) / 0.25         # vasoplegia / shock index
    z_hr = (cur_hr - 65.0) / 15.0         # bradycardia blunts response
    z_lac = (cur_lac - 1.5) / 1.5         # acidosis blunts alpha-1 receptor sensitivity!

    # Smooth nonlinear CATE in mmHg (clinically realistic range: +2 to +14 mmHg)
    base_eff = (
        6.5
        + 2.2 * np.tanh(0.8 * z_map + 0.5 * z_si)
        + 1.6 * np.tanh(0.7 * z_age + 0.6 * z_asa)
        - 1.8 * np.tanh(0.8 * z_lac)          # lactic acidosis -> catecholamine resistance!
        + 1.2 * np.tanh(0.6 * z_hr) * np.tanh(0.5 * z_map)
    )
    # PK-PD temporal profile across [+5m, +10m, +15m]: peaks at +5m/+10m, wanes by +15m
    tau_true = np.stack([
        base_eff * 1.00,
        base_eff * 0.85 + 0.6 * np.tanh(z_age),
        base_eff * 0.55 - 0.5 * np.tanh(z_lac),
    ], axis=1).astype(np.float32)  # (N, 3)

    # Strong confounding by indication: doctors treat falling MAP & high SI & high ASA
    conf_raw = 0.9 * z_map - 0.5 * (map_slope / 2.0) + 0.6 * z_si + 0.3 * z_asa
    conf_z = (conf_raw - conf_raw.mean()) / (conf_raw.std() + 1e-6)
    e_true = 1.0 / (1.0 + np.exp(-(gamma * conf_z - 1.1)))  # ~25-30% treated overall
    t_sim = (rng.uniform(size=len(idx)) < e_true).astype(np.float32)

    # Potential outcomes Y(0) = real future MAP + small noise, Y(1) = Y(0) + tau_true
    y0 = fmap_base
    y1 = fmap_base + tau_true
    y_obs = np.where(t_sim[:, None] > 0.5, y1, y0).astype(np.float32)
    return t_sim, y_obs, tau_true, e_true.astype(np.float32)


class SemiSynthDataset(Dataset):
    def __init__(self, inspire, idx, scaler, t_sim, y_obs, tau_true, map_mean, map_std):
        self.hist = scaler.transform_history(inspire["history"][idx], inspire["missing_mask"][idx])
        self.miss = inspire["missing_mask"][idx].astype(np.float32)
        ld = inspire["load"][idx].astype(np.float32).copy()
        ld[:, -1, :] = 0.0
        self.load = ld
        self.phase = np.clip(inspire["phase"][idx].astype(np.int64) - 1, 0, 2)
        self.preop = scaler.transform_preop(inspire["preop"][idx], inspire["preop_mask"][idx])
        self.preop_miss = inspire["preop_mask"][idx].astype(np.float32)
        self.t = t_sim.astype(np.float32)
        self.y_raw = y_obs.astype(np.float32)
        self.y_norm = ((y_obs - map_mean) / map_std).astype(np.float32)
        self.y_mask = inspire["future_map_observed"][idx].astype(np.float32)
        self.tau_true = tau_true.astype(np.float32)

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        act = np.array([self.t[i], 0.0, 0.0], dtype=np.float32)
        return (
            self.hist[i], self.miss[i], self.load[i], self.phase[i],
            self.preop[i], self.preop_miss[i], act, self.t[i],
            self.y_norm[i], self.y_raw[i], self.y_mask[i], self.tau_true[i]
        )


# ==============================================================================
# Causal Baselines & Causal-MedPPLA for PEHE Benchmark
# ==============================================================================
class SLearnerNet(nn.Module):
    def __init__(self, mode="gru", d_model=64, K=6):
        super().__init__()
        self.mode = mode
        self.enc = StrictCausalEncoders(d_model=d_model)
        if mode == "gru":
            self.net = nn.Sequential(
                nn.Linear(d_model * 3 + d_model // 2, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
                nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 3)
            )
        elif mode == "moe":
            self.K = K
            self.router = nn.Linear(d_model, K)
            self.experts = nn.ModuleList([
                nn.Sequential(nn.Linear(d_model * 2 + d_model // 2, d_model), nn.GELU(), nn.Linear(d_model, 3))
                for _ in range(K)
            ])
        elif mode == "crn":
            self.bal = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.adv = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1))
            self.y0_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3))
            self.y1_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3))
        elif mode == "dragonnet":
            self.phi = nn.Sequential(nn.Linear(d_model * 3, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model), nn.GELU())
            self.prop = nn.Linear(d_model, 1)
            self.y0_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3))
            self.y1_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3))
            self.eps_treg = nn.Parameter(torch.zeros(3))

    def forward_loss(self, hist, miss, load, phase, preop, preop_miss, act, t, y_norm, y_mask):
        z_t, d_fast, r_slow, a_emb = self.enc(hist, miss, load, phase, preop, preop_miss, act)
        if self.mode == "gru":
            pred = self.net(torch.cat([z_t, d_fast, r_slow, a_emb], dim=-1))
            return (((pred - y_norm) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
        elif self.mode == "moe":
            pi = F.softmax(self.router(r_slow), dim=-1)
            x = torch.cat([z_t, d_fast, a_emb], dim=-1)
            pred = (pi.unsqueeze(-1) * torch.stack([e(x) for e in self.experts], dim=1)).sum(dim=1)
            return (((pred - y_norm) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
        elif self.mode == "crn":
            phi = self.bal(torch.cat([z_t, d_fast, r_slow], dim=-1))
            adv_l = F.binary_cross_entropy_with_logits(self.adv(GradReverse.apply(phi, 0.3)).squeeze(-1), t)
            y0, y1 = self.y0_head(phi), self.y1_head(phi)
            pred = torch.where(t.unsqueeze(-1) > 0.5, y1, y0)
            mse = (((pred - y_norm) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
            return mse + 0.2 * adv_l
        elif self.mode == "dragonnet":
            phi = self.phi(torch.cat([z_t, d_fast, r_slow], dim=-1))
            p_lg = self.prop(phi).squeeze(-1)
            e = torch.sigmoid(p_lg).clamp(0.02, 0.98)
            y0, y1 = self.y0_head(phi), self.y1_head(phi)
            pred = torch.where(t.unsqueeze(-1) > 0.5, y1, y0)
            mse = (((pred - y_norm) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
            prop_l = F.binary_cross_entropy_with_logits(p_lg, t)
            # Targeted regularization (Shi et al., NeurIPS 2019)
            h_clever = (t / e - (1.0 - t) / (1.0 - e)).unsqueeze(-1)
            pred_tilde = pred + self.eps_treg.unsqueeze(0) * h_clever
            treg = (((pred_tilde - y_norm) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
            return mse + 0.5 * prop_l + 0.5 * treg

    @torch.no_grad()
    def predict_tau(self, hist, miss, load, phase, preop, preop_miss, map_std):
        B = hist.size(0)
        a0 = torch.zeros(B, 3, device=hist.device)
        a1 = torch.zeros(B, 3, device=hist.device)
        a1[:, 0] = 1.0
        if self.mode in ("gru", "moe"):
            z0, d0, r0, ae0 = self.enc(hist, miss, load, phase, preop, preop_miss, a0)
            z1, d1, r1, ae1 = self.enc(hist, miss, load, phase, preop, preop_miss, a1)
            if self.mode == "gru":
                p0 = self.net(torch.cat([z0, d0, r0, ae0], dim=-1))
                p1 = self.net(torch.cat([z1, d1, r1, ae1], dim=-1))
            else:
                pi = F.softmax(self.router(r0), dim=-1)
                p0 = (pi.unsqueeze(-1) * torch.stack([e(torch.cat([z0, d0, ae0], dim=-1)) for e in self.experts], dim=1)).sum(dim=1)
                p1 = (pi.unsqueeze(-1) * torch.stack([e(torch.cat([z1, d1, ae1], dim=-1)) for e in self.experts], dim=1)).sum(dim=1)
        else:
            z0, d0, r0, _ = self.enc(hist, miss, load, phase, preop, preop_miss, a0)
            phi = self.bal(torch.cat([z0, d0, r0], dim=-1)) if self.mode == "crn" else self.phi(torch.cat([z0, d0, r0], dim=-1))
            p0, p1 = self.y0_head(phi), self.y1_head(phi)
        return (p1 - p0) * map_std


class MedPPLACATE(nn.Module):
    """Causal-MedPPLA Subspace R-Learner for Semi-Synthetic PEHE Benchmark."""
    def __init__(self, d_model=64, K=6, r=24):
        super().__init__()
        self.enc = StrictCausalEncoders(d_model=d_model)
        self.K, self.r, self.d_model = K, r, d_model
        self.router = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, K))
        self.U_raw = nn.Parameter(torch.randn(K, d_model, r) * (1.0 / math.sqrt(d_model)))
        self.c_k = nn.Parameter(torch.zeros(K, d_model))

        self.prop_head = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.m_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 3)
        )
        # Subspace-projected CATE tau_k(q_{k,t}, d_fast, r_slow)
        self.cate_W1 = nn.Parameter(torch.randn(K, r + d_model, r) * (1.0 / math.sqrt(r + d_model)))
        self.cate_b1 = nn.Parameter(torch.zeros(K, r))
        self.cate_W2 = nn.Parameter(torch.randn(K, r, 3) * (0.1 / math.sqrt(r)))
        self.cate_b2 = nn.Parameter(torch.zeros(K, 3))

    def get_U(self):
        Q, _ = torch.linalg.qr(self.U_raw.float())
        return Q.to(self.U_raw.dtype)

    def _forward_core(self, hist, miss, load, phase, preop, preop_miss, act):
        z_t, d_fast, r_slow, _ = self.enc(hist, miss, load, phase, preop, preop_miss, act)
        pi = F.softmax(self.router(r_slow), dim=-1)
        U = self.get_U()
        q_t = torch.einsum("bkd,kdr->bkr", z_t.unsqueeze(1) - self.c_k.unsqueeze(0), U)
        d_exp = d_fast.unsqueeze(1).expand(-1, self.K, -1)
        h_c = F.gelu(torch.einsum("bki,kij->bkj", torch.cat([q_t, d_exp], dim=-1), self.cate_W1) + self.cate_b1.unsqueeze(0))
        tau_k = torch.einsum("bki,kij->bkj", h_c, self.cate_W2) + self.cate_b2.unsqueeze(0)
        tau = torch.einsum("bk,bkh->bh", pi, tau_k)
        x_all = torch.cat([z_t, d_fast, r_slow], dim=-1)
        prop_lg = self.prop_head(x_all).squeeze(-1)
        m_hat = self.m_head(x_all)
        # Subspace diversity & balance
        gram = torch.einsum("kdr,lds->klrs", U, U)
        r_div = ((gram ** 2).sum(dim=(-1, -2)) * (1.0 - torch.eye(self.K, device=z_t.device))).sum() / (self.K * (self.K - 1) * self.r)
        pi_bar = pi.mean(dim=0)
        r_bal = (pi_bar * torch.log(pi_bar * self.K + 1e-8)).sum()
        return prop_lg, m_hat, tau, 0.05 * r_div + 0.05 * r_bal

    def forward_loss(self, hist, miss, load, phase, preop, preop_miss, act, t, y_norm, y_mask):
        prop_lg, m_hat, tau, reg = self._forward_core(hist, miss, load, phase, preop, preop_miss, act)
        e_hat = torch.sigmoid(prop_lg).clamp(0.02, 0.98)
        loss_prop = F.binary_cross_entropy_with_logits(prop_lg, t)
        loss_m = (((m_hat - y_norm) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
        # Robinson R-Loss (orthogonalized!)
        t_res = (t - e_hat.detach()).unsqueeze(-1)
        y_res = y_norm - m_hat.detach()
        loss_r = (((y_res - t_res * tau) ** 2) * y_mask).sum() / y_mask.sum().clamp(min=1.0)
        return loss_m + 0.5 * loss_prop + 3.0 * loss_r + reg

    @torch.no_grad()
    def predict_tau(self, hist, miss, load, phase, preop, preop_miss, map_std):
        B = hist.size(0)
        act = torch.zeros(B, 3, device=hist.device)
        _, _, tau, _ = self._forward_core(hist, miss, load, phase, preop, preop_miss, act)
        return tau * map_std


def run_tlearner_lgb(ds_tr, ds_te, seed=42):
    def feats(ds):
        return np.concatenate([ds.hist[:, -1, :], ds.hist.mean(1), ds.preop, ds.phase[:, None]], axis=1)
    X_tr, X_te = feats(ds_tr), feats(ds_te)
    t0 = ds_tr.t < 0.5
    t1 = ds_tr.t > 0.5
    taus = []
    for h in range(3):
        m0 = t0 & (ds_tr.y_mask[:, h] > 0.5)
        m1 = t1 & (ds_tr.y_mask[:, h] > 0.5)
        r0 = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=8, verbose=-1)
        r1 = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=8, verbose=-1)
        r0.fit(X_tr[m0], ds_tr.y_raw[m0, h])
        r1.fit(X_tr[m1], ds_tr.y_raw[m1, h])
        taus.append(r1.predict(X_te) - r0.predict(X_te))
    tau_hat = np.stack(taus, axis=1)
    pehe = float(np.sqrt(np.mean((tau_hat - ds_te.tau_true) ** 2)))
    ate_err = float(np.abs(tau_hat.mean(axis=0) - ds_te.tau_true.mean(axis=0)).mean())
    return {"sqrt_pehe": pehe, "ate_mae": ate_err}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/cache_v2")
    parser.add_argument("--out_dir", type=str, default="./results_summary")
    parser.add_argument("--device", type=str, default="cuda:1")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    inspire = load_center_npz(os.path.join(args.data_dir, "INSPIRE.npz"))
    folds = inspire["fold"]
    tr_idx = np.where(np.isin(folds, [0, 1, 2]))[0]
    te_idx = np.where(folds == 4)[0]

    scaler = Standardizer().fit(
        inspire["history"][tr_idx], inspire["missing_mask"][tr_idx],
        inspire["preop"][tr_idx], inspire["preop_mask"][tr_idx],
    )
    map_vals = inspire["future_map"][tr_idx][inspire["future_map_observed"][tr_idx]]
    map_mean, map_std = float(map_vals.mean()), float(map_vals.std())

    results = {}
    for gamma in [1.0, 2.0, 3.0]:
        results[f"gamma_{gamma}"] = {}
        for mname in ["lgb_tlearner", "gru_slearner", "moe_slearner", "crn_causal", "dragonnet", "causal_medppla"]:
            results[f"gamma_{gamma}"][mname] = []

        for seed in [42, 43, 44]:
            t_tr, y_tr, tau_tr, _ = generate_semisynthetic_pkpd(inspire, tr_idx, gamma=gamma, seed=seed)
            t_te, y_te, tau_te, _ = generate_semisynthetic_pkpd(inspire, te_idx, gamma=gamma, seed=seed + 100)
            ds_tr = SemiSynthDataset(inspire, tr_idx, scaler, t_tr, y_tr, tau_tr, map_mean, map_std)
            ds_te = SemiSynthDataset(inspire, te_idx, scaler, t_te, y_te, tau_te, map_mean, map_std)

            # 1. LightGBM T-Learner
            lgb_r = run_tlearner_lgb(ds_tr, ds_te, seed=seed)
            results[f"gamma_{gamma}"]["lgb_tlearner"].append(lgb_r)

            # 2. Neural causal models
            te_loader = DataLoader(ds_te, batch_size=1024, shuffle=False, num_workers=2)
            for mname in ["gru_slearner", "moe_slearner", "crn_causal", "dragonnet", "causal_medppla"]:
                set_seed(seed)
                tr_loader = DataLoader(ds_tr, batch_size=512, shuffle=True, num_workers=2, drop_last=True)
                if mname == "gru_slearner":
                    model = SLearnerNet("gru").to(device)
                elif mname == "moe_slearner":
                    model = SLearnerNet("moe").to(device)
                elif mname == "crn_causal":
                    model = SLearnerNet("crn").to(device)
                elif mname == "dragonnet":
                    model = SLearnerNet("dragonnet").to(device)
                else:
                    model = MedPPLACATE(d_model=64, K=6, r=24).to(device)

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
                taus_pred = []
                for batch in te_loader:
                    (hist, miss, load, phase, preop, preop_miss, *_) = [b.to(device) for b in batch]
                    taus_pred.append(model.predict_tau(hist, miss, load, phase, preop, preop_miss, map_std).cpu().numpy())
                tau_hat = np.concatenate(taus_pred, axis=0)
                pehe = float(np.sqrt(np.mean((tau_hat - tau_te) ** 2)))
                ate_err = float(np.abs(tau_hat.mean(axis=0) - tau_te.mean(axis=0)).mean())
                results[f"gamma_{gamma}"][mname].append({"sqrt_pehe": pehe, "ate_mae": ate_err})

            print(f"[gamma={gamma} | s={seed}] " + " | ".join(
                f"{m}:{results[f'gamma_{gamma}'][m][-1]['sqrt_pehe']:.3f}"
                for m in ["lgb_tlearner", "gru_slearner", "moe_slearner", "crn_causal", "dragonnet", "causal_medppla"]
            ))
            with open(os.path.join(args.out_dir, "exp2_pehe_results.json"), "w") as f:
                json.dump(results, f, indent=2)

    print("Semi-synthetic PEHE completed!")


if __name__ == "__main__":
    main()
