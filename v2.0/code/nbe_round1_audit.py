import os
import copy
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import lightgbm as lgb


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# Leak-Free Calibration & Patient-Clustered Bootstrap 95% CI
# ==============================================================================
def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def fit_platt_temp(logits, y_true):
    lg_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y_true, dtype=torch.float32)
    a = torch.ones(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * lg_t + b, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(a.detach().item()), float(b.detach().item())


def patient_equal_and_bootstrap(per_win_err, per_win_cnt, subject_ids, n_boot=500, seed=42):
    """
    Aggregate errors strictly within each patient first (equal patient weight),
    and compute patient-clustered bootstrap 95% CI.
    """
    uniq_s, inv = np.unique(subject_ids, return_inverse=True)
    n_pat = len(uniq_s)
    pat_err = np.bincount(inv, weights=per_win_err, minlength=n_pat)
    pat_cnt = np.bincount(inv, weights=per_win_cnt, minlength=n_pat)
    valid = pat_cnt > 0
    pat_vals = pat_err[valid] / pat_cnt[valid]
    point = float(pat_vals.mean())
    if n_boot <= 0 or len(pat_vals) < 10:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pat_vals), size=(n_boot, len(pat_vals)))
    boot_means = pat_vals[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return point, float(lo), float(hi)


# ==============================================================================
# Data Loading (Strictly Pre-Treatment: NO action, load[:, -1, :] = 0)
# ==============================================================================
class Standardizer:
    def __init__(self):
        self.hist_mean = None
        self.hist_std = None
        self.preop_mean = None
        self.preop_std = None

    def fit(self, history, missing_mask, preop, preop_mask):
        obs = ~missing_mask
        h_sum = np.where(obs, history, 0.0).sum(axis=(0, 1))
        h_cnt = np.maximum(obs.sum(axis=(0, 1)), 1.0)
        self.hist_mean = (h_sum / h_cnt).astype(np.float32)
        h_sq = np.where(obs, (history - self.hist_mean) ** 2, 0.0).sum(axis=(0, 1))
        self.hist_std = np.sqrt(np.maximum(h_sq / h_cnt, 1e-4)).astype(np.float32)

        p_obs = ~preop_mask
        p_sum = np.where(p_obs, preop, 0.0).sum(axis=0)
        p_cnt = np.maximum(p_obs.sum(axis=0), 1.0)
        self.preop_mean = (p_sum / p_cnt).astype(np.float32)
        p_sq = np.where(p_obs, (preop - self.preop_mean) ** 2, 0.0).sum(axis=0)
        self.preop_std = np.sqrt(np.maximum(p_sq / p_cnt, 1e-4)).astype(np.float32)
        return self

    def transform_history(self, history, missing_mask):
        x = (history - self.hist_mean) / self.hist_std
        x = np.clip(x, -8.0, 8.0)
        return np.where(missing_mask, 0.0, x).astype(np.float32)

    def transform_preop(self, preop, preop_mask):
        p = (preop - self.preop_mean) / self.preop_std
        p = np.clip(p, -8.0, 8.0)
        return np.where(preop_mask, 0.0, p).astype(np.float32)


def load_center_whole_patients(path, split_filter=None, max_patients=None, seed=42):
    """Load npz preserving WHOLE patients (never splits a patient across windows)."""
    d = np.load(path, allow_pickle=True)
    keys = [
        "history", "missing_mask", "load", "phase", "preop", "preop_mask",
        "future_obs", "future_obs_mask", "future_map", "future_map_observed",
        "labels", "eligible", "causal_y_ioh", "causal_eligible_ioh",
        "op_id", "subject_id", "fold", "split"
    ]
    N = d["history"].shape[0]
    if split_filter is not None:
        mask = (d["split"] == split_filter)
        idx = np.where(mask)[0]
    else:
        idx = np.arange(N)

    if max_patients is not None:
        sids = d["subject_id"][idx]
        uniq_s = np.unique(sids)
        if len(uniq_s) > max_patients:
            rng = np.random.default_rng(seed)
            chosen_s = set(rng.choice(uniq_s, size=max_patients, replace=False).tolist())
            keep = np.array([s in chosen_s for s in sids], dtype=bool)
            idx = idx[keep]

    return {k: d[k][idx] for k in keys if k in d.files}


class PreTreatmentDataset(Dataset):
    """Strictly pre-treatment clinical dataset: NO action input, load[:, -1, :] = 0."""
    def __init__(self, data_dict, indices, scaler: Standardizer, map_mean=69.5, map_std=12.0):
        idx = indices
        self.hist = scaler.transform_history(data_dict["history"][idx], data_dict["missing_mask"][idx])
        self.miss = data_dict["missing_mask"][idx].astype(np.float32)
        ld = data_dict["load"][idx].astype(np.float32).copy()
        ld[:, -1, :] = 0.0  # strictly lagged medication history (t-15..t-1)
        self.load = ld
        self.phase = np.clip(data_dict["phase"][idx].astype(np.int64) - 1, 0, 2)
        self.preop = scaler.transform_preop(data_dict["preop"][idx], data_dict["preop_mask"][idx])
        self.preop_miss = data_dict["preop_mask"][idx].astype(np.float32)

        self.future_obs = data_dict["future_obs"][idx].astype(np.float32)
        self.future_obs_mask = data_dict["future_obs_mask"][idx].astype(np.float32)
        self.future_map = data_dict["future_map"][idx].astype(np.float32)
        self.future_map_norm = ((self.future_map - map_mean) / map_std).astype(np.float32)
        self.future_map_obs = data_dict["future_map_observed"][idx].astype(np.float32)

        self.labels = data_dict["labels"][idx].astype(np.float32)
        self.eligible = data_dict["eligible"][idx].astype(np.float32)
        self.causal_y = data_dict["causal_y_ioh"][idx].astype(np.float32)
        self.causal_elig = data_dict["causal_eligible_ioh"][idx].astype(np.float32)

        self.subject_id = data_dict["subject_id"][idx]
        self.op_id = data_dict["op_id"][idx]
        # Raw MAP for naive Last-Value & 5-min Mean baselines
        self.raw_map_hist = data_dict["history"][idx, :, 0].astype(np.float32)

    def __len__(self):
        return self.hist.shape[0]

    def __getitem__(self, i):
        return (
            self.hist[i], self.miss[i], self.load[i], self.phase[i],
            self.preop[i], self.preop_miss[i],
            self.future_obs[i], self.future_obs_mask[i],
            self.future_map_norm[i], self.future_map[i], self.future_map_obs[i],
            self.labels[i], self.eligible[i], self.causal_y[i], self.causal_elig[i],
        )


def eval_naive_baselines(ds: PreTreatmentDataset):
    """Evaluate Last-Value and 5-min Mean MAP baselines (window & patient-equal)."""
    last_map = np.repeat(ds.raw_map_hist[:, -1:], 3, axis=1)
    mean5_map = np.repeat(ds.raw_map_hist[:, -5:].mean(axis=1, keepdims=True), 3, axis=1)
    obs = ds.future_map_obs
    out = {}
    for name, pred in [("last_value", last_map), ("mean_5min", mean5_map)]:
        abs_err = (np.abs(pred - ds.future_map) * obs).sum(axis=1)
        cnt = obs.sum(axis=1)
        win_mae = float(abs_err.sum() / max(cnt.sum(), 1.0))
        pat_mae, lo, hi = patient_equal_and_bootstrap(abs_err, cnt, ds.subject_id, n_boot=500)
        out[name] = {"map_mae_win": win_mae, "map_mae_pat": pat_mae, "map_mae_pat_ci": [lo, hi]}
    return out


# ==============================================================================
# Strictly No-Action Models (Identical Pre-Treatment Inputs Across All Models!)
# ==============================================================================
class LoRALinear(nn.Module):
    def __init__(self, in_f, out_f, r=8):
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.lora_A = nn.Parameter(torch.randn(in_f, r) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(r, out_f))
        self.scale = 1.0 / r

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scale


class NoActionEncoders(nn.Module):
    def __init__(self, d_hist=40, d_preop=16, d_model=64, use_transformer=False, route_mode="full"):
        super().__init__()
        self.use_transformer = use_transformer
        self.route_mode = route_mode  # "full", "preop_only", "phase_only"
        self.phase_emb = nn.Embedding(3, 8)
        self.state_enc = nn.Sequential(
            nn.Linear(d_hist * 2 + 8, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model),
        )
        if use_transformer:
            self.seq_in_proj = nn.Linear(d_hist * 2 + 2, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True
            )
            self.fast_tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        else:
            self.fast_gru = nn.GRU(input_size=d_hist * 2 + 2, hidden_size=d_model, num_layers=1, batch_first=True)
        self.fast_norm = nn.LayerNorm(d_model)

        if route_mode == "preop_only":
            slow_dim = d_preop * 2
        elif route_mode == "phase_only":
            slow_dim = 8
        else:
            slow_dim = d_preop * 2 + d_hist + 8

        self.slow_enc = nn.Sequential(
            nn.Linear(slow_dim, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model),
        )

    def forward(self, hist, miss, load, phase, preop, preop_miss):
        p_emb = self.phase_emb(phase)
        seq_in = torch.cat([hist, miss, load], dim=-1)
        z_t = self.state_enc(torch.cat([hist[:, -1, :], miss[:, -1, :], p_emb], dim=-1))
        if self.use_transformer:
            d_fast = self.fast_norm(self.fast_tr(self.seq_in_proj(seq_in) + self.pos_emb)[:, -1, :])
        else:
            _, h_n = self.fast_gru(seq_in)
            d_fast = self.fast_norm(h_n.squeeze(0))

        if self.route_mode == "preop_only":
            slow_in = torch.cat([preop, preop_miss], dim=-1)
        elif self.route_mode == "phase_only":
            slow_in = p_emb
        else:
            early_base = hist[:, :4, :].mean(dim=1)
            slow_in = torch.cat([preop, preop_miss, early_base, p_emb], dim=-1)
        r_slow = self.slow_enc(slow_in)
        return z_t, d_fast, r_slow


class FlatLoRANoAction(nn.Module):
    def __init__(self, d_model=64, n_horizons=3, d_fobs=12, use_transformer=False, lora_r=8):
        super().__init__()
        self.enc = NoActionEncoders(d_model=d_model, use_transformer=use_transformer)
        in_dim = d_model * 3
        self.fc1 = LoRALinear(in_dim, d_model * 2, r=lora_r)
        self.ln1 = nn.LayerNorm(d_model * 2)
        self.fc2 = LoRALinear(d_model * 2, d_model * 2, r=lora_r)
        self.ln2 = nn.LayerNorm(d_model * 2)
        self.drop = nn.Dropout(0.1)
        self.fobs_head = nn.Linear(d_model * 2, n_horizons * d_fobs)
        self.fmap_head = nn.Linear(d_model * 2, n_horizons)
        self.risk_head = nn.Linear(d_model * 2, 2)
        self.n_horizons = n_horizons
        self.d_fobs = d_fobs

    def get_adapt_params(self, mode):
        heads = [*self.fobs_head.parameters(), *self.fmap_head.parameters(), *self.risk_head.parameters()]
        if mode == "head_only":
            return heads
        elif mode == "peft":
            return [self.fc1.lora_A, self.fc1.lora_B, self.fc2.lora_A, self.fc2.lora_B] + heads
        else:
            return list(self.parameters())

    def forward(self, hist, miss, load, phase, preop, preop_miss):
        z_t, d_fast, r_slow = self.enc(hist, miss, load, phase, preop, preop_miss)
        h = self.drop(F.gelu(self.ln1(self.fc1(torch.cat([z_t, d_fast, r_slow], dim=-1)))))
        h = F.gelu(self.ln2(self.fc2(h)))
        return {
            "fobs": self.fobs_head(h).view(-1, self.n_horizons, self.d_fobs),
            "fmap": self.fmap_head(h),
            "logits": self.risk_head(h),
            "reg_loss": torch.tensor(0.0, device=z_t.device),
            "pi": None,
        }


class GenericMoENoAction(nn.Module):
    def __init__(self, d_model=64, K=6, n_horizons=3, d_fobs=12):
        super().__init__()
        self.enc = NoActionEncoders(d_model=d_model)
        self.K, self.n_horizons, self.d_fobs = K, n_horizons, d_fobs
        self.router = nn.Linear(d_model, K)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(),
                          nn.Linear(d_model, d_model), nn.GELU())
            for _ in range(K)
        ])
        self.fobs_head = nn.Linear(d_model, n_horizons * d_fobs)
        self.fmap_head = nn.Linear(d_model, n_horizons)
        self.risk_head = nn.Linear(d_model, 2)

    def get_adapt_params(self, mode):
        heads = [*self.fobs_head.parameters(), *self.fmap_head.parameters(), *self.risk_head.parameters()]
        if mode == "head_only":
            return heads
        elif mode == "peft":
            return [*self.router.parameters()] + heads
        else:
            return list(self.parameters())

    def forward(self, hist, miss, load, phase, preop, preop_miss):
        z_t, d_fast, r_slow = self.enc(hist, miss, load, phase, preop, preop_miss)
        pi = F.softmax(self.router(r_slow), dim=-1)
        x = torch.cat([z_t, d_fast], dim=-1)
        h = (pi.unsqueeze(-1) * torch.stack([e(x) for e in self.experts], dim=1)).sum(dim=1)
        pi_bar = pi.mean(dim=0)
        bal = (pi_bar * torch.log(pi_bar * self.K + 1e-8)).sum()
        return {
            "fobs": self.fobs_head(h).view(-1, self.n_horizons, self.d_fobs),
            "fmap": self.fmap_head(h),
            "logits": self.risk_head(h),
            "reg_loss": 0.05 * bal,
            "pi": pi,
        }


class MedPPLANoAction(nn.Module):
    """
    Strictly pre-treatment MedPPLA supporting:
    - route_mode: 'full', 'preop_only', 'phase_only'
    - freeze_random_qr: if True, fixes U_k to random orthonormal QR bases (geometric control!)
    - Adaptation modes: 'head_only', 'subspace_only', 'subspace_head', 'full'
    """
    def __init__(self, d_model=64, K=6, r=24, n_horizons=3, d_fobs=12, eps=2.0,
                 route_mode="full", freeze_random_qr=False,
                 lam_div=0.05, lam_bal=0.05, lam_rec=0.05):
        super().__init__()
        self.enc = NoActionEncoders(d_model=d_model, route_mode=route_mode)
        self.d_model, self.K, self.r = d_model, K, r
        self.n_horizons, self.d_fobs, self.eps = n_horizons, d_fobs, eps
        self.freeze_random_qr = freeze_random_qr
        self.lam_div, self.lam_bal, self.lam_rec = lam_div, lam_bal, lam_rec

        self.pop_dyn = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
            nn.Linear(d_model * 2, n_horizons * d_model),
        )
        self.pop_risk = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(d_model * 2, 2),
        )

        self.router = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, K))
        U_init = torch.randn(K, d_model, r) * (1.0 / math.sqrt(d_model))
        if freeze_random_qr:
            Q_init, _ = torch.linalg.qr(U_init)
            self.register_buffer("U_fixed", Q_init)
            self.U_raw = None
        else:
            self.U_raw = nn.Parameter(U_init)
        self.c_k = nn.Parameter(torch.zeros(K, d_model))

        self.sub_W1 = nn.Parameter(torch.randn(K, r + d_model, r * 2) * (1.0 / math.sqrt(r + d_model)))
        self.sub_b1 = nn.Parameter(torch.zeros(K, r * 2))
        self.sub_W2 = nn.Parameter(torch.randn(K, r * 2, n_horizons * r) * (1.0 / math.sqrt(r * 2)))
        self.sub_b2 = nn.Parameter(torch.zeros(K, n_horizons * r))

        self.fobs_dec = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_fobs))
        self.fmap_dec = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.cur_dec = nn.Linear(d_model, 40)

        self.mu_risk = nn.Parameter(torch.randn(K, 2, r) * 0.2)
        self.log_lam = nn.Parameter(torch.zeros(K, 2, r))
        self.risk_scale = nn.Parameter(torch.ones(2) * 1.2)
        self.risk_bias = nn.Parameter(torch.tensor([-2.0, -0.8]))
        self.energy_mix = nn.Parameter(torch.zeros(K, 2, r))

        self.cal_map_scale = nn.Parameter(torch.ones(1, n_horizons))
        self.cal_map_shift = nn.Parameter(torch.zeros(1, n_horizons))
        self.cal_risk_scale = nn.Parameter(torch.ones(1, 2))
        self.cal_risk_shift = nn.Parameter(torch.zeros(1, 2))

    def get_U(self):
        if self.freeze_random_qr:
            return self.U_fixed
        Q, _ = torch.linalg.qr(self.U_raw.float())
        return Q.to(self.U_raw.dtype)

    def get_adapt_params(self, mode):
        readout_heads = [*self.fobs_dec.parameters(), *self.fmap_dec.parameters(),
                         self.cal_map_scale, self.cal_map_shift, self.cal_risk_scale, self.cal_risk_shift]
        sub_params = [*self.router.parameters(), self.c_k, self.mu_risk, self.log_lam,
                      self.risk_scale, self.risk_bias, self.energy_mix,
                      self.cal_map_scale, self.cal_map_shift, self.cal_risk_scale, self.cal_risk_shift]
        if self.U_raw is not None:
            sub_params.append(self.U_raw)
        if mode == "head_only":
            return readout_heads + [*self.pop_risk[-1].parameters()]
        elif mode == "subspace_only":
            return sub_params
        elif mode == "subspace_head":
            # Deduplicate parameters cleanly
            seen, out = set(), []
            for p in sub_params + readout_heads + [*self.pop_risk[-1].parameters()]:
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
            return out
        else:
            return list(self.parameters())

    def forward(self, hist, miss, load, phase, preop, preop_miss):
        B = hist.size(0)
        z_t, d_fast, r_slow = self.enc(hist, miss, load, phase, preop, preop_miss)
        pi = F.softmax(self.router(r_slow), dim=-1)
        U = self.get_U()
        q_t = torch.einsum("bkd,kdr->bkr", z_t.unsqueeze(1) - self.c_k.unsqueeze(0), U)

        d_fast_exp = d_fast.unsqueeze(1).expand(-1, self.K, -1)
        h_sub = F.gelu(torch.einsum("bki,kij->bkj", torch.cat([q_t, d_fast_exp], dim=-1), self.sub_W1) + self.sub_b1.unsqueeze(0))
        delta_q = self.eps * torch.tanh(
            torch.einsum("bki,kij->bkj", h_sub, self.sub_W2) + self.sub_b2.unsqueeze(0)
        ).view(B, self.K, self.n_horizons, self.r)
        q_fut = q_t.unsqueeze(2) + delta_q

        z_sub = torch.einsum("bk,bkhd->bhd", pi, torch.einsum("bkhr,kdr->bkhd", q_fut, U) + self.c_k.view(1, self.K, 1, self.d_model))
        z_pop = z_t.unsqueeze(1) + self.pop_dyn(torch.cat([z_t, d_fast], dim=-1)).view(B, self.n_horizons, self.d_model)
        z_m = z_pop + 0.5 * (z_sub - z_t.unsqueeze(1))

        fobs = self.fobs_dec(z_m)
        fmap = self.fmap_dec(z_m).squeeze(-1) * self.cal_map_scale + self.cal_map_shift

        q_bar = q_fut.mean(dim=2)
        diff = q_bar.unsqueeze(2) - self.mu_risk.unsqueeze(0)
        prec = F.softplus(self.log_lam) + 0.1
        energy = (prec.unsqueeze(0) * (diff ** 2)).sum(dim=-1) / self.r
        lin_term = torch.einsum("bkr,kmr->bkm", q_bar, self.energy_mix) / math.sqrt(self.r)
        plane_score = -self.risk_scale.view(1, 1, 2) * energy + lin_term
        logits_sub = torch.logsumexp(torch.log(pi.clamp(min=1e-6)).unsqueeze(-1) + plane_score, dim=1) + self.risk_bias.view(1, 2)
        logits_pop = self.pop_risk(torch.cat([z_t, d_fast, r_slow], dim=-1))
        logits = (logits_pop + 0.5 * logits_sub) * self.cal_risk_scale + self.cal_risk_shift

        reg = torch.tensor(0.0, device=z_t.device)
        if not self.freeze_random_qr and self.K > 1:
            gram = torch.einsum("kdr,lds->klrs", U, U)
            r_div = ((gram ** 2).sum(dim=(-1, -2)) * (1.0 - torch.eye(self.K, device=z_t.device))).sum() / (self.K * (self.K - 1) * self.r)
            reg = reg + self.lam_div * r_div
        pi_bar = pi.mean(dim=0)
        r_bal = (pi_bar * torch.log(pi_bar * self.K + 1e-8)).sum()
        cur_obs = 1.0 - miss[:, -1, :]
        r_rec = (((self.cur_dec(z_t) - hist[:, -1, :]) ** 2) * cur_obs).sum() / cur_obs.sum().clamp(min=1.0)
        reg = reg + self.lam_bal * r_bal + self.lam_rec * r_rec

        return {"fobs": fobs, "fmap": fmap, "logits": logits, "reg_loss": reg, "pi": pi}


def compute_noact_loss(out, fobs, fobs_mask, fmap_norm, fmap_obs, labels, eligible, pos_weights):
    loss_fobs = (((out["fobs"] - fobs) ** 2) * fobs_mask).sum() / fobs_mask.sum().clamp(min=1.0)
    loss_fmap = (F.smooth_l1_loss(out["fmap"], fmap_norm, reduction="none") * fmap_obs).sum() / fmap_obs.sum().clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits(out["logits"], labels, pos_weight=pos_weights, reduction="none")
    loss_ioh = (bce[:, 0] * eligible[:, 0]).sum() / eligible[:, 0].sum().clamp(min=1.0)
    loss_cri = (bce[:, 1] * eligible[:, 1]).sum() / eligible[:, 1].sum().clamp(min=1.0)
    return 2.0 * loss_fobs + 1.0 * loss_fmap + 0.5 * loss_ioh + 0.5 * loss_cri + out["reg_loss"]


@torch.no_grad()
def evaluate_clean(model, loader, ds: PreTreatmentDataset, device, map_mean, map_std, platt_params, do_bootstrap=False):
    """
    100% leak-free evaluation:
    - Uses ONLY pre-fitted platt_params (NEVER fits Platt on test_loader!).
    - Reports both window-level and patient-equal-weighted metrics (+ patient-clustered bootstrap 95% CI).
    """
    model.eval()
    fobs_err_w, fobs_cnt_w = [], []
    fmap_err_w, fmap_cnt_w = [], []
    logits_all, labels_all, elig_all, cy_all, ce_all, pi_all = [], [], [], [], [], []

    for batch in loader:
        (hist, miss, load, phase, preop, preop_miss,
         fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device) for b in batch]
        out = model(hist, miss, load, phase, preop, preop_miss)

        fobs_err_w.append((((out["fobs"] - fobs) ** 2) * fobs_mask).sum(dim=(1, 2)).cpu().numpy())
        fobs_cnt_w.append(fobs_mask.sum(dim=(1, 2)).cpu().numpy())

        pred_map = out["fmap"] * map_std + map_mean
        fmap_err_w.append(((pred_map - fmap_raw).abs() * fmap_obs).sum(dim=1).cpu().numpy())
        fmap_cnt_w.append(fmap_obs.sum(dim=1).cpu().numpy())

        logits_all.append(out["logits"].cpu().numpy())
        labels_all.append(labels.cpu().numpy())
        elig_all.append(eligible.cpu().numpy())
        cy_all.append(cy.cpu().numpy())
        ce_all.append(ce.cpu().numpy())
        if out["pi"] is not None:
            pi_all.append(out["pi"].cpu().numpy())

    fobs_err = np.concatenate(fobs_err_w)
    fobs_cnt = np.concatenate(fobs_cnt_w)
    fmap_err = np.concatenate(fmap_err_w)
    fmap_cnt = np.concatenate(fmap_cnt_w)
    logits = np.concatenate(logits_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    elig = np.concatenate(elig_all, axis=0) > 0.5
    cy = np.concatenate(cy_all, axis=0)
    ce = np.concatenate(ce_all, axis=0) > 0.5

    n_boot = 500 if do_bootstrap else 0
    fobs_pat, fobs_lo, fobs_hi = patient_equal_and_bootstrap(fobs_err, fobs_cnt, ds.subject_id, n_boot=n_boot)
    fmap_pat, fmap_lo, fmap_hi = patient_equal_and_bootstrap(fmap_err, fmap_cnt, ds.subject_id, n_boot=n_boot)

    res = {
        "fobs_mse_win": float(fobs_err.sum() / max(fobs_cnt.sum(), 1.0)),
        "fobs_mse_pat": fobs_pat,
        "map_mae_win": float(fmap_err.sum() / max(fmap_cnt.sum(), 1.0)),
        "map_mae_pat": fmap_pat,
    }
    if do_bootstrap:
        res["fobs_mse_pat_ci"] = [fobs_lo, fobs_hi]
        res["map_mae_pat_ci"] = [fmap_lo, fmap_hi]

    for j, name in enumerate(["ioh", "crisis"]):
        m = elig[:, j]
        y = labels[m, j]
        lg = logits[m, j]
        a, b = platt_params[name]
        prob = 1.0 / (1.0 + np.exp(-np.clip(a * lg + b, -30, 30)))
        res[f"{name}_auroc"] = float(roc_auc_score(y, lg))  # raw logits: invariant to monotone Platt!
        res[f"{name}_auprc"] = float(average_precision_score(y, prob))
        res[f"{name}_brier"] = float(brier_score_loss(y, prob))
        res[f"{name}_ece"] = compute_ece(y, prob)

    res["causal_ioh_auroc"] = float(roc_auc_score(cy[ce], logits[ce, 0]))

    # Measure within-operation plane switching rate if pi is present
    if pi_all:
        pi = np.concatenate(pi_all, axis=0)
        grp = pi.argmax(axis=1)
        # Fraction of operations that visit >1 plane across their windows
        uniq_op, inv_op = np.unique(ds.op_id, return_inverse=True)
        switches = 0
        for oi in range(min(len(uniq_op), 1000)):
            g_op = grp[inv_op == oi]
            if len(g_op) > 1 and len(np.unique(g_op)) > 1:
                switches += 1
        res["op_plane_switch_rate"] = float(switches / max(min(len(uniq_op), 1000), 1))
    return res, logits, labels, elig


def patient_level_adapt(model, cal_ds: PreTreatmentDataset, test_loader, test_ds: PreTreatmentDataset,
                        device, pos_weights, map_mean, map_std, source_platt,
                        chosen_patients, mode, do_bootstrap=False):
    """Adapt model on exact set of independent patients; NEVER touches test labels for calibration."""
    m = copy.deepcopy(model).to(device)
    pat_set = set(chosen_patients)
    sub_idx = np.where(np.array([s in pat_set for s in cal_ds.subject_id], dtype=bool))[0]
    sub_ds = torch.utils.data.Subset(cal_ds, sub_idx)
    bs = min(256, max(32, len(sub_ds) // 4))
    cal_loader = DataLoader(sub_ds, batch_size=bs, shuffle=True)

    for p in m.parameters():
        p.requires_grad = False
    adapt_params = m.get_adapt_params(mode)
    for p in adapt_params:
        p.requires_grad = True

    lr = 2e-3 if mode != "full" else 5e-4
    epochs = 6 if len(chosen_patients) <= 32 else 4
    opt = torch.optim.AdamW(adapt_params, lr=lr, weight_decay=1e-3)

    for _ in range(epochs):
        m.train()
        for batch in cal_loader:
            (hist, miss, load, phase, preop, preop_miss,
             fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device) for b in batch]
            opt.zero_grad(set_to_none=True)
            out = m(hist, miss, load, phase, preop, preop_miss)
            loss = compute_noact_loss(out, fobs, fobs_mask, fmap_norm, fmap_obs, labels, eligible, pos_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_params, 2.0)
            opt.step()

    # Leak-free calibration: refit Platt ONLY on the adaptation patients (NEVER test_loader!)
    cal_eval_loader = DataLoader(sub_ds, batch_size=512, shuffle=False)
    m.eval()
    c_lg, c_lb, c_el = [], [], []
    with torch.no_grad():
        for batch in cal_eval_loader:
            (hist, miss, load, phase, preop, preop_miss, *rest) = [b.to(device) for b in batch]
            out = m(hist, miss, load, phase, preop, preop_miss)
            c_lg.append(out["logits"].cpu().numpy())
            c_lb.append(rest[5].cpu().numpy())
            c_el.append(rest[6].cpu().numpy())
    c_lg = np.concatenate(c_lg)
    c_lb = np.concatenate(c_lb)
    c_el = np.concatenate(c_el) > 0.5
    cal_platt = {}
    for j, name in enumerate(["ioh", "crisis"]):
        mj = c_el[:, j]
        if mj.sum() >= 20 and len(np.unique(c_lb[mj, j])) == 2:
            cal_platt[name] = fit_platt_temp(c_lg[mj, j], c_lb[mj, j])
        else:
            cal_platt[name] = source_platt[name]

    res, _, _, _ = evaluate_clean(m, test_loader, test_ds, device, map_mean, map_std, cal_platt, do_bootstrap=do_bootstrap)
    res["n_adapt_params"] = int(sum(p.numel() for p in adapt_params))
    res["n_cal_windows"] = int(len(sub_idx))
    return res


def build_lgb_noact_features(ds: PreTreatmentDataset):
    return np.concatenate([
        ds.hist[:, -1, :], ds.hist.mean(1), ds.hist.std(1),
        ds.hist[:, -1, :] - ds.hist[:, 0, :], ds.miss[:, -1, :],
        ds.load[:, :-1, :].mean(1), ds.preop, ds.preop_miss, ds.phase[:, None].astype(np.float32)
    ], axis=1)


def build_model(name):
    if name == "gru_lora":
        return FlatLoRANoAction(d_model=64, use_transformer=False, lora_r=8)
    elif name == "tr_lora":
        return FlatLoRANoAction(d_model=64, use_transformer=True, lora_r=8)
    elif name == "generic_moe":
        return GenericMoENoAction(d_model=64, K=6)
    elif name == "medppla":
        return MedPPLANoAction(d_model=64, K=6, r=24, route_mode="full", freeze_random_qr=False)
    elif name == "medppla_randqr":
        return MedPPLANoAction(d_model=64, K=6, r=24, route_mode="full", freeze_random_qr=True)
    elif name == "medppla_preop":
        return MedPPLANoAction(d_model=64, K=6, r=24, route_mode="preop_only", freeze_random_qr=False)
    elif name == "medppla_phase":
        return MedPPLANoAction(d_model=64, K=6, r=24, route_mode="phase_only", freeze_random_qr=False)
    else:
        raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/cache_v2")
    parser.add_argument("--out_dir", type=str, default="./results")
    parser.add_argument("--out_file", type=str, required=True)
    parser.add_argument("--models", type=str, nargs="+", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[{args.out_file}] Device={device}, Models={args.models}, Folds={args.folds}")

    inspire = load_center_whole_patients(os.path.join(args.data_dir, "INSPIRE.npz"))
    folds_arr = inspire["fold"]

    # Load external centers preserving WHOLE patients (AHMU all 3714, ZD all 1964, NJF 3500 whole patients)
    ext_raw_cal, ext_raw_tst = {}, {}
    for cname, max_p in [("AHMU", None), ("NJF", 3500), ("ZD", None)]:
        ext_raw_cal[cname] = load_center_whole_patients(os.path.join(args.data_dir, f"{cname}.npz"), split_filter="calibration")
        ext_raw_tst[cname] = load_center_whole_patients(os.path.join(args.data_dir, f"{cname}.npz"), split_filter="held_out_test", max_patients=max_p, seed=42)

    # Pre-generate IDENTICAL nested patient sets across all models for 100% paired fairness!
    patient_budgets = [8, 16, 32, 64, 128]
    nested_patients = {}
    for cname in ["AHMU", "NJF", "ZD"]:
        uniq_cal_p = np.unique(ext_raw_cal[cname]["subject_id"])
        nested_patients[cname] = {}
        for rep in range(3):  # 3 nested random patient draws per fold
            rng = np.random.default_rng(1000 + rep)
            perm = rng.permutation(uniq_cal_p)
            nested_patients[cname][rep] = {n_p: perm[:n_p].tolist() for n_p in patient_budgets}

    all_res = {m: [] for m in args.models}
    if "naive" in args.models:
        all_res["naive"] = {}

    for fold in args.folds:
        val_fold = (fold + 1) % 5
        tr_idx = np.where((folds_arr != fold) & (folds_arr != val_fold))[0]
        va_idx = np.where(folds_arr == val_fold)[0]
        te_idx = np.where(folds_arr == fold)[0]

        scaler = Standardizer().fit(
            inspire["history"][tr_idx], inspire["missing_mask"][tr_idx],
            inspire["preop"][tr_idx], inspire["preop_mask"][tr_idx],
        )
        map_vals = inspire["future_map"][tr_idx][inspire["future_map_observed"][tr_idx]]
        map_mean, map_std = float(map_vals.mean()), float(map_vals.std())

        pw = []
        for j in range(2):
            m = inspire["eligible"][tr_idx, j]
            pos = inspire["labels"][tr_idx, j][m].sum()
            pw.append(min(float((m.sum() - pos) / max(pos, 1.0)), 8.0))
        pos_weights = torch.tensor(pw, dtype=torch.float32, device=device)

        ds_tr = PreTreatmentDataset(inspire, tr_idx, scaler, map_mean, map_std)
        ds_va = PreTreatmentDataset(inspire, va_idx, scaler, map_mean, map_std)
        ds_te = PreTreatmentDataset(inspire, te_idx, scaler, map_mean, map_std)
        va_loader = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)
        te_loader = DataLoader(ds_te, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

        ext_cal_ds, ext_tst_ds, ext_tst_loaders = {}, {}, {}
        for cname in ["AHMU", "NJF", "ZD"]:
            ext_cal_ds[cname] = PreTreatmentDataset(ext_raw_cal[cname], np.arange(len(ext_raw_cal[cname]["phase"])), scaler, map_mean, map_std)
            ext_tst_ds[cname] = PreTreatmentDataset(ext_raw_tst[cname], np.arange(len(ext_raw_tst[cname]["phase"])), scaler, map_mean, map_std)
            ext_tst_loaders[cname] = DataLoader(ext_tst_ds[cname], batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

        if "naive" in args.models and fold == 0:
            all_res["naive"]["INSPIRE"] = eval_naive_baselines(ds_te)
            for cname in ["AHMU", "NJF", "ZD"]:
                all_res["naive"][cname] = eval_naive_baselines(ext_tst_ds[cname])
            print("[naive]", {k: round(v["last_value"]["map_mae_pat"], 3) for k, v in all_res["naive"].items()})

        for mname in args.models:
            if mname == "naive":
                continue
            seed = 42 + fold
            if mname == "lightgbm":
                # Strictly no-action LightGBM + patient-level Refit/WarmStart at 16, 64, 128 patients
                X_tr, X_va, X_te = build_lgb_noact_features(ds_tr), build_lgb_noact_features(ds_va), build_lgb_noact_features(ds_te)
                base_clfs = {}
                for j, lname in enumerate(["ioh", "crisis"]):
                    mtr, mva = ds_tr.eligible[:, j] > 0.5, ds_va.eligible[:, j] > 0.5
                    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8, random_state=seed, n_jobs=8, verbose=-1)
                    clf.fit(X_tr[mtr], ds_tr.labels[mtr, j], eval_set=[(X_va[mva], ds_va.labels[mva, j])], callbacks=[lgb.early_stopping(30, verbose=False)])
                    base_clfs[lname] = clf
                base_regs = []
                for h in range(3):
                    mtr, mva = ds_tr.future_map_obs[:, h] > 0.5, ds_va.future_map_obs[:, h] > 0.5
                    reg = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8, random_state=seed, n_jobs=8, verbose=-1)
                    reg.fit(X_tr[mtr], ds_tr.future_map[mtr, h], eval_set=[(X_va[mva], ds_va.future_map[mva, h])], callbacks=[lgb.early_stopping(30, verbose=False)])
                    base_regs.append(reg)

                def eval_lgb_ds(ds_e, X_e, clfs, regs, do_boot=False):
                    pm = np.stack([r.predict(X_e) for r in regs], axis=1)
                    obs = ds_e.future_map_obs
                    err = (np.abs(pm - ds_e.future_map) * obs).sum(1)
                    cnt = obs.sum(1)
                    pat_m, lo, hi = patient_equal_and_bootstrap(err, cnt, ds_e.subject_id, n_boot=500 if do_boot else 0)
                    out = {"map_mae_win": float(err.sum() / max(cnt.sum(), 1.0)), "map_mae_pat": pat_m}
                    if do_boot:
                        out["map_mae_pat_ci"] = [lo, hi]
                    for j, lname in enumerate(["ioh", "crisis"]):
                        mj = ds_e.eligible[:, j] > 0.5
                        p = clfs[lname].predict_proba(X_e[mj])[:, 1]
                        out[f"{lname}_auroc"] = float(roc_auc_score(ds_e.labels[mj, j], p))
                        out[f"{lname}_brier"] = float(brier_score_loss(ds_e.labels[mj, j], p))
                    return out

                te_r = eval_lgb_ds(ds_te, X_te, base_clfs, base_regs, do_boot=(fold == 0))
                ext_zs, ext_ad = {}, {}
                for cname in ["AHMU", "NJF", "ZD"]:
                    X_et = build_lgb_noact_features(ext_tst_ds[cname])
                    X_ec = build_lgb_noact_features(ext_cal_ds[cname])
                    ext_zs[cname] = eval_lgb_ds(ext_tst_ds[cname], X_et, base_clfs, base_regs, do_boot=(fold == 0))
                    ext_ad[cname] = {}
                    for n_p in [16, 64, 128]:
                        pat_set = set(nested_patients[cname][fold % 3][n_p])
                        sidx = np.where(np.array([s in pat_set for s in ext_cal_ds[cname].subject_id], dtype=bool))[0]
                        for warm in [False, True]:
                            clfs_a, regs_a = {}, []
                            for j, lname in enumerate(["ioh", "crisis"]):
                                mc = ext_cal_ds[cname].eligible[sidx, j] > 0.5
                                if len(np.unique(ext_cal_ds[cname].labels[sidx[mc], j])) < 2:
                                    clfs_a[lname] = base_clfs[lname]
                                else:
                                    c_a = lgb.LGBMClassifier(n_estimators=40 if warm else 100, learning_rate=0.05, num_leaves=15 if n_p <= 32 else 31, random_state=seed, n_jobs=8, verbose=-1)
                                    c_a.fit(X_ec[sidx[mc]], ext_cal_ds[cname].labels[sidx[mc], j], init_model=base_clfs[lname] if warm else None)
                                    clfs_a[lname] = c_a
                            for h in range(3):
                                mc = ext_cal_ds[cname].future_map_obs[sidx, h] > 0.5
                                r_a = lgb.LGBMRegressor(n_estimators=40 if warm else 100, learning_rate=0.05, num_leaves=15 if n_p <= 32 else 31, random_state=seed, n_jobs=8, verbose=-1)
                                r_a.fit(X_ec[sidx[mc]], ext_cal_ds[cname].future_map[sidx[mc], h], init_model=base_regs[h] if warm else None)
                                regs_a.append(r_a)
                            ext_ad[cname][f"{'warm' if warm else 'refit'}_{n_p}p"] = eval_lgb_ds(ext_tst_ds[cname], X_et, clfs_a, regs_a, do_boot=(fold == 0 and n_p == 128))
                all_res[mname].append({"fold": fold, "internal_test": te_r, "external_zeroshot": ext_zs, "external_adapt": ext_ad})
                print(f"[lightgbm-noact | F{fold}] INS: MAE_pat={te_r['map_mae_pat']:.3f}, IOH={te_r['ioh_auroc']:.4f}, Cri={te_r['crisis_auroc']:.4f} | EXT128_warm Cri={np.mean([ext_ad[c]['warm_128p']['crisis_auroc'] for c in ['AHMU','NJF','ZD']]):.4f}")
            else:
                set_seed(seed)
                tr_loader = DataLoader(ds_tr, batch_size=512, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
                model = build_model(mname).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
                best_score, best_state = -1e9, None
                t0 = time.time()

                for ep in range(1, args.epochs + 1):
                    model.train()
                    for batch in tr_loader:
                        (hist, miss, load, phase, preop, preop_miss,
                         fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device, non_blocking=True) for b in batch]
                        opt.zero_grad(set_to_none=True)
                        out = model(hist, miss, load, phase, preop, preop_miss)
                        loss = compute_noact_loss(out, fobs, fobs_mask, fmap_norm, fmap_obs, labels, eligible, pos_weights)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()
                    if ep % 3 == 0 or ep == args.epochs:
                        vr, _, _, _ = evaluate_clean(model, va_loader, ds_va, device, map_mean, map_std, {"ioh": (1.0, 0.0), "crisis": (1.0, 0.0)})
                        comp = 0.5 * (vr["ioh_auroc"] + vr["crisis_auroc"]) - 0.02 * vr["map_mae_pat"] - 0.5 * vr["fobs_mse_pat"]
                        if comp > best_score:
                            best_score = comp
                            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                elapsed = time.time() - t0

                # Fit leak-free Platt scaling strictly on INSPIRE validation fold
                _, va_lg, va_lb, va_el = evaluate_clean(model, va_loader, ds_va, device, map_mean, map_std, {"ioh": (1.0, 0.0), "crisis": (1.0, 0.0)})
                src_platt = {name: fit_platt_temp(va_lg[va_el[:, j], j], va_lb[va_el[:, j], j]) for j, name in enumerate(["ioh", "crisis"])}

                te_r, _, _, _ = evaluate_clean(model, te_loader, ds_te, device, map_mean, map_std, src_platt, do_bootstrap=(fold == 0))
                ext_zs, ext_ad = {}, {}
                for cname in ["AHMU", "NJF", "ZD"]:
                    ext_zs[cname], _, _, _ = evaluate_clean(model, ext_tst_loaders[cname], ext_tst_ds[cname], device, map_mean, map_std, src_platt, do_bootstrap=(fold == 0))

                # Patient-level nested adaptation matrix
                if mname in ["gru_lora", "tr_lora", "generic_moe"]:
                    modes = ["head_only", "peft", "full"]
                    budgets = [16, 64, 128] if fold > 0 else [8, 16, 32, 64, 128]
                elif mname == "medppla":
                    modes = ["head_only", "subspace_only", "subspace_head", "full"]
                    budgets = [16, 64, 128] if fold > 0 else [8, 16, 32, 64, 128]
                else:
                    # Geometric & routing controls (medppla_randqr, medppla_preop, medppla_phase)
                    modes = ["subspace_head", "full"]
                    budgets = [16, 128]

                for cname in ["AHMU", "NJF", "ZD"]:
                    ext_ad[cname] = {}
                    for n_p in budgets:
                        pats = nested_patients[cname][fold % 3][n_p]
                        for md in modes:
                            ext_ad[cname][f"{md}_{n_p}p"] = patient_level_adapt(
                                model, ext_cal_ds[cname], ext_tst_loaders[cname], ext_tst_ds[cname],
                                device, pos_weights, map_mean, map_std, src_platt,
                                pats, mode=md, do_bootstrap=(fold == 0 and n_p in [16, 128])
                            )

                rec = {
                    "fold": fold, "model": mname, "train_sec": round(elapsed, 1),
                    "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                    "internal_test": te_r, "external_zeroshot": ext_zs, "external_adapt": ext_ad,
                }
                all_res[mname].append(rec)
                # Print clean summary line
                sh_128 = ext_ad["AHMU"].get("subspace_head_128p", ext_ad["AHMU"].get("peft_128p"))
                fl_128 = ext_ad["AHMU"]["full_128p"]
                print(
                    f"[{mname:14s} | F{fold} | {elapsed:5.1f}s] INS: fobs_pat={te_r['fobs_mse_pat']:.5f}, "
                    f"MAE_pat={te_r['map_mae_pat']:.3f}, IOH={te_r['ioh_auroc']:.4f}, Cri={te_r['crisis_auroc']:.4f}, "
                    f"sw={te_r.get('op_plane_switch_rate', 0):.2f} | "
                    f"AHMU 128p PEFT/SH fobs={sh_128['fobs_mse_pat']:.5f} Cri={sh_128['crisis_auroc']:.4f} | "
                    f"Full fobs={fl_128['fobs_mse_pat']:.5f} Cri={fl_128['crisis_auroc']:.4f}"
                )

            with open(os.path.join(args.out_dir, args.out_file), "w") as f:
                json.dump(all_res, f, indent=2)

    print("Completed! Saved to", os.path.join(args.out_dir, args.out_file))


if __name__ == "__main__":
    main()
