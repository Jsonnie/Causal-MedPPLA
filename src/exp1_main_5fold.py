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
from scipy.stats import chi2_contingency, kruskal
import lightgbm as lgb


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# Clinical Calibration & Decision Curve Analysis (DCA) Metrics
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
    """Fit scalar temperature + bias on validation fold for calibrated clinical probabilities."""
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
    return float(a.item()), float(b.item())


def compute_dca(y_true, y_prob, thresholds=(0.05, 0.10, 0.15, 0.20, 0.30)):
    n = len(y_true)
    prev = float(y_true.mean())
    out = {}
    for pt in thresholds:
        pred = (y_prob >= pt)
        tp = float((pred & (y_true > 0.5)).sum())
        fp = float((pred & (y_true <= 0.5)).sum())
        nb_model = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
        out[f"{pt:.2f}"] = {"model": float(nb_model), "treat_all": float(nb_all), "treat_none": 0.0}
    return out


# ==============================================================================
# Data Loading & Standardization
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


class ClinicalWindowDataset(Dataset):
    def __init__(self, data_dict, indices, scaler: Standardizer, map_mean=69.5, map_std=12.0):
        idx = indices
        self.hist = scaler.transform_history(data_dict["history"][idx], data_dict["missing_mask"][idx])
        self.miss = data_dict["missing_mask"][idx].astype(np.float32)
        # Strictly causal: zero out current-step load[:, -1, :] for ALL models
        ld = data_dict["load"][idx].astype(np.float32).copy()
        ld[:, -1, :] = 0.0
        self.load = ld
        self.phase = np.clip(data_dict["phase"][idx].astype(np.int64) - 1, 0, 2)
        self.preop = scaler.transform_preop(data_dict["preop"][idx], data_dict["preop_mask"][idx])
        self.preop_miss = data_dict["preop_mask"][idx].astype(np.float32)
        self.action = data_dict["action"][idx].astype(np.float32)

        self.future_obs = data_dict["future_obs"][idx].astype(np.float32)
        self.future_obs_mask = data_dict["future_obs_mask"][idx].astype(np.float32)
        self.future_map = data_dict["future_map"][idx].astype(np.float32)
        self.future_map_norm = ((self.future_map - map_mean) / map_std).astype(np.float32)
        self.future_map_obs = data_dict["future_map_observed"][idx].astype(np.float32)

        self.labels = data_dict["labels"][idx].astype(np.float32)
        self.eligible = data_dict["eligible"][idx].astype(np.float32)
        self.causal_y = data_dict["causal_y_ioh"][idx].astype(np.float32)
        self.causal_elig = data_dict["causal_eligible_ioh"][idx].astype(np.float32)

        self.raw_age = data_dict["preop"][idx, 0].astype(np.float32)
        self.raw_asa = data_dict["preop"][idx, 3].astype(np.float32)
        self.raw_cur_map = data_dict["history"][idx, -1, 0].astype(np.float32)
        self.raw_cur_hr = data_dict["history"][idx, -1, 3].astype(np.float32)

    def __len__(self):
        return self.hist.shape[0]

    def __getitem__(self, i):
        return (
            self.hist[i], self.miss[i], self.load[i], self.phase[i],
            self.preop[i], self.preop_miss[i], self.action[i],
            self.future_obs[i], self.future_obs_mask[i],
            self.future_map_norm[i], self.future_map[i], self.future_map_obs[i],
            self.labels[i], self.eligible[i], self.causal_y[i], self.causal_elig[i],
        )


def load_center_npz(path, split_filter=None, max_samples=None, seed=42):
    d = np.load(path, allow_pickle=True)
    keys = [
        "history", "missing_mask", "load", "phase", "preop", "preop_mask",
        "action", "future_obs", "future_obs_mask", "future_map",
        "future_map_observed", "labels", "eligible", "causal_y_ioh",
        "causal_eligible_ioh", "fold", "split"
    ]
    N = d["history"].shape[0]
    idx = np.where(d["split"] == split_filter)[0] if split_filter is not None else np.arange(N)
    if max_samples is not None and len(idx) > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=max_samples, replace=False))
    return {k: d[k][idx] for k in keys if k in d.files}


# ==============================================================================
# LightGBM Clinical Tabular Baseline
# ==============================================================================
def build_lgb_features(ds: ClinicalWindowDataset):
    # Rich clinical tabular summary: last step (40), 16-min mean (40), 16-min std (40),
    # delta last-first (40), last missingness (40), lagged load mean (2), preop (16), preop_miss (16), phase (1), action (3)
    h_last = ds.hist[:, -1, :]
    h_mean = ds.hist.mean(axis=1)
    h_std = ds.hist.std(axis=1)
    h_delta = ds.hist[:, -1, :] - ds.hist[:, 0, :]
    m_last = ds.miss[:, -1, :]
    ld_mean = ds.load[:, :-1, :].mean(axis=1)
    ph = ds.phase[:, None].astype(np.float32)
    return np.concatenate([h_last, h_mean, h_std, h_delta, m_last, ld_mean, ds.preop, ds.preop_miss, ph, ds.action], axis=1)


def run_lightgbm_fold(ds_tr, ds_va, ds_te, ext_test_ds, seed=42):
    t0 = time.time()
    X_tr = build_lgb_features(ds_tr)
    X_va = build_lgb_features(ds_va)
    X_te = build_lgb_features(ds_te)

    # 1. IOH & Crisis classifiers
    clfs = {}
    for j, name in enumerate(["ioh", "crisis"]):
        m_tr = ds_tr.eligible[:, j] > 0.5
        m_va = ds_va.eligible[:, j] > 0.5
        clf = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.8,
            random_state=seed, n_jobs=8, verbose=-1
        )
        clf.fit(
            X_tr[m_tr], ds_tr.labels[m_tr, j],
            eval_set=[(X_va[m_va], ds_va.labels[m_va, j])],
            callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        clfs[name] = clf

    # 2. Future MAP regressors (+5, +10, +15m)
    map_regs = []
    for h in range(3):
        m_tr = ds_tr.future_map_obs[:, h] > 0.5
        m_va = ds_va.future_map_obs[:, h] > 0.5
        reg = lgb.LGBMRegressor(
            n_estimators=350, learning_rate=0.05, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, random_state=seed, n_jobs=8, verbose=-1
        )
        reg.fit(
            X_tr[m_tr], ds_tr.future_map[m_tr, h],
            eval_set=[(X_va[m_va], ds_va.future_map[m_va, h])],
            callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        map_regs.append(reg)

    def eval_lgb(ds, X):
        out = {}
        pred_map = np.stack([r.predict(X) for r in map_regs], axis=1)
        obs = ds.future_map_obs
        err = np.abs(pred_map - ds.future_map) * obs
        out["map_mae_all"] = float(err.sum() / max(obs.sum(), 1.0))
        out["map_mae_5m"] = float(err[:, 0].sum() / max(obs[:, 0].sum(), 1.0))
        out["map_mae_10m"] = float(err[:, 1].sum() / max(obs[:, 1].sum(), 1.0))
        out["map_mae_15m"] = float(err[:, 2].sum() / max(obs[:, 2].sum(), 1.0))
        out["fobs_mse"] = float("nan")
        for j, name in enumerate(["ioh", "crisis"]):
            m = ds.eligible[:, j] > 0.5
            p = clfs[name].predict_proba(X[m])[:, 1]
            y = ds.labels[m, j]
            out[f"{name}_auroc"] = float(roc_auc_score(y, p))
            out[f"{name}_auprc"] = float(average_precision_score(y, p))
            out[f"{name}_brier"] = float(brier_score_loss(y, p))
            out[f"{name}_ece"] = compute_ece(y, p)
            if name == "ioh":
                out["ioh_dca"] = compute_dca(y, p)
        ce = ds.causal_elig > 0.5
        p_c = clfs["ioh"].predict_proba(X[ce])[:, 1]
        out["causal_ioh_auroc"] = float(roc_auc_score(ds.causal_y[ce], p_c))
        return out

    res_te = eval_lgb(ds_te, X_te)
    res_ext = {}
    for cname, cds in ext_test_ds.items():
        res_ext[cname] = eval_lgb(cds, build_lgb_features(cds))
    return {"train_sec": round(time.time() - t0, 1), "internal_test": res_te, "external_zeroshot": res_ext}


# ==============================================================================
# Neural Modules: Shared Strictly-Causal Encoders, LoRA, CRN, Formal Med-PPLA
# ==============================================================================
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class LoRALinear(nn.Module):
    def __init__(self, in_f, out_f, r=8):
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.lora_A = nn.Parameter(torch.randn(in_f, r) * (0.02))
        self.lora_B = nn.Parameter(torch.zeros(r, out_f))
        self.scale = 1.0 / r

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scale


class StrictCausalEncoders(nn.Module):
    def __init__(self, d_hist=40, d_preop=16, d_action=3, d_model=64, use_transformer=False):
        super().__init__()
        self.use_transformer = use_transformer
        self.phase_emb = nn.Embedding(3, 8)
        self.state_enc = nn.Sequential(
            nn.Linear(d_hist * 2 + 8, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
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
        self.slow_enc = nn.Sequential(
            nn.Linear(d_preop * 2 + d_hist + 8, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.action_enc = nn.Sequential(
            nn.Linear(d_action, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 2),
        )

    def forward(self, hist, miss, load, phase, preop, preop_miss, action):
        p_emb = self.phase_emb(phase)
        seq_in = torch.cat([hist, miss, load], dim=-1)
        cur_in = torch.cat([hist[:, -1, :], miss[:, -1, :], p_emb], dim=-1)
        z_t = self.state_enc(cur_in)
        if self.use_transformer:
            h_seq = self.fast_tr(self.seq_in_proj(seq_in) + self.pos_emb)
            d_fast = self.fast_norm(h_seq[:, -1, :])
        else:
            _, h_n = self.fast_gru(seq_in)
            d_fast = self.fast_norm(h_n.squeeze(0))
        early_base = hist[:, :4, :].mean(dim=1)
        r_slow = self.slow_enc(torch.cat([preop, preop_miss, early_base, p_emb], dim=-1))
        a_emb = self.action_enc(action)
        return z_t, d_fast, r_slow, a_emb


class FlatLoRABaseline(nn.Module):
    """GRU-Flat or Transformer-Flat equipped with LoRA adapters for PEFT few-shot comparison."""
    def __init__(self, d_model=64, n_horizons=3, d_fobs=12, use_transformer=False, lora_r=8):
        super().__init__()
        self.enc = StrictCausalEncoders(d_model=d_model, use_transformer=use_transformer)
        in_dim = d_model * 3 + d_model // 2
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

    def get_adapt_parameters(self):
        # LoRA parameters + lightweight prediction heads
        return [
            self.fc1.lora_A, self.fc1.lora_B, self.fc2.lora_A, self.fc2.lora_B,
            *self.fobs_head.parameters(), *self.fmap_head.parameters(), *self.risk_head.parameters()
        ]

    def forward(self, hist, miss, load, phase, preop, preop_miss, action):
        z_t, d_fast, r_slow, a_emb = self.enc(hist, miss, load, phase, preop, preop_miss, action)
        x = torch.cat([z_t, d_fast, r_slow, a_emb], dim=-1)
        h = self.drop(F.gelu(self.ln1(self.fc1(x))))
        h = F.gelu(self.ln2(self.fc2(h)))
        return {
            "fobs": self.fobs_head(h).view(-1, self.n_horizons, self.d_fobs),
            "fmap": self.fmap_head(h),
            "logits": self.risk_head(h),
            "reg_loss": torch.tensor(0.0, device=z_t.device),
            "pi": None,
        }


class GenericMoEBaseline(nn.Module):
    def __init__(self, d_model=64, K=6, n_horizons=3, d_fobs=12):
        super().__init__()
        self.enc = StrictCausalEncoders(d_model=d_model)
        self.K = K
        self.n_horizons = n_horizons
        self.d_fobs = d_fobs
        self.router = nn.Linear(d_model, K)
        in_dim = d_model * 2 + d_model // 2
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(),
                nn.Linear(d_model, d_model), nn.GELU(),
            ) for _ in range(K)
        ])
        self.fobs_head = nn.Linear(d_model, n_horizons * d_fobs)
        self.fmap_head = nn.Linear(d_model, n_horizons)
        self.risk_head = nn.Linear(d_model, 2)

    def get_adapt_parameters(self):
        return [*self.router.parameters(), *self.fobs_head.parameters(), *self.fmap_head.parameters(), *self.risk_head.parameters()]

    def forward(self, hist, miss, load, phase, preop, preop_miss, action):
        z_t, d_fast, r_slow, a_emb = self.enc(hist, miss, load, phase, preop, preop_miss, action)
        pi = F.softmax(self.router(r_slow), dim=-1)
        x_exp = torch.cat([z_t, d_fast, a_emb], dim=-1)
        h = (pi.unsqueeze(-1) * torch.stack([e(x_exp) for e in self.experts], dim=1)).sum(dim=1)
        pi_bar = pi.mean(dim=0)
        bal = (pi_bar * torch.log(pi_bar * self.K + 1e-8)).sum()
        return {
            "fobs": self.fobs_head(h).view(-1, self.n_horizons, self.d_fobs),
            "fmap": self.fmap_head(h),
            "logits": self.risk_head(h),
            "reg_loss": 0.05 * bal,
            "pi": pi,
        }


class CRNCausalBaseline(nn.Module):
    """Counterfactual Recurrent Network (Bica et al., ICLR 2020):
    Adversarial GRL treatment-invariant balancing representation + factual/counterfactual heads."""
    def __init__(self, d_model=64, n_horizons=3, d_fobs=12):
        super().__init__()
        self.enc = StrictCausalEncoders(d_model=d_model)
        self.bal_net = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.treat_adv = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.out_head = nn.Sequential(
            nn.Linear(d_model + d_model // 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
        )
        self.fobs_head = nn.Linear(d_model * 2, n_horizons * d_fobs)
        self.fmap_head = nn.Linear(d_model * 2, n_horizons)
        self.risk_head = nn.Linear(d_model * 2, 2)
        self.n_horizons = n_horizons
        self.d_fobs = d_fobs

    def get_adapt_parameters(self):
        return [*self.fobs_head.parameters(), *self.fmap_head.parameters(), *self.risk_head.parameters()]

    def forward(self, hist, miss, load, phase, preop, preop_miss, action):
        z_t, d_fast, r_slow, a_emb = self.enc(hist, miss, load, phase, preop, preop_miss, action)
        phi = self.bal_net(torch.cat([z_t, d_fast, r_slow], dim=-1))
        t_adv_logit = self.treat_adv(GradReverse.apply(phi, 0.2)).squeeze(-1)
        t_bin = (action[:, 0] > 0).float()
        adv_loss = 0.1 * F.binary_cross_entropy_with_logits(t_adv_logit, t_bin)
        h = self.out_head(torch.cat([phi, a_emb], dim=-1))
        return {
            "fobs": self.fobs_head(h).view(-1, self.n_horizons, self.d_fobs),
            "fmap": self.fmap_head(h),
            "logits": self.risk_head(h),
            "reg_loss": adv_loss,
            "pi": None,
        }


class FormalCausalMedPPLA(nn.Module):
    """Formal npj Digital Medicine Causal-MedPPLA:
    - Strictly causal pre-treatment encoding (no current-step load leakage)
    - Full-rank shared physiological dynamics + K=6 orthonormal low-rank residual planes
    - Enhanced full-rank + quadratic projection-energy clinical risk fusion
    - Subspace-decomposed Robinson R-Learner CATE
    - Frozen-manifold Few-Shot Subspace Adaptation
    """
    def __init__(self, d_model=64, K=6, r=24, n_horizons=3, d_fobs=12, eps=2.0,
                 lam_div=0.05, lam_bal=0.05, lam_rec=0.05):
        super().__init__()
        self.enc = StrictCausalEncoders(d_model=d_model)
        self.d_model = d_model
        self.K = K
        self.r = r
        self.n_horizons = n_horizons
        self.d_fobs = d_fobs
        self.eps = eps
        self.lam_div = lam_div
        self.lam_bal = lam_bal
        self.lam_rec = lam_rec

        self.pop_dyn = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, n_horizons * d_model),
        )
        # Enhanced population + slow phenotype full-rank risk backbone (boosts Crisis AUROC!)
        self.pop_risk = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, 2),
        )

        self.router = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, K),
        )
        self.U_raw = nn.Parameter(torch.randn(K, d_model, r) * (1.0 / math.sqrt(d_model)))
        self.c_k = nn.Parameter(torch.zeros(K, d_model))

        self.sub_W1 = nn.Parameter(torch.randn(K, r + d_model, r * 2) * (1.0 / math.sqrt(r + d_model)))
        self.sub_b1 = nn.Parameter(torch.zeros(K, r * 2))
        self.sub_W2 = nn.Parameter(torch.randn(K, r * 2, n_horizons * r) * (1.0 / math.sqrt(r * 2)))
        self.sub_b2 = nn.Parameter(torch.zeros(K, n_horizons * r))

        self.prop_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, 1),
        )
        self.cate_W1 = nn.Parameter(torch.randn(K, r + d_model, r) * (1.0 / math.sqrt(r + d_model)))
        self.cate_b1 = nn.Parameter(torch.zeros(K, r))
        self.cate_map_W2 = nn.Parameter(torch.randn(K, r, n_horizons) * (0.2 / math.sqrt(r)))
        self.cate_map_b2 = nn.Parameter(torch.zeros(K, n_horizons))
        self.cate_ioh_W2 = nn.Parameter(torch.randn(K, r, 2) * (0.2 / math.sqrt(r)))
        self.cate_ioh_b2 = nn.Parameter(torch.zeros(K, 2))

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

    def get_orthonormal_U(self):
        Q, _ = torch.linalg.qr(self.U_raw.float())
        return Q.to(self.U_raw.dtype)

    def get_adapt_parameters(self):
        return (
            list(self.router.parameters())
            + [self.U_raw, self.c_k, self.mu_risk, self.log_lam, self.risk_scale, self.risk_bias,
               self.energy_mix, self.cal_map_scale, self.cal_map_shift, self.cal_risk_scale, self.cal_risk_shift]
        )

    def forward(self, hist, miss, load, phase, preop, preop_miss, action):
        B = hist.size(0)
        z_t, d_fast, r_slow, _ = self.enc(hist, miss, load, phase, preop, preop_miss, action)

        prop_logit = self.prop_head(torch.cat([z_t, d_fast, r_slow], dim=-1)).squeeze(-1)
        e_hat = torch.sigmoid(prop_logit).clamp(0.02, 0.98)
        t_bin = (action[:, 0] > 0).float()

        pi = F.softmax(self.router(r_slow), dim=-1)
        U = self.get_orthonormal_U()
        q_t = torch.einsum("bkd,kdr->bkr", z_t.unsqueeze(1) - self.c_k.unsqueeze(0), U)

        d_fast_exp = d_fast.unsqueeze(1).expand(-1, self.K, -1)
        h_sub = F.gelu(torch.einsum("bki,kij->bkj", torch.cat([q_t, d_fast_exp], dim=-1), self.sub_W1) + self.sub_b1.unsqueeze(0))
        delta_q = self.eps * torch.tanh(
            torch.einsum("bki,kij->bkj", h_sub, self.sub_W2) + self.sub_b2.unsqueeze(0)
        ).view(B, self.K, self.n_horizons, self.r)
        q_fut = q_t.unsqueeze(2) + delta_q

        z_sub_k = torch.einsum("bkhr,kdr->bkhd", q_fut, U) + self.c_k.view(1, self.K, 1, self.d_model)
        z_sub = torch.einsum("bk,bkhd->bhd", pi, z_sub_k)

        z_pop = z_t.unsqueeze(1) + self.pop_dyn(torch.cat([z_t, d_fast], dim=-1)).view(B, self.n_horizons, self.d_model)
        z_m = z_pop + 0.5 * (z_sub - z_t.unsqueeze(1))

        fobs_m = self.fobs_dec(z_m)
        fmap_m = self.fmap_dec(z_m).squeeze(-1) * self.cal_map_scale + self.cal_map_shift

        q_bar = q_fut.mean(dim=2)
        diff = q_bar.unsqueeze(2) - self.mu_risk.unsqueeze(0)
        prec = F.softplus(self.log_lam) + 0.1
        energy = (prec.unsqueeze(0) * (diff ** 2)).sum(dim=-1) / self.r
        lin_term = torch.einsum("bkr,kmr->bkm", q_bar, self.energy_mix) / math.sqrt(self.r)
        plane_score = -self.risk_scale.view(1, 1, 2) * energy + lin_term
        logits_sub = torch.logsumexp(torch.log(pi.clamp(min=1e-6)).unsqueeze(-1) + plane_score, dim=1) + self.risk_bias.view(1, 2)
        logits_pop = self.pop_risk(torch.cat([z_t, d_fast, r_slow], dim=-1))
        logits_m = (logits_pop + 0.5 * logits_sub) * self.cal_risk_scale + self.cal_risk_shift

        h_cate = F.gelu(torch.einsum("bki,kij->bkj", torch.cat([q_t, d_fast_exp], dim=-1), self.cate_W1) + self.cate_b1.unsqueeze(0))
        tau_map = torch.einsum("bk,bkh->bh", pi, 2.5 * torch.tanh(torch.einsum("bki,kij->bkj", h_cate, self.cate_map_W2) + self.cate_map_b2.unsqueeze(0)))
        tau_risk = torch.einsum("bk,bkm->bm", pi, 2.5 * torch.tanh(torch.einsum("bki,kij->bkj", h_cate, self.cate_ioh_W2) + self.cate_ioh_b2.unsqueeze(0)))

        t_res = (t_bin - e_hat.detach()).unsqueeze(-1)
        fmap_pred = fmap_m + t_res * tau_map
        logits_pred = logits_m + t_res * tau_risk

        gram = torch.einsum("kdr,lds->klrs", U, U)
        off_diag = 1.0 - torch.eye(self.K, device=z_t.device)
        r_div = ((gram ** 2).sum(dim=(-1, -2)) * off_diag).sum() / (self.K * (self.K - 1) * self.r)
        pi_bar = pi.mean(dim=0)
        r_bal = (pi_bar * torch.log(pi_bar * self.K + 1e-8)).sum()
        cur_obs = 1.0 - miss[:, -1, :]
        r_rec = (((self.cur_dec(z_t) - hist[:, -1, :]) ** 2) * cur_obs).sum() / cur_obs.sum().clamp(min=1.0)
        reg = self.lam_div * r_div + self.lam_bal * r_bal + self.lam_rec * r_rec

        return {
            "fobs": fobs_m, "fmap": fmap_pred, "fmap_m": fmap_m,
            "logits": logits_pred, "logits_m": logits_m,
            "prop_logit": prop_logit, "e_hat": e_hat, "tau_map": tau_map, "tau_risk": tau_risk,
            "reg_loss": reg, "pi": pi,
        }


def compute_loss(out, action, fobs, fobs_mask, fmap_norm, fmap_obs, labels, eligible, pos_weights, is_rlearner=False):
    loss_fobs = (((out["fobs"] - fobs) ** 2) * fobs_mask).sum() / fobs_mask.sum().clamp(min=1.0)
    if is_rlearner:
        t_bin = (action[:, 0] > 0).float()
        loss_prop = F.binary_cross_entropy_with_logits(out["prop_logit"], t_bin)
        loss_fmap_m = (F.smooth_l1_loss(out["fmap_m"], fmap_norm, reduction="none") * fmap_obs).sum() / fmap_obs.sum().clamp(min=1.0)
        bce_m = F.binary_cross_entropy_with_logits(out["logits_m"], labels, pos_weight=pos_weights, reduction="none")
        loss_ioh_m = (bce_m[:, 0] * eligible[:, 0]).sum() / eligible[:, 0].sum().clamp(min=1.0)
        loss_cri_m = (bce_m[:, 1] * eligible[:, 1]).sum() / eligible[:, 1].sum().clamp(min=1.0)

        t_res = (t_bin - out["e_hat"].detach()).unsqueeze(-1)
        loss_r_map = ((((fmap_norm - out["fmap_m"].detach()) - t_res * out["tau_map"]) ** 2) * fmap_obs).sum() / fmap_obs.sum().clamp(min=1.0)
        bce_r = F.binary_cross_entropy_with_logits(out["logits_m"].detach() + t_res * out["tau_risk"], labels, pos_weight=pos_weights, reduction="none")
        loss_r_ioh = (bce_r[:, 0] * eligible[:, 0]).sum() / eligible[:, 0].sum().clamp(min=1.0)
        loss_r_cri = (bce_r[:, 1] * eligible[:, 1]).sum() / eligible[:, 1].sum().clamp(min=1.0)
        cate_reg = 0.005 * ((out["tau_map"] ** 2).mean() + (out["tau_risk"] ** 2).mean())
        return (2.0 * loss_fobs + 1.0 * loss_fmap_m + 0.5 * loss_ioh_m + 0.5 * loss_cri_m
                + 0.3 * loss_prop + 2.0 * loss_r_map + 0.6 * loss_r_ioh + 0.3 * loss_r_cri
                + cate_reg + out["reg_loss"])
    else:
        loss_fmap = (F.smooth_l1_loss(out["fmap"], fmap_norm, reduction="none") * fmap_obs).sum() / fmap_obs.sum().clamp(min=1.0)
        bce = F.binary_cross_entropy_with_logits(out["logits"], labels, pos_weight=pos_weights, reduction="none")
        loss_ioh = (bce[:, 0] * eligible[:, 0]).sum() / eligible[:, 0].sum().clamp(min=1.0)
        loss_cri = (bce[:, 1] * eligible[:, 1]).sum() / eligible[:, 1].sum().clamp(min=1.0)
        return 2.0 * loss_fobs + 1.0 * loss_fmap + 0.5 * loss_ioh + 0.5 * loss_cri + out["reg_loss"]


@torch.no_grad()
def evaluate_clinical(model, loader, device, map_mean, map_std, platt_params=None):
    model.eval()
    fobs_sq, fobs_cnt = 0.0, 0.0
    fmap_abs = np.zeros(3, dtype=np.float64)
    fmap_cnt = np.zeros(3, dtype=np.float64)
    logits_all, labels_all, elig_all, cy_all, ce_all, pi_all = [], [], [], [], [], []

    for batch in loader:
        (hist, miss, load, phase, preop, preop_miss, action,
         fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device) for b in batch]
        out = model(hist, miss, load, phase, preop, preop_miss, action)
        fobs_sq += (((out["fobs"] - fobs) ** 2) * fobs_mask).sum().item()
        fobs_cnt += fobs_mask.sum().item()
        pred_map = out["fmap"] * map_std + map_mean
        fmap_abs += ((pred_map - fmap_raw).abs() * fmap_obs).sum(dim=0).cpu().numpy()
        fmap_cnt += fmap_obs.sum(dim=0).cpu().numpy()
        logits_all.append(out["logits"].cpu().numpy())
        labels_all.append(labels.cpu().numpy())
        elig_all.append(eligible.cpu().numpy())
        cy_all.append(cy.cpu().numpy())
        ce_all.append(ce.cpu().numpy())
        if out["pi"] is not None:
            pi_all.append(out["pi"].cpu().numpy())

    logits = np.concatenate(logits_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    elig = np.concatenate(elig_all, axis=0) > 0.5
    cy = np.concatenate(cy_all, axis=0)
    ce = np.concatenate(ce_all, axis=0) > 0.5

    res = {
        "fobs_mse": float(fobs_sq / max(fobs_cnt, 1.0)),
        "map_mae_all": float(fmap_abs.sum() / max(fmap_cnt.sum(), 1.0)),
        "map_mae_5m": float(fmap_abs[0] / max(fmap_cnt[0], 1.0)),
        "map_mae_10m": float(fmap_abs[1] / max(fmap_cnt[1], 1.0)),
        "map_mae_15m": float(fmap_abs[2] / max(fmap_cnt[2], 1.0)),
    }
    fitted_platt = {}
    for j, name in enumerate(["ioh", "crisis"]):
        m = elig[:, j]
        y = labels[m, j]
        lg = logits[m, j]
        if platt_params is None:
            a, b = fit_platt_temp(lg, y)
            fitted_platt[name] = (a, b)
        else:
            a, b = platt_params[name]
        prob = 1.0 / (1.0 + np.exp(-np.clip(a * lg + b, -30, 30)))
        res[f"{name}_auroc"] = float(roc_auc_score(y, prob))
        res[f"{name}_auprc"] = float(average_precision_score(y, prob))
        res[f"{name}_brier"] = float(brier_score_loss(y, prob))
        res[f"{name}_ece"] = compute_ece(y, prob)
        if name == "ioh":
            res["ioh_dca"] = compute_dca(y, prob)

    a0, b0 = (fitted_platt if platt_params is None else platt_params)["ioh"]
    p_c = 1.0 / (1.0 + np.exp(-np.clip(a0 * logits[ce, 0] + b0, -30, 30)))
    res["causal_ioh_auroc"] = float(roc_auc_score(cy[ce], p_c))
    pi_cat = np.concatenate(pi_all, axis=0) if pi_all else None
    return res, fitted_platt, pi_cat


def summarize_cross_center_endotypes(pi, ds: ClinicalWindowDataset):
    grp = pi.argmax(axis=1)
    K = pi.shape[1]
    out = {}
    ioh_table, cri_table, age_groups, map_groups = [], [], [], []
    for k in range(K):
        mk = (grp == k)
        if mk.sum() < 20:
            continue
        e_ioh = ds.eligible[mk, 0] > 0.5
        e_cri = ds.eligible[mk, 1] > 0.5
        ioh_pos = int(ds.labels[mk, 0][e_ioh].sum())
        ioh_neg = int(e_ioh.sum() - ioh_pos)
        cri_pos = int(ds.labels[mk, 1][e_cri].sum())
        cri_neg = int(e_cri.sum() - cri_pos)
        ioh_table.append([ioh_pos, ioh_neg])
        cri_table.append([cri_pos, cri_neg])
        age_groups.append(ds.raw_age[mk])
        map_groups.append(ds.raw_cur_map[mk])
        out[f"plane_{k}"] = {
            "n": int(mk.sum()),
            "frac": float(mk.mean()),
            "mean_age": float(ds.raw_age[mk].mean()),
            "mean_asa": float(ds.raw_asa[mk].mean()),
            "mean_cur_map": float(ds.raw_cur_map[mk].mean()),
            "ioh_rate": float(ioh_pos / max(e_ioh.sum(), 1)),
            "crisis_rate": float(cri_pos / max(e_cri.sum(), 1)),
        }
    stats = {}
    if len(ioh_table) >= 2:
        stats["ioh_chi2_p"] = float(chi2_contingency(ioh_table)[1])
        stats["crisis_chi2_p"] = float(chi2_contingency(cri_table)[1])
        stats["age_kw_p"] = float(kruskal(*age_groups)[1])
        stats["map_kw_p"] = float(kruskal(*map_groups)[1])
    return {"planes": out, "stats": stats}


def few_shot_adapt(model, cal_dataset, test_loader, device, pos_weights, map_mean, map_std,
                   n_shots, mode="peft", is_rlearner=False, seed=42):
    m = copy.deepcopy(model).to(device)
    N = len(cal_dataset)
    rng = np.random.default_rng(seed)
    sub_idx = rng.choice(N, size=min(n_shots, N), replace=False)
    sub_ds = torch.utils.data.Subset(cal_dataset, sub_idx)
    bs = min(256, max(32, len(sub_ds) // 4))
    cal_loader = DataLoader(sub_ds, batch_size=bs, shuffle=True)

    if mode == "peft":
        for p in m.parameters():
            p.requires_grad = False
        adapt_params = m.get_adapt_parameters()
        for p in adapt_params:
            p.requires_grad = True
        lr = 2e-3 if n_shots <= 1024 else 1e-3
    else:
        adapt_params = list(m.parameters())
        lr = 5e-4

    opt = torch.optim.AdamW(adapt_params, lr=lr, weight_decay=1e-3)
    epochs = 6 if n_shots <= 1024 else 4
    for _ in range(epochs):
        m.train()
        for batch in cal_loader:
            (hist, miss, load, phase, preop, preop_miss, action,
             fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device) for b in batch]
            opt.zero_grad(set_to_none=True)
            out = m(hist, miss, load, phase, preop, preop_miss, action)
            loss = compute_loss(out, action, fobs, fobs_mask, fmap_norm, fmap_obs, labels, eligible, pos_weights, is_rlearner=is_rlearner)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_params, 2.0)
            opt.step()

    res, _, _ = evaluate_clinical(m, test_loader, device, map_mean, map_std, platt_params=None)
    return res


def build_model(name):
    if name == "gru_lora":
        return FlatLoRABaseline(d_model=64, use_transformer=False, lora_r=8), False
    elif name == "tr_lora":
        return FlatLoRABaseline(d_model=64, use_transformer=True, lora_r=8), False
    elif name == "generic_moe":
        return GenericMoEBaseline(d_model=64, K=6), False
    elif name == "crn_causal":
        return CRNCausalBaseline(d_model=64), False
    elif name == "causal_medppla":
        return FormalCausalMedPPLA(d_model=64, K=6, r=24), True
    else:
        raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/cache_v2")
    parser.add_argument("--out_dir", type=str, default="./results_summary")
    parser.add_argument("--out_file", type=str, required=True)
    parser.add_argument("--models", type=str, nargs="+", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[{args.out_file}] Device={device}, Models={args.models}, Folds={args.folds}")

    inspire = load_center_npz(os.path.join(args.data_dir, "INSPIRE.npz"))
    folds_arr = inspire["fold"]

    # Load raw external centers once
    ext_raw_cal = {}
    ext_raw_tst = {}
    for cname, cap in [("AHMU", None), ("NJF", 120000), ("ZD", None)]:
        ext_raw_cal[cname] = load_center_npz(os.path.join(args.data_dir, f"{cname}.npz"), split_filter="calibration")
        ext_raw_tst[cname] = load_center_npz(os.path.join(args.data_dir, f"{cname}.npz"), split_filter="held_out_test", max_samples=cap, seed=42)

    all_res = {m: [] for m in args.models}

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

        ds_tr = ClinicalWindowDataset(inspire, tr_idx, scaler, map_mean, map_std)
        ds_va = ClinicalWindowDataset(inspire, va_idx, scaler, map_mean, map_std)
        ds_te = ClinicalWindowDataset(inspire, te_idx, scaler, map_mean, map_std)
        va_loader = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)
        te_loader = DataLoader(ds_te, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

        ext_cal_ds, ext_tst_ds, ext_tst_loaders = {}, {}, {}
        for cname in ["AHMU", "NJF", "ZD"]:
            ext_cal_ds[cname] = ClinicalWindowDataset(ext_raw_cal[cname], np.arange(len(ext_raw_cal[cname]["phase"])), scaler, map_mean, map_std)
            ext_tst_ds[cname] = ClinicalWindowDataset(ext_raw_tst[cname], np.arange(len(ext_raw_tst[cname]["phase"])), scaler, map_mean, map_std)
            ext_tst_loaders[cname] = DataLoader(ext_tst_ds[cname], batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

        for mname in args.models:
            seed = 42 + fold
            if mname == "lightgbm":
                lgb_res = run_lightgbm_fold(ds_tr, ds_va, ds_te, ext_tst_ds, seed=seed)
                lgb_res["fold"] = fold
                all_res[mname].append(lgb_res)
                te = lgb_res["internal_test"]
                print(f"[lightgbm       | F{fold} | {lgb_res['train_sec']:5.1f}s] INS: MAE={te['map_mae_all']:.3f}, IOH={te['ioh_auroc']:.4f} (Brier={te['ioh_brier']:.4f}), cIOH={te['causal_ioh_auroc']:.4f}, Cri={te['crisis_auroc']:.4f}")
            else:
                set_seed(seed)
                tr_loader = DataLoader(ds_tr, batch_size=512, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
                model, is_rl = build_model(mname)
                model = model.to(device)
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                n_adapt = sum(p.numel() for p in model.get_adapt_parameters())

                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
                best_score, best_state = -1e9, None
                t0 = time.time()

                for ep in range(1, args.epochs + 1):
                    model.train()
                    for batch in tr_loader:
                        (hist, miss, load, phase, preop, preop_miss, action,
                         fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device, non_blocking=True) for b in batch]
                        opt.zero_grad(set_to_none=True)
                        out = model(hist, miss, load, phase, preop, preop_miss, action)
                        loss = compute_loss(out, action, fobs, fobs_mask, fmap_norm, fmap_obs, labels, eligible, pos_weights, is_rlearner=is_rl)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()
                    if ep % 3 == 0 or ep == args.epochs:
                        vr, _, _ = evaluate_clinical(model, va_loader, device, map_mean, map_std)
                        comp = 0.5 * (vr["ioh_auroc"] + vr["crisis_auroc"]) - 0.02 * vr["map_mae_all"] - 0.5 * vr["fobs_mse"]
                        if comp > best_score:
                            best_score = comp
                            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                elapsed = time.time() - t0
                # Fit Platt calibration on validation fold, apply to internal test & external zero-shot
                _, platt_va, _ = evaluate_clinical(model, va_loader, device, map_mean, map_std, platt_params=None)
                te_res, _, te_pi = evaluate_clinical(model, te_loader, device, map_mean, map_std, platt_params=platt_va)

                ext_zs = {}
                cross_endotypes = {}
                if mname == "causal_medppla" and fold == 0 and te_pi is not None:
                    cross_endotypes["INSPIRE"] = summarize_cross_center_endotypes(te_pi, ds_te)

                for cname in ["AHMU", "NJF", "ZD"]:
                    ext_zs[cname], _, c_pi = evaluate_clinical(model, ext_tst_loaders[cname], device, map_mean, map_std, platt_params=platt_va)
                    if mname == "causal_medppla" and fold == 0 and c_pi is not None:
                        cross_endotypes[cname] = summarize_cross_center_endotypes(c_pi, ext_tst_ds[cname])

                # Run Few-Shot Adaptation on folds 0, 1, 2 (3-fold mean ± std for clean LoRA vs Subspace curve!)
                ext_fs = {}
                if fold in [0, 1, 2] and mname in ["gru_lora", "tr_lora", "generic_moe", "crn_causal", "causal_medppla"]:
                    for cname in ["AHMU", "NJF", "ZD"]:
                        ext_fs[cname] = {}
                        for n_shots in [256, 1024, 4096]:
                            ext_fs[cname][f"peft_{n_shots}"] = few_shot_adapt(
                                model, ext_cal_ds[cname], ext_tst_loaders[cname], device,
                                pos_weights, map_mean, map_std, n_shots=n_shots, mode="peft", is_rlearner=is_rl, seed=seed
                            )
                            ext_fs[cname][f"full_{n_shots}"] = few_shot_adapt(
                                model, ext_cal_ds[cname], ext_tst_loaders[cname], device,
                                pos_weights, map_mean, map_std, n_shots=n_shots, mode="full", is_rlearner=is_rl, seed=seed
                            )

                rec = {
                    "fold": fold, "model": mname, "n_params": n_params, "n_adapt_params": n_adapt,
                    "train_sec": round(elapsed, 1), "internal_test": te_res,
                    "external_zeroshot": ext_zs, "external_fewshot": ext_fs,
                }
                if cross_endotypes:
                    rec["cross_center_endotypes"] = cross_endotypes
                all_res[mname].append(rec)
                print(
                    f"[{mname:14s} | F{fold} | P={n_params:6d} (peft={n_adapt:5d}) | {elapsed:5.1f}s] "
                    f"INS: MAE={te_res['map_mae_all']:.3f}, fobs={te_res['fobs_mse']:.5f}, "
                    f"IOH={te_res['ioh_auroc']:.4f} (Brier={te_res['ioh_brier']:.4f}, ECE={te_res['ioh_ece']:.4f}), "
                    f"cIOH={te_res['causal_ioh_auroc']:.4f}, Cri={te_res['crisis_auroc']:.4f}"
                )

            with open(os.path.join(args.out_dir, args.out_file), "w") as f:
                json.dump(all_res, f, indent=2)

    print("Completed! Saved to", os.path.join(args.out_dir, args.out_file))


if __name__ == "__main__":
    main()
