"""
Standalone PyTorch model definitions for MedPPLA and all neural baselines
(strictly pre-treatment, no concurrent action input).

Included architectures:
  - MedPPLANoAction: Shared physiological manifold + K=6 QR-orthonormal subspaces
    + dynamic routing + residual trajectory forecasting + quadratic energy risk scoring.
    Supports ablation controls:
      * route_mode in {"full", "preop_only", "phase_only"}
      * freeze_random_qr in {False, True} (MedPPLA-RandQR)
    Supports adaptation modes:
      * "head_only", "subspace_only", "subspace_head" (9.9% params), "full" (100%)
  - FlatLoRANoAction: GRU-LoRA and Transformer-LoRA baselines
  - GenericMoENoAction: Unconstrained Mixture-of-Experts (K=6) baseline
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def build_model(name: str):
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
        raise ValueError(f"Unknown model: {name}")
