import os
import json
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

from exp1_main_5fold import (
    set_seed, Standardizer, ClinicalWindowDataset, load_center_npz,
    build_lgb_features, FormalCausalMedPPLA, compute_loss, evaluate_clinical
)


def run_lgb_fewshot(inspire, ext_raw_cal, ext_raw_tst):
    folds_arr = inspire["fold"]
    centers = ["AHMU", "NJF", "ZD"]
    shots_list = [256, 1024, 4096]
    res = {"refit": {s: [] for s in shots_list}, "warm": {s: [] for s in shots_list}}

    for fold in [0, 1, 2]:
        val_fold = (fold + 1) % 5
        tr_idx = np.where((folds_arr != fold) & (folds_arr != val_fold))[0]
        va_idx = np.where(folds_arr == val_fold)[0]
        scaler = Standardizer().fit(
            inspire["history"][tr_idx], inspire["missing_mask"][tr_idx],
            inspire["preop"][tr_idx], inspire["preop_mask"][tr_idx],
        )
        map_vals = inspire["future_map"][tr_idx][inspire["future_map_observed"][tr_idx]]
        map_mean, map_std = float(map_vals.mean()), float(map_vals.std())

        ds_tr = ClinicalWindowDataset(inspire, tr_idx, scaler, map_mean, map_std)
        X_tr = build_lgb_features(ds_tr)
        seed = 42 + fold

        # Pretrain INSPIRE LightGBM models for warm-start comparison
        base_clfs = {}
        for j, name in enumerate(["ioh", "crisis"]):
            m_tr = ds_tr.eligible[:, j] > 0.5
            clf = lgb.LGBMClassifier(
                n_estimators=250, learning_rate=0.05, num_leaves=31,
                colsample_bytree=0.8, subsample=0.8, random_state=seed, n_jobs=8, verbose=-1
            )
            clf.fit(X_tr[m_tr], ds_tr.labels[m_tr, j])
            base_clfs[name] = clf

        base_regs = []
        for h in range(3):
            m_tr = ds_tr.future_map_obs[:, h] > 0.5
            reg = lgb.LGBMRegressor(
                n_estimators=250, learning_rate=0.05, num_leaves=31,
                colsample_bytree=0.8, subsample=0.8, random_state=seed, n_jobs=8, verbose=-1
            )
            reg.fit(X_tr[m_tr], ds_tr.future_map[m_tr, h])
            base_regs.append(reg)

        for n_shots in shots_list:
            c_refit, c_warm = {}, {}
            for cname in centers:
                ds_cal = ClinicalWindowDataset(ext_raw_cal[cname], np.arange(len(ext_raw_cal[cname]["phase"])), scaler, map_mean, map_std)
                ds_tst = ClinicalWindowDataset(ext_raw_tst[cname], np.arange(len(ext_raw_tst[cname]["phase"])), scaler, map_mean, map_std)
                rng = np.random.default_rng(seed)
                sub_idx = rng.choice(len(ds_cal), size=min(n_shots, len(ds_cal)), replace=False)

                X_cal = build_lgb_features(ds_cal)[sub_idx]
                y_cal = ds_cal.labels[sub_idx]
                e_cal = ds_cal.eligible[sub_idx]
                fm_cal = ds_cal.future_map[sub_idx]
                fmo_cal = ds_cal.future_map_obs[sub_idx]
                X_tst = build_lgb_features(ds_tst)

                for mode_name, use_warm in [("refit", False), ("warm", True)]:
                    out = {}
                    # Classifiers
                    for j, name in enumerate(["ioh", "crisis"]):
                        mc = e_cal[:, j] > 0.5
                        mt = ds_tst.eligible[:, j] > 0.5
                        if len(np.unique(y_cal[mc, j])) < 2:
                            p = base_clfs[name].predict_proba(X_tst[mt])[:, 1]
                        else:
                            n_est = 40 if use_warm else (80 if n_shots <= 1024 else 150)
                            clf = lgb.LGBMClassifier(
                                n_estimators=n_est, learning_rate=0.05, num_leaves=15 if n_shots <= 1024 else 31,
                                min_child_samples=max(5, n_shots // 40), random_state=seed, n_jobs=8, verbose=-1
                            )
                            clf.fit(X_cal[mc], y_cal[mc, j], init_model=base_clfs[name] if use_warm else None)
                            p = clf.predict_proba(X_tst[mt])[:, 1]
                        out[f"{name}_auroc"] = float(roc_auc_score(ds_tst.labels[mt, j], p))

                    # MAP Regressors
                    preds = []
                    for h in range(3):
                        mc = fmo_cal[:, h] > 0.5
                        n_est = 40 if use_warm else (80 if n_shots <= 1024 else 150)
                        reg = lgb.LGBMRegressor(
                            n_estimators=n_est, learning_rate=0.05, num_leaves=15 if n_shots <= 1024 else 31,
                            min_child_samples=max(5, n_shots // 40), random_state=seed, n_jobs=8, verbose=-1
                        )
                        reg.fit(X_cal[mc], fm_cal[mc, h], init_model=base_regs[h] if use_warm else None)
                        preds.append(reg.predict(X_tst))
                    pm = np.stack(preds, axis=1)
                    obs = ds_tst.future_map_obs
                    out["map_mae_all"] = float((np.abs(pm - ds_tst.future_map) * obs).sum() / max(obs.sum(), 1.0))

                    if use_warm:
                        c_warm[cname] = out
                    else:
                        c_refit[cname] = out

            res["refit"][n_shots].append(c_refit)
            res["warm"][n_shots].append(c_warm)
            print(
                f"[LGB F{fold} | {n_shots:4d} shots] "
                f"Refit: IOH={np.mean([c_refit[c]['ioh_auroc'] for c in centers]):.4f}, "
                f"Cri={np.mean([c_refit[c]['crisis_auroc'] for c in centers]):.4f}, "
                f"MAE={np.mean([c_refit[c]['map_mae_all'] for c in centers]):.3f} | "
                f"Warm: IOH={np.mean([c_warm[c]['ioh_auroc'] for c in centers]):.4f}, "
                f"Cri={np.mean([c_warm[c]['crisis_auroc'] for c in centers]):.4f}, "
                f"MAE={np.mean([c_warm[c]['map_mae_all'] for c in centers]):.3f}"
            )
    return res


def run_subspace_feature_loadings(inspire, device):
    """Train Fold 0 Causal-MedPPLA and compute exact Jacobian physiological feature loadings
    for each orthogonal subspace U_k (showing which vital/lab channels dominate Plane 1 vs Plane 4)."""
    folds_arr = inspire["fold"]
    tr_idx = np.where((folds_arr != 0) & (folds_arr != 1))[0]
    va_idx = np.where(folds_arr == 1)[0]
    te_idx = np.where(folds_arr == 0)[0]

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
    tr_loader = DataLoader(ds_tr, batch_size=512, shuffle=True, num_workers=2, drop_last=True)
    va_loader = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2)
    te_loader = DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=2)

    set_seed(42)
    model = FormalCausalMedPPLA(d_model=64, K=6, r=24).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
    best_s, best_st = -1e9, None
    for ep in range(1, 16):
        model.train()
        for batch in tr_loader:
            (hist, miss, load, phase, preop, preop_miss, action,
             fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device) for b in batch]
            opt.zero_grad(set_to_none=True)
            out = model(hist, miss, load, phase, preop, preop_miss, action)
            loss = compute_loss(out, action, fobs, fobs_mask, fmap_norm, fmap_obs, labels, eligible, pos_weights, is_rlearner=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep % 3 == 0 or ep == 15:
            vr, _, _ = evaluate_clinical(model, va_loader, device, map_mean, map_std)
            comp = 0.5 * (vr["ioh_auroc"] + vr["crisis_auroc"]) - 0.02 * vr["map_mae_all"] - 0.5 * vr["fobs_mse"]
            if comp > best_s:
                best_s = comp
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()

    # Compute exact gradient sensitivity d||q_{k,t}||_2^2 / dx_t on INSPIRE test set
    U = model.get_orthonormal_U().detach()  # (K, 64, 24)
    c_k = model.c_k.detach()
    sens = np.zeros((6, 40), dtype=np.float64)
    cnt = np.zeros(6, dtype=np.float64)

    for b_idx, batch in enumerate(te_loader):
        if b_idx >= 12:  # 6,144 test windows is plenty for ultra-stable Jacobian averages
            break
        (hist, miss, load, phase, preop, preop_miss, action, *_) = [b.to(device) for b in batch]
        cur_x = hist[:, -1, :].clone().detach().requires_grad_(True)
        p_emb = model.enc.phase_emb(phase)
        z_t = model.enc.state_enc(torch.cat([cur_x, miss[:, -1, :], p_emb], dim=-1))
        # Determine dominant plane per patient
        with torch.no_grad():
            early_base = hist[:, :4, :].mean(dim=1)
            r_slow = model.enc.slow_enc(torch.cat([preop, preop_miss, early_base, p_emb], dim=-1))
            pi = torch.softmax(model.router(r_slow), dim=-1)
            grp = pi.argmax(dim=1)

        for k in range(6):
            mk = (grp == k)
            if mk.sum() == 0:
                continue
            q_k = (z_t[mk] - c_k[k]) @ U[k]  # (nk, 24)
            norm_sq = (q_k ** 2).sum()
            grad_x = torch.autograd.grad(norm_sq, cur_x, retain_graph=True)[0][mk]
            sens[k] += grad_x.abs().sum(dim=0).detach().cpu().numpy()
            cnt[k] += float(mk.sum())

    sens = sens / np.maximum(cnt[:, None], 1.0)
    # Also compute domain-grouped relative share: Hemodynamic Pressure, Heart Rate/SI, Slope/Variability, Resp/ABG/BIS
    d_npz = np.load("./data/cache_v2/INSPIRE.npz", allow_pickle=True)
    feat_names = [str(x) for x in d_npz["history_names"]]

    # Normalize each plane's sensitivity vector to sum to 100% and compute relative enrichment vs mean across planes
    sens_pct = 100.0 * sens / (sens.sum(axis=1, keepdims=True) + 1e-8)
    mean_pct = sens_pct.mean(axis=0, keepdims=True)
    enrich = sens_pct / (mean_pct + 1e-8)

    loadings = {}
    for k in range(6):
        top_abs = np.argsort(sens_pct[k])[::-1][:8]
        top_enr = np.argsort(enrich[k])[::-1][:8]
        loadings[f"plane_{k}"] = {
            "top_sensitivity": [(feat_names[i], round(float(sens_pct[k, i]), 2)) for i in top_abs],
            "top_enriched": [(feat_names[i], round(float(enrich[k, i]), 2), round(float(sens_pct[k, i]), 2)) for i in top_enr],
        }
        print(f"\nPlane {k} Top Sensitivity:", loadings[f"plane_{k}"]["top_sensitivity"][:6])
        print(f"Plane {k} Top Enriched   :", loadings[f"plane_{k}"]["top_enriched"][:6])
    return loadings


def main():
    data_dir = "./data/cache_v2"
    out_path = "./results_summary/rebuttal_checks.json"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    inspire = load_center_npz(os.path.join(data_dir, "INSPIRE.npz"))
    ext_raw_cal, ext_raw_tst = {}, {}
    for cname, cap in [("AHMU", None), ("NJF", 120000), ("ZD", None)]:
        ext_raw_cal[cname] = load_center_npz(os.path.join(data_dir, f"{cname}.npz"), split_filter="calibration")
        ext_raw_tst[cname] = load_center_npz(os.path.join(data_dir, f"{cname}.npz"), split_filter="held_out_test", max_samples=cap, seed=42)

    print("=== 1. Running LightGBM Few-Shot Refit & Warm-Start ===")
    lgb_fs = run_lgb_fewshot(inspire, ext_raw_cal, ext_raw_tst)

    print("\n=== 2. Running Subspace Physiological Feature Loading Analysis ===")
    loadings = run_subspace_feature_loadings(inspire, device)

    with open(out_path, "w") as f:
        json.dump({"lgb_fewshot": lgb_fs, "subspace_loadings": loadings}, f, indent=2)
    print("\nSaved to", out_path)


if __name__ == "__main__":
    main()
