import os
import sys
import copy
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbe_round1_audit import (
    set_seed, compute_ece, fit_platt_temp, Standardizer,
    load_center_whole_patients, PreTreatmentDataset,
    build_model, compute_noact_loss, evaluate_clean, build_lgb_noact_features
)


def load_center_with_meta(path, split_filter=None, max_patients=None, seed=42):
    """Load npz preserving whole patients + minute, onset, raw history/preop for clinical utility & subgroups."""
    d = np.load(path, allow_pickle=True)
    keys = [
        "history", "missing_mask", "load", "phase", "preop", "preop_mask",
        "future_obs", "future_obs_mask", "future_map", "future_map_observed",
        "labels", "eligible", "causal_y_ioh", "causal_eligible_ioh",
        "op_id", "subject_id", "fold", "split", "minute", "onset"
    ]
    N = d["history"].shape[0]
    if split_filter is not None:
        idx = np.where(d["split"] == split_filter)[0]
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


@torch.no_grad()
def predict_full(model, loader, ds, device, map_mean, map_std, platt_params):
    """Return raw per-window predictions, errors, calibrated probabilities, and routing weights."""
    model.eval()
    fobs_err_list, fobs_cnt_list = [], []
    map_err_list, map_cnt_list = [], []
    logits_list, pi_list = [], []

    for batch in loader:
        (hist, miss, load, phase, preop, preop_miss,
         fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device, non_blocking=True) for b in batch]
        out = model(hist, miss, load, phase, preop, preop_miss)

        fe = ((out["fobs"] - fobs) ** 2 * fobs_mask).sum(dim=(1, 2))
        fc = fobs_mask.sum(dim=(1, 2))
        fobs_err_list.append(fe.cpu().numpy())
        fobs_cnt_list.append(fc.cpu().numpy())

        fmap_pred = out["fmap"] * map_std + map_mean
        me = (torch.abs(fmap_pred - fmap_raw) * fmap_obs).sum(dim=1)
        mc = fmap_obs.sum(dim=1)
        map_err_list.append(me.cpu().numpy())
        map_cnt_list.append(mc.cpu().numpy())

        logits_list.append(out["logits"].cpu().numpy())
        if "pi" in out and out["pi"] is not None:
            pi_list.append(out["pi"].cpu().numpy())

    fobs_err = np.concatenate(fobs_err_list)
    fobs_cnt = np.concatenate(fobs_cnt_list)
    map_err = np.concatenate(map_err_list)
    map_cnt = np.concatenate(map_cnt_list)
    logits = np.concatenate(logits_list)
    pi = np.concatenate(pi_list) if pi_list else None

    probs = np.zeros_like(logits)
    for j, name in enumerate(["ioh", "crisis"]):
        a, b = platt_params[name]
        z = np.clip(a * logits[:, j] + b, -30.0, 30.0)
        probs[:, j] = 1.0 / (1.0 + np.exp(-z))

    return {
        "fobs_err": fobs_err, "fobs_cnt": fobs_cnt,
        "map_err": map_err, "map_cnt": map_cnt,
        "logits": logits, "probs": probs, "pi": pi,
    }


def adapt_and_predict(base_model, cal_ds, tst_loader, tst_ds, device, pos_weights, map_mean, map_std, src_platt, pat_list, mode, epochs=12, lr=1e-3):
    """Leak-free patient-level adaptation returning both cal-set probs (for threshold selection) and test-set predictions."""
    model = copy.deepcopy(base_model).to(device)
    pat_set = set(pat_list)
    sidx = np.where(np.array([s in pat_set for s in cal_ds.subject_id], dtype=bool))[0]

    sub_ds = torch.utils.data.Subset(cal_ds, sidx)
    cal_loader_tr = DataLoader(sub_ds, batch_size=256, shuffle=True, num_workers=0)
    cal_loader_ev = DataLoader(sub_ds, batch_size=1024, shuffle=False, num_workers=0)

    if mode != "frozen":
        params = model.get_adapt_params(mode)
        for p in model.parameters():
            p.requires_grad = False
        for p in params:
            p.requires_grad = True
        opt = torch.optim.AdamW(params, lr=lr if mode != "full" else 3e-4, weight_decay=1e-4)
        model.train()
        for ep in range(epochs):
            for batch in cal_loader_tr:
                (hist, miss, load, phase, preop, preop_miss,
                 fobs, fobs_mask, fmap_norm, fmap_raw, fmap_obs, labels, eligible, cy, ce) = [b.to(device, non_blocking=True) for b in batch]
                opt.zero_grad(set_to_none=True)
                out = model(hist, miss, load, phase, preop, preop_miss)
                loss = compute_noact_loss(out, fobs, fobs_mask, fmap_norm, fmap_obs, labels, eligible, pos_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()

    # Leak-free Platt fit strictly on target calibration patients
    cal_raw = predict_full(model, cal_loader_ev, cal_ds, device, map_mean, map_std, {"ioh": (1.0, 0.0), "crisis": (1.0, 0.0)})
    cal_lg = cal_raw["logits"]
    cal_lb = cal_ds.labels[sidx]
    cal_el = cal_ds.eligible[sidx] > 0.5
    platt = {}
    for j, name in enumerate(["ioh", "crisis"]):
        mj = cal_el[:, j]
        if mj.sum() >= 20 and len(np.unique(cal_lb[mj, j])) == 2:
            platt[name] = fit_platt_temp(cal_lg[mj, j], cal_lb[mj, j])
        else:
            platt[name] = src_platt[name]

    # Calibrated probabilities on cal set (for leak-free threshold calibration)
    cal_probs = np.zeros_like(cal_lg)
    for j, name in enumerate(["ioh", "crisis"]):
        a, b = platt[name]
        cal_probs[:, j] = 1.0 / (1.0 + np.exp(-np.clip(a * cal_lg[:, j] + b, -30.0, 30.0)))

    tst_pred = predict_full(model, tst_loader, tst_ds, device, map_mean, map_std, platt)
    return tst_pred, {"probs": cal_probs, "labels": cal_lb, "eligible": cal_el}


# ==============================================================================
# Paired Patient-Clustered Bootstrap (95% CI + Two-Sided p-value)
# ==============================================================================
def paired_bootstrap_pat_err(err_a, cnt_a, err_b, cnt_b, subject_ids, n_boot=1000, seed=42):
    """Paired patient-equal-weighted difference (A - B). Negative = A better (lower error)."""
    uniq_s, inv = np.unique(subject_ids, return_inverse=True)
    n_pat = len(uniq_s)
    pa = np.bincount(inv, weights=err_a, minlength=n_pat) / np.maximum(np.bincount(inv, weights=cnt_a, minlength=n_pat), 1e-8)
    pb = np.bincount(inv, weights=err_b, minlength=n_pat) / np.maximum(np.bincount(inv, weights=cnt_b, minlength=n_pat), 1e-8)
    valid = (np.bincount(inv, weights=cnt_a, minlength=n_pat) > 0) & (np.bincount(inv, weights=cnt_b, minlength=n_pat) > 0)
    pa, pb = pa[valid], pb[valid]
    diff = pa - pb
    point_a, point_b, point_d = float(pa.mean()), float(pb.mean()), float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_d = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_d, [0.025, 0.975])
    p_val = float(2.0 * min((boot_d <= 0).mean(), (boot_d >= 0).mean()))
    return {"a": point_a, "b": point_b, "diff": point_d, "ci95": [float(lo), float(hi)], "p_val": min(p_val, 1.0)}


def paired_bootstrap_auc(prob_a, prob_b, y_true, eligible, subject_ids, n_boot=250, seed=42):
    """Patient-clustered paired bootstrap for AUROC and AUPRC (A - B). Positive = A better."""
    m = eligible > 0.5
    pa, pb, y, sids = prob_a[m], prob_b[m], y_true[m], subject_ids[m]
    auc_a = float(roc_auc_score(y, pa))
    auc_b = float(roc_auc_score(y, pb))
    ap_a = float(average_precision_score(y, pa))
    ap_b = float(average_precision_score(y, pb))
    ece_a = compute_ece(y, pa)
    ece_b = compute_ece(y, pb)

    # Group indices by patient for fast clustered resampling
    order = np.argsort(sids)
    s_sorted = sids[order]
    uniq_s, starts, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    n_pat = len(uniq_s)
    # Pre-slice arrays in sorted order
    pa_s, pb_s, y_s = pa[order], pb[order], y[order]

    rng = np.random.default_rng(seed)
    auc_diffs, ap_diffs = [], []
    # Fast patient-block sampling using index slices
    pat_slices = [np.arange(st, st + ct) for st, ct in zip(starts, counts)]
    for _ in range(n_boot):
        chosen = rng.integers(0, n_pat, size=n_pat)
        idx = np.concatenate([pat_slices[i] for i in chosen])
        yb = y_s[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        auc_diffs.append(roc_auc_score(yb, pa_s[idx]) - roc_auc_score(yb, pb_s[idx]))
        ap_diffs.append(average_precision_score(yb, pa_s[idx]) - average_precision_score(yb, pb_s[idx]))

    auc_diffs = np.array(auc_diffs)
    ap_diffs = np.array(ap_diffs)
    return {
        "auroc": {
            "a": auc_a, "b": auc_b, "diff": auc_a - auc_b,
            "ci95": [float(np.quantile(auc_diffs, 0.025)), float(np.quantile(auc_diffs, 0.975))],
            "p_val": float(min(2.0 * min((auc_diffs <= 0).mean(), (auc_diffs >= 0).mean()), 1.0)),
        },
        "auprc": {
            "a": ap_a, "b": ap_b, "diff": ap_a - ap_b,
            "ci95": [float(np.quantile(ap_diffs, 0.025)), float(np.quantile(ap_diffs, 0.975))],
            "p_val": float(min(2.0 * min((ap_diffs <= 0).mean(), (ap_diffs >= 0).mean()), 1.0)),
        },
        "ece": {"a": ece_a, "b": ece_b, "diff": ece_a - ece_b},
    }


# ==============================================================================
# Clinical Utility: DCA, Alarm Burden (FA/hr with 15-min cooldown), Lead Time
# ==============================================================================
def compute_dca(y_true, probs, thresholds=None):
    if thresholds is None:
        thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    N = len(y_true)
    prev = float(y_true.mean())
    nb_model, nb_all = [], []
    for pt in thresholds:
        pred = probs >= pt
        tp = float((pred & (y_true == 1)).sum())
        fp = float((pred & (y_true == 0)).sum())
        w = pt / (1.0 - pt)
        nb_model.append(round((tp / N) - (fp / N) * w, 5))
        nb_all.append(round(prev - (1.0 - prev) * w, 5))
    return {"thresholds": thresholds, "prevalence": round(prev, 5), "nb_model": nb_model, "nb_all": nb_all}


def compute_alarm_and_leadtime(y_true, probs, eligible, op_ids, minutes, onsets, cal_y, cal_probs, cal_elig):
    """
    Select operating thresholds STRICTLY on cal_probs (target hospital adaptation patients),
    then evaluate Sensitivity, Specificity, PPV, NPV, FA/hr (raw + 15-min cooldown), and Lead Time on test.
    """
    mc = cal_elig > 0.5
    cy, cp = cal_y[mc], cal_probs[mc]
    # Threshold 1: 80% specificity on calibration set
    neg_cp = cp[cy == 0]
    thr_spec80 = float(np.quantile(neg_cp, 0.80)) if len(neg_cp) > 10 else 0.5
    # Threshold 2: 70% sensitivity on calibration set
    pos_cp = cp[cy == 1]
    thr_sens70 = float(np.quantile(pos_cp, 0.30)) if len(pos_cp) > 10 else 0.3

    mt = eligible > 0.5
    yt, pt = y_true[mt], probs[mt]
    ops, mins, ons = op_ids[mt], minutes[mt], onsets[mt]

    # Pre-group test windows by op_id sorted by minute
    order = np.lexsort((mins, ops))
    ops_s, mins_s, ons_s, yt_s, pt_s = ops[order], mins[order], ons[order], yt[order], pt[order]
    uniq_ops, starts, counts = np.unique(ops_s, return_index=True, return_counts=True)
    # Total operating hours across eligible test windows (5-min stride = 1/12 hr per window)
    total_hours = len(yt_s) / 12.0

    results = {}
    for tname, thr in [("spec80", thr_spec80), ("sens70", thr_sens70)]:
        pred = pt_s >= thr
        tp = int((pred & (yt_s == 1)).sum())
        fp = int((pred & (yt_s == 0)).sum())
        tn = int((~pred & (yt_s == 0)).sum())
        fn = int((~pred & (yt_s == 1)).sum())

        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        ppv = tp / max(tp + fp, 1)
        npv = tn / max(tn + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        fa_hr_raw = fp / max(total_hours, 1e-6)

        # Episode-level refractory cooldown (15 min) & Lead Time per operation
        fa_episodes = 0
        lead_times = []
        op_with_event = 0
        op_detected = 0
        for st, ct in zip(starts, counts):
            en = st + ct
            m_op = mins_s[st:en]
            y_op = yt_s[st:en]
            p_op = pred[st:en]
            o_op = ons_s[st:en]

            # Cooldown false alarm count
            last_fa_min = -999
            for k in range(ct):
                if p_op[k] and y_op[k] == 0:
                    if m_op[k] - last_fa_min >= 15:
                        fa_episodes += 1
                        last_fa_min = m_op[k]

            # Lead time for positive events in this op
            pos_idx = np.where(y_op == 1)[0]
            if len(pos_idx) > 0:
                op_with_event += 1
                tp_idx = pos_idx[p_op[pos_idx]]
                if len(tp_idx) > 0:
                    op_detected += 1
                    # Earliest true-positive lead time before onset
                    lt = o_op[tp_idx] - m_op[tp_idx]
                    lt_valid = lt[lt >= 0]
                    if len(lt_valid) > 0:
                        lead_times.append(float(np.max(lt_valid)))

        fa_hr_cool15 = fa_episodes / max(total_hours, 1e-6)
        lt_arr = np.array(lead_times) if lead_times else np.array([0.0])
        results[tname] = {
            "threshold_cal": round(thr, 4),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "ppv": round(ppv, 4),
            "npv": round(npv, 4),
            "f1": round(f1, 4),
            "fa_per_hour_raw": round(fa_hr_raw, 3),
            "fa_per_hour_cool15": round(fa_hr_cool15, 3),
            "op_event_detection_rate": round(op_detected / max(op_with_event, 1), 4),
            "lead_time_med_min": round(float(np.median(lt_arr)), 2),
            "lead_time_iqr_min": [round(float(np.quantile(lt_arr, 0.25)), 2), round(float(np.quantile(lt_arr, 0.75)), 2)],
        }
    return results


# ==============================================================================
# Subgroup Stratification (CPB Phase, Age, Sex, ASA)
# ==============================================================================
def compute_subgroups(pred, raw_dict):
    phase = raw_dict["phase"]
    preop = raw_dict["preop"]
    pmask = raw_dict["preop_mask"]
    labels = raw_dict["labels"]
    elig = raw_dict["eligible"] > 0.5
    sids = raw_dict["subject_id"]

    age_valid = ~pmask[:, 0]
    sex_valid = ~pmask[:, 1]
    asa_valid = ~pmask[:, 3]

    masks = {
        "phase_preCPB": phase == 1,
        "phase_onCPB": phase == 2,
        "phase_postCPB": phase == 3,
        "age_lt60": age_valid & (preop[:, 0] < 60),
        "age_60_74": age_valid & (preop[:, 0] >= 60) & (preop[:, 0] < 75),
        "age_ge75": age_valid & (preop[:, 0] >= 75),
        "sex_0": sex_valid & (preop[:, 1] == 0),
        "sex_1": sex_valid & (preop[:, 1] == 1),
        "asa_1_2": asa_valid & (preop[:, 3] <= 2),
        "asa_3": asa_valid & (preop[:, 3] == 3),
        "asa_4_5": asa_valid & (preop[:, 3] >= 4),
    }
    out = {}
    for gname, gm in masks.items():
        if gm.sum() < 100:
            continue
        rec = {"n_windows": int(gm.sum()), "n_patients": int(len(np.unique(sids[gm])))}
        # MAP MAE
        me, mc = pred["map_err"][gm], pred["map_cnt"][gm]
        rec["map_mae_win"] = round(float(me.sum() / max(mc.sum(), 1.0)), 3)
        if pred["fobs_err"] is not None:
            fe, fc = pred["fobs_err"][gm], pred["fobs_cnt"][gm]
            rec["fobs_mse_win"] = round(float(fe.sum() / max(fc.sum(), 1.0)), 5)
        for j, lname in enumerate(["ioh", "crisis"]):
            mj = gm & elig[:, j]
            if mj.sum() >= 50 and len(np.unique(labels[mj, j])) == 2:
                rec[f"{lname}_auroc"] = round(float(roc_auc_score(labels[mj, j], pred["probs"][mj, j])), 4)
                rec[f"{lname}_prev"] = round(float(labels[mj, j].mean()), 4)
        out[gname] = rec
    return out


# ==============================================================================
# Dynamic Physiological Regime Analysis (6 Learned Subspaces of MedPPLA)
# ==============================================================================
def analyze_dynamic_regimes(pi, raw_dict, K=6):
    dom = np.argmax(pi, axis=1)
    hist = raw_dict["history"]  # (N, 16, 40) raw unstandardized; col 0=MAP, 3=HR, 4=SpO2, 5=CVP, 6=MPP
    miss = raw_dict["missing_mask"]
    phase = raw_dict["phase"]
    labels = raw_dict["labels"]
    elig = raw_dict["eligible"] > 0.5
    ops = raw_dict["op_id"]
    mins = raw_dict["minute"]

    # 1. Per-regime clinical profile
    profiles = {}
    for k in range(K):
        mk = dom == k
        if mk.sum() == 0:
            continue
        prof = {"occupancy": round(float(mk.mean()), 4), "n_windows": int(mk.sum())}
        for cname, cidx in [("MAP", 0), ("HR", 3), ("SpO2", 4), ("CVP", 5), ("MPP", 6)]:
            vals = hist[mk, -1, cidx]
            obs = ~miss[mk, -1, cidx]
            prof[cname] = round(float(vals[obs].mean()), 2) if obs.sum() > 0 else None
        prof["on_cpb_rate"] = round(float((phase[mk] == 2).mean()), 4)
        for j, lname in enumerate(["ioh", "crisis"]):
            mj = mk & elig[:, j]
            prof[f"{lname}_rate"] = round(float(labels[mj, j].mean()), 4) if mj.sum() > 0 else None
        profiles[f"regime_{k}"] = prof

    # 2. Markov transition matrix & dwell times within surgeries
    order = np.lexsort((mins, ops))
    ops_s, mins_s, dom_s, lb_s, el_s = ops[order], mins[order], dom[order], labels[order], elig[order]
    uniq_ops, starts, counts = np.unique(ops_s, return_index=True, return_counts=True)

    trans = np.zeros((K, K), dtype=np.int64)
    total_switches = 0
    total_steps = 0
    ops_with_switch = 0
    dwell_runs = []

    # 3. Pre-crisis trajectory: regime distribution at t-15, t-10, t-5, t=0 before FIRST crisis window in op
    pre_crisis_counts = {lag: np.zeros(K, dtype=np.int64) for lag in [15, 10, 5, 0]}

    for st, ct in zip(starts, counts):
        if ct < 2:
            continue
        en = st + ct
        d_op = dom_s[st:en]
        m_op = mins_s[st:en]
        y_cri = lb_s[st:en, 1]
        e_cri = el_s[st:en, 1]

        sw_op = 0
        run_len = 1
        for i in range(ct - 1):
            if m_op[i + 1] - m_op[i] <= 10:  # consecutive window
                trans[d_op[i], d_op[i + 1]] += 1
                total_steps += 1
                if d_op[i + 1] != d_op[i]:
                    sw_op += 1
                    total_switches += 1
                    dwell_runs.append(run_len * 5.0)
                    run_len = 1
                else:
                    run_len += 1
            else:
                dwell_runs.append(run_len * 5.0)
                run_len = 1
        dwell_runs.append(run_len * 5.0)
        if sw_op > 0:
            ops_with_switch += 1

        # First crisis window in this operation
        cri_idx = np.where((y_cri == 1) & e_cri)[0]
        if len(cri_idx) > 0:
            c0 = cri_idx[0]
            t0 = m_op[c0]
            for lag in [15, 10, 5, 0]:
                target_t = t0 - lag
                match = np.where(m_op == target_t)[0]
                if len(match) > 0:
                    pre_crisis_counts[lag][d_op[match[0]]] += 1

    trans_prob = trans / np.maximum(trans.sum(axis=1, keepdims=True), 1)
    pre_crisis_dist = {}
    for lag in [15, 10, 5, 0]:
        cnt = pre_crisis_counts[lag]
        pre_crisis_dist[f"t_minus_{lag}m"] = [round(float(x), 4) for x in (cnt / max(cnt.sum(), 1))]

    return {
        "profiles": profiles,
        "op_switch_rate": round(ops_with_switch / max(len(uniq_ops), 1), 4),
        "switches_per_hour": round((total_switches / max(total_steps, 1)) * 12.0, 3),
        "mean_dwell_min": round(float(np.mean(dwell_runs)) if dwell_runs else 0.0, 2),
        "transition_matrix": [[round(float(v), 4) for v in row] for row in trans_prob],
        "pre_crisis_trajectory": pre_crisis_dist,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/cache_v2")
    parser.add_argument("--out_file", type=str, default="./results/nbe_r2_clinical_analysis.json")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Round 2 Clinical & Paired Statistical Analysis] Device={device}")

    inspire = load_center_with_meta(os.path.join(args.data_dir, "INSPIRE.npz"))
    folds_arr = inspire["fold"]
    fold = 0
    val_fold = 1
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
        neg = m.sum() - pos
        pw.append(float(np.clip(neg / max(pos, 1.0), 1.0, 10.0)))
    pos_weights = torch.tensor(pw, dtype=torch.float32, device=device)

    ds_tr = PreTreatmentDataset(inspire, tr_idx, scaler, map_mean, map_std)
    ds_va = PreTreatmentDataset(inspire, va_idx, scaler, map_mean, map_std)
    ds_te = PreTreatmentDataset(inspire, te_idx, scaler, map_mean, map_std)
    va_loader = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(ds_te, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)
    ins_te_raw = {k: v[te_idx] for k, v in inspire.items()}

    ext_raw_cal, ext_raw_tst, ext_cal_ds, ext_tst_ds, ext_tst_loaders = {}, {}, {}, {}, {}
    nested_patients = {}
    for cname, max_p in [("AHMU", None), ("NJF", 3500), ("ZD", None)]:
        ext_raw_cal[cname] = load_center_with_meta(os.path.join(args.data_dir, f"{cname}.npz"), split_filter="calibration")
        ext_raw_tst[cname] = load_center_with_meta(os.path.join(args.data_dir, f"{cname}.npz"), split_filter="held_out_test", max_patients=max_p, seed=42)
        ext_cal_ds[cname] = PreTreatmentDataset(ext_raw_cal[cname], np.arange(len(ext_raw_cal[cname]["history"])), scaler, map_mean, map_std)
        ext_tst_ds[cname] = PreTreatmentDataset(ext_raw_tst[cname], np.arange(len(ext_raw_tst[cname]["history"])), scaler, map_mean, map_std)
        ext_tst_loaders[cname] = DataLoader(ext_tst_ds[cname], batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

        uniq_cal_p = np.unique(ext_raw_cal[cname]["subject_id"])
        rng = np.random.default_rng(1000)  # identical to Round 1 rep=0
        perm = rng.permutation(uniq_cal_p)
        nested_patients[cname] = {n_p: perm[:n_p].tolist() for n_p in [8, 16, 32, 64, 128]}

    # Store test predictions for paired tests & clinical utility: preds[cname][key] = dict
    preds = {c: {} for c in ["INSPIRE", "AHMU", "NJF", "ZD"]}
    cals = {c: {} for c in ["AHMU", "NJF", "ZD"]}

    # 1. LightGBM (WarmStart 128p & Zero-Shot)
    t0 = time.time()
    X_tr = build_lgb_noact_features(ds_tr)
    X_va = build_lgb_noact_features(ds_va)
    X_te = build_lgb_noact_features(ds_te)
    base_clfs, base_regs = {}, []
    for j, lname in enumerate(["ioh", "crisis"]):
        m_tr = ds_tr.eligible[:, j] > 0.5
        m_va = ds_va.eligible[:, j] > 0.5
        clf = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, subsample_for_bin=50000, random_state=42, n_jobs=8, verbose=-1)
        clf.fit(X_tr[m_tr], ds_tr.labels[m_tr, j], eval_set=[(X_va[m_va], ds_va.labels[m_va, j])], callbacks=[lgb.early_stopping(25, verbose=False)])
        base_clfs[lname] = clf
    for h in range(3):
        m_tr = ds_tr.future_map_obs[:, h] > 0.5
        reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, subsample_for_bin=50000, random_state=42, n_jobs=8, verbose=-1)
        reg.fit(X_tr[m_tr], ds_tr.future_map[m_tr, h])
        base_regs.append(reg)

    def lgb_predict(ds_e, X_e, clfs, regs):
        pm = np.stack([r.predict(X_e) for r in regs], axis=1)
        obs = ds_e.future_map_obs
        me = (np.abs(pm - ds_e.future_map) * obs).sum(1)
        mc = obs.sum(1)
        probs = np.stack([clfs["ioh"].predict_proba(X_e)[:, 1], clfs["crisis"].predict_proba(X_e)[:, 1]], axis=1)
        return {"fobs_err": None, "fobs_cnt": None, "map_err": me, "map_cnt": mc, "probs": probs, "pi": None}

    preds["INSPIRE"]["lightgbm"] = lgb_predict(ds_te, X_te, base_clfs, base_regs)
    for cname in ["AHMU", "NJF", "ZD"]:
        X_et = build_lgb_noact_features(ext_tst_ds[cname])
        X_ec = build_lgb_noact_features(ext_cal_ds[cname])
        pat_set = set(nested_patients[cname][128])
        sidx = np.where(np.array([s in pat_set for s in ext_cal_ds[cname].subject_id], dtype=bool))[0]
        clfs_a, regs_a = {}, []
        for j, lname in enumerate(["ioh", "crisis"]):
            mc = ext_cal_ds[cname].eligible[sidx, j] > 0.5
            c_a = lgb.LGBMClassifier(n_estimators=40, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=8, verbose=-1)
            c_a.fit(X_ec[sidx[mc]], ext_cal_ds[cname].labels[sidx[mc], j], init_model=base_clfs[lname])
            clfs_a[lname] = c_a
        for h in range(3):
            mc = ext_cal_ds[cname].future_map_obs[sidx, h] > 0.5
            r_a = lgb.LGBMRegressor(n_estimators=40, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=8, verbose=-1)
            r_a.fit(X_ec[sidx[mc]], ext_cal_ds[cname].future_map[sidx[mc], h], init_model=base_regs[h])
            regs_a.append(r_a)
        preds[cname]["lightgbm_warm_128p"] = lgb_predict(ext_tst_ds[cname], X_et, clfs_a, regs_a)
        cal_p = np.stack([clfs_a["ioh"].predict_proba(X_ec[sidx])[:, 1], clfs_a["crisis"].predict_proba(X_ec[sidx])[:, 1]], axis=1)
        cals[cname]["lightgbm_warm_128p"] = {"probs": cal_p, "labels": ext_cal_ds[cname].labels[sidx], "eligible": ext_cal_ds[cname].eligible[sidx] > 0.5}
    print(f"[LightGBM] done in {time.time()-t0:.1f}s")

    # 2. Train Neural Models on Fold 0
    neural_specs = [
        ("gru_lora", [("peft", 128), ("full", 128)]),
        ("tr_lora", [("peft", 128), ("full", 128)]),
        ("generic_moe", [("peft", 128)]),
        ("medppla_randqr", [("subspace_head", 128)]),
        ("medppla_preop", [("subspace_head", 128)]),
        ("medppla", [("frozen", 128), ("head_only", 128), ("subspace_head", 16), ("subspace_head", 128), ("full", 16), ("full", 128)]),
    ]

    for mname, adapt_list in neural_specs:
        set_seed(42)
        t0 = time.time()
        tr_loader = DataLoader(ds_tr, batch_size=512, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        model = build_model(mname).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best_score, best_state = -1e9, None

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
        _, va_lg, va_lb, va_el = evaluate_clean(model, va_loader, ds_va, device, map_mean, map_std, {"ioh": (1.0, 0.0), "crisis": (1.0, 0.0)})
        src_platt = {name: fit_platt_temp(va_lg[va_el[:, j], j], va_lb[va_el[:, j], j]) for j, name in enumerate(["ioh", "crisis"])}

        preds["INSPIRE"][mname] = predict_full(model, te_loader, ds_te, device, map_mean, map_std, src_platt)

        for cname in ["AHMU", "NJF", "ZD"]:
            if mname == "medppla":
                preds[cname]["medppla_zeroshot"] = predict_full(model, ext_tst_loaders[cname], ext_tst_ds[cname], device, map_mean, map_std, src_platt)
                # For zero-shot alarm threshold, calibrate threshold on INSPIRE val set (0 target data)
                va_p = np.zeros_like(va_lg)
                for j, nm in enumerate(["ioh", "crisis"]):
                    a, b = src_platt[nm]
                    va_p[:, j] = 1.0 / (1.0 + np.exp(-np.clip(a * va_lg[:, j] + b, -30.0, 30.0)))
                cals[cname]["medppla_zeroshot"] = {"probs": va_p, "labels": va_lb, "eligible": va_el}
            for md, npat in adapt_list:
                key = f"{mname}_{md}_{npat}p"
                tp, cp = adapt_and_predict(
                    model, ext_cal_ds[cname], ext_tst_loaders[cname], ext_tst_ds[cname],
                    device, pos_weights, map_mean, map_std, src_platt, nested_patients[cname][npat], mode=md
                )
                preds[cname][key] = tp
                cals[cname][key] = cp
        print(f"[{mname}] trained & predicted in {time.time()-t0:.1f}s")

    # ==========================================================================
    # 3. Run All Statistical & Clinical Analyses
    # ==========================================================================
    report = {"paired_bootstrap": {}, "dca": {}, "alarm_burden": {}, "subgroups": {}, "dynamic_regimes": {}}

    # A. Paired Patient-Clustered Bootstrap on AHMU, NJF, ZD
    pairs = [
        ("medppla_subspace_head_128p", "medppla_head_only_128p"),
        ("medppla_subspace_head_128p", "gru_lora_peft_128p"),
        ("medppla_subspace_head_128p", "tr_lora_peft_128p"),
        ("medppla_subspace_head_128p", "generic_moe_peft_128p"),
        ("medppla_subspace_head_128p", "medppla_randqr_subspace_head_128p"),
        ("medppla_subspace_head_128p", "medppla_preop_subspace_head_128p"),
        ("medppla_subspace_head_128p", "lightgbm_warm_128p"),
        ("medppla_full_128p", "tr_lora_full_128p"),
        ("medppla_full_128p", "gru_lora_full_128p"),
        ("medppla_full_128p", "lightgbm_warm_128p"),
    ]
    for cname in ["AHMU", "NJF", "ZD"]:
        report["paired_bootstrap"][cname] = {}
        raw = ext_raw_tst[cname]
        sids = raw["subject_id"]
        labels = raw["labels"]
        elig = raw["eligible"]
        for ma, mb in pairs:
            pa, pb = preds[cname][ma], preds[cname][mb]
            res_pair = {}
            if pa["fobs_err"] is not None and pb["fobs_err"] is not None:
                res_pair["fobs_mse_pat"] = paired_bootstrap_pat_err(pa["fobs_err"], pa["fobs_cnt"], pb["fobs_err"], pb["fobs_cnt"], sids, n_boot=1000)
            res_pair["map_mae_pat"] = paired_bootstrap_pat_err(pa["map_err"], pa["map_cnt"], pb["map_err"], pb["map_cnt"], sids, n_boot=1000)
            res_pair["ioh"] = paired_bootstrap_auc(pa["probs"][:, 0], pb["probs"][:, 0], labels[:, 0], elig[:, 0], sids, n_boot=250)
            res_pair["crisis"] = paired_bootstrap_auc(pa["probs"][:, 1], pb["probs"][:, 1], labels[:, 1], elig[:, 1], sids, n_boot=250)
            report["paired_bootstrap"][cname][f"{ma}__vs__{mb}"] = res_pair
        print(f"[Paired Bootstrap] {cname} done")

    # B. Decision Curve Analysis & Clinical Alarm Burden (FA/hr + Lead Time)
    clin_models = [
        "medppla_zeroshot", "medppla_subspace_head_16p", "medppla_subspace_head_128p",
        "medppla_full_16p", "medppla_full_128p", "tr_lora_peft_128p", "gru_lora_peft_128p", "lightgbm_warm_128p"
    ]
    for cname in ["AHMU", "NJF", "ZD"]:
        report["dca"][cname] = {}
        report["alarm_burden"][cname] = {}
        raw = ext_raw_tst[cname]
        for km in clin_models:
            report["dca"][cname][km] = {}
            report["alarm_burden"][cname][km] = {}
            for j, lname in enumerate(["ioh", "crisis"]):
                mj = raw["eligible"][:, j] > 0.5
                report["dca"][cname][km][lname] = compute_dca(raw["labels"][mj, j], preds[cname][km]["probs"][mj, j])
                report["alarm_burden"][cname][km][lname] = compute_alarm_and_leadtime(
                    raw["labels"][:, j], preds[cname][km]["probs"][:, j], raw["eligible"][:, j],
                    raw["op_id"], raw["minute"], raw["onset"][:, j],
                    cals[cname][km]["labels"][:, j], cals[cname][km]["probs"][:, j], cals[cname][km]["eligible"][:, j]
                )
        print(f"[DCA & Alarm Burden] {cname} done")

    # C. Subgroup Stratification (CPB Phase, Age, Sex, ASA)
    for cname in ["AHMU", "NJF", "ZD"]:
        report["subgroups"][cname] = {}
        for km in ["medppla_subspace_head_128p", "medppla_full_128p", "tr_lora_peft_128p", "lightgbm_warm_128p"]:
            report["subgroups"][cname][km] = compute_subgroups(preds[cname][km], ext_raw_tst[cname])
    report["subgroups"]["INSPIRE"] = {
        "medppla": compute_subgroups(preds["INSPIRE"]["medppla"], ins_te_raw),
        "lightgbm": compute_subgroups(preds["INSPIRE"]["lightgbm"], ins_te_raw),
    }
    print("[Subgroups] done")

    # D. Dynamic Physiological Regime Analysis (6 Learned Subspaces of MedPPLA)
    report["dynamic_regimes"]["INSPIRE"] = analyze_dynamic_regimes(preds["INSPIRE"]["medppla"]["pi"], ins_te_raw)
    for cname in ["AHMU", "NJF", "ZD"]:
        report["dynamic_regimes"][cname] = analyze_dynamic_regimes(preds[cname]["medppla_subspace_head_128p"]["pi"], ext_raw_tst[cname])
    print("[Dynamic Regimes] done")

    with open(args.out_file, "w") as f:
        json.dump(report, f, indent=2)
    print("Saved Round 2 Clinical & Statistical Report to", args.out_file)


if __name__ == "__main__":
    main()
