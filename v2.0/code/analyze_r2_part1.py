import json
import math

with open("nbe_r1_baselines.json") as f:
    b012 = json.load(f)
with open("nbe_r2_baselines_f34.json") as f:
    b34 = json.load(f)
with open("nbe_r1_medppla.json") as f:
    m012 = json.load(f)
with open("nbe_r2_medppla_f34.json") as f:
    m34 = json.load(f)
with open("nbe_r2_clinical_analysis.json") as f:
    clin = json.load(f)

# Merge 5 folds for every model
models_5f = {}
for k in ["lightgbm", "gru_lora", "tr_lora", "generic_moe"]:
    models_5f[k] = b012[k] + b34[k]
for k in ["medppla", "medppla_randqr", "medppla_preop", "medppla_phase"]:
    models_5f[k] = m012[k] + m34[k]

def ms(vals):
    vals = [v for v in vals if v is not None and not math.isnan(v)]
    if not vals:
        return float("nan"), float("nan")
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
    return mu, sd

def fmt(mu, sd, d=4):
    return "   -   " if math.isnan(mu) else f"{mu:.{d}f}±{sd:.{d}f}"

hosps = ["AHMU", "NJF", "ZD"]

print("=" * 125)
print("1. COMPLETE 5-FOLD CV: INTERNAL INSPIRE (STRICT NO-ACTION, PATIENT-EQUAL-WEIGHTED)")
print("=" * 125)
print(f"{'Model':<16} {'nF':>2} {'fobs_pat':>15} {'MAP_MAE_pat':>13} {'IOH_AUC':>13} {'Cri_AUC':>13} {'Cri_AP':>13} {'Cri_ECE':>11} {'Switch%':>8}")
for name in ["lightgbm", "gru_lora", "tr_lora", "generic_moe", "medppla", "medppla_randqr", "medppla_preop", "medppla_phase"]:
    folds = models_5f[name]
    fobs = ms([f["internal_test"].get("fobs_mse_pat") for f in folds])
    mae = ms([f["internal_test"].get("map_mae_pat") for f in folds])
    iauc = ms([f["internal_test"].get("ioh_auroc") for f in folds])
    cauc = ms([f["internal_test"].get("crisis_auroc") for f in folds])
    cap = ms([f["internal_test"].get("crisis_auprc") for f in folds])
    cece = ms([f["internal_test"].get("crisis_ece") for f in folds])
    sw = ms([f["internal_test"].get("op_plane_switch_rate", 0.0) for f in folds])
    print(f"{name:<16} {len(folds):>2} {fmt(*fobs,5):>15} {fmt(*mae,3):>13} {fmt(*iauc,4):>13} {fmt(*cauc,4):>13} {fmt(*cap,4):>13} {fmt(*cece,4):>11} {sw[0]*100:>7.1f}%")

print("\n" + "=" * 125)
print("2. COMPLETE 5-FOLD CV: 128-PATIENT EXTERNAL ADAPTATION (MACRO-AVG OVER AHMU/NJF/ZD)")
print("=" * 125)
print(f"{'Model + Mode':<34} {'%Tot':>6} {'fobs_pat':>15} {'MAP_MAE_pat':>13} {'IOH_AUC':>13} {'Cri_AUC':>13} {'Cri_AP':>13} {'Cri_ECE':>11}")
rows = [
    ("lightgbm", "refit_128p"),
    ("lightgbm", "warm_128p"),
    ("gru_lora", "peft_128p"),
    ("tr_lora", "peft_128p"),
    ("generic_moe", "peft_128p"),
    ("medppla", "head_only_128p"),
    ("medppla", "subspace_only_128p"),
    ("medppla", "subspace_head_128p"),
    ("medppla_randqr", "subspace_head_128p"),
    ("medppla_preop", "subspace_head_128p"),
    ("medppla_phase", "subspace_head_128p"),
    ("gru_lora", "full_128p"),
    ("tr_lora", "full_128p"),
    ("generic_moe", "full_128p"),
    ("medppla", "full_128p"),
]
for name, mode in rows:
    folds = models_5f[name]
    tot_p = folds[0].get("n_params", 0)
    ad_p = folds[0]["external_adapt"]["AHMU"][mode].get("n_adapt_params", 0)
    pct = (100.0 * ad_p / tot_p) if tot_p else 0.0
    fobs = ms([sum(f["external_adapt"][h][mode].get("fobs_mse_pat", float("nan")) for h in hosps)/3 for f in folds])
    mae = ms([sum(f["external_adapt"][h][mode].get("map_mae_pat", float("nan")) for h in hosps)/3 for f in folds])
    iauc = ms([sum(f["external_adapt"][h][mode].get("ioh_auroc", float("nan")) for h in hosps)/3 for f in folds])
    cauc = ms([sum(f["external_adapt"][h][mode].get("crisis_auroc", float("nan")) for h in hosps)/3 for f in folds])
    cap = ms([sum(f["external_adapt"][h][mode].get("crisis_auprc", float("nan")) for h in hosps)/3 for f in folds])
    cece = ms([sum(f["external_adapt"][h][mode].get("crisis_ece", float("nan")) for h in hosps)/3 for f in folds])
    print(f"{name+' ('+mode.replace('_128p','')+')':<34} {pct:>5.1f}% {fmt(*fobs,5):>15} {fmt(*mae,3):>13} {fmt(*iauc,4):>13} {fmt(*cauc,4):>13} {fmt(*cap,4):>13} {fmt(*cece,4):>11}")

print("\n" + "=" * 125)
print("3. PAIRED PATIENT-CLUSTERED BOOTSTRAP P-VALUES (128p, AHMU / NJF / ZD)")
print("=" * 125)
for pair_key in list(clin["paired_bootstrap"]["AHMU"].keys()):
    print(f"\nPair: {pair_key}")
    for h in hosps:
        r = clin["paired_bootstrap"][h][pair_key]
        fobs_s = f"dfobs={r['fobs_mse_pat']['diff']:+.5f}(p={r['fobs_mse_pat']['p_val']:.3f})" if "fobs_mse_pat" in r else "dfobs=N/A"
        mae_s = f"dMAE={r['map_mae_pat']['diff']:+.3f}(p={r['map_mae_pat']['p_val']:.3f})"
        ioh_s = f"dIOH={r['ioh']['auroc']['diff']:+.4f}[{r['ioh']['auroc']['ci95'][0]:+.4f},{r['ioh']['auroc']['ci95'][1]:+.4f}](p={r['ioh']['auroc']['p_val']:.3f})"
        cri_s = f"dCri={r['crisis']['auroc']['diff']:+.4f}[{r['crisis']['auroc']['ci95'][0]:+.4f},{r['crisis']['auroc']['ci95'][1]:+.4f}](p={r['crisis']['auroc']['p_val']:.3f})"
        print(f"  {h}: {fobs_s} | {mae_s} | {ioh_s} | {cri_s}")
