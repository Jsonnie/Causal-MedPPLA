import json

with open("nbe_r2_clinical_analysis.json") as f:
    clin = json.load(f)

hosps = ["AHMU", "NJF", "ZD"]

print("=" * 125)
print("4. CLINICAL ALARM BURDEN & LEAD TIME (MULTI-ORGAN CRISIS, THRESHOLDS FIT STRICTLY ON CAL PATIENTS)")
print("=" * 125)
cmods = ["medppla_zeroshot", "medppla_subspace_head_16p", "medppla_subspace_head_128p", "medppla_full_128p", "tr_lora_peft_128p", "gru_lora_peft_128p", "lightgbm_warm_128p"]
for op_pt in ["spec80", "sens70"]:
    print(f"\n--- Operating Point: {op_pt} (Macro-Avg across AHMU/NJF/ZD) ---")
    print(f"{'Model':<30} {'Sens':>7} {'Spec':>7} {'PPV':>7} {'F1':>7} {'FA/hr(raw)':>11} {'FA/hr(15m)':>11} {'OpDet%':>8} {'Lead(m)':>8}")
    for km in cmods:
        vals = [clin["alarm_burden"][h][km]["crisis"][op_pt] for h in hosps]
        avg = lambda k: sum(v[k] for v in vals) / 3.0
        print(f"{km:<30} {avg('sensitivity'):>7.4f} {avg('specificity'):>7.4f} {avg('ppv'):>7.4f} {avg('f1'):>7.4f} {avg('fa_per_hour_raw'):>11.3f} {avg('fa_per_hour_cool15'):>11.3f} {avg('op_event_detection_rate')*100:>7.1f}% {avg('lead_time_med_min'):>8.1f}")

print("\n" + "=" * 125)
print("5. DECISION CURVE ANALYSIS (CRISIS NET BENEFIT, MACRO-AVG OVER AHMU/NJF/ZD)")
print("=" * 125)
thrs = clin["dca"]["AHMU"]["medppla_subspace_head_128p"]["crisis"]["thresholds"]
print(f"{'Model':<30} " + " ".join(f"pt={t:.2f}" for t in thrs[:8]))
nb_all = [sum(clin["dca"][h]["medppla_subspace_head_128p"]["crisis"]["nb_all"][i] for h in hosps)/3 for i in range(8)]
print(f"{'Treat-All':<30} " + " ".join(f"{v:>7.4f}" for v in nb_all))
for km in cmods:
    nb = [sum(clin["dca"][h][km]["crisis"]["nb_model"][i] for h in hosps)/3 for i in range(8)]
    print(f"{km:<30} " + " ".join(f"{v:>7.4f}" for v in nb))

print("\n" + "=" * 125)
print("6. SUBGROUP STRATIFICATION (MACRO-AVG OVER AHMU/NJF/ZD: CRISIS AUROC / IOH AUROC / MAP MAE)")
print("=" * 125)
groups = ["phase_preCPB", "phase_onCPB", "phase_postCPB", "age_lt60", "age_60_74", "age_ge75", "sex_0", "sex_1", "asa_1_2", "asa_3", "asa_4_5"]
print(f"{'Subgroup':<16} {'SH_Cri':>8} {'Full_Cri':>9} {'TrP_Cri':>8} {'LGB_Cri':>8} | {'SH_IOH':>8} {'TrP_IOH':>8} | {'SH_MAE':>8} {'TrP_MAE':>8}")
for g in groups:
    def get_avg(km, metric):
        vs = [clin["subgroups"][h][km][g][metric] for h in hosps if g in clin["subgroups"][h][km] and metric in clin["subgroups"][h][km][g]]
        return sum(vs)/len(vs) if vs else float("nan")
    print(f"{g:<16} {get_avg('medppla_subspace_head_128p','crisis_auroc'):>8.4f} {get_avg('medppla_full_128p','crisis_auroc'):>9.4f} {get_avg('tr_lora_peft_128p','crisis_auroc'):>8.4f} {get_avg('lightgbm_warm_128p','crisis_auroc'):>8.4f} | "
          f"{get_avg('medppla_subspace_head_128p','ioh_auroc'):>8.4f} {get_avg('tr_lora_peft_128p','ioh_auroc'):>8.4f} | "
          f"{get_avg('medppla_subspace_head_128p','map_mae_win'):>8.3f} {get_avg('tr_lora_peft_128p','map_mae_win'):>8.3f}")

print("\n" + "=" * 125)
print("7. DYNAMIC PHYSIOLOGICAL REGIME ANALYSIS (6 LEARNED SUBSPACES OF MEDPPLA)")
print("=" * 125)
for c in ["INSPIRE", "AHMU", "NJF", "ZD"]:
    dr = clin["dynamic_regimes"][c]
    print(f"\n--- {c}: op_switch_rate={dr['op_switch_rate']*100:.1f}%, switches/hr={dr['switches_per_hour']:.2f}, mean_dwell={dr['mean_dwell_min']:.1f} min ---")
    print(f"{'Regime':<10} {'Occ%':>7} {'MAP':>7} {'HR':>7} {'SpO2':>7} {'CVP':>7} {'MPP':>7} {'OnCPB%':>8} {'IOH%':>7} {'Cri%':>7}")
    for rk, p in dr["profiles"].items():
        fmtv = lambda v: f"{v:>7.1f}" if v is not None else f"{'-':>7}"
        print(f"{rk:<10} {p['occupancy']*100:>6.1f}% {fmtv(p['MAP'])} {fmtv(p['HR'])} {fmtv(p['SpO2'])} {fmtv(p['CVP'])} {fmtv(p['MPP'])} {p['on_cpb_rate']*100:>7.1f}% {(p['ioh_rate'] or 0)*100:>6.1f}% {(p['crisis_rate'] or 0)*100:>6.1f}%")
    print("  Pre-Crisis Regime Trajectory (fraction in regimes 0..5):")
    for lag in ["t_minus_15m", "t_minus_10m", "t_minus_5m", "t_minus_0m"]:
        vals = dr["pre_crisis_trajectory"][lag]
        print(f"    {lag:<12}: " + "  ".join(f"R{k}:{v*100:4.1f}%" for k, v in enumerate(vals)))
