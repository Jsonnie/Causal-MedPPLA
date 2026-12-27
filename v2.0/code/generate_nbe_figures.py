import os
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Nature Biomedical Engineering visual style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(BASE_DIR, "results")
OUT_DIR = os.path.join(BASE_DIR, "manuscript", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

with open(os.path.join(RES_DIR, "nbe_r1_baselines.json")) as f: b012 = json.load(f)
with open(os.path.join(RES_DIR, "nbe_r2_baselines_f34.json")) as f: b34 = json.load(f)
with open(os.path.join(RES_DIR, "nbe_r1_medppla.json")) as f: m012 = json.load(f)
with open(os.path.join(RES_DIR, "nbe_r2_medppla_f34.json")) as f: m34 = json.load(f)
with open(os.path.join(RES_DIR, "nbe_r2_clinical_analysis.json")) as f: clin = json.load(f)

models_5f = {}
for k in ["lightgbm", "gru_lora", "tr_lora", "generic_moe"]:
    models_5f[k] = b012[k] + b34[k]
for k in ["medppla", "medppla_randqr", "medppla_preop", "medppla_phase"]:
    models_5f[k] = m012[k] + m34[k]

HOSPS = ["AHMU", "NJF", "ZD"]
PAL = {
    "medppla_sh": "#1B4F72",      # deep navy
    "medppla_full": "#0E6251",    # dark teal
    "tr_lora": "#D35400",         # burnt orange
    "gru_lora": "#8E44AD",        # purple
    "generic_moe": "#7F8C8D",     # slate gray
    "head_only": "#5DADE2",       # light blue
    "randqr": "#E67E22",          # amber
    "preop": "#C0392B",           # crimson
    "phase": "#2E86C1",           # medium blue
    "lgb": "#27AE60",             # emerald green
    "zeroshot": "#95A5A6",        # cool gray
}

def ms(vals):
    arr = np.array([v for v in vals if v is not None and not np.isnan(v)], dtype=float)
    if len(arr) == 0:
        return np.nan, np.nan
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

def get_5f_macro(model, mode, metric):
    folds = models_5f[model]
    vals = []
    for f in folds:
        if mode == "zeroshot":
            vals.append(np.mean([f["external_zeroshot"][h][metric] for h in HOSPS]))
        else:
            vals.append(np.mean([f["external_adapt"][h][mode][metric] for h in HOSPS]))
    return ms(vals)

def get_5f_hosp(model, mode, hosp, metric):
    folds = models_5f[model]
    if mode == "zeroshot":
        return ms([f["external_zeroshot"][hosp][metric] for f in folds])
    return ms([f["external_adapt"][hosp][mode][metric] for f in folds])

# ==============================================================================
# FIG 1: Conceptual & Architectural Overview (Clean Nature Vector Diagram)
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, body="", title_color="#111111", lw=1.1, fs=7.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if body:
            ax.text(x + w/2, y + h - 2.2, title, ha="center", va="top", fontsize=fs+0.5, fontweight="bold", color=title_color)
            ax.text(x + w/2, y + h/2 - 1.3, body, ha="center", va="center", fontsize=fs-0.3, color="#222222", linespacing=1.35)
        else:
            ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color, linespacing=1.3)

    def arrow(x1, y1, x2, y2, color="#333333", ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=color, lw=1.2, linestyle=ls))

    # Panel headers
    ax.text(1.5, 42.0, "a   Strictly pre-treatment inputs", fontsize=9.2, fontweight="bold", color="#1B4F72")
    ax.text(30.5, 42.0, "b   Dynamic orthonormal subspace projection (MedPPLA)", fontsize=9.2, fontweight="bold", color="#1B4F72")
    ax.text(74.5, 42.0, "c   Cross-hospital transfer", fontsize=9.2, fontweight="bold", color="#1B4F72")

    # Panel dividers
    ax.plot([28.5, 28.5], [2, 40.5], color="#CCCCCC", lw=0.8, ls="--")
    ax.plot([72.5, 72.5], [2, 40.5], color="#CCCCCC", lw=0.8, ls="--")

    # Panel A: Inputs
    box(1.5, 24.5, 25.0, 14.5, "#EBF5FB", "#2E86C1",
        "16-min Physiological History",
        "40 channels (MAP, HR, SpO2, CVP,\nMPP, ABG, BIS, missingness masks)\n+ Lagged drug load (t-15 .. t-1)\nNo current action (leak-free)")
    box(1.5, 11.5, 25.0, 10.5, "#F4ECF7", "#7D3C98",
        "Preoperative & CPB Context",
        "Age, sex, BMI, ASA class, labs\nIntraoperative CPB phase\n(Pre-CPB / On-CPB / Post-CPB)")
    box(1.5, 2.5, 25.0, 6.8, "#FEF9E7", "#B7950B",
        "Shared Physiological Encoder",
        "64-D latent state z_t  +  GRU fast dynamics d_t")
    arrow(14.0, 24.3, 14.0, 22.3)
    arrow(14.0, 11.3, 14.0, 9.6)

    # Panel B: MedPPLA Core
    box(30.5, 27.5, 19.5, 11.5, "#EAF2F8", "#1B4F72",
        "Dynamic Regime Router",
        "Soft weights  π_t = softmax(g(z_t, p, c))\nSwitches 2.4–3.5×/hr across\n6 physiological risk regimes")
    box(30.5, 11.5, 19.5, 13.5, "#E8F8F5", "#117A65",
        "6 Orthonormal Subspaces",
        "QR-enforced  U_k^T U_k = I_24\nOverlap penalty  ||U_k^T U_l||_F^2\nProjection  q_{k,t} = U_k^T (z_t - c_k)\nResidual subspace dynamics Δq_k")
    box(30.5, 2.0, 19.5, 7.6, "#FDEDEC", "#B03A2E",
        "Population + Subspace Residual",
        r"$z_{t+h} = z_t + f_{\mathrm{pop}}(z_t,d_t)$" + "\n" + r"$+ \frac{1}{2}\sum_k \pi_{t,k} U_k \Delta q_k$", fs=7.0)

    arrow(26.8, 6.0, 30.2, 17.5, color="#1B4F72")
    arrow(26.8, 16.5, 30.2, 33.0, color="#7D3C98")
    arrow(40.2, 27.3, 40.2, 25.3, color="#1B4F72")
    arrow(40.2, 11.3, 40.2, 9.6, color="#117A65")

    # Panel B Outputs
    box(52.5, 24.5, 18.0, 14.5, "#E8F6F3", "#0E6251",
        "12-Channel Forecasts",
        "5-, 10-, 15-min multi-organ\ntrajectories + MAP (mmHg)\n(fobs_dec, fmap_dec)")
    box(52.5, 6.0, 18.0, 15.5, "#FEF5E7", "#CA6F1E",
        "Calibrated Crisis Risk",
        "Quadratic energy mixture\n" + r"$e_{k,m} = \|\Lambda^{1/2}(q_k-\mu_{k,m})\|^2$" + "\nIOH & Multi-Organ Crisis\nLeak-free local Platt scaling", fs=7.1)

    arrow(50.3, 6.0, 52.2, 28.0, color="#0E6251")
    arrow(50.3, 18.0, 52.2, 14.0, color="#CA6F1E")

    # Panel C: Cross-Hospital Transfer
    box(74.5, 25.5, 24.0, 13.5, "#F2F4F4", "#566573",
        "4-Hospital Validation Cohort",
        "Source (Korea): INSPIRE (2,673 ops)\nExternal (China, 0 overlap):\n  AHMU: 4,127 ops  |  NJF: 16,387 ops\n  ZD: 2,183 ops  (Total: 25,370 ops)")
    box(74.5, 13.0, 24.0, 10.5, "#D4E6F1", "#1B4F72",
        "Subspace+Head PEFT (9.9%)",
        "90.1% backbone frozen\nUpdates U_k, router, heads & Platt\non 16–128 target patients\nBest PEFT + lowest ECE (0.024)")
    box(74.5, 2.5, 24.0, 8.5, "#D1F2EB", "#0E6251",
        "Full Fine-Tuning (100%)",
        "Best 12-ch MSE (0.1581), MAP MAE\n(8.79 mmHg) & Crisis AUROC (0.8152)\nwhen ≥128 patients available")
    arrow(70.8, 31.0, 74.2, 31.0, color="#566573")
    arrow(86.5, 25.3, 86.5, 23.8, color="#1B4F72")
    arrow(86.5, 12.8, 86.5, 11.3, color="#0E6251")

    plt.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig1_nbe_framework.png"), bbox_inches="tight")
    plt.close(fig)

# ==============================================================================
# FIG 2: 5-Fold Cross-Hospital Adaptation & Calibration Curves (4 panels)
# ==============================================================================
def make_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))
    budgets_x = [0, 16, 64, 128]
    x_pos = np.arange(len(budgets_x))

    # Panel A: 12-channel trajectory MSE curve (0 -> 16 -> 64 -> 128p)
    ax = axes[0, 0]
    curves_a = [
        ("MedPPLA (Full, 100%)", "medppla", "full", PAL["medppla_full"], "-o", 2.0),
        ("MedPPLA (Subspace+Head, 9.9%)", "medppla", "subspace_head", PAL["medppla_sh"], "-s", 2.2),
        ("MedPPLA (Head-Only, 3.6%)", "medppla", "head_only", PAL["head_only"], "--^", 1.5),
        ("Transformer-LoRA (PEFT, 6.0%)", "tr_lora", "peft", PAL["tr_lora"], "--D", 1.6),
        ("GRU-LoRA (PEFT, 8.3%)", "gru_lora", "peft", PAL["gru_lora"], ":v", 1.6),
        ("MedPPLA (Subspace-Only, 6.3%)", "medppla", "subspace_only", "#B03A2E", ":x", 1.5),
    ]
    for label, mod, md, col, sty, lw in curves_a:
        ys, es = [], []
        for b in budgets_x:
            mu, sd = get_5f_macro(mod, "zeroshot" if b == 0 else f"{md}_{b}p", "fobs_mse_pat")
            ys.append(mu); es.append(sd)
        ax.errorbar(x_pos, ys, yerr=es, fmt=sty, color=col, lw=lw, ms=5, capsize=2.5, label=label)
    ax.set_xticks(x_pos); ax.set_xticklabels(["0\n(Zero-shot)", "16", "64", "128"])
    ax.set_xlabel("Target hospital calibration patients")
    ax.set_ylabel("12-channel trajectory MSE (patient-weighted ↓)")
    ax.set_title("a   Multi-organ trajectory transfer (5-fold, 3-hospital avg)", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: MAP MAE (mmHg) curve + Naive baseline
    ax = axes[0, 1]
    naive_5m = np.mean([b012["naive"][h]["mean_5min"]["map_mae_pat"] for h in HOSPS])
    ax.axhline(naive_5m, color="#555555", ls="--", lw=1.1, label=f"Naive 5-min mean ({naive_5m:.2f} mmHg)")
    curves_b = [
        ("MedPPLA (Full, 100%)", "medppla", "full", PAL["medppla_full"], "-o", 2.0),
        ("MedPPLA (Subspace+Head, 9.9%)", "medppla", "subspace_head", PAL["medppla_sh"], "-s", 2.2),
        ("LightGBM (Warm-Start)", "lightgbm", "warm", PAL["lgb"], "-.^", 1.8),
        ("Transformer-LoRA (PEFT, 6.0%)", "tr_lora", "peft", PAL["tr_lora"], "--D", 1.6),
        ("GRU-LoRA (PEFT, 8.3%)", "gru_lora", "peft", PAL["gru_lora"], ":v", 1.6),
    ]
    for label, mod, md, col, sty, lw in curves_b:
        ys, es = [], []
        for b in budgets_x:
            mu, sd = get_5f_macro(mod, "zeroshot" if b == 0 else f"{md}_{b}p", "map_mae_pat")
            ys.append(mu); es.append(sd)
        ax.errorbar(x_pos, ys, yerr=es, fmt=sty, color=col, lw=lw, ms=5, capsize=2.5, label=label)
    ax.set_xticks(x_pos); ax.set_xticklabels(["0\n(Zero-shot)", "16", "64", "128"])
    ax.set_xlabel("Target hospital calibration patients")
    ax.set_ylabel("MAP MAE (mmHg, patient-weighted ↓)")
    ax.set_title("b   Blood pressure forecast error vs naive baseline", loc="left")
    ax.set_ylim(8.65, 10.85)
    ax.legend(frameon=False, loc="center right", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 128-patient IOH & Crisis AUROC bar comparison
    ax = axes[1, 0]
    bar_specs = [
        ("MedPPLA\nFull", "medppla", "full_128p", PAL["medppla_full"]),
        ("GRU-LoRA\nFull", "gru_lora", "full_128p", "#A569BD"),
        ("Tr-LoRA\nFull", "tr_lora", "full_128p", "#EB984E"),
        ("LightGBM\nWarm", "lightgbm", "warm_128p", PAL["lgb"]),
        ("MedPPLA\nSub+Head", "medppla", "subspace_head_128p", PAL["medppla_sh"]),
        ("Tr-LoRA\nPEFT", "tr_lora", "peft_128p", PAL["tr_lora"]),
        ("GRU-LoRA\nPEFT", "gru_lora", "peft_128p", PAL["gru_lora"]),
        ("Generic\nMoE PEFT", "generic_moe", "peft_128p", PAL["generic_moe"]),
    ]
    x = np.arange(len(bar_specs))
    w = 0.36
    ioh_m, ioh_s, cri_m, cri_s = [], [], [], []
    for _, mod, md, _ in bar_specs:
        im, isd = get_5f_macro(mod, md, "ioh_auroc")
        cm, csd = get_5f_macro(mod, md, "crisis_auroc")
        ioh_m.append(im); ioh_s.append(isd); cri_m.append(cm); cri_s.append(csd)
    b1 = ax.bar(x - w/2, ioh_m, w, yerr=ioh_s, capsize=2, color="#2E86C1", alpha=0.9, label="IOH AUROC")
    b2 = ax.bar(x + w/2, cri_m, w, yerr=cri_s, capsize=2, color="#1B4F72", alpha=0.95, label="Multi-Organ Crisis AUROC")
    ax.axvline(3.5, color="#888888", ls="--", lw=0.8)
    ax.text(1.5, 0.824, "Full / Tree", ha="center", fontsize=7.2, color="#444444", fontweight="bold")
    ax.text(5.5, 0.824, "PEFT (2–10% params)", ha="center", fontsize=7.2, color="#1B4F72", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in bar_specs], fontsize=6.8)
    ax.set_ylim(0.70, 0.835)
    ax.set_ylabel("AUROC (↑)")
    ax.set_title("c   128-patient external discrimination (5-fold avg)", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, loc="lower left", fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Leak-Free Crisis ECE Calibration Curve (PEFT vs Full!)
    ax = axes[1, 1]
    curves_d = [
        ("MedPPLA (Subspace+Head, 9.9%)", "medppla", "subspace_head", PAL["medppla_sh"], "-s", 2.3),
        ("MedPPLA (Head-Only, 3.6%)", "medppla", "head_only", PAL["head_only"], "--^", 1.6),
        ("Transformer-LoRA (PEFT, 6.0%)", "tr_lora", "peft", PAL["tr_lora"], "--D", 1.6),
        ("MedPPLA (Full, 100%)", "medppla", "full", PAL["medppla_full"], "-o", 2.0),
        ("Transformer-LoRA (Full, 100%)", "tr_lora", "full", "#C0392B", ":o", 1.7),
    ]
    for label, mod, md, col, sty, lw in curves_d:
        ys, es = [], []
        for b in budgets_x:
            mu, sd = get_5f_macro(mod, "zeroshot" if b == 0 else f"{md}_{b}p", "crisis_ece")
            ys.append(mu); es.append(sd)
        ax.errorbar(x_pos, ys, yerr=es, fmt=sty, color=col, lw=lw, ms=5, capsize=2.5, label=label)
    ax.annotate("Full fine-tuning\noverfits calibration\n(ECE 0.071 vs 0.041)",
                xy=(1, 0.0713), xytext=(1.55, 0.125),
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.0),
                fontsize=7.0, color="#922B21", fontweight="bold")
    ax.set_xticks(x_pos); ax.set_xticklabels(["0\n(Zero-shot)", "16", "64", "128"])
    ax.set_xlabel("Target hospital calibration patients")
    ax.set_ylabel("Crisis Expected Calibration Error (ECE ↓)")
    ax.set_title("d   Leak-free calibration: PEFT prevents small-sample overfitting", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.2)
    fig.savefig(os.path.join(OUT_DIR, "fig2_nbe_adaptation_curves.png"), bbox_inches="tight")
    plt.close(fig)

# ==============================================================================
# FIG 3: Mechanistic Controls (Learned vs Random QR; Dynamic vs Static Routing)
# ==============================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    x = np.arange(3)
    w = 0.19

    # Panel A: IOH AUROC per hospital across mechanistic ablations
    ax = axes[0]
    specs = [
        ("MedPPLA (Sub+Head)", "medppla", "subspace_head_128p", PAL["medppla_sh"]),
        ("RandQR (Frozen QR)", "medppla_randqr", "subspace_head_128p", PAL["randqr"]),
        ("PreopRoute (Static)", "medppla_preop", "subspace_head_128p", PAL["preop"]),
        ("Head-Only", "medppla", "head_only_128p", PAL["head_only"]),
    ]
    for i, (lab, mod, md, col) in enumerate(specs):
        ys, es = [], []
        for h in HOSPS:
            mu, sd = get_5f_hosp(mod, md, h, "ioh_auroc")
            ys.append(mu); es.append(sd)
        ax.bar(x + (i - 1.5)*w, ys, w, yerr=es, capsize=2.2, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(["AHMU\n(n=3,714)", "NJF\n(n=3,500)", "ZD\n(n=1,964)"])
    ax.set_ylim(0.67, 0.785)
    ax.set_ylabel("IOH AUROC (5-fold mean ± s.d. ↑)")
    ax.set_title("a   IOH transfer: learned dynamic subspaces vs controls", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Crisis AUROC per hospital across mechanistic ablations
    ax = axes[1]
    for i, (lab, mod, md, col) in enumerate(specs):
        ys, es = [], []
        for h in HOSPS:
            mu, sd = get_5f_hosp(mod, md, h, "crisis_auroc")
            ys.append(mu); es.append(sd)
        ax.bar(x + (i - 1.5)*w, ys, w, yerr=es, capsize=2.2, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(["AHMU\n(n=3,714)", "NJF\n(n=3,500)", "ZD\n(n=1,964)"])
    ax.set_ylim(0.71, 0.875)
    ax.set_ylabel("Multi-Organ Crisis AUROC (5-fold mean ± s.d. ↑)")
    ax.set_title("b   Crisis transfer: learned dynamic subspaces vs controls", loc="left")
    ax.text(1, 0.768, "*** p<0.001\nvs all controls", ha="center", fontsize=6.9, color="#1B4F72", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.2)
    fig.savefig(os.path.join(OUT_DIR, "fig3_nbe_mechanisms.png"), bbox_inches="tight")
    plt.close(fig)

# ==============================================================================
# FIG 4: Clinical Utility (DCA, Alarm Burden FA/hr, Lead Time)
# ==============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))

    # Panel A: DCA Macro-3Hosp
    ax = axes[0]
    thrs = clin["dca"]["AHMU"]["medppla_subspace_head_128p"]["crisis"]["thresholds"][:8]
    nb_all = [np.mean([clin["dca"][h]["medppla_subspace_head_128p"]["crisis"]["nb_all"][i] for h in HOSPS]) for i in range(8)]
    ax.plot(thrs, nb_all, color="#444444", ls="--", lw=1.1, label="Treat all")
    ax.axhline(0, color="#888888", ls=":", lw=1.0, label="Treat none")
    dca_specs = [
        ("MedPPLA Zero-shot (0p)", "medppla_zeroshot", "#C0392B", "-.x", 1.6),
        ("MedPPLA Sub+Head (16p)", "medppla_subspace_head_16p", "#5DADE2", "--^", 1.7),
        ("MedPPLA Sub+Head (128p)", "medppla_subspace_head_128p", PAL["medppla_sh"], "-s", 2.2),
        ("MedPPLA Full (128p)", "medppla_full_128p", PAL["medppla_full"], "-o", 1.8),
        ("Tr-LoRA PEFT (128p)", "tr_lora_peft_128p", PAL["tr_lora"], ":D", 1.5),
    ]
    for lab, km, col, sty, lw in dca_specs:
        nb = [np.mean([clin["dca"][h][km]["crisis"]["nb_model"][i] for h in HOSPS]) for i in range(8)]
        ax.plot(thrs, nb, sty, color=col, lw=lw, ms=4, label=lab)
    ax.set_ylim(-0.08, 0.17)
    ax.set_xlabel("Decision threshold probability (p_t)")
    ax.set_ylabel("Net benefit (3-hospital avg)")
    ax.set_title("a   Decision curve analysis (Crisis)", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=6.5)
    ax.grid(alpha=0.25)

    # Panel B: Alarm Burden (FA/hr 15-min cooldown vs Sensitivity at spec80 & sens70)
    ax = axes[1]
    ab_specs = [
        ("Zero-shot\n(0p)", "medppla_zeroshot", "#C0392B"),
        ("Sub+Head\n(16p)", "medppla_subspace_head_16p", "#5DADE2"),
        ("Sub+Head\n(128p)", "medppla_subspace_head_128p", PAL["medppla_sh"]),
        ("Tr-LoRA\nPEFT", "tr_lora_peft_128p", PAL["tr_lora"]),
        ("LightGBM\nWarm", "lightgbm_warm_128p", PAL["lgb"]),
    ]
    x = np.arange(len(ab_specs))
    fa_s80 = [np.mean([clin["alarm_burden"][h][km]["crisis"]["spec80"]["fa_per_hour_cool15"] for h in HOSPS]) for _, km, _ in ab_specs]
    fa_s70 = [np.mean([clin["alarm_burden"][h][km]["crisis"]["sens70"]["fa_per_hour_cool15"] for h in HOSPS]) for _, km, _ in ab_specs]
    det_s70 = [np.mean([clin["alarm_burden"][h][km]["crisis"]["sens70"]["op_event_detection_rate"]*100 for h in HOSPS]) for _, km, _ in ab_specs]
    w = 0.36
    ax.bar(x - w/2, fa_s80, w, color="#2E86C1", alpha=0.9, label="FA/hr @ spec80")
    ax.bar(x + w/2, fa_s70, w, color="#1B4F72", alpha=0.9, label="FA/hr @ sens70")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, det_s70, "-o", color="#D35400", lw=1.8, ms=5, label="Op detection % @ sens70")
    ax2.set_ylabel("Surgeries with crisis detected (%)", color="#D35400", fontsize=7.8)
    ax2.tick_params(axis="y", labelcolor="#D35400")
    ax2.set_ylim(55, 105)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in ab_specs], fontsize=6.9)
    ax.set_ylabel("False alarms / operating hour (15-min cooldown ↓)")
    ax.set_title("b   Alarm burden & surgery detection", loc="left")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=6.4)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Per-hospital Lead Time & Specificity Restoration (0p -> 16p -> 128p)
    ax = axes[2]
    xh = np.arange(3)
    w = 0.25
    for idx_m, (lab, km, col) in enumerate([
        ("Zero-shot (0p)", "medppla_zeroshot", "#C0392B"),
        ("Sub+Head (16p)", "medppla_subspace_head_16p", "#5DADE2"),
        ("Sub+Head (128p)", "medppla_subspace_head_128p", PAL["medppla_sh"]),
    ]):
        specs_v = [clin["alarm_burden"][h][km]["crisis"]["spec80"]["specificity"]*100 for h in HOSPS]
        ax.bar(xh + (idx_m - 1)*w, specs_v, w, color=col, label=lab)
    ax.axhline(80.0, color="#333333", ls="--", lw=1.0, label="Target specificity (80%)")
    ax.set_xticks(xh); ax.set_xticklabels(["AHMU\n(Lead 11m)", "NJF\n(Lead 10m)", "ZD\n(Lead 11m)"], fontsize=7.5)
    ax.set_ylim(35, 102)
    ax.set_ylabel("Realized test specificity (%)")
    ax.set_title("c   Operating-point stability across hospitals", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, loc="upper right", fontsize=6.4, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.0)
    fig.savefig(os.path.join(OUT_DIR, "fig4_nbe_clinical_utility.png"), bbox_inches="tight")
    plt.close(fig)

# ==============================================================================
# FIG 5: Subgroup Stratification (11 Clinical Subgroups)
# ==============================================================================
def make_fig5():
    groups = [
        ("phase_preCPB", "Pre-CPB"), ("phase_onCPB", "On-CPB"), ("phase_postCPB", "Post-CPB"),
        ("age_lt60", "Age < 60"), ("age_60_74", "Age 60–74"), ("age_ge75", "Age ≥ 75"),
        ("sex_0", "Sex: Female/0"), ("sex_1", "Sex: Male/1"),
        ("asa_1_2", "ASA I–II"), ("asa_3", "ASA III"), ("asa_4_5", "ASA IV–V"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), sharey=True)
    y = np.arange(len(groups))[::-1]

    def gavg(km, g, met):
        vs = [clin["subgroups"][h][km][g][met] for h in HOSPS if g in clin["subgroups"][h][km] and met in clin["subgroups"][h][km][g]]
        return float(np.mean(vs))

    for ax, met, title, xlim in [
        (axes[0], "crisis_auroc", "a   Multi-Organ Crisis AUROC by subgroup", (0.745, 0.825)),
        (axes[1], "ioh_auroc", "b   Intraoperative Hypotension (IOH) AUROC", (0.700, 0.785)),
    ]:
        sh = [gavg("medppla_subspace_head_128p", g, met) for g, _ in groups]
        fl = [gavg("medppla_full_128p", g, met) for g, _ in groups]
        tr = [gavg("tr_lora_peft_128p", g, met) for g, _ in groups]
        lg = [gavg("lightgbm_warm_128p", g, met) for g, _ in groups]

        for yi, v_tr, v_sh in zip(y, tr, sh):
            ax.plot([v_tr, v_sh], [yi, yi], color="#BDC3C7", lw=1.6, zorder=1)
        ax.scatter(tr, y, color=PAL["tr_lora"], marker="D", s=34, zorder=3, label="Transformer-LoRA (PEFT)")
        ax.scatter(sh, y, color=PAL["medppla_sh"], marker="s", s=42, zorder=4, label="MedPPLA (Subspace+Head)")
        ax.scatter(fl, y, color=PAL["medppla_full"], marker="o", s=36, zorder=3, label="MedPPLA (Full)")
        ax.scatter(lg, y, color=PAL["lgb"], marker="^", s=34, zorder=2, label="LightGBM (Warm)")
        for sep in [2.5, 4.5, 7.5]:
            ax.axhline(sep, color="#E5E8E8", lw=0.8)
        ax.set_xlim(*xlim)
        ax.set_xlabel("AUROC (3-hospital macro-average ↑)")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=0.25)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in groups], fontsize=8.0)
    axes[1].legend(frameon=False, loc="lower right", fontsize=7.2)

    plt.tight_layout(pad=1.0)
    fig.savefig(os.path.join(OUT_DIR, "fig5_nbe_subgroups.png"), bbox_inches="tight")
    plt.close(fig)

# ==============================================================================
# FIG 6: Dynamic Physiological Regimes & Pre-Crisis Trajectory Shifts
# ==============================================================================
def make_fig6():
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7))

    # Panel A: Cross-hospital Crisis Incidence by Learned Regime (0..5)
    ax = axes[0]
    mat = np.zeros((4, 6))
    centers = ["INSPIRE", "AHMU", "NJF", "ZD"]
    for i, c in enumerate(centers):
        for k in range(6):
            mat[i, k] = (clin["dynamic_regimes"][c]["profiles"][f"regime_{k}"]["crisis_rate"] or 0.0) * 100
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=8, vmax=42)
    for i in range(4):
        for k in range(6):
            ax.text(k, i, f"{mat[i, k]:.1f}%", ha="center", va="center",
                    fontsize=7.3, color="white" if mat[i, k] > 28 else "#111111", fontweight="bold")
    ax.set_xticks(range(6)); ax.set_xticklabels([f"R{k}" for k in range(6)])
    ax.set_yticks(range(4)); ax.set_yticklabels(centers)
    ax.set_xlabel("Learned orthonormal subspace (regime)")
    ax.set_title("a   Crisis rate across dynamic regimes (%)", loc="left")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=7)

    # Panel B: NJF (largest external hospital) 6x6 Within-Surgery Markov Transition Matrix
    ax = axes[1]
    tmat = np.array(clin["dynamic_regimes"]["NJF"]["transition_matrix"]) * 100
    im2 = ax.imshow(tmat, cmap="Blues", aspect="auto", vmin=0, vmax=75)
    for i in range(6):
        for j in range(6):
            if tmat[i, j] >= 2.0:
                ax.text(j, i, f"{tmat[i, j]:.0f}", ha="center", va="center",
                        fontsize=6.8, color="white" if tmat[i, j] > 38 else "#111111")
    ax.set_xticks(range(6)); ax.set_xticklabels([f"R{k}" for k in range(6)])
    ax.set_yticks(range(6)); ax.set_yticklabels([f"R{k}" for k in range(6)])
    ax.set_xlabel("Next regime at t + 5 min")
    ax.set_ylabel("Current regime at t")
    ax.set_title("b   Within-surgery transition matrix (NJF, %)", loc="left")
    cb2 = plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cb2.ax.tick_params(labelsize=7)

    # Panel C: Pre-Crisis Regime Shift (t-15m -> t=0m): Exit from Stable Regime R3
    ax = axes[2]
    lags = ["t-15m", "t-10m", "t-5m", "Onset\n(t=0)"]
    lx = np.arange(4)
    for c, col, mk in [("AHMU", "#1B4F72", "-s"), ("NJF", "#0E6251", "-o"), ("ZD", "#D35400", "-^")]:
        r3 = [clin["dynamic_regimes"][c]["pre_crisis_trajectory"][f"t_minus_{m}m"][3] * 100 for m in [15, 10, 5, 0]]
        ax.plot(lx, r3, mk, color=col, lw=2.0, ms=5.5, label=f"{c} (Stable R3)")
    # Also plot high-risk unstable regime sum (R0+R4 for AHMU, R4+R5 for NJF, R0+R1 for ZD)
    ahmu_hi = [(clin["dynamic_regimes"]["AHMU"]["pre_crisis_trajectory"][f"t_minus_{m}m"][0] +
                clin["dynamic_regimes"]["AHMU"]["pre_crisis_trajectory"][f"t_minus_{m}m"][4]) * 100 for m in [15, 10, 5, 0]]
    zd_hi = [(clin["dynamic_regimes"]["ZD"]["pre_crisis_trajectory"][f"t_minus_{m}m"][0] +
              clin["dynamic_regimes"]["ZD"]["pre_crisis_trajectory"][f"t_minus_{m}m"][1]) * 100 for m in [15, 10, 5, 0]]
    ax.plot(lx, ahmu_hi, "--s", color="#1B4F72", alpha=0.65, lw=1.5, ms=4.5, label="AHMU (High-risk R0+R4)")
    ax.plot(lx, zd_hi, "--^", color="#D35400", alpha=0.65, lw=1.5, ms=4.5, label="ZD (High-risk R0+R1)")
    ax.set_xticks(lx); ax.set_xticklabels(lags)
    ax.set_ylabel("Share of pre-crisis surgeries (%)")
    ax.set_title("c   Pre-crisis exit from stable R3", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.4, ncol=1)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.0)
    fig.savefig(os.path.join(OUT_DIR, "fig6_nbe_dynamic_regimes.png"), bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Generated all 6 NBE figures in", OUT_DIR)
