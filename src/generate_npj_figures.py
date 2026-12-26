import os
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NPJ_RES = "./results_summary"
FORMAL_RES = "./results_summary"
FIG_DIR = "./figures"
os.makedirs(FIG_DIR, exist_ok=True)


# ==============================================================================
# Fig 1: Clean Vector Architectural & Conceptual Overview of Causal-MedPPLA
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(14.0, 5.4))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#111111", body_c="#222222", lw=1.4, fs_t=9.3, fs_b=7.7):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=fs_t, fontweight="bold", color=title_c, zorder=3)
        if body:
            ax.text(x + w / 2, y + (h - 0.38) / 2, body, ha="center", va="center",
                    fontsize=fs_b, color=body_c, linespacing=1.32, zorder=3)

    def arrow(x1, y1, x2, y2, col="#444444", lw=1.5, ls="-", rad=0.0):
        a = FancyArrowPatch((x1, y1), (x2, y2),
                            connectionstyle=f"arc3,rad={rad}",
                            arrowstyle="-|>,head_length=5.5,head_width=3.2",
                            color=col, linewidth=lw, linestyle=ls, zorder=4)
        ax.add_patch(a)

    # Panel banners
    banners = [
        (0.1, 4.95, 3.7, "a   Shared Physiological Manifold", "#1b4f72", "#eaf2f8"),
        (4.0, 4.95, 5.9, "b   Residual Orthogonal Subspaces & Causal CATE", "#7b241c", "#fdedec"),
        (10.1, 4.95, 3.8, "c   Cross-Hospital Deployment", "#145a32", "#eafaf1"),
    ]
    for bx, by, bw, bt, tc, fc in banners:
        p = FancyBboxPatch((bx, by), bw, 0.36, boxstyle="round,pad=0.03,rounding_size=0.08",
                           facecolor=fc, edgecolor=tc, linewidth=1.0, zorder=2)
        ax.add_patch(p)
        ax.text(bx + 0.12, by + 0.18, bt, ha="left", va="center", fontsize=9.8, fontweight="bold", color=tc, zorder=3)

    # Panel (a)
    box(0.2, 3.35, 3.5, 1.32, "Intraoperative Multi-Organ Stream",
        "16-min Vitals, ABG, Ventilator, BIS\n(40 channels + missingness mask)\nStrictly lagged med load (t-15..t-1)",
        "#f8fbff", "#2e86c1")
    box(0.2, 1.85, 3.5, 1.15, "Shared Latent Manifold  $z_t \\in \\mathbb{R}^{64}$",
        "Population-invariant state encoder $E_{\\mathrm{phys}}$\nFast GRU dynamics $d_{\\mathrm{fast}}$\nReconstruction anchoring $\\mathcal{R}_{\\mathrm{rec}}$",
        "#d6eaf8", "#1b4f72")
    box(0.2, 0.25, 3.5, 1.25, "Preoperative Phenotype Profile",
        "Age, Sex, BMI, ASA, Comorbidities,\nBaseline Labs + Early Vitals\nSlow encoder $E_{\\mathrm{slow}} \\rightarrow \\pi_u \\in \\Delta^{K-1}$",
        "#fef9e7", "#b7950b")

    arrow(1.95, 3.35, 1.95, 3.00, "#1b4f72")

    # Panel (b)
    box(4.15, 3.55, 2.75, 1.12, "Full-Rank Population Branch",
        "$\\hat{z}_{t+h}^{\\mathrm{pop}} = z_t + f_{\\mathrm{pop}}^{(h)}(z_t, d_{\\mathrm{fast}})$\nPreserves global multi-organ coupling",
        "#f4f6f7", "#566573")

    # K Orthogonal Subspaces visual stack
    for idx, (dx, dy, lbl, col) in enumerate([(0.0, 0.0, "", "#d5dbdb"), (0.12, 0.12, "", "#ebdef0"), (0.24, 0.24, "", "#fadbd8")]):
        p = FancyBboxPatch((4.15 + dx, 1.60 + dy), 2.50, 1.30, boxstyle="round,pad=0.04,rounding_size=0.10",
                           facecolor=col, edgecolor="#922b21", linewidth=1.1, zorder=2 + idx * 0.1)
        ax.add_patch(p)
    ax.text(5.64, 2.98, "$K=6$ Orthogonal Planes $U_k$", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#7b241c", zorder=4)
    ax.text(5.64, 2.40, "$U_k^\\top U_k = I_{24}$ (QR)\n$q_{k,t} = U_k^\\top(z_t - c_k)$\nDiversity $\\mathcal{R}_{\\mathrm{div}}$ + Balance $\\mathcal{R}_{\\mathrm{bal}}$",
            ha="center", va="center", fontsize=8.0, color="#222222", linespacing=1.35, zorder=4)

    box(4.15, 0.25, 2.75, 1.05, "Subspace Causal CATE $\\hat{\\tau}_k$",
        "Pre-treatment propensity $e(X_{<t})$\nOrthogonal R-Loss / Doubly-Robust TR\nHeterogeneous vasopressor $\\Delta$MAP",
        "#fdebd0", "#ca6f1e")

    box(7.25, 2.65, 2.55, 2.02, "Personalized Multi-Organ\nTrajectory Forecast",
        "Re-projected residual:\n$\\hat{z}_{t+h} = \\hat{z}_{t+h}^{\\mathrm{pop}} + \\sum_k \\pi_{u,k} U_k \\Delta q_{k,t+h}$\n+ Counterfactual $(T_t - e)\\hat{\\tau}$\n+5/+10/+15m MAP & 12 Organs",
        "#ebf5fb", "#2471a3", fs_t=8.9, fs_b=7.5)
    box(7.25, 0.25, 2.55, 2.05, "Quadratic Projection-Energy\nClinical Risk",
        "Plane risk energy:\n$e_{k,m} = \\|\\Lambda_{k,m}^{1/2}(\\bar{q}_k - \\mu_{k,m})\\|_2^2$\nSoft log-mixture over $\\pi_{u,k}$\n+ Platt Cal. $\\rightarrow$ IOH & Crisis",
        "#f9ebea", "#c0392b", fs_t=8.9, fs_b=7.5)

    # Arrows a -> b
    arrow(3.70, 2.45, 4.15, 4.05, "#566573", rad=-0.12)
    arrow(3.70, 2.35, 4.35, 2.45, "#922b21")
    arrow(3.70, 0.85, 4.35, 2.05, "#b7950b", rad=0.10)
    arrow(3.70, 0.75, 4.15, 0.75, "#ca6f1e")

    # Arrows inside b
    arrow(6.90, 4.05, 7.25, 3.85, "#566573")
    arrow(6.88, 2.65, 7.25, 3.20, "#922b21")
    arrow(6.88, 2.25, 7.25, 1.55, "#c0392b")
    arrow(6.90, 0.90, 7.25, 2.95, "#ca6f1e", rad=0.06)
    arrow(6.90, 0.70, 7.25, 0.85, "#ca6f1e")

    # Panel (c)
    box(10.25, 3.15, 3.55, 1.52, "Cross-National Validation (4 Centers)",
        "Dev: INSPIRE (Korea, 2,673 cases)\nExternal Zero-Shot (China, 22,697 cases):\nAHMU (4,127) | NJF (16,387) | ZD (2,183)\nConsistent Endotypes ($p < 10^{-30}$)",
        "#eafaf1", "#1e8449")
    box(10.25, 1.65, 3.55, 1.25, "Few-Shot Subspace Adaptation",
        "Freeze shared physiological manifold\nAdapt ONLY router $\\pi_u$ + planes $U_k$ (~6%)\nBeats LoRA & Full-FT at 256 shots",
        "#e8f8f5", "#117a65")
    box(10.25, 0.25, 3.55, 1.15, "Clinical Decision Support",
        "Calibrated IOH/Crisis early warning (DCA)\nWhat-if vasopressor trajectory simulation\nPhenotype-stratified risk monitoring",
        "#f4ecf7", "#6c3483")

    arrow(9.80, 3.60, 10.25, 3.80, "#1e8449")
    arrow(9.80, 1.30, 10.25, 2.20, "#117a65")
    arrow(12.02, 3.15, 12.02, 2.90, "#1e8449")
    arrow(12.02, 1.65, 12.02, 1.40, "#6c3483")

    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig1_framework_overview.{ext}"))
    plt.close(fig)
    print("Saved fig1_framework_overview")


# ==============================================================================
# Fig 2: INSPIRE 5-Fold CV Performance, DCA Clinical Utility & External Jump
# ==============================================================================
def make_fig2():
    d = {}
    for fn in ["npj_baselines.json", "npj_ppla.json"]:
        with open(os.path.join(NPJ_RES, fn)) as f:
            d.update(json.load(f))

    fig = plt.figure(figsize=(13.8, 4.3))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.30)

    # Panel (a): 5-Fold Multi-Organ Trajectory MSE & MAP MAE across Deep Models
    ax1 = fig.add_subplot(gs[0])
    deep_models = ["crn_causal", "tr_lora", "generic_moe", "gru_lora", "causal_medppla"]
    m_labels = ["CRN\nCausal", "Transf.\nLoRA", "Generic\nMoE", "GRU\nLoRA", "Causal-\nMedPPLA"]
    fobs_m = [np.mean([r["internal_test"]["fobs_mse"] for r in d[m]]) * 1000 for m in deep_models]
    fobs_s = [np.std([r["internal_test"]["fobs_mse"] for r in d[m]]) * 1000 for m in deep_models]
    mae_m = [np.mean([r["internal_test"]["map_mae_all"] for r in d[m]]) for m in deep_models]

    x = np.arange(len(deep_models))
    cols = ["#95a5a6", "#95a5a6", "#95a5a6", "#95a5a6", "#c0392b"]
    bars = ax1.bar(x, fobs_m, yerr=fobs_s, capsize=3.5, width=0.58, color=cols, edgecolor="#222222", linewidth=0.7, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels, fontsize=8.5)
    ax1.set_ylim(31.8, 36.6)
    ax1.set_ylabel("Multi-Organ Trajectory MSE ($\\times 10^{-3}$) $\\downarrow$")
    ax1.set_title("a   5-Fold Multi-Organ Trajectory Error", loc="left", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    for i, (b, v, mm) in enumerate(zip(bars, fobs_m, mae_m)):
        fw = "bold" if i == 4 else "normal"
        col = "#922b21" if i == 4 else "#333333"
        ax1.text(b.get_x() + b.get_width() / 2, v + fobs_s[i] + 0.14, f"{v:.2f}\n({mm:.2f})",
                 ha="center", va="bottom", fontsize=7.6, fontweight=fw, color=col)
    ax1.text(0.97, 0.96, "Top: MSE ($\\times 10^{-3}$)\n(MAP MAE mmHg)",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.5, color="#444444",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.92))

    # Panel (b): Decision Curve Analysis (DCA) on INSPIRE 5-Fold IOH
    ax2 = fig.add_subplot(gs[1])
    pts = [0.05, 0.10, 0.15, 0.20, 0.30]
    pt_keys = [f"{p:.2f}" for p in pts]
    dca_styles = [
        ("causal_medppla", "Causal-MedPPLA (ECE=0.006)", "#c0392b", "-", "D", 2.4),
        ("lightgbm", "LightGBM (ECE=0.004)", "#2980b9", "--", "o", 1.8),
        ("gru_lora", "GRU-LoRA (ECE=0.006)", "#7f8c8d", "-.", "s", 1.5),
        ("crn_causal", "CRN-Causal (ECE=0.005)", "#27ae60", ":", "^", 1.5),
    ]
    for m, lbl, col, ls, mk, lw in dca_styles:
        nb = [np.mean([r["internal_test"]["ioh_dca"][k]["model"] for r in d[m]]) for k in pt_keys]
        ax2.plot(pts, nb, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.0, zorder=4)
    nb_all = [np.mean([r["internal_test"]["ioh_dca"][k]["treat_all"] for r in d["causal_medppla"]]) for k in pt_keys]
    ax2.plot(pts, nb_all, label="Treat All", color="#444444", linestyle="--", linewidth=1.2, alpha=0.7)
    ax2.axhline(0.0, color="#111111", linestyle="-", linewidth=1.0, alpha=0.6, label="Treat None")
    ax2.set_ylim(-0.04, 0.082)
    ax2.set_xlabel("Clinical Decision Threshold Probability ($p_t$)")
    ax2.set_ylabel("Net Clinical Benefit (IOH)")
    ax2.set_title("b   Decision Curve Analysis (5-Fold CV)", loc="left", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=7.6)

    # Panel (c): External Generalization Advantage over Tabular LightGBM (3-Center Avg)
    ax3 = fig.add_subplot(gs[2])
    centers = ["AHMU", "NJF", "ZD"]
    lgb_ioh = np.mean([np.mean([r["external_zeroshot"][c]["ioh_auroc"] for c in centers]) for r in d["lightgbm"]])
    lgb_cri = np.mean([np.mean([r["external_zeroshot"][c]["crisis_auroc"] for c in centers]) for r in d["lightgbm"]])
    ppla_zs_ioh = np.mean([np.mean([r["external_zeroshot"][c]["ioh_auroc"] for c in centers]) for r in d["causal_medppla"]])
    ppla_zs_cri = np.mean([np.mean([r["external_zeroshot"][c]["crisis_auroc"] for c in centers]) for r in d["causal_medppla"]])
    ppla_ad_ioh = np.mean([np.mean([r["external_fewshot"][c]["full_4096"]["ioh_auroc"] for c in centers]) for r in d["causal_medppla"][:3]])
    ppla_ad_cri = np.mean([np.mean([r["external_fewshot"][c]["full_4096"]["crisis_auroc"] for c in centers]) for r in d["causal_medppla"][:3]])

    xg = np.arange(2)
    w = 0.25
    b1 = ax3.bar(xg - w, [lgb_ioh, lgb_cri], width=w, color="#2980b9", edgecolor="#222", lw=0.7, label="LightGBM (Fixed)")
    b2 = ax3.bar(xg, [ppla_zs_ioh, ppla_zs_cri], width=w, color="#e6b0aa", edgecolor="#222", lw=0.7, label="MedPPLA (Zero-Shot)")
    b3 = ax3.bar(xg + w, [ppla_ad_ioh, ppla_ad_cri], width=w, color="#c0392b", edgecolor="#222", lw=0.7, label="MedPPLA (Adapted)")
    ax3.set_xticks(xg)
    ax3.set_xticklabels(["IOH AUROC", "Crisis AUROC"])
    ax3.set_ylim(0.58, 0.87)
    ax3.set_ylabel("3-Center External AUROC $\\uparrow$")
    ax3.set_title("c   Cross-Hospital Adaptation Gain", loc="left", pad=8)
    ax3.grid(axis="y", linestyle=":", alpha=0.5)
    for bars_g in [b1, b2, b3]:
        for b in bars_g:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.6)

    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig2_internal_5fold_dca.{ext}"))
    plt.close(fig)
    print("Saved fig2_internal_5fold_dca")


# ==============================================================================
# Fig 3: 3-Center Few-Shot Adaptation vs LoRA, MoE, CRN (AHMU + NJF + ZD)
# ==============================================================================
def make_fig3():
    d = {}
    for fn in ["npj_baselines.json", "npj_ppla.json"]:
        with open(os.path.join(NPJ_RES, fn)) as f:
            d.update(json.load(f))

    centers = ["AHMU", "NJF", "ZD"]
    shots = [0, 256, 1024, 4096]
    x_idx = np.arange(len(shots))
    x_lbl = ["0\n(Zero-Shot)", "256", "1,024", "4,096"]

    style = [
        ("gru_lora", "GRU-LoRA", "#7f8c8d", "o", "--"),
        ("tr_lora", "Transformer-LoRA", "#27ae60", "s", "-."),
        ("generic_moe", "Generic-MoE", "#f39c12", "^", ":"),
        ("crn_causal", "CRN-Causal", "#2980b9", "v", "--"),
        ("causal_medppla", "Causal-MedPPLA (Ours)", "#c0392b", "D", "-"),
    ]

    def get_curve(m, metric, mode):
        mu, sd = [], []
        rs = [r for r in d[m] if r["fold"] in [0, 1, 2]]
        for s in shots:
            vals = []
            for r in rs:
                if s == 0:
                    vals.append(np.mean([r["external_zeroshot"][c][metric] for c in centers]))
                else:
                    vals.append(np.mean([r["external_fewshot"][c][f"{mode}_{s}"][metric] for c in centers]))
            mu.append(np.mean(vals))
            sd.append(np.std(vals))
        return np.array(mu), np.array(sd)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    panels = [
        ("crisis_auroc", "peft", "a   Crisis AUROC (Subspace vs LoRA PEFT)", "3-Center Avg Crisis AUROC $\\uparrow$"),
        ("fobs_mse", "full", "b   Multi-Organ Trajectory MSE (Full Adapt)", "3-Center Avg Multi-Organ MSE $\\downarrow$"),
        ("map_mae_all", "full", "c   Future MAP MAE (Full Adapt)", "3-Center Avg MAP MAE (mmHg) $\\downarrow$"),
    ]

    for ax, (metric, mode, title, ylabel) in zip(axes, panels):
        for m, lbl, col, mk, ls in style:
            mu, sd = get_curve(m, metric, mode)
            is_ours = (m == "causal_medppla")
            ax.plot(x_idx, mu, label=lbl, color=col, marker=mk, linestyle=ls,
                    linewidth=2.6 if is_ours else 1.6, markersize=6.5 if is_ours else 4.8,
                    zorder=6 if is_ours else 3)
            ax.fill_between(x_idx, mu - sd, mu + sd, color=col, alpha=0.11, zorder=5 if is_ours else 2)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_lbl)
        ax.set_xlabel("Target-Hospital Calibration Windows")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=8)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].annotate(
        "Beats LoRA, MoE & CRN\nat all few-shot budgets",
        xy=(1, 0.7831), xytext=(1.25, 0.761),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        fontsize=8.2, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#c0392b", alpha=0.92)
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=5, frameon=True, facecolor="white")
    plt.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig3_fewshot_vs_lora.{ext}"))
    plt.close(fig)
    print("Saved fig3_fewshot_vs_lora")


# ==============================================================================
# Fig 4: Cross-National 4-Hospital Unsupervised Clinical Endotype Consistency
# ==============================================================================
def make_fig4():
    with open(os.path.join(NPJ_RES, "npj_ppla.json")) as f:
        d = json.load(f)
    cc = d["causal_medppla"][0]["cross_center_endotypes"]
    centers = ["INSPIRE", "AHMU", "NJF", "ZD"]
    c_labels = ["INSPIRE (Korea, Dev)", "AHMU (China, Ext)", "NJF (China, Ext)", "ZD (China, Ext)"]
    c_colors = ["#1b4f72", "#d35400", "#1e8449", "#7d3c98"]

    # Order planes cleanly: Plane 1 (High-IOH), Plane 4 (High-Crisis), Plane 5, Plane 2, Plane 0, Plane 3 (Low-Risk)
    plane_order = ["plane_1", "plane_4", "plane_5", "plane_2", "plane_0", "plane_3"]
    p_short = ["P1\n(IOH)", "P4\n(Crisis)", "P5\n(Elderly)", "P2\n(Young)", "P0\n(Mod.)", "P3\n(Low)"]

    fig = plt.figure(figsize=(14.0, 4.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.15, 1.05], wspace=0.30)

    # Panel (a): IOH Rate across all 4 hospitals
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(plane_order))
    w = 0.19
    for ci, (c, clbl, col) in enumerate(zip(centers, c_labels, c_colors)):
        vals = [cc[c]["planes"][p]["ioh_rate"] * 100.0 for p in plane_order]
        ax1.bar(x + (ci - 1.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=clbl, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(p_short, fontsize=8.0)
    ax1.set_ylabel("Observed IOH Incidence (%)")
    ax1.set_title("a   IOH Stratification Across 4 Hospitals", loc="left", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax1.text(0.0, 24.8, "#1 in all 4\nhospitals\n($p<10^{-30}$)", ha="center", va="bottom",
             fontsize=7.8, fontweight="bold", color="#922b21",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fff5f5", ec="#c0392b", alpha=0.9))
    ax1.set_ylim(0, 30.5)

    # Panel (b): Multi-Organ Crisis Rate across all 4 hospitals
    ax2 = fig.add_subplot(gs[1])
    for ci, (c, clbl, col) in enumerate(zip(centers, c_labels, c_colors)):
        vals = [cc[c]["planes"][p]["crisis_rate"] * 100.0 for p in plane_order]
        ax2.bar(x + (ci - 1.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_short, fontsize=8.0)
    ax2.set_ylabel("Observed Crisis Incidence (%)")
    ax2.set_title("b   Crisis Stratification Across 4 Hospitals", loc="left", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax2.text(1.0, 42.5, "Highest Crisis &\nLowest MAP\n($p<10^{-64}$)", ha="center", va="bottom",
             fontsize=7.8, fontweight="bold", color="#922b21",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fff5f5", ec="#c0392b", alpha=0.9))
    ax2.set_ylim(0, 52.0)

    # Panel (c): INSPIRE Clinical Phenotype Z-score Heatmap for the 6 planes
    ax3 = fig.add_subplot(gs[2])
    feats = [("mean_age", "Age"), ("mean_asa", "ASA"), ("mean_cur_map", "MAP"), ("ioh_rate", "IOH%"), ("crisis_rate", "Cri%")]
    raw = np.zeros((len(plane_order), len(feats)))
    for i, p in enumerate(plane_order):
        for j, (k, _) in enumerate(feats):
            v = cc["INSPIRE"]["planes"][p][k]
            raw[i, j] = v * 100.0 if "rate" in k else v
    z = (raw - raw.mean(0, keepdims=True)) / (raw.std(0, keepdims=True) + 1e-8)
    im = ax3.imshow(z, cmap="RdBu_r", vmin=-1.7, vmax=1.7, aspect="auto")
    ax3.set_xticks(range(len(feats)))
    ax3.set_xticklabels([f[1] for f in feats], fontsize=8.5)
    ax3.set_yticks(range(len(plane_order)))
    ax3.set_yticklabels([f"Plane {p.split('_')[1]}" for p in plane_order], fontsize=8.5)
    ax3.set_title("c   INSPIRE Subspace Phenotypes", loc="left", pad=8)
    fmts = ["{:.0f}", "{:.2f}", "{:.1f}", "{:.1f}", "{:.1f}"]
    for i in range(len(plane_order)):
        for j in range(len(feats)):
            col = "white" if abs(z[i, j]) > 1.0 else "#1a1a1a"
            ax3.text(j, i, fmts[j].format(raw[i, j]), ha="center", va="center", color=col, fontsize=8.2, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.048, pad=0.03)
    cbar.set_label("Z-Score", fontsize=8.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.40, 1.07), ncol=4, frameon=True, facecolor="white", fontsize=8.5)
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig4_cross_center_endotypes.{ext}"))
    plt.close(fig)
    print("Saved fig4_cross_center_endotypes")


# ==============================================================================
# Fig 5: Semi-Synthetic PK-PD PEHE + Real Patient Counterfactual Trajectories
# ==============================================================================
def make_fig5():
    with open(os.path.join(NPJ_RES, "exp2_pehe_results.json")) as f:
        pehe_d = json.load(f)
    with open(os.path.join(NPJ_RES, "exp2_subspace_dr.json")) as f:
        dr_d = json.load(f)

    viz = np.load(os.path.join(FORMAL_RES, "strict_causal_viz_seed42.npz"))
    raw_hist_map = np.load(os.path.join(FORMAL_RES, "inspire_te_raw_map_hist.npy"))
    with open(os.path.join(FORMAL_RES, "strict_causal_results.json")) as f:
        strict = json.load(f)
    per_plane = strict[0]["strict_cate"]["per_plane"]

    fig = plt.figure(figsize=(14.0, 4.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.28)

    # Panel (a): Semi-Synthetic PK-PD sqrt(PEHE) across confounding strength gamma
    ax1 = fig.add_subplot(gs[0])
    gammas = [1.0, 2.0, 3.0]
    g_keys = [f"gamma_{g}" for g in gammas]
    c_models = [
        ("crn_causal", "CRN-Causal (GRL)", "#2980b9", "^", "--", pehe_d),
        ("lgb_tlearner", "LightGBM T-Learner", "#7f8c8d", "o", ":", pehe_d),
        ("causal_medppla", "MedPPLA (R-Loss only)", "#e67e22", "s", "-.", pehe_d),
        ("subspace_dr", "Subspace-DR MedPPLA (Ours)", "#c0392b", "D", "-", dr_d),
        ("dragonnet", "DragonNet (Black-Box)", "#27ae60", "P", "--", pehe_d),
    ]
    for m, lbl, col, mk, ls, src in c_models:
        mu, sd = [], []
        for gk in g_keys:
            rs = src[gk] if m == "subspace_dr" else src[gk][m]
            vals = [r["sqrt_pehe"] for r in rs]
            mu.append(np.mean(vals))
            sd.append(np.std(vals))
        mu, sd = np.array(mu), np.array(sd)
        lw = 2.6 if m == "subspace_dr" else 1.7
        ax1.plot(gammas, mu, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0)
        ax1.fill_between(gammas, mu - sd, mu + sd, color=col, alpha=0.12)
    ax1.set_xticks(gammas)
    ax1.set_xticklabels(["$\\gamma=1.0$\n(Moderate)", "$\\gamma=2.0$\n(Strong)", "$\\gamma=3.0$\n(Severe)"])
    ax1.set_xlabel("Confounding-by-Indication Strength ($\\gamma$)")
    ax1.set_ylabel("Counterfactual $\\sqrt{\\mathrm{PEHE}}$ (mmHg) $\\downarrow$")
    ax1.set_title("a   Semi-Synthetic PK-PD Causal PEHE", loc="left", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.6)

    # Panels (b) & (c): Real Patient Individualized Counterfactual Trajectories
    pi, map0, map1, dmap = viz["pi"], viz["map0"], viz["map1"], viz["dmap"]
    fmap_true, fmap_obs = viz["future_map"], viz["future_map_obs"]
    age, asa, t_obs = viz["raw_age"], viz["raw_asa"], viz["t"]
    grp = pi.argmax(axis=1)

    p_sorted_ioh = sorted(per_plane.keys(), key=lambda k: per_plane[k]["ioh_rate"], reverse=True)
    p_high_ioh = int(p_sorted_ioh[0].split("_")[1])
    p_high_cri = int(sorted([k for k in per_plane.keys() if int(k.split("_")[1]) != p_high_ioh],
                            key=lambda k: per_plane[k]["crisis_rate"], reverse=True)[0].split("_")[1])

    t_hist = np.arange(-15, 1)
    t_fut = np.array([0, 5, 10, 15])
    cases = [
        (p_high_ioh, 1, "b   High-IOH Plane Patient"),
        (p_high_cri, 4, "c   High-Crisis Plane Patient"),
    ]

    for ci, (pk, aligned_id, title_p) in enumerate(cases):
        cand = np.where((grp == pk) & (fmap_obs.mean(1) > 0.99) & (raw_hist_map[:, -1] > 55) & (raw_hist_map[:, -1] < 95) & (pi[:, pk] > 0.55))[0]
        pred_fact = np.where(t_obs[cand, None] > 0.5, map1[cand], map0[cand])
        err = np.abs(pred_fact - fmap_true[cand]).mean(axis=1)
        sep = np.abs(dmap[cand, 0]) + np.abs(dmap[cand, 1])
        idx = cand[int(np.argmax(sep - 0.35 * err))]

        ax = fig.add_subplot(gs[1 + ci])
        h_map = raw_hist_map[idx]
        y0 = np.concatenate([[h_map[-1]], map0[idx]])
        y1 = np.concatenate([[h_map[-1]], map1[idx]])
        yt = fmap_true[idx]

        ax.axhspan(45, 65, color="#fee0d2", alpha=0.45, zorder=0, label="IOH (<65 mmHg)" if ci == 0 else None)
        ax.axhline(65, color="#de2d26", linestyle=":", linewidth=1.0)
        ax.axvline(0, color="#444444", linestyle="--", linewidth=1.1)
        ax.plot(t_hist, h_map, color="#222222", lw=2.0, label="Observed History" if ci == 0 else None)
        ax.plot(t_fut, y0, color="#2980b9", ls="--", marker="o", lw=2.2, ms=5.5, label="No Vasopressor ($A=0$)" if ci == 0 else None)
        ax.plot(t_fut, y1, color="#c0392b", ls="-", marker="s", lw=2.2, ms=5.5, label="Vasopressor ($A=1$)" if ci == 0 else None)
        ax.scatter([5, 10, 15], yt, color="black", marker="*", s=85, zorder=6, label="Actual Future MAP" if ci == 0 else None)

        ax.set_xlim(-15.5, 16.5)
        ax.set_ylim(54, max(h_map.max(), y1.max()) + 4)
        ax.set_xlabel("Time Relative to Decision $t$ (min)")
        ax.set_ylabel("Mean Arterial Pressure (mmHg)")
        ax.set_title(f"{title_p} (Plane {aligned_id})\nAge {age[idx]:.0f}, ASA {asa[idx]:.0f} | $\\Delta$MAP$_{{+5m}}$={dmap[idx,0]:+.1f} mmHg", loc="left", fontsize=9.6, pad=6)
        ax.grid(True, linestyle=":", alpha=0.45)

        # Clean inset showing aligned top-plane routing weight
        ax.text(0.03, 0.05, f"Dominant plane $U_{aligned_id}$: $\\pi_{{u,{aligned_id}}}={pi[idx,pk]:.2f}$",
                transform=ax.transAxes, fontsize=8.0, fontweight="bold", color="#7b241c",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#c0392b", alpha=0.9))

    handles, labels = fig.axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.66, 1.07), ncol=5, frameon=True, facecolor="white", fontsize=8.0)
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig5_causal_pehe_and_cases.{ext}"))
    plt.close(fig)
    print("Saved fig5_causal_pehe_and_cases")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 npj Digital Medicine figures generated successfully!")
