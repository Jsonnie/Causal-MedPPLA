# Causal-MedPPLA: Cross-Hospital Intraoperative Deterioration Forecasting and Counterfactual Intervention

**Version 2.0:** See [v2.0/README.md](v2.0/README.md) for the updated manuscript, supplement, research code, results, and reproduction limitations. The original v1.0 materials and documentation remain in the repository root below.


Official PyTorch implementation for:

> **Personalized Orthogonal Subspace Projection on a Shared Physiological Manifold Enables Cross-Hospital Intraoperative Deterioration Forecasting and Counterfactual Intervention**  
> Weizhi Nie, Zhen Qu, Rihao Chang*, Weijie Wang, Qiang Li, Keliang Xie, Lihai Chen*, and E Wang*
>
> [Manuscript (PDF)](main_npj.pdf) | [Supplementary material (PDF)](supplement_npj.pdf)
## Motivation

Patients undergoing the same surgical stress can have different physiological trajectories, and models trained at one hospital may lose accuracy at another. This work studies personalized forecasting of intraoperative deterioration and vasopressor response across hospitals.

## Framework

![Causal-MedPPLA framework](figures/fig1_framework_overview.jpg)

Causal-MedPPLA maps intraoperative physiology onto a shared latent manifold and projects each patient's state onto personalized low-rank clinical subspaces selected from preoperative profiles. It combines forecasting, counterfactual treatment-effect estimation, and few-shot adaptation to new hospitals.

![Orthogonal projection mechanism](figures/fig6_orthogonal_projection_mechanism.jpg)

## Results reported in the manuscript

The manuscript reports evaluation across four cardiac surgical centers in South Korea and China, covering 25,370 operations and 962,461 windows. In five-fold internal validation on INSPIRE, it reports IOH AUROC of 0.901, Causal-IOH AUROC of 0.906, and ECE of 0.006.

Across three external Chinese hospitals, the manuscript reports crisis AUROC of 0.7903 when the shared manifold is frozen and subspaces are tuned. Under full adaptation, it reports external IOH AUROC of 0.7554 and crisis AUROC of 0.8175. These are manuscript-reported results, not independently verified here.

[Internal validation and DCA](figures/fig2_internal_5fold_dca.pdf) | [Few-shot adaptation](figures/fig3_fewshot_vs_lora.pdf) | [Cross-center endotypes](figures/fig4_cross_center_endotypes.pdf) | [Causal PEHE and cases](figures/fig5_causal_pehe_and_cases.pdf)

The repository includes experiment summaries, not raw clinical cohort data. See Data Preparation below for access and preparation details.


## Overview

**Causal-MedPPLA** (230.9K parameters) decomposes intraoperative multi-organ physiological modeling into:
1. **Shared Physiological Manifold ($z_t \in \mathbb{R}^{64}$):** Captures hospital-invariant acute physiological dynamics from 40 intraoperative channels, missingness masks, and strictly pre-treatment lagged medication load ($t-15,\dots,t-1$).
2. **Personalized Low-Rank Clinical Subspaces ($K=6$, $U_k \in \mathbb{R}^{64 \times 24}$):** Guided by preoperative patient profiles ($\pi_u \in \Delta^5$), each subspace maintains strictly orthonormal internal bases ($U_k^\top U_k = I_{24}$ via differentiable QR) with a pairwise between-subspace overlap penalty ($\mathcal{R}_{\mathrm{div}}$) and routing balance ($\mathcal{R}_{\mathrm{bal}}$).
3. **Subspace-Decomposed Causal CATE & Quadratic Energy Risk:** Estimates deconfounded vasopressor effects via Robinson orthogonal R-Loss / doubly-robust targeted regularization (`Subspace-DR MedPPLA`) and calibrated clinical risks (IOH & Multi-Organ Crisis) via Platt scaling.
4. **Frozen-Manifold Few-Shot Subspace Adaptation:** Freezes the shared physiological backbone and adapts only the router, subspaces, risk centers, and calibration affines (12.8K parameters, 5.5% of total) to new hospitals.

## Repository Structure

```text
Causal-MedPPLA/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/
│   ├── exp1_main_5fold.py          # 5-fold CV (INSPIRE), 3-center external validation, PEFT vs LoRA/MoE/CRN, DCA, cross-center endotypes
│   ├── exp2_semisynthetic_pehe.py  # Semi-synthetic clinical PK-PD counterfactual PEHE benchmark (gamma = 1.0, 2.0, 3.0)
│   ├── exp2_subspace_dr.py         # Subspace-DR MedPPLA (doubly-robust targeted regularization)
│   ├── run_rebuttal_checks.py      # LightGBM-Refit / WarmStart few-shot baseline & subspace Jacobian physiological loadings
│   └── generate_npj_figures.py     # Reproduces publication figures (Figs. 2–5) from saved JSON summaries
└── results_summary/
    ├── npj_baselines.json
    ├── npj_ppla.json
    ├── exp2_pehe_results.json
    ├── exp2_subspace_dr.json
    └── rebuttal_checks.json
```

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch 2.8+ (CUDA 12.8), LightGBM 4.7, scikit-learn 1.9, and SciPy 1.18 on NVIDIA RTX 4080 SUPER GPUs.

## Data Preparation

- **INSPIRE (Development Cohort, South Korea):** Publicly available via PhysioNet (`Lim et al., Scientific Data 2024`).
- **External Cohorts (AHMU, NJF, ZD, China):** Available from the participating institutions upon reasonable request and institutional ethics approval.

Place harmonized `.npz` cohort caches (`INSPIRE.npz`, `AHMU.npz`, `NJF.npz`, `ZD.npz`) in a local directory (e.g., `./data/cache_v2`).

## Reproducing Experiments

### 1. Five-Fold Internal CV & Three-Center External Few-Shot Adaptation
```bash
# Causal-MedPPLA and CRN-Causal
python src/exp1_main_5fold.py \
  --data_dir ./data/cache_v2 \
  --out_dir ./results \
  --out_file npj_ppla.json \
  --models crn_causal causal_medppla \
  --folds 0 1 2 3 4 --epochs 15 --device cuda:0

# Baselines: LightGBM, GRU-LoRA, Transformer-LoRA, Generic-MoE
python src/exp1_main_5fold.py \
  --data_dir ./data/cache_v2 \
  --out_dir ./results \
  --out_file npj_baselines.json \
  --models lightgbm gru_lora tr_lora generic_moe \
  --folds 0 1 2 3 4 --epochs 15 --device cuda:0
```

### 2. Semi-Synthetic Clinical PK-PD Counterfactual PEHE Benchmark
```bash
python src/exp2_semisynthetic_pehe.py --data_dir ./data/cache_v2 --out_dir ./results --device cuda:0
python src/exp2_subspace_dr.py
```

### 3. LightGBM Few-Shot Refit/WarmStart & Subspace Physiological Feature Loadings
```bash
python src/run_rebuttal_checks.py
```

## License

This project is released under the MIT License. See `LICENSE` for details.
