# Dynamic Orthonormal Subspace Projection Enables Sample-Efficient Cross-Hospital Forecasting of Intraoperative Hemodynamic Deterioration

Repository release `v2.0` for **Causal-MedPPLA**.

## Releases

- **v2.0 (Current — `v2.0/`)**: Current release containing the manuscript PDF, Supplementary Information PDF, figures, standalone PyTorch model definitions, training/evaluation/clinical-analysis scripts, figure/table helper scripts, and aggregate JSON summary files.
- **v1.0 (Previous release)**: Preserved in the repository as the earlier release.

## Directory Structure

- [manuscript/main_nbe.pdf](manuscript/main_nbe.pdf) — Manuscript PDF (LaTeX source excluded).
- `manuscript/figures/` — Figures referenced in the manuscript:
  - [fig1_nbe_framework.pdf](manuscript/figures/fig1_nbe_framework.pdf)
  - [fig2_nbe_adaptation_curves.png](manuscript/figures/fig2_nbe_adaptation_curves.png)
  - [fig3_nbe_mechanisms.png](manuscript/figures/fig3_nbe_mechanisms.png)
  - [fig4_nbe_clinical_utility.png](manuscript/figures/fig4_nbe_clinical_utility.png)
  - [fig5_nbe_subgroups.png](manuscript/figures/fig5_nbe_subgroups.png)
  - [fig6_nbe_dynamic_regimes.png](manuscript/figures/fig6_nbe_dynamic_regimes.png)
  - [fig_method_geometry.pdf](manuscript/figures/fig_method_geometry.pdf)
- [supplement/supplement_nbe.pdf](supplement/supplement_nbe.pdf) — Supplementary Information PDF (LaTeX source excluded).
- `code/`:
  - [models.py](code/models.py) — Standalone PyTorch model definitions (`MedPPLANoAction`, `NoActionEncoders`, `FlatLoRANoAction`, `GenericMoENoAction`, `LoRALinear`, `compute_noact_loss`, `build_model`).
  - [nbe_round1_audit.py](code/nbe_round1_audit.py) — Five-fold training and cross-hospital adaptation script.
  - [nbe_round2_clinical.py](code/nbe_round2_clinical.py) — Paired patient-clustered bootstrap, decision curve analysis, alarm burden, lead time, subgroup stratification, and dynamic regime transition analysis script.
  - [generate_nbe_figures.py](code/generate_nbe_figures.py) — Script intended to plot Figs. 2–6 from the JSON files in `results/` (requires `numpy` and `matplotlib`; `fig1_nbe_framework.pdf` and `fig_method_geometry.pdf` are external vector schematics not produced by this script).
  - [analyze_r2_part1.py](code/analyze_r2_part1.py) and [analyze_r2_part2.py](code/analyze_r2_part2.py) — Scripts intended to print summary tables from the JSON files in `results/` using the Python 3 standard library.
- `results/` — Aggregate JSON summary files (no patient-level raw data or patient identifiers):
  - [nbe_r1_baselines.json](results/nbe_r1_baselines.json)
  - [nbe_r2_baselines_f34.json](results/nbe_r2_baselines_f34.json)
  - [nbe_r1_medppla.json](results/nbe_r1_medppla.json)
  - [nbe_r2_medppla_f34.json](results/nbe_r2_medppla_f34.json)
  - [nbe_r2_clinical_analysis.json](results/nbe_r2_clinical_analysis.json)

## Data and Retraining Limitations

- **Restricted datasets**: The source cohort (**INSPIRE**) requires credentialed access via PhysioNet. The three external Chinese hospital cohorts (**AHMU**, **NJF**, **ZD**) are restricted under institutional ethics agreements and are not included in this repository.
- **Preprocessing and checkpoints**: `code/nbe_round1_audit.py` and `code/nbe_round2_clinical.py` expect preprocessed `.npz` files (`INSPIRE.npz`, `AHMU.npz`, `NJF.npz`, `ZD.npz`) under `--data_dir` (default `./data/cache_v2`). Hospital-specific raw EHR-to-tensor preprocessing scripts and trained model checkpoints (`.pt`) are not included in `v2.0/`.
- **Execution status in `v2.0/`**: None of the training, evaluation, table-printing (`analyze_r2_part1.py`, `analyze_r2_part2.py`), or figure-plotting (`generate_nbe_figures.py`) scripts were executed inside this packaged `v2.0/` copy; only Python syntax compilation (`py_compile`) was checked after updating default file paths to relative paths.
