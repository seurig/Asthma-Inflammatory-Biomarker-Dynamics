# Asthma Inflammatory Biomarker Dynamics

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25024863.svg)](https://doi.org/10.5281/zenodo.25024863)

A reduced-order, semi-mechanistic simulator of longitudinal blood eosinophil count (BEC) and fractional exhaled nitric oxide (FeNO) responses to asthma therapies. Companion code and input data for the manuscript **A semi-mechanistic model of longitudinal blood eosinophil and FeNO responses to asthma therapies** by Sebastian Seurig and Joachim H. Ficker.

## Model scope

The deterministic daily model represents untreated biomarker equilibria, treatment exposure and activity, and simplified effects on marrow release, tissue recruitment, direct eosinophil depletion and FeNO drive. It supports inhaled corticosteroids (low, medium and high reference categories), oral corticosteroids, benralizumab, mepolizumab, depemokimab, dupilumab and tezepelumab. Exposure is a latent model state, not measured drug concentration or receptor occupancy. Treatment schedules and concurrent treatments can be varied.

The notebook reproduces literature-informed calibration, descriptive evaluation, direct transfer of study-derived response ratios, COMET withdrawal comparisons, a calibration-equivalence diagnostic, local sensitivity analysis and all six manuscript figures.

## Getting started

Use Python 3.13. Clone or download the repository and run the following commands from its root directory:

```bash
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on macOS/Linux; `.venv\Scripts\Activate.ps1` in Windows PowerShell), then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Open `Asthma_Inflammatory_Biomarker_Dynamics.ipynb` in a Jupyter-compatible editor using this environment, restart the kernel and run all cells in order. Alternatively, execute the notebook without a graphical interface:

```bash
jupyter execute Asthma_Inflammatory_Biomarker_Dynamics.ipynb --kernel_name=python3 --timeout=300
```

Ensure the selected kernel uses the installed environment. The notebook reads the supplied `inputs/` directory and creates `outputs/tables/`, `outputs/figures/` and `outputs/regression_checks.csv`. Internet access is not needed for the analyses after installing dependencies. The optional `reference/` directory is not required: if supplied with compatible archived result CSVs, the notebook additionally compares regenerated numerical results against them. Without that directory the final regression table checks figure-file generation; other numerical assertions are executed earlier in the notebook.

### Software environments

The original manuscript analysis used the reported versions in the middle column. The supplied `requirements.txt` pins the dependencies used in a separate clean-directory reproduction check. All principal numerical results reproduced at the reported precision in the latter environment.

| Software | Original manuscript | Clean-directory check |
| --- | --- | --- |
| Python | 3.13.18 | 3.13.5 |
| NumPy | 2.4.6 | 2.3.5 |
| SciPy | 1.16.3 | 1.17.0 |
| pandas | 2.2.3 | 2.2.3 |
| Matplotlib | 3.10.0 | 3.10.8 |

The clean-directory check used an existing installation of the pinned packages, not a fresh installation from a package index. For exact original-environment reproduction, use the manuscript versions; the complete original transitive dependency inventory is not recorded here.

## Repository contents

| File or directory | Purpose |
| --- | --- |
| `Asthma_Inflammatory_Biomarker_Dynamics.ipynb` | Main reproducible analysis and figure workflow |
| `patient.py`, `routes.py`, `simulation.py` | Patient reference states, treatment parameters and daily dynamics |
| `calculations.py`, `fitting.py` | Numerical helpers and calibration |
| `validation.py`, `experiments.py` | Evaluation, external comparisons, withdrawal and diagnostic experiments |
| `sensitivity.py` | One-at-a-time sensitivity scenarios and bounds |
| `publication_figures.py` | Publication figure generation |
| `inputs/` | Eight structured input datasets and evidence crosswalks |
| `requirements.txt` | Pinned dependencies for the tested execution environment |
| `CITATION.cff`, `LICENSE` | Software citation and license |

### Reproduction targets

The workflow produces 17 calibration inputs (15 direct and two conditional), 25 dashboard checkpoints (9 calibration, 4 within-study, 7 different-study, 5 exploratory), seven primary external checkpoints, a seven-convention withdrawal diagnostic (six feasible), and 720 selected-time sensitivity evaluations (660 valid, 60 infeasible), with 102 tornado comparisons. Figures 1–5 and S1 are exported as PNG (300 dpi) and SVG. Key error summaries are exported as CSVs, including `primary_external_checkpoints.csv`, `empirical_benchmark_summary.csv`, `followup_metrics.csv` and `calibration_equivalent_parameters.csv`.

## Scientific limitations and intended use

The model is designed for research and methodological exploration, not clinical decision-making. It uses published aggregate observations; no individual participant data are included. Literature identification was targeted and iterative, not a documented systematic search. Group-level comparisons do not establish individual prediction, causal treatment effects or clinical superiority. The selected direct response-ratio benchmark does not represent treatment histories; the simulator offers functional flexibility, not demonstrated predictive superiority. The structural assumptions, limited evaluation data and sensitivity analysis do not establish joint uncertainty or clinical prediction intervals. See the accompanying manuscript and supplementary material for details.

## Citation and license

Use `CITATION.cff` to cite the software. A version-specific release and archive identifier should be used for reproducible research when available. The accompanying manuscript citation will be added when published.

The original software is distributed under the MIT License (see `LICENSE`). Published aggregate observations and literature citations are documented in the notebook, input crosswalks and sensitivity module; third-party publications are not relicensed by the software license.
