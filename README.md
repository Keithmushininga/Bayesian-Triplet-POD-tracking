# Bayesian-enhanced Triplet–POD: analysis code and results

Code archive accompanying the manuscript:

> **Medical image tracking with uncertainty estimation: a Bayesian-enhanced Triplet–proper orthogonal decomposition framework**
> K. Mushininga, A. El Hamidi, B. Denis de Senneville, M. L. Hbid.

It contains analysis code and numerical results. The results include per-frame and per-patient values calculated from the public
TrackRAD2025 dataset. **It contains no MRI images, target masks or manuscript text.**

## Which file gives which result

The final method uses converged optical flow with a template cross-check. Notebooks `01` to `04` use an earlier optical-flow implementation
and are included because some supporting results come from them, as the table shows.

| Manuscript item | Code | Saved results |
|---|---|---|
| Figure 1; section 3.1.1 (A_001); sections S10–S11, tables S9–S10 | `notebooks/06_Development_Checks_and_A001.ipynb` | `results/development/` |
| Final test, sections 3.1.3 and S9, table S8 | `notebooks/05_Final_Test.ipynb` | `results/final_test/` (plan: `plan.json`) |
| Figures 2–5 | `notebooks/07_Manuscript_Figures_2_to_5.ipynb` (data bundled) | – |
| Patient numbers in the text | `scripts/patient_numbers.py` | `results/` |
| Figures 6–7, S9–S10; tables 2–3, S4–S5 | `phantom_coverage/PMB_Phantom_Study.ipynb` | `phantom_coverage/*.csv` |
| Section 3.2, table S6 | `spontaneous_motion/` | `spontaneous_motion/results/` |
| Section S8, table S7 | `independent_thresholds/` | `independent_thresholds/results/` |
| Section S9 simulation | `python scripts/front_end_simulation.py 20` | `results/simulation/` |
| Section S10 simulation | `python scripts/readout_simulation.py 6` | `results/simulation/` |
| Figures S12–S14 | `python scripts/supplementary_figures.py` | `results/final_test/report/` |
| Table 1, tables S1 and S3, figures S1–S8 | `notebooks/01`, `02`, `04` (earlier optical flow) | – |
| Section S4, exploratory optical-flow arm | `notebooks/03` | – |

The coverage results in the manuscript come from `phantom_coverage/`, not notebook `03`. That study filters continuously through all time blocks.
Figure S12 shows MRI frames; it is drawn only after notebook `05` has been run on the dataset.
The optical-flow solver is written in C and compiled on first use, so `gcc` is required.

Names in the result files: `flow` = earlier solver, `converged` = converged solver, `checked` = converged solver with template cross-check (the
final method), `Motion field (no POD)` = optical flow. "Design A" entries are exploratory and are not in the manuscript.
The 59 final-test patients were analysed once and should not be treated as unseen data in later work.

The sections below describe notebooks `01` to `04`. Their figure numbers come from an earlier draft; use the table above for the manuscript.

Contact for the code: K. Mushininga, The UM6P Vanguard Center, University Mohammed VI
Polytechnic (UM6P), Rabat, Morocco — <keith.mushininga@um6p.ma>

---

## 1. Notebooks 01 to 04

```
README.md                 this file
LICENSE                   licence terms for the code (CC BY 4.0)
CITATION.cff              machine-readable citation metadata
requirements.txt          third-party Python dependencies
MANIFEST.sha256           SHA-256 checksums of every file in the archive

notebooks/
  01_TrackRAD2025_A001_Analysis.ipynb        development case A_001: pipeline run,
                                             mechanistic analysis, figure package
  02_TrackRAD2025_Cohort_Analysis.ipynb      case-family-stratified cohort protocol,
                                             eligibility/selection, held-out evaluation,
                                             reliability and rank/coverage audits
  03_Dense_DVF_Phantom_Validation.ipynb      synthetic cine-MRI phantom with a known
                                             dense displacement field; empirical spatial
                                             coverage experiments
  04_Supporting_Figure_S1.ipynb              drop-in regeneration of the qualitative
                                             overlay figure with reference-frame context

src/
  trackrad_target_regularized_of.py          Horn–Schunck front end, patient-specific
                                             unsupervised alpha selection, target-preserving
                                             field construction
  trackrad_target_preserving_rank_audit.py   fit-only rank / retained-energy audit
  trackrad_bayesian_triplet_pod_final.py     Triplet–POD representation, causal
                                             Savitzky–Golay derivatives, coefficient-space
                                             Kalman filter, truncation-aware uncertainty,
                                             innovation diagnostics
  trackrad_dva_state_space_ablation.py       D / DV / DA / DVA fixed-rank ablation
  trackrad_high_level_manuscript_figures.py  A_001 figure and table generation
  trackrad_corrected_cohort_v2.py            cohort orchestration and patient-level statistics
```

### Relationship between `notebooks/` and `src/`

Notebooks `01` and `02` are **self-contained**: their first code cells write the Python
modules to the working directory before importing them, so the notebooks run without
`src/` being present.

The files in `src/` are **verbatim extractions** of exactly those embedded modules,
provided so that the analysis code can be read, searched, diffed, and cited without
executing a notebook. The four modules shared by notebooks `01` and `02`
(`trackrad_target_regularized_of.py`, `trackrad_target_preserving_rank_audit.py`,
`trackrad_bayesian_triplet_pod_final.py`, `trackrad_dva_state_space_ablation.py`) are
byte-identical in both notebooks. If you edit anything in `src/`, note that the notebooks
will still write and import their own embedded copies unless you also edit the
corresponding notebook cell.

---

## 2. Data

The code analyses the publicly available **TrackRAD2025** cine-MRI dataset
(doi:10.57967/hf/4539), described in Wang et al., *Med. Phys.* 52 e17964 (2025).
The dataset is **not** redistributed here and is covered by its own licence, which is
separate from the licence of this code.

Notebook `03` requires no external data: the phantom sequences are generated internally
from fixed seeds.

---

## 3. Running the code

### 3.1 Environment

The reported results were produced on CPU only (NumPy/SciPy); no GPU was used.
See `requirements.txt` for the recorded package versions.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

### 3.2 Configuring the data and output locations

Notebooks `01`, `02` and `04` were executed in a Kaggle environment, so the paths in the
notebooks point at `/kaggle/input` and `/kaggle/working`. To run elsewhere, change these
single configuration points:

| Notebook | Setting | Default | Change to |
|---|---|---|---|
| `01` | `CFG_BASE.data_root` | `"/kaggle/input"` | directory containing the TrackRAD2025 cases |
| `01` | `CFG_BASE.output_root` | `"/kaggle/working/trackrad_high_level_A001"` | any writable output directory |
| `02` | `DATA_ROOT` | `"/kaggle/input"` | directory containing the TrackRAD2025 cases |
| `02` | `CFG_BASE.output_root` | `"/kaggle/working/trackrad_corrected_cohort_v2"` | any writable output directory |
| `04` | `_outdir` | `Path("/kaggle/working")` | the output directory used by `01` |

The module-writing cells at the top of `01` and `02` also write to `/kaggle/working` and
insert that directory on `sys.path`; point both at the same writable directory when
running locally.

Notebook `03` is already portable: it writes to
`phantom_validation_outputs_affine_final/` inside the directory it is launched from, and
places publication figures in the `journal_figures/` subfolder. Run it top to bottom so
that the CSV files exist before the plotting cell. `QUICK_MODE = False` reproduces the
manuscript configuration; setting it to `True` gives a fast smoke test only.

### 3.3 Suggested order

1. `01` — development case A_001. Run this before `04`, which is a drop-in replacement
   cell that reuses objects already defined by `01` (`normalized_images`, `crop`, and the
   tracking fields) and does **not** recompute optical flow, POD, or filtering.
2. `02` — cohort analysis. Independent of `01`; A_001 is excluded from the cohort by design.
3. `03` — phantom validation. Fully independent of `01` and `02`.

### 3.4 Runtime note

The dominant cost in `01` and `02` is the dense Horn–Schunck solve, which is repeated per
frame, per candidate smoothness parameter, and per patient. Expect the cohort notebook to
run for a long time on a 2-core CPU. End-to-end latency was not benchmarked under a
controlled timing protocol, and no real-time performance claim is made.

---

## 4. Reproducibility

Fixed seeds are embedded in the code and are not command-line arguments:

- cohort selection and patient-level bootstrap: `20260811` (10,000 replicates)
- A_001 moving-block bootstrap: `20260625` (2,000 replicates, block length 5)
- phantom master seed: `20260811`; the independent statistical unit is the phantom
  realisation, and bootstrap intervals resample realisations

All fitting, calibration and held-out quantities follow the frozen chronological
35% / 15% / 50% split described in the manuscript. Fitted parameters are estimated on the
fitting segment, covariance scales and the scalar diagnostic factor `c` on the calibration
segment, and everything is frozen before held-out evaluation.

### Output-to-manuscript mapping (earlier draft numbering)

Filenames use each notebook's internal numbering, which is **not** the final manuscript
numbering. The correspondence is:

| Produced by | Output file | Manuscript item |
|---|---|---|
| `01` | `Figure_1_Main_Temporal_Amplitude_EPE_Reliability.png` | Figure 1 |
| `02` | `CohortV2_Figure_1_Controlled_Method_Performance.png` | Figure 2 |
| `02` | `CohortV2_Figure_2_Gaussian_Representation_Ablation.png` | Figure 3 |
| `02` | `CohortV2_Figure_3_Gaussian_DVA_Reliability.png` | Figure 4 |
| `03` | `Figure5_main_journal.png` | Figure 5 |
| `03` | `summary.csv` | Table 1 (phantom coverage) |
| `03` | `FigureS9_journal.png` | Supporting Figure S9 |
| `01` + `04` | qualitative ROI overlays with reference-frame context | Supporting Figure S1 |
| `02` | `CohortV2_Supplementary_Figure_S1_Selected_Alpha.png` | Supporting Figure S4 (selected α<sub>HS</sub>) |
| `02` | `CohortV2_Supplementary_Figure_S2_Family_Effects.png` | Supporting Figure S5 (family-stratified contrasts) |
| `01` | `Supplementary_Figure_S1_Bootstrap_Comparisons.png` | Supporting Figure S6 (single-case bootstrap contrasts) |
| `01` | `Supplementary_Figure_S2_StudentT_Mechanism.png` | Supporting Figure S7 (Student-*t* ablation) |
| `01` | `Supplementary_Figure_S3_Spontaneous_Motion_Diagnostic.png` | Supporting Figure S8 (acceleration–innovation) |
| `02` | rank-sensitivity and residual/coverage audit CSVs | Tables C2 and C3 |

Supporting-figure numbers should be checked against the final Supporting Information as
published, since supporting numbering can shift during production.

---

## 5. Scope and limitations of the code

The code implements the analyses exactly as reported, including their stated limitations.
In particular:

- Coverage quantities computed on patient data are **model-implied** under the stated
  Gaussian variance-decomposition assumptions, not empirical spatial coverage; TrackRAD2025
  provides target masks but no dense ground-truth displacement fields.
- Pointwise uncertainty uses a diagonal 2 × 2 residual approximation at each grid location.
- The innovation statistic is a same-frame model-consistency diagnostic, not a validated
  predictor of tracking failure.
- The phantom is a controlled two-dimensional generator for isolating reduced-order failure
  mechanisms, not a physiological deformation model.

---

## 6. Licence and citation

The code in this archive is released under **CC BY 4.0** (see `LICENSE`). The TrackRAD2025
dataset is distributed under its own separate licence.

Please cite both the manuscript and this software archive; `CITATION.cff` contains the
machine-readable metadata.

## 7. Generative AI use

As declared in the manuscript, generative AI assistance was used during development,
testing, and verification of the computational code. All AI-generated suggestions and code
were reviewed, tested, and where necessary modified by the authors, and all reported
analyses, numerical results, and figures were verified by the authors, who take full
responsibility for the content.
