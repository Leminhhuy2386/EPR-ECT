# EPR-ECT: Physics-Guided Eddy-Current Crack Characterization

Development workspace for **Physics-Guided Eddy-Current Crack Characterization via Class-Weighted Dipole-Model Residuals with Sparse Geometry Labels**.

This project investigates whether a dipole forward model can help a convolutional neural network classify crack shape and estimate width, length, and depth with few directly supervised simulation examples. Simulation pretraining and adaptation to measured signals are evaluated separately.

**Repository:** Public code and summary results are maintained at `https://github.com/Leminhhuy2386/EPR-ECT`. Large simulation archives (`sim_5k_v1.npz`, `sim_5k_offset.npz`) and raw checkpoints are excluded from Git tracking due to size limits and are available from the corresponding author upon reasonable request.

## Method

The CNN receives two channels from a 32 × 32 differential magnetic map: the signal and its spatial gradient magnitude. It predicts probabilities for five shapes and a width/length/depth candidate for each shape.

The **expected physics residual (EPR)** weights each candidate's dipole reconstruction error by its predicted class probability. **EPR-Aug** also perturbs the network input while retaining the clean simulated response as the physics target. The physics term learns from additional simulated maps without using their individual geometry labels.

The shape classes are elliptical, rectangular, rectangular step, triangular step, and triangular. Dimensions are expressed in millimeters.

![Two-channel CNN estimator architecture](docs/figures/architecture.png)

## Key Results

### 1. Simulated 5-kHz Al7075 Label Efficiency (3,306 Test Maps, 3 Seeds)

| Ref. maps | Method | Clean acc. (%) | Perturbed acc. (%) | $W$ MAE (mm) | $L$ MAE (mm) | $D$ MAE (mm) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 55 | Supervised | 76.49 ± 0.54 | 75.63 ± 0.84 | 0.317 | 1.319 | 0.292 |
| 55 | Pseudo-labeling | 77.98 ± 4.36 | 77.95 ± 4.37 | 0.362 | 1.379 | 0.334 |
| 55 | **EPR** | **87.15 ± 0.61** | 83.60 ± 0.21 | **0.223** | **0.235** | **0.209** |
| 55 | **EPR-Aug** | 86.55 ± 0.58 | **85.63 ± 0.54** | 0.240 | 0.245 | 0.218 |
| 230 | Supervised | 91.49 ± 0.30 | 91.09 ± 0.50 | 0.146 | 0.651 | 0.165 |
| 230 | **EPR** | **94.24 ± 0.26** | 92.17 ± 0.00 | **0.129** | **0.192** | **0.132** |
| 230 | **EPR-Aug** | 93.52 ± 0.21 | **92.97 ± 0.20** | 0.135 | 0.233 | 0.143 |
| 2,312 | Supervised | 97.59 ± 0.11 | 96.18 ± 0.26 | 0.104 | 0.499 | 0.125 |
| 2,312 | **EPR** | **97.66 ± 0.09** | 95.02 ± 0.35 | 0.107 | **0.184** | **0.107** |
| 2,312 | **EPR-Aug** | 97.24 ± 0.22 | **96.25 ± 0.08** | **0.103** | 0.197 | 0.113 |

![Simulated 5-kHz label efficiency across six reference budgets](docs/figures/dipole_learning.png)

### 2. Paired Component Controls (12,000 Steps, Strict FP32, 3 Seeds)

| Comparison ($A - B$) | Ref. maps | $\Delta$ Clean acc. (pp) | $\Delta$ Pert. acc. (pp) | $\Delta W$ (mm) | $\Delta L$ (mm) | $\Delta D$ (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EPR − Hard-EPR** | 55 | **+12.72 ± 0.64** | **+10.24 ± 0.95** | −0.030 | −0.042 | −0.036 |
| **EPR − Labeled-EPR** | 55 | **+11.17 ± 0.29** | **+8.97 ± 0.85** | −0.097 | **−0.877** | −0.082 |
| Norm. residual − log residual | 55 | +0.13 ± 0.52 | +0.15 ± 0.38 | −0.002 | −0.018 | −0.001 |
| **EPR − Hard-EPR** | 230 | **+1.63 ± 0.41** | **+1.35 ± 0.47** | +0.001 | −0.007 | −0.001 |
| **EPR − Labeled-EPR** | 230 | **+2.17 ± 0.36** | **+1.59 ± 0.45** | −0.009 | **−0.149** | −0.009 |
| Norm. residual − log residual | 230 | −0.13 ± 0.55 | −0.06 ± 0.10 | −0.004 | 0.000 | −0.002 |

### 3. Measured 5-kHz Al7075 Surface Notches (10-Notch LOCO, 3 Seeds)

| Pretraining | Adaptation / Control | Profile acc. (%) | $W$ MAE (mm) | $L$ MAE (mm) | $D$ MAE (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| *230 simulated ref. maps* | | | | | |
| EPR-Aug | No fine-tuning | 30.0 ± 0.0 | 0.684 ± 0.050 | 3.298 ± 1.402 | 0.647 ± 0.334 |
| Supervised | Sup. FT | 70.0 ± 17.3 | 0.141 ± 0.038 | 1.888 ± 0.435 | 0.586 ± 0.037 |
| Supervised | Physics FT | 76.7 ± 5.8 | 0.146 ± 0.031 | 1.747 ± 0.349 | 0.634 ± 0.056 |
| EPR-Aug | Sup. FT | 53.3 ± 15.3 | 0.140 ± 0.013 | 1.303 ± 0.345 | 0.440 ± 0.104 |
| EPR-Aug | Entropy FT | 33.3 ± 5.8 | 0.109 ± 0.011 | 0.781 ± 0.133 | 0.795 ± 0.043 |
| **EPR-Aug** | **Physics FT** | **76.7 ± 5.8** | **0.144 ± 0.069** | **1.488 ± 0.386** | **0.555 ± 0.051** |
| *2,312 simulated ref. maps* | | | | | |
| Supervised | Sup. FT | 66.7 ± 11.5 | 0.092 ± 0.042 | 1.768 ± 0.868 | 0.471 ± 0.082 |
| Supervised | Physics FT | 66.7 ± 5.8 | 0.107 ± 0.025 | 1.238 ± 0.351 | 0.523 ± 0.042 |
| EPR-Aug | Sup. FT | 63.3 ± 5.8 | 0.108 ± 0.021 | 1.200 ± 0.318 | 0.479 ± 0.040 |
| **EPR-Aug** | **Physics FT** | **83.3 ± 5.8** | **0.109 ± 0.010** | **1.056 ± 0.263** | **0.527 ± 0.024** |
| *Direct library search (no network training)* | | | | | |
| — | **Template inversion** | **90.0** | **0.396** | **0.400** | **0.718** |

<p align="center">
  <img src="docs/figures/measured_5k_results.png" width="46%" alt="LOCO profile identification on ten 5-kHz Al7075 notches" />
</p>

![Per-notch profile identification across ten Al7075 notches](docs/figures/classification_by_crack.png)

![Flaw-level sizing estimates across ten Al7075 notches](docs/figures/measured_depth_predictions.png)

> **Scope note:** The measured archive contains ten Al7075 notches (all with $L = 10$ mm; eight with $D \in \{2,3\}$ mm, corresponding to $1.67\text{--}2.50$ skin depths). Physics FT operates transductively in LOCO using held-out signals without labels. Results use three training seeds on fixed data; seed variation is distinct from measurement uncertainty.

### 4. Single-Scan Inference Latency Across Dipole-Library Resolutions (Strict FP32, $B=1$)

| Method | Tesla T4 GPU med. (p95) (ms/scan) | 2-Thread CPU med. (p95) (ms/scan) |
| --- | ---: | ---: |
| **CNN, end-to-end (library-free)** | **1.95 (2.11)** | **1.93 (2.07)** |
| Template search, 33,060 templates | 2.19 (2.89) | 52.08 (119.72) |
| Template search, 63,365 templates | 3.41 (3.57) | 190.36 (230.36) |
| Template search, 242,535 templates | 8.21 (8.69) | 377.09 (404.81) |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/pfl/` | CNN, preprocessing, forward models, losses, training, adaptation, and evaluation |
| `scripts/` | Experiment and result-aggregation entry points |
| `notebooks/` | Colab experiment notebooks |
| `tests/` | Forward-model, preprocessing, and pipeline checks |
| `data/` | Available measurements and calibration files; large simulation archives are stored separately |
| `runs/` | Saved metrics, fold predictions, histories, and checkpoints |
| `results_v5/` | Latest consolidated Colab supplemental and review experiment outputs (v5) |
| `reports/04_du_lieu/` | Consolidated numerical results and audit records |
| `reports/03_bao_cao/` | Generated research reports, including exploratory FEM results |
| `reports/02_giai_thich/` | Internal explanations in Vietnamese |
| `reports/01_paper/` | Earlier manuscript and figure-generation assets |
| `reports/99_luu_tru/` | Earlier documents and rendering checks |
| `kaggle/`, `hpc/`, `hpc_out/`, `logs/` | Execution configurations and logs |
| `prereg/` | Records associated with the exploratory FEM study |

The maintained manuscript is in the sibling directory `../IEEE_Paper_Only_v4/`. The draft in `reports/01_paper/` predates it and includes a different scope. Use the maintained manuscript when preparing publication material.

## Data and protocols

The dipole archive contains 33,060 simulated maps at 5 kHz: five shapes on a 12 × 19 × 29 geometry grid. The fixed split contains 23,148 training, 6,606 validation, and 3,306 test maps. Direct label budgets are 55, 115, 230, 461, 1,155, and 2,312 maps. These counts exclude information supplied by the unlabeled pool and full forward library.

The current paper uses twenty measured 5 kHz scans from ten cracks, with two scans per crack and corrected version 2 labels. Each leave-one-crack-out fold adapts on 18 labeled scans and evaluates the remaining two. Physics FT also uses the test signals without labels, making the evaluation transductive. Gain and temperature calibration use training scans only.

| Identifier | Method |
| --- | --- |
| `sup` | Supervised pretraining |
| `pseudo` | Confidence-based pseudo-label control |
| `pinn_legacy` | Physics on labeled maps at their true classes; tested at 230 labels |
| `pinn` | EPR |
| `pinn_aug` | EPR-Aug |
| `ft_sup` | Supervised fine tuning with simulation replay |
| `ft_pinn` | Physics FT: supervision, simulated EPR, and measured class agreement |
| `ft_ent` | Entropy adaptation using unlabeled test signals |
| `zero_shot` | Prediction without adaptation |
| `physics_only` | Library class evidence with retained CNN size outputs; distinct from direct template inversion |

The main saved dipole simulation study contains **75 runs**: four methods at six budgets and three seeds, plus three labeled-physics runs. Shifted-library results are stored separately in `runs/sim_v1_offset/`.

## Inspect saved results

- [Simulation metrics by run](reports/04_du_lieu/sim_runs.csv).
- [Measured crack predictions](reports/04_du_lieu/real_predictions_complete.csv).
- [Measured run summaries](reports/04_du_lieu/real_runs.csv).
- [Direct dipole template matching](reports/04_du_lieu/real_physics_check.json).
- [Shifted-library comparison](reports/04_du_lieu/offset_runs.json).

Some consolidated files include both dipole and FEM studies. Filter by domain, frequency scope, budget, pretraining, and adaptation method. The current paper's main measured comparison uses dipole pretraining with 230 labels and the 5 kHz scope.

## Development environment

Python 3.10 or later is required. Dependencies are specified in `pyproject.toml` and pinned in `uv.lock`.

```powershell
uv sync
```

The environment selects PyTorch CUDA 12.6 wheels for the original Pascal GPU setup. Other hardware may require a different PyTorch installation. `PFL_DATA` and `PFL_RUNS` override the default data and run directories.

Large archives such as `sim_5k_v1.npz`, `sim_5k_offset.npz`, and the FEM libraries are absent from this local snapshot. Restore the required archives before running data-dependent experiments or tests. To run the provided tests in a configured environment:

```powershell
uv run pytest
```

## Reproduce the dipole experiments

After restoring the data, these examples start training and write to separate reproduction study directories:

```powershell
uv run python scripts/run_sim.py --arms sup pseudo pinn pinn_aug --percents 0.25 0.5 1 2 5 10 --seeds 0 1 2 --study sim_reproduction
uv run python scripts/run_sim.py --arms pinn_legacy --percents 1 --seeds 0 1 2 --study sim_reproduction
uv run python scripts/run_real.py --pre-study sim_reproduction --pre-arms sup pinn_aug --percent 1 --seeds 0 1 2 --ft-arms ft_sup ft_pinn ft_ent --study real_reproduction
```

The percentage argument selects a per-class share of the simulation training pool. These examples do not execute every additional control in the manuscript. Reading saved CSV results does not require rerunning training.

## Exploratory work and forward-model conventions

FEM studies in `runs/fem_v1/` and `runs/fem_real_v1/` use different libraries, protocols, and frequency coverage. Keep them separate from the current dipole paper when assembling a public results package.

Saved results retain archived responses. The reproduction code uses `(x - x'/2)^2` in the rectangular end-face kernel, whereas the revised manuscript equation uses `(x - x')^2`. A triangular-step face also retains an archived coordinate convention. The results have not been regenerated using revised kernels. A code release must distinguish the implementation that reproduces these results from any corrected forward-model experiment.

## Data sources

This project reuses previously acquired measurements. The Hall-array experiments, dipole formulation, and magnetic-map dataset are described in:

1. M. Le et al., “Hall sensor array based validation of estimation of crack size in metals using magnetic dipole models,” *NDT & E International*, 2013. [DOI](https://doi.org/10.1016/j.ndteint.2012.08.012).
2. H. Le, V. S. Luong, and M. Le, “Development of magnetic image super-resolution model for nondestructive testing,” *Measurement Science and Technology*, 2023. [DOI](https://doi.org/10.1088/1361-6501/acf2b3).

The release of code, weights, and source datasets will be documented separately from the release of derived results.
