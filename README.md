# EPR-ECT: Physics-Guided Eddy-Current Crack Characterization

Development workspace for **Physics-Guided Eddy-Current Crack Characterization via Class-Weighted Dipole-Model Residuals with Sparse Geometry Labels**.

This project investigates whether a dipole forward model can help a convolutional neural network classify crack shape and estimate width, length, and depth with few directly supervised simulation examples. Simulation pretraining and adaptation to measured signals are evaluated separately.

**Repository:** Public code and summary results are maintained at `https://github.com/Leminhhuy2386/EPR-ECT`. Large simulation archives (`sim_5k_v1.npz`, `sim_5k_offset.npz`) and raw checkpoints are excluded from Git tracking due to size limits and are available from the corresponding author upon reasonable request.

## Method

The CNN receives two channels from a 32 × 32 differential magnetic map: the signal and its spatial gradient magnitude. It predicts probabilities for five shapes and a width/length/depth candidate for each shape.

The **expected physics residual (EPR)** weights each candidate's dipole reconstruction error by its predicted class probability. **EPR-Aug** also perturbs the network input while retaining the clean simulated response as the physics target. The physics term learns from additional simulated maps without using their individual geometry labels.

The shape classes are elliptical, rectangular, rectangular step, triangular step, and triangular. Dimensions are expressed in millimeters.

## Main findings

- At 55 directly supervised simulation maps, EPR increases clean test accuracy from **76.49% to 87.15%** and reduces length mean absolute error (MAE) from **1.319 to 0.235 mm**, relative to supervised learning.
- For the EPR-Aug model pretrained with 230 labels, Physics FT increases measured crack accuracy from **53.3% to 76.7%** relative to supervised fine tuning, while increasing all three sizing errors.
- The measured study contains ten cracks, all with length 10 mm. It uses held-out signals without labels during physics adaptation. These results do not establish performance on an independent acquisition campaign or a range of measured crack lengths.

Results use three training seeds on fixed data. Seed variation is distinct from measurement uncertainty and does not increase the number of independent specimens.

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
