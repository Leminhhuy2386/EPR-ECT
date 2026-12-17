# Pre-registration: sim2real with the calibrated FEM model

Written on 2026-10-21, before any real-data scoring of the FEM pipeline. This file is not edited
after real results are seen. Deviations are recorded in `reports/results_sim2real.md` under
"Deviations".

## What changes compared with the dipole study (`runs/real_v1`)

1. **Forward model.** The semi-analytic dipole is replaced by the NGSolve FEM library of ectinv:
   5 shapes x W {0.3, 0.5, 0.7, 1, 1.5} x L {5, 10, 15, 20} x D {0.25 ... 3.5} x 6 skin depths.
   - The library is kept at heights 0.5 / 0.75 / 1.0 mm, decimated to 0.39 mm.
   - Its measurement head is `|beta + S| - |beta|`, followed by the differential transform and a
     gain.
   - It is evaluated by `FemDataset.sensor_at`: linear in W and D, tip-aligned in L, log-linear in
     delta, linear in height.
2. **Simulated data are synthesised from the FEM library**, with domain randomisation:
   - geometry uniform in the library box;
   - frequency in {5, 10, 20} kHz;
   - delta_5k in [1.85, 2.10] mm;
   - height in [0.55, 0.75] mm;
   - |beta| / max|S| log-uniform in [8, 100], arg(beta) in [1.40, 1.65] rad;
   - gain: log uniform +-0.2;
   - shift +-0.8 mm;
   - white noise 0-5 % of the map std.

   These ranges bracket the leave-one-crack-out FEM fits in `data/fem_folds_v2.csv` (all 10 folds),
   so they carry weak information from every crack. They are wide priors and are fixed here.
3. **One network for all three frequencies.** The input channels are the map, its gradient
   magnitude, and a constant channel log2(f / 5 kHz). Real maps are divided by the fold's
   calibrated gain at their frequency, which puts them in FEM units.
4. **Per-fold calibration only.** When crack k is held out, every real-data quantity uses row k of
   `data/fem_folds_v2.csv`: delta_5k, height, beta per frequency and gain per frequency. That row
   was fitted by ectinv on the 9 other cracks only. Nothing is fitted on all 10 cracks.

## Protocol (frozen)

**Pretraining** (simulation, FEM):
- Labelled sets: 230 and 2310 maps (the dipole study's 1 % and 10 % budgets), drawn once with
  split seed 42.
- Unlabelled pool: 20,000 maps. Test set: 3,000 maps.
- 12,000 steps, batch 32 labelled + 64 unlabelled, AdamW 1e-3 with cosine schedule, fp32.
  Physics warm-up 15 % then a 15 % ramp, alpha = 1.
- Seeds 0, 1, 2.
- Arms:
  - `sup`: supervised only.
  - `pinn_aug`: supervised + physics consistency on unlabelled maps. The network sees the noisy
    map. The residual compares the clean map with the FEM forward model at the predicted class
    probabilities and per-class sizes, using that map's measurement model.

**Fine-tuning** (real, leave-one-crack-out):
- All 40 scans. Fold k holds out every scan of crack k (2 at 5 kHz, 1 at 10, 1 at 20) and trains
  on the 36 scans of the other 9 cracks.
- 400 steps, AdamW 3e-4 with cosine schedule. Each step uses all 36 real training scans
  (augmented) plus 32 simulated labelled maps.
- Arms:
  - `ft_sup`: supervised on real + simulated replay.
  - `ft_pinn` (primary), adds three terms:
    - the simulated physics term;
    - the physics class evidence on every scan of the fold, held-out scans included and without
      labels: q = softmax(-r*/T), where r* is the best FEM residual over a geometry grid and over
      sensor shifts, using the fold's calibration; T is fitted on the training cracks; loss
      KL(q || p);
    - local residual descent of the predicted sizes against the FEM model on the real scans,
      with weight gamma = 0.5.
  - `ft_pinn_kl` (secondary): as ft_pinn with gamma = 0.
  - `physics_only`: FEM template matching with no learning. Class from r*; sizes from the
    best-fitting geometry.
- Crack-level prediction: summed log-probabilities over the crack's scans, median sizes.
  Reported twice: over all scans, and over the 5 kHz scans only (comparable with `runs/real_v1`).

**Baselines:** median of the 9 training cracks, 1-NN on the real maps, and the dipole results in
`runs/real_v1`.

## Hypotheses (crack level, n = 10, pooled over 3 seeds)

- **H1 (sim2real).** The FEM full pipeline (`pinn_aug` -> `ft_pinn`, 230 labels) has a higher
  5 kHz crack accuracy than the dipole full pipeline (77 %), and a D MAE below the 0.60 mm of the
  median predictor.
- **H2 (physics within FEM).** `pinn_aug` -> `ft_pinn` beats `sup` -> `ft_sup` on crack accuracy
  (paired by seed and crack, exact McNemar) and on D MAE (sign test over seed x crack).
- **H3 (descriptive).** FEM `physics_only` vs the learned pipelines.

With 10 cracks, a null result is the expected outcome for small effects. Results are reported
whatever they are.
