# Interpretability figures (paper Sec. "What and How Does the Network Learn?")

Minimal scripts for the three interpretability figures in the paper. One folder per
figure, named after its LaTeX label. Copied from `demdemo` on 2026-11-06.

| Folder | Paper label | Figure file | Scripts |
|---|---|---|---|
| `fig_interp_pc1/` | `fig:interp_pc1` | `interp_pc1_layers_wide.pdf` | `compute_activations.py` (GPU) → `plot.py` |
| `fig_interp_linear_probe/` | `fig:interp_linear_probe` | `interp_linear_probe_crossdisk.pdf` | `compute_probes.py` (GPU) → `plot.py` |
| `fig_interp_head_scaling/` | `fig:interp_head_scaling` | `interp_head_weights_scaling.pdf` | `plot.py` (CPU, reads checkpoints directly) |

`plot.py --w1280` additionally writes `interp_head_weights_scaling_w1280.pdf`, the same
figure with the 25.17M-parameter W1280 checkpoint appended as a sixth panel (not in the
paper, whose model-size curve stops at Wide).

`matplotconfig.py` is the shared ApJ plot style (needs `scienceplots`).

## fig:interp_pc1 — activation PC1 across layers

1. `compute_activations.py --model wide` runs the Wide BP model on the 512×512 limb-flare
   crop, takes PCA of every stage's activations, and writes
   `cache/pc_joint_cache_wide.npz`. (It also draws an exploratory joint
   figure that is not in the paper.)
2. `plot.py` (default `--model wide`) bins PC1 mean / std over (mean log T, total AIA counts).

## fig:interp_linear_probe — linearity of each layer

1. `compute_probes.py` fits input→activation and activation→DEM OLS probes on one training
   disk, evaluates R² on one test disk, split bright/quiet by
   `cache/aia_thresholds.json`, and writes
   `cache/linear_probe_crossdisk_stratified_accs.npz`.
2. `plot.py` re-solves from those sufficient statistics and plots R² per stage.

## fig:interp_head_scaling — regression-head PCA across model size

`plot.py` loads `student_package/checkpoints/BP_*.pth`, the five width-scaling BP models (W72, W128, W224, W400,
Wide), takes PCA of the 18 regression-head weight rows, and plots PC1 vs PC2 coloured by log T.
`--w1280` adds W1280 (25.17M) as a sixth panel: PC1 keeps falling (60 → 55 → 54 → 46 → 49
→ 43%) while PC2 keeps rising (9 → 9 → 11 → 12 → 15 → 19%), and its trace is the largest
and cleanest loop of the six.

## Inputs (copied, minimal)

| Folder | Cache copied into `cache/` | Size | Produced by |
|---|---|---|---|
| `fig_interp_pc1/` | `pc_joint_cache_wide.npz` (DEM + PC scores per stage), `flare_limb_hof_mid_crop_raw.npz` (AIA crop) | 39 MB | `compute_activations.py` / finesst crop |
| `fig_interp_linear_probe/` | `linear_probe_crossdisk_stratified_accs.npz` (OLS sufficient statistics), `aia_thresholds.json` | 211 MB | `compute_probes.py` |
| `fig_interp_head_scaling/` | none: reads `student_package/checkpoints/BP_*.pth` | | |

Also used: `RData.npz` (repo root), `src/model.py` (compute scripts only).
The `student_package/checkpoints/BP_*.pth` weights are identical to the demdemo
`model_best.pth` checkpoints used in the paper (regression heads verified equal for all
five; full state dicts verified equal for W128 and Wide, the two the compute scripts load), and the plots
rebuilt from these caches are pixel-identical to the paper PNGs.

`*.npz` is in `.gitignore`, so the caches are not tracked by git; `aia_thresholds.json` is.

The compute scripts are only needed to rebuild the caches. They still read raw data from
fixed paths: the flare crop from `cache/`, and for the probe the full-disk dataset
`/scratch/vp2435/workspace/dem/data/bp_AIA_hofdeconv_full`. They write back into `cache/`.

Plots are written to `interpretability/figures/`:

```bash
launchfaster python3 interpretability/fig_interp_pc1/plot.py
launchfaster python3 interpretability/fig_interp_linear_probe/plot.py
launchfaster python3 interpretability/fig_interp_head_scaling/plot.py
launchfaster python3 interpretability/fig_interp_head_scaling/plot.py --w1280
```
