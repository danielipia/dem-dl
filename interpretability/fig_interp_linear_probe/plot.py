#!/usr/bin/env python3
"""
interp_linear_probe_crossdisk.py

fig:interp_linear_probe_crossdisk -- how linear each backbone stage is, tested with a
genuine out-of-distribution gap rather than in-sample structure, and split by pixel
brightness. Two OLS linear probes are fit per network stage:
  input -> stage   (how linearly the stage is reachable from the raw sqrt(AIA) input)
  stage -> DEM     (how linearly the final DEM is decodable from that stage)
Both are FIT on one full solar disk from the wide model's own training set and TESTED
on one full disk from its own test set (20140101_060356 / 20150921_180014, real
train_datetimes.txt / test_datetimes.txt entries) -- this is the network's actual
generalization gap, not a distribution-shift stress test we picked. Held-out R^2 uses a
train-set-mean baseline (never touches the test set beyond scoring), uniform-averaged
over output columns.

Two panels, Bright and Quiet: same convention as interp_linear_probe.py's --stratify
(paperplots' top-5%-per-channel threshold, cached in paperplots/cache/aia_thresholds.json,
"test" split -- a pixel is Bright if ANY of its 6 raw AIA channels exceeds that channel's
threshold; "quiet" here means the dimmer complement of an already-bright dataset, not
literal quiet Sun). Each subset's FIT/TEST accumulation and probe fit are independent --
Bright's beta is fit only on Bright pixels of the FIT disk and scored only on Bright
pixels of the TEST disk, and likewise for Quiet.

Fitting uses the exact streaming OLS sufficient statistics (X^T X, X^T Y, sum Y,
sum Y^2, n, per subset) accumulated over both ~17M-pixel disks by
scripts/interp_linear_probe_crossdisk.py (GPU streaming job); this script only
re-solves and re-plots from that cache, so it needs no GPU and reruns in seconds.

Ridge regularization: solving beta via lstsq(X^T X, X^T Y) (the normal equations)
squares the effective condition number relative to the raw design matrix. The
intermediate stages are 1440-wide with many correlated SiLU units, so X^T X can be
close to singular; unregularized, beta can pick up huge, effectively-unconstrained
components along near-zero-eigenvalue directions that fit FIT-disk noise and explode on
the TEST disk (this was observed and root-caused on the unstratified run: Layer 3->DEM
was R^2=-66 unregularized, cond(X^T X)~4e10). A small ridge term (excluded from the
intercept row/col, RIDGE_FRAC=1e-3 of trace(X^T X)/dim) fixes this with <0.03 R^2 change
to already-well-conditioned stages; kept here for consistency even though neither Bright
nor Quiet actually needed it (both came out well-conditioned, unlike the unstratified fit).

R^2 can go very negative for a badly-generalizing stage (unlike the within-crop version
in interp_linear_probe.py, which never went below 0), so the y axis is NOT clipped to
[0,1] -- clipping would hide exactly how badly a stage fails to generalize. Instead a
signed-sqrt transform (sign(v)*sqrt(|v|)) keeps the [0,1] region legible while still
showing large negative outliers, with tick POSITIONS placed evenly in transformed space
and LABELED with the real R^2 values (never evenly spaced in original units, which would
hide the compression).

Input: results/interp/linear_probe/linear_probe_crossdisk_stratified_accs.npz
(sufficient statistics cache written by scripts/interp_linear_probe_crossdisk.py)
Run: launchfaster python3 paperplots/apj_figures/scripts/interp_linear_probe_crossdisk.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))  # dem-dl root
sys.path.insert(0, os.path.join(HERE, '..'))  # interpretability/matplotconfig.py
import matplotconfig  # noqa: E402,F401  serif/Computer Modern via the 'science' style
import matplotlib.pyplot as plt  # noqa: E402

ACCS_NPZ = os.path.join(HERE, "cache", "linear_probe_crossdisk_stratified_accs.npz")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")

STAGE_NAMES = ["Input", "Layer 1", "Layer 2", "Layer 3", "Layer 4"]
SUBSETS = ["Bright", "Quiet"]
RIDGE_FRAC = 1e-3

TEXT_COLOR = "#000000"
FS_LABEL = 18  # matches scaling_law_*.py convention for this repo's apj figures
FS_TICK = 15


def r2_crossdisk(d, sub, x_name, y_name):
    """Ridge-regularized held-out R^2 (uniform avg over Y columns), re-solved purely
    from cached OLS sufficient statistics -- see module docstring for why the ridge
    term is kept and how RIDGE_FRAC was chosen."""
    XtX = d[f"fit__{sub}__{x_name}__{y_name}__XtX"]
    XtY = d[f"fit__{sub}__{x_name}__{y_name}__XtY"]
    n = d[f"fit__{sub}__{x_name}__{y_name}__n"]
    sumY = d[f"fit__{sub}__{x_name}__{y_name}__sumY"]
    tXtX = d[f"test__{sub}__{x_name}__{y_name}__XtX"]
    tXtY = d[f"test__{sub}__{x_name}__{y_name}__XtY"]
    t_sumsqY = d[f"test__{sub}__{x_name}__{y_name}__sumsqY"]
    t_sumY = d[f"test__{sub}__{x_name}__{y_name}__sumY"]
    t_n = d[f"test__{sub}__{x_name}__{y_name}__n"]

    dim = XtX.shape[0]
    lam = RIDGE_FRAC * np.trace(XtX) / dim
    reg = np.eye(dim)
    reg[-1, -1] = 0.0  # never regularize the intercept
    beta, *_ = np.linalg.lstsq(XtX + lam * reg, XtY, rcond=None)

    train_mean = sumY / n
    term2 = np.sum(beta * tXtY, axis=0)
    term3 = np.sum(beta * (tXtX @ beta), axis=0)
    ss_res = t_sumsqY - 2 * term2 + term3
    ss_tot = t_sumsqY - 2 * train_mean * t_sumY + t_n * train_mean ** 2
    r2_per_col = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
    return float(np.mean(r2_per_col))


def signed_sqrt(v):
    v = np.asarray(v, dtype=float)
    return np.sign(v) * np.sqrt(np.abs(v))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    d = np.load(ACCS_NPZ)

    r2_in_by_sub, r2_dem_by_sub = {}, {}
    for sub in SUBSETS:
        r2_in, r2_dem = [1.0], []  # Input->Input trivially 1.0, kept for x-axis alignment
        for name in STAGE_NAMES[1:]:
            r2_in.append(r2_crossdisk(d, sub, "Input", name))
        for name in STAGE_NAMES:
            r2_dem.append(r2_crossdisk(d, sub, name, "DEM"))
        r2_in_by_sub[sub], r2_dem_by_sub[sub] = r2_in, r2_dem
        for i, name in enumerate(STAGE_NAMES):
            print(f"[{sub}] {name}: R^2(input->stage)={r2_in[i]:.3f}  R^2(stage->DEM)={r2_dem[i]:.3f}")

    all_vals = np.array([v for sub in SUBSETS for v in r2_in_by_sub[sub] + r2_dem_by_sub[sub]])
    candidates = np.array([1.0, 0.5, 0.25, 0.0, -0.5, -1, -2, -5, -10, -20, -50, -100, -200])
    lo, hi = all_vals.min(), all_vals.max()
    ticks = candidates[(candidates >= lo - 0.05 * abs(lo)) & (candidates <= max(hi, 1.0) + 0.05)]

    # Tight y-limits around the actual (transformed) data range, with a small margin --
    # NOT anchored to R^2=0 unconditionally (this run never goes negative, unlike the
    # unstratified fit before the ridge fix, so forcing the axis down to 0 would just
    # waste more than half the panel on empty space).
    t_all = signed_sqrt(all_vals)
    t_lo, t_hi = t_all.min(), t_all.max()
    pad = 0.06 * (t_hi - t_lo)
    ylim = (t_lo - pad, t_hi + pad)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    x = np.arange(len(STAGE_NAMES))
    for ax, sub in zip(axes, SUBSETS):
        ax.plot(x, signed_sqrt(r2_in_by_sub[sub]), "-o", color="#1f77b4", linewidth=3.2, markersize=8,
                markeredgecolor="black", markeredgewidth=0.8, label=r"input $\to$ activations")
        ax.plot(x, signed_sqrt(r2_dem_by_sub[sub]), "-o", color="#d62728", linewidth=3.2, markersize=8,
                markeredgecolor="black", markeredgewidth=0.8, label=r"activations $\to$ DEM")
        ax.axhline(signed_sqrt(1.0), color="0.4", linewidth=0.8, linestyle="--")
        if ylim[0] <= 0.0 <= ylim[1]:
            ax.axhline(0.0, color="0.4", linewidth=0.8, linestyle="--")
        ax.set_ylim(ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(STAGE_NAMES, fontsize=FS_TICK, rotation=20)
        ax.set_title(sub, fontsize=FS_LABEL, color=TEXT_COLOR, pad=6)
        ax.tick_params(labelsize=FS_TICK, colors=TEXT_COLOR, width=1.4, length=5, which="major")
    axes[0].set_yticks(signed_sqrt(ticks))
    axes[0].set_yticklabels([f"{t:g}" for t in ticks])
    axes[0].set_ylabel(r"$R^2$", fontsize=FS_LABEL, color=TEXT_COLOR)
    fig.supxlabel("Activations", fontsize=FS_LABEL, color=TEXT_COLOR)  # centered on the
    # whole figure, not just axes[1] -- ax.set_xlabel on one panel biases it off-center
    fig.tight_layout(rect=(0, 0.02, 1, 1))

    # Shared legend above both panels, out of the way of the data (a per-axis legend cut
    # through the falling blue line in the Bright panel at every tested corner).
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=FS_TICK, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.14), ncol=2, columnspacing=1.5, handlelength=1.8)

    stem = os.path.join(OUTPUT_DIR, "interp_linear_probe_crossdisk")
    for ext in (".png", ".pdf"):
        out = stem + ext
        fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.1)
        print(f"saved -> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
