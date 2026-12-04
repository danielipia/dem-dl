#!/usr/bin/env python3
"""
interp_head_weights_scaling.py

fig:interp_head_scaling -- how the regression head's temperature representation evolves
with model size. One panel per point of the 5-point width scaling law, smallest to
largest, left to right.

With --w1280 the 25.17M-parameter W1280 checkpoint is appended as a sixth, largest
panel and the output is written as interp_head_weights_scaling_w1280.{pdf,png}. That
point is not in the paper (the paper's model-size curve stops at Wide), so the default
run still produces exactly the 5-panel paper figure.

The regression head is a 1x1 conv, so its weight matrix W has one row per output DEM bin;
the first 18 rows are the AIA-sensitive bins at the RData log T grid. Each point in a panel
is ONE temperature bin, placed at its (PC1, PC2) score from an SVD of W's 18 rows (rows
centered, no scaling) and colored by that bin's log T (the log T colorbar is dumped to
interp_head_weights_scaling_colorbar.{pdf,png} for placement in the caption). Points are joined in bin order, so
the polyline traces the path the head takes through weight space as temperature increases.

Reading it: a smooth, ordered curve means the head has organized its bins into a
one-dimensional temperature manifold -- neighboring temperatures use similar incoming
weights. Kinks, crossings or collapsed segments mean neighboring bins are NOT being treated
as neighbors. The scaling question is whether that organization sharpens with capacity.

PC signs are arbitrary, so every panel is oriented identically before plotting: PC1 flipped
so the six coolest bins sit on the left, PC2 flipped so increasing log T runs
counterclockwise. Without this the panels could not be compared at all. All panels share one square window (same x limits,
same y limits, equal span on both axes), so positions as well as shapes are directly
comparable; the explained-variance fractions are annotated per panel.

Companion to scaling_law_horizontal.py, whose model-size panels plot error vs parameters for the same five
checkpoints; this is the representational counterpart of that curve.

Run: launchfaster python3 interpretability/fig_interp_head_scaling/plot.py [--w1280]
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))  # dem-dl root
sys.path.insert(0, os.path.join(HERE, '..'))  # interpretability/matplotconfig.py
import matplotconfig  # noqa: E402,F401  serif/Computer Modern via the 'science' style
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

# same weights as demdemo results/models/<run>/model_best.pth (regression heads verified identical)
MODELS = os.path.join(REPO, 'student_package', 'checkpoints')
RDATA = os.path.join(REPO, 'RData.npz')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
N_AIA_BINS = 18
CMAP = 'turbo'

# The 5-point width scaling law, smallest to largest, labelled by backbone width so no
# point is typographically privileged: the k=1 (128/256) point used to be called
# "Base", but the paper model is now Wide, so that name would be misleading. Its
# checkpoint is still BP-lrfix, matching scaling_law_horizontal.py so the two agree.
SWEEP = [
    ('W72',  'BP_1_W72_0.55M.pth'),
    ('W128', 'BP_2_base_1.05M.pth'),
    ('W224', 'BP_3_W224_2.0M.pth'),
    ('W400', 'BP_4_W400_4.3M.pth'),
    ('Wide', 'BP_5_Wide_10.1M.pth'),
]
W1280 = ('W1280', 'BP_6_W1280_25.2M.pth')   # appended by --w1280

TEXT_COLOR = '#000000'
FS_LABEL = 13
FS_TICK = FS_LABEL + 2
FS_TITLE = 14


def load_head(name):
    """The head's [18, C_in] weight block, plus the checkpoint's epoch and param count."""
    path = os.path.join(MODELS, name)
    ck = torch.load(path, map_location='cpu')
    sd = {k.replace('module.', ''): v for k, v in ck['model_state_dict'].items()}
    W = sd['regression_head.0.weight'][:N_AIA_BINS, :, 0, 0].numpy().astype(np.float64)
    nparam = int(sum(v.numel() for v in sd.values()))
    return W, ck.get('epoch', -1), nparam


def head_pcs(W):
    """[18, 3] PC scores and the top-3 explained-variance fractions, in a canonical
    orientation so panels are comparable (PC signs are otherwise arbitrary)."""
    Wc = W - W.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(Wc, full_matrices=False)
    P = U * S
    evr = S ** 2 / np.sum(S ** 2)
    if P[:6, 0].mean() > 0:                      # six coolest bins on the left
        P[:, 0] *= -1
    cx, cy = P[:, 0].mean(), P[:, 1].mean()
    if spearmanr(np.arange(len(P)), np.arctan2(P[:, 1] - cy, P[:, 0] - cx)).correlation < 0:
        P[:, 1] *= -1                            # increasing log T runs counterclockwise
    return P[:, :3], evr[:3]


def main():
    with_w1280 = '--w1280' in sys.argv
    sweep = SWEEP + [W1280] if with_w1280 else SWEEP
    stem_name = 'interp_head_weights_scaling' + ('_w1280' if with_w1280 else '')
    logT = np.load(RDATA)['logT'][:N_AIA_BINS]

    panels = []
    for label, name in sweep:
        W, epoch, nparam = load_head(name)
        P, evr = head_pcs(W)
        panels.append(dict(label=label, P=P, evr=evr, nparam=nparam, epoch=epoch,
                           cin=W.shape[1]))
        print(f'{label:5s} {nparam/1e6:6.3f}M params  C_in={W.shape[1]:5d}  epoch {epoch:3d}  '
              f'PC1 {evr[0]:.1%}  PC2 {evr[1]:.1%}  PC3 {evr[2]:.1%}')
    panels.sort(key=lambda d: d['nparam'])

    # ONE square window shared by every panel: same x limits, same y limits, same span on
    # both axes. Absolute positions are then comparable across models, not just shapes.
    # adjustable='box' keeps these limits instead of letting the aspect widen an axis.
    allp = np.concatenate([d['P'][:, :2] for d in panels])
    lo, hi = allp.min(0), allp.max(0)
    half = 0.5 * float(max(hi - lo)) * 1.10
    cx, cy = 0.5 * (hi[0] + lo[0]), 0.5 * (hi[1] + lo[1])
    gx0, gx1, gy0, gy1 = cx - half, cx + half, cy - half, cy + half
    print(f'shared window: x {gx0:.2f}..{gx1:.2f}  y {gy0:.2f}..{gy1:.2f}')

    # same per-panel size whether there are 5 or 6 of them
    fig_w = 13.2 * len(panels) / 5.0
    fig, axes = plt.subplots(1, len(panels), figsize=(fig_w, 3.25), sharex=True, sharey=True)
    sc = None
    for ax, d in zip(axes, panels):
        P = d['P'][:, :2]
        ax.plot(P[:, 0], P[:, 1], '-', color='0.45', linewidth=1.2, zorder=1)
        sc = ax.scatter(P[:, 0], P[:, 1], c=logT, cmap=CMAP, vmin=logT.min(), vmax=logT.max(),
                        s=95, edgecolors='black', linewidths=1.0, zorder=3)
        ax.set_xlim(gx0, gx1)
        ax.set_ylim(gy0, gy1)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f"{d['label']}\n{d['nparam']/1e6:.2f}M params",
                     fontsize=FS_TITLE - 3, color=TEXT_COLOR, pad=5)
        ax.set_xlabel('PC1', fontsize=FS_LABEL - 3, color=TEXT_COLOR, labelpad=1)
        ax.tick_params(labelsize=FS_TICK - 7, colors=TEXT_COLOR, width=1.2, length=3.5)
        ax.text(0.03, 0.97, f"PC1 {d['evr'][0]:.0%}\nPC2 {d['evr'][1]:.0%}",
                transform=ax.transAxes, ha='left', va='top', fontsize=FS_TICK - 7,
                color=TEXT_COLOR)
    axes[0].set_ylabel('PC2', fontsize=FS_LABEL - 3, color=TEXT_COLOR, labelpad=1)

    fig.subplots_adjust(left=0.037 * 5.0 / len(panels), right=0.995, top=0.80, bottom=0.135, wspace=0.28)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = os.path.join(OUTPUT_DIR, stem_name)
    for ext in ('.pdf', '.png'):
        fig.savefig(stem + ext, dpi=300, bbox_inches='tight')
        print('saved', stem + ext)
    plt.close(fig)

    # The colorbar is dumped as its own bare image so it can be placed in the caption,
    # matching the existing paperplots/plots/dem_temporal_colorbar_*.png convention: just
    # the gradient, no ticks, labels or frame -- the caption states the range.
    cfig = plt.figure(figsize=(5.0, 0.5))
    cax = cfig.add_axes([0, 0, 1, 1])
    cax.imshow(np.linspace(0, 1, 512)[None, :], aspect='auto', cmap=CMAP)
    cax.set_axis_off()
    for ext in ('.pdf', '.png'):
        out = stem + '_colorbar' + ext
        cfig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0)
        print('saved', out, f'(bare gradient, log T {logT.min():.1f} -> {logT.max():.1f})')
    plt.close(cfig)


if __name__ == '__main__':
    main()
