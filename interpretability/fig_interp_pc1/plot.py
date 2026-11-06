#!/usr/bin/env python3
"""
interp_pc1_layers.py

fig:interp_pc1 -- how DEMNet's leading activation component varies over the physical
state of the plasma, stage by stage. Columns are network stages (backbone layers 1-4 and
the regression head); the top row is the mean of PC1, the bottom row its within-bin
standard deviation. Both are drawn over the same plane: DEM-weighted mean log T on x,
total AIA counts on y, hexagon-binned over every pixel of the limb-flare crop.

Top row: where PC1's zero contour sits over the plane, and how it reorients with depth.
Bottom row: the spread of PC1 among pixels that share a physical
state, i.e. what the top row averages away. It concentrates on the sparse hot / bright
population and collapses with depth -- layers 1-3 are broadly noisy, while layer 4 and the
head are tight almost everywhere else.

Per-panel color scales. PC1's magnitude grows by roughly an order of magnitude from layer 1
to layer 4 (see the ranges printed at build time), so a single scale would flatten every
early panel. Each panel is therefore normalized by its own 99th-percentile |value| and the
colorbars are labeled in those normalized units; the figure is about the GEOMETRY of the
gradient, not the magnitude, and the absolute ranges belong in the caption. PC1 is drawn on
a signed-sqrt scale and centered so the pale midpoint is exactly PC1 = 0; the spread, being
non-negative, uses a plain sqrt scale and a sequential map. PC signs are arbitrary (they are
eigenvector signs), so the red/blue orientation carries no meaning -- only the geometry does.

Input: the activation cache written by scripts/interp_pc_joint_figure.py
  results/interp/pc_joint/pc_joint_cache[_wide].npz
Run: launchfaster python3 paperplots/apj_figures/scripts/interp_pc1_layers.py
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))  # dem-dl root
sys.path.insert(0, os.path.join(HERE, '..'))  # interpretability/matplotconfig.py
import matplotconfig  # noqa: E402,F401  serif/Computer Modern via the 'science' style
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

CACHE_DIR = os.path.join(HERE, 'cache')
CROP_NPZ = os.path.join(HERE, 'cache', 'flare_limb_hof_mid_crop_raw.npz')
RDATA = os.path.join(REPO, 'RData.npz')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')

# cache keys, as written by scripts/interp_pc_joint_figure.py -- do not retitle these
STAGES = ['Layer 1', 'Layer 2', 'Layer 3', 'Layer 4', 'Regression head']
# what the column titles say (display only)
STAGE_TITLES = ['Layer 1', 'Layer 2', 'Layer 3', 'Layer 4', 'Regression Head']
HALF = 256
N_AIA_BINS = 18
GRIDSIZE = 44
# Both rows use the same cutoff so their outlines match. 1 = draw every occupied hexagon:
# a cutoff would clip ~0.06 dex off the hot edge for only 0.156% of pixels. The cost is on
# the std row, where a hexagon holding 1-2 pixels has a standard deviation of ~0 by
# construction and reads as "very tight" when it means "nearly empty" -- the dark speckle
# around the perimeter of the bottom row is that, not signal.
MINCNT = 1
PCT = 99.0  # per-panel normalization percentile

# Paul Tol's "sunset" diverging scheme, hardcoded rather than imported from tol_colors
# (that import has silently no-op'd in this environment before).
SUNSET = ['#364B9A', '#4A7BB7', '#6EA6CD', '#98CAE1', '#C2E4EF', '#EAECCC',
          '#FEDA8B', '#FDB366', '#F67E4B', '#DD3D2D', '#A50026']
CMAP_PC = LinearSegmentedColormap.from_list('sunset', SUNSET)
CMAP_SPREAD = 'inferno'

TEXT_COLOR = '#000000'
FS_LABEL = 13
FS_TICK = FS_LABEL + 2
FS_TITLE = 14
# 5 columns across a two-column figure leaves ~1.4 in per panel, so ticks and axis labels
# step down from the APJ defaults above; titles and colorbar labels keep them.
FS_TICK_PANEL = FS_TICK - 6
FS_AXIS_PANEL = FS_LABEL - 3


def ssqrt(v):
    return np.sign(v) * np.sqrt(np.abs(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['wide', 'base'], default='wide',
                    help='wide = the paper model (10.1M FreqClassNonReLUWide); base = the '
                         'older 1.05M BP-lrfix model, kept for comparison')
    args = ap.parse_args()
    tag = '' if args.model == 'base' else '_wide'
    logT = np.load(RDATA)['logT'][:N_AIA_BINS]

    cache = np.load(os.path.join(CACHE_DIR, f'pc_joint_cache{tag}.npz'))
    dem = cache['dem']

    crop = np.load(CROP_NPZ)['mid_crop']
    mc = crop.shape[1] // 2
    aia = crop[:, mc - HALF:mc + HALF, mc - HALF:mc + HALF]
    bright = np.log10(np.clip(aia.sum(0).ravel(), 1e-3, None))
    # The cache is already clamped at the source (interp_pc_joint_figure.py applies the
    # canonical inference ReLU, predict_classification.py --apply_relu, to the regression
    # head before the PCA and before caching), so this clip is a no-op guard against an
    # older unclamped cache rather than a transform applied here.
    assert dem.min() >= 0, ('cache holds unclamped DEM -- rebuild it with '
                            'scripts/interp_pc_joint_figure.py --recompute')
    w = np.clip(dem, 0, None)
    tot = w.sum(1)
    mlt = (w @ logT) / np.maximum(tot, 1e-30)             # DEM-weighted mean log T
    mlt[tot <= 0] = logT.mean()

    # x spans the FULL 18-bin log T grid, not just the occupied range: a DEM-weighted mean
    # only reaches the top of the grid if all the emission sits in the last bin, so the
    # empty right-hand margin is itself the result.
    bp = 0.5 * float(np.median(np.diff(logT)))
    ypad = 0.01 * np.ptp(bright)
    extent = (float(logT.min()) - bp, float(logT.max()) + bp,
              bright.min() - ypad, bright.max() + ypad)
    common = dict(x=mlt, y=bright, gridsize=GRIDSIZE, extent=extent,
                  edgecolors='face', linewidths=0.2, rasterized=True)
    print(f'{args.model}: mean log T {mlt.min():.2f}..{mlt.max():.2f} '
          f'(grid {logT.min():.1f}..{logT.max():.1f}), '
          f'log10 counts {bright.min():.2f}..{bright.max():.2f}')

    fig, axes = plt.subplots(2, len(STAGES), figsize=(9.6, 4.35), sharex=True, sharey=True)
    hb_pc = None
    for c, stage in enumerate(STAGES):
        pc1 = cache[f'scores_{stage}'][:, 0].astype(np.float64)

        ax = axes[0, c]
        hb_pc = ax.hexbin(C=pc1, reduce_C_function=np.mean, cmap=CMAP_PC,
                          mincnt=MINCNT, **common)
        v = ssqrt(np.asarray(hb_pc.get_array()))          # mean PC1, on a signed-sqrt scale
        scale = np.percentile(np.abs(v), PCT)
        # symmetric and clipped: 0 lands exactly on sunset's pale midpoint, and the far
        # tail (a handful of hexagons reaching several times the 99th percentile) is
        # saturated rather than being allowed to compress every other panel.
        hb_pc.set_array(np.clip(v / scale, -1.0, 1.0))
        hb_pc.set_norm(Normalize(vmin=-1.0, vmax=1.0))
        ax.set_title(STAGE_TITLES[c], fontsize=FS_TITLE - 2, pad=4, color=TEXT_COLOR)

        ax = axes[1, c]
        # Plain standard deviation of PC1 within each bin, on each panel's own linear
        # scale (matplotlib autoscales it). No normalization, no shared scale.
        ax.hexbin(C=pc1, reduce_C_function=np.std, cmap=CMAP_SPREAD, mincnt=MINCNT, **common)

        print(f'  {stage:16s} mean PC1 {np.sign(v.min()) * v.min() ** 2:+9.3g} .. '
              f'{np.sign(v.max()) * v.max() ** 2:+9.3g}')

    for r, (label, lo, hi) in enumerate(((r'log$_{10}$ total AIA counts', None, None),) * 2):
        for c in range(len(STAGES)):
            ax = axes[r, c]
            ax.tick_params(labelsize=FS_TICK_PANEL, colors=TEXT_COLOR, width=1.4, length=4,
                           which='major')
            ax.tick_params(which='minor', width=0.9, length=2.0, colors=TEXT_COLOR)
            ax.set_xticks([5.5, 6.0, 6.5, 7.0])
            ax.xaxis.set_minor_locator(FixedLocator(logT))
            ax.set_yticks([2.5, 3.0, 3.5, 4.0])
            ax.yaxis.set_minor_locator(FixedLocator(np.arange(2.0, 4.2, 0.1)))
            if r == 1:
                ax.set_xlabel(r'mean log $T$ [K]', fontsize=FS_AXIS_PANEL, color=TEXT_COLOR)
        axes[r, 0].set_ylabel(label, fontsize=FS_AXIS_PANEL, color=TEXT_COLOR)

    fig.subplots_adjust(left=0.105, right=0.995, top=0.925, bottom=0.115,
                        wspace=0.10, hspace=0.12)

    # No colorbars: the scales are per panel, so a shared bar would be meaningless and five
    # bars per row would swamp the panels. The quantity each row shows is named in the left
    # margin instead, and the absolute ranges (printed at build time) belong in the caption.
    for r, name in enumerate((r'Mean PC1', r'PC1 Standard Deviation')):
        box = axes[r, 0].get_position()
        fig.text(0.012, 0.5 * (box.y0 + box.y1), name, rotation=90, va='center', ha='left',
                 fontsize=FS_LABEL - 1, color=TEXT_COLOR)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = os.path.join(OUTPUT_DIR, 'interp_pc1_layers' + tag)

    # Colorbars are dumped as bare gradient strips for placement in the caption, matching
    # the paperplots/plots/dem_temporal_colorbar_*.png convention: gradient only, no ticks,
    # labels or frame. The caption states the range, which is per-panel normalized for the
    # top row and shared across the bottom row.
    for cname, cmap in (('pc1', CMAP_PC), ('std', CMAP_SPREAD)):
        cfig = plt.figure(figsize=(5.0, 0.5))
        cax = cfig.add_axes([0, 0, 1, 1])
        cax.imshow(np.linspace(0, 1, 512)[None, :], aspect='auto', cmap=cmap)
        cax.set_axis_off()
        for ext in ('.pdf', '.png'):
            out = f'{stem}_colorbar_{cname}{ext}'
            cfig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0)
            print('saved', out)
        plt.close(cfig)
    for ext in ('.pdf', '.png'):
        fig.savefig(stem + ext, dpi=300, bbox_inches='tight')
        print('saved', stem + ext)
    plt.close(fig)


if __name__ == '__main__':
    main()
