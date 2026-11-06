"""
One-figure joint view of the PCA probe: what the network's per-pixel activation PCs
mean, in the PC plane AND on the Sun, next to the AIA and DEM they come from.

Companion to interp_pc_scatter_grid.py, which spreads the same information over four
files and 55 panels (6 AIA columns x 5 stages, 5 DEM columns x 5 stages). Two changes
make it readable at a glance:

  1. The 6 AIA / 5 DEM columns collapse to their two actual degrees of freedom --
     total brightness (log10 sum of the 6 channels' counts) and the DEM-weighted mean
     log T of the model's own regression output. One panel each instead of eleven.
  2. A 2D color key over (PC1, PC2) is painted back into the 512x512 crop, so a lobe
     in the PC plane and the structure on the Sun that produces it carry the same
     color. This is the link the old grids never drew.

Layout: one row per network stage (backbone layers 1-4, regression head) x 4 columns,
with the 2D key in the right margin above the colorbars:
  A  PC plane, hexagon color = mean log T of the predicted DEM   (RdYlBu_r)
  B  PC plane, hexagon color = total AIA brightness              (viridis)
  C  PC plane, hexagon color = pixel count (log)
  D  the crop in real space, every pixel in its 2D-key color
Reading a row left to right gives what is hot, what is bright, how many pixels actually
sit there (mincnt=1 draws every occupied hexagon, so A and B alone can make a lobe of a
few dozen outliers look as emphatic as the bulk), and where it all lives on the Sun.
Column D is read against the 2D key in the margin, not against a panel of its own: a
PC-plane panel colored by PC-plane position would be a smooth gradient carrying nothing
the key does not already state.

The 2D key uses the QUANTILE of each PC (rank/N), not its raw value: the PC
distributions are extremely heavy-tailed (hence the signed-log axes) and a linear key
would put >99% of pixels in one corner. Quantiles guarantee the map uses the full
gamut; the key's tick labels give the PC value at each quartile. Palette is a high-chroma
Stevens bivariate scheme (white -> teal for PC1, white -> magenta for PC2, deep blue
for both), saturated enough that the spatial map keeps its structure.

Hexbin axes, signed-log transform, gridsize and the stage list all match
interp_pc_scatter_grid.py, so panels compare cell-by-cell with the existing figures.

PCA is over ALL 262,144 crop pixels (no subsampling): the spatial map needs every
pixel, so the activations are streamed in row blocks -- pass 1 accumulates each
stage's mean and covariance, pass 2 projects onto the top two eigenvectors. Memory is
O(C^2), not O(N*C), so the 1440-unit wide model fits on one GPU. Results are cached to
pc_joint_cache[_wide].npz; --recompute forces the passes to run again.

Usage:
    launchfaster python3 scripts/interp_pc_joint_figure.py --model base
    launchfaster python3 scripts/interp_pc_joint_figure.py --model wide
"""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))  # interpretability/matplotconfig.py
sys.path.append(os.path.join(_HERE, "..", ".."))  # dem-dl root, for src.model
import matplotconfig  # noqa: E402,F401  APJ style
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize  # noqa: E402

from src.model import FreqClassNonReLU, FreqClassNonReLUWide, posEncode  # noqa: E402

MID_CROP_NPZ = os.path.join(_HERE, "cache", "flare_limb_hof_mid_crop_raw.npz")
MODEL_CKPT = os.path.join(_HERE, "..", "..", "student_package", "checkpoints", "BP_2_base_1.05M.pth")
WIDE_CKPT = os.path.join(_HERE, "..", "..", "student_package", "checkpoints", "BP_5_Wide_10.1M.pth")
OUT_DIR = os.path.join(_HERE, "cache")
RDATA_PATH = os.path.join(_HERE, "..", "..", "RData.npz")

HALF = 256
N_AIA_BINS = 18
GRIDSIZE = 48
MINCNT = 1
ROW_BLOCK = 32  # image rows per streamed forward pass
SILU_INDICES = [1, 4, 7, 10]
ROW_NAMES = ["Layer 1", "Layer 2", "Layer 3", "Layer 4", "Regression head"]
SLOG_ROWS = {"Layer 2", "Layer 3", "Layer 4", "Regression head"}
MAX_DECADES_X = 1
MAX_DECADES_Y = 2

# Stevens bivariate palette: (PC1 low/high) x (PC2 low/high)
KEY_CORNERS = np.array([
    [[0.945, 0.945, 0.945], [0.000, 0.639, 0.639]],   # PC2 low : PC1 low, PC1 high
    [[0.753, 0.000, 0.627], [0.125, 0.125, 0.502]],   # PC2 high: PC1 low, PC1 high
])

# Paul Tol's "sunset" diverging scheme (technical note, sec. 12), hardcoded rather than
# imported from tol_colors: that import has silently failed in this environment before.
SUNSET = ["#364B9A", "#4A7BB7", "#6EA6CD", "#98CAE1", "#C2E4EF", "#EAECCC",
          "#FEDA8B", "#FDB366", "#F67E4B", "#DD3D2D", "#A50026"]
CMAP_SUNSET = LinearSegmentedColormap.from_list("sunset", SUNSET)
# Sequential map for the spread panels: a std is non-negative, so a diverging scheme
# would invent a meaningless midpoint. Note inferno runs dark -> bright, so here HIGH
# spread is bright (the reverse of the YlOrBr this replaced).
CMAP_SPREAD = "inferno"

TEXT_COLOR = "#000000"
FS_LABEL = 13
FS_TICK = FS_LABEL + 2
FS_TITLE = 14


# ---------------------------------------------------------------- transforms

def slog(v, linthresh):
    return np.sign(v) * np.log10(1.0 + np.abs(v) / linthresh)


def ssqrt(v):
    """Signed square root, sign(v) sqrt(|v|): compresses the PC tails enough to see the
    bulk, but far more gently than a signed log, so magnitude contrast survives."""
    return np.sign(v) * np.sqrt(np.abs(v))


def inv_ssqrt(t):
    return np.sign(t) * t ** 2


def inv_slog(t, linthresh):
    return np.sign(t) * linthresh * (10.0 ** np.abs(t) - 1.0)


def slog_ticks(lo, hi, linthresh, max_decades):
    """Ticks for data spanning raw values [lo, hi]: 0 and +-10^k with 10^k >= linthresh
    (at most max_decades per side, largest kept)."""
    kmin = int(np.ceil(np.log10(linthresh)))
    vals, labels = [0.0], ["0"]
    for sign, extent in ((1, hi), (-1, -lo)):
        if extent <= 0:
            continue
        kmax = int(np.floor(np.log10(extent)))
        for k in list(range(kmin, kmax + 1))[-max_decades:]:
            vals.append(sign * 10.0 ** k)
            labels.append(("$-$" if sign < 0 else "") + r"$10^{%d}$" % k)
    order = np.argsort(vals)
    return slog(np.array(vals)[order], linthresh), [labels[i] for i in order]


def stretch01(v, lo_p=1, hi_p=99):
    lo, hi = np.percentile(v, [lo_p, hi_p])
    return np.clip((v - lo) / max(hi - lo, 1e-8), 0, 1)


def quantile01(v):
    """Rank transform to [0, 1]: the fraction of pixels below each value."""
    order = np.argsort(v, kind="stable")
    q = np.empty(len(v), dtype=np.float64)
    q[order] = np.arange(len(v)) / max(len(v) - 1, 1)
    return q


def key_rgb(u, v):
    """Bilinear blend of KEY_CORNERS. u, v in [0, 1] -> [..., 3] RGB."""
    u, v = np.asarray(u)[..., None], np.asarray(v)[..., None]
    lo = KEY_CORNERS[0, 0] * (1 - u) + KEY_CORNERS[0, 1] * u
    hi = KEY_CORNERS[1, 0] * (1 - u) + KEY_CORNERS[1, 1] * u
    return np.clip(lo * (1 - v) + hi * v, 0, 1)


# ---------------------------------------------------------------- activations

def load_model(kind, device):
    cls, ckpt_path = (FreqClassNonReLU, MODEL_CKPT) if kind == "base" else (FreqClassNonReLUWide, WIDE_CKPT)
    print(f"loading {cls.__name__} from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model = cls(nIn=6, nOut=26, nFreq=12, n_bins=state_dict["classification_head.weight"].shape[0] // 26)
    model.load_state_dict(state_dict)
    return model.eval().to(device)


def stream_stages(model, aia, device, visit):
    """Run the crop through the backbone + regression head in row blocks, calling
    visit(stage_name, feat[Nblock, C]) for each stage of each block. The model is
    strictly pixel-wise (1x1 convs, posEncode encodes the VALUE not the position), so
    blocking is exact."""
    H = aia.shape[1]
    feats = {}

    def hook(name):
        def fn(mod, inp, out):
            feats[name] = out.detach()[0].reshape(out.shape[1], -1).T.contiguous()
        return fn

    handles = [model.backbone[i].register_forward_hook(hook(name))
               for name, i in zip(ROW_NAMES[:4], SILU_INDICES)]
    try:
        for r0 in range(0, H, ROW_BLOCK):
            block = torch.from_numpy(aia[:, r0:r0 + ROW_BLOCK]).float().unsqueeze(0).to(device)
            with torch.no_grad():
                x_sqrt = torch.pow(torch.clamp(block, 0, None), 0.5)
                backbone_out = model.backbone(posEncode(x_sqrt, 12))
                # Canonical inference clamp: predict_classification.py applies
                # torch.clamp(reg_out, min=0) whenever --apply_relu is set, and
                # predictVisualFlare.py sets it for any model whose name contains
                # "nonrelu" -- which both checkpoints here do. Applying it HERE means the
                # regression head's PCA and the cached DEM both describe the DEM the
                # pipeline actually produces, not the raw pre-ReLU output. Without it the
                # head's DEM is ~14% negative and any DEM-weighted quantity is garbage
                # wherever the bins sum to about zero.
                reg = torch.clamp(model.regression_head(backbone_out)[:, :N_AIA_BINS], min=0)
            feats["Regression head"] = reg.detach()[0].reshape(N_AIA_BINS, -1).T.contiguous()
            for name in ROW_NAMES:
                visit(name, feats[name])
            feats.clear()
    finally:
        for h in handles:
            h.remove()


def compute_cache(kind, aia, device):
    """Two streamed passes: covariance, then projection. Returns the cache dict."""
    model = load_model(kind, device)
    H, W = aia.shape[1:]
    N = H * W

    # pass 1: per-stage mean and covariance over every crop pixel
    acc = {}

    def accumulate(name, feat):
        f = feat.double()
        if name not in acc:
            C = f.shape[1]
            acc[name] = [torch.zeros(C, dtype=torch.float64, device=f.device),
                         torch.zeros(C, C, dtype=torch.float64, device=f.device), 0]
        a = acc[name]
        a[0] += f.sum(0)
        a[1] += f.T @ f
        a[2] += f.shape[0]

    print("pass 1/2: accumulating covariance over all crop pixels")
    stream_stages(model, aia, device, accumulate)

    basis = {}
    for name in ROW_NAMES:
        s, ss, n = acc[name]
        mean = s / n
        cov = ss / n - torch.outer(mean, mean)
        w, v = torch.linalg.eigh(cov)
        order = torch.argsort(w, descending=True)
        w, v = w[order], v[:, order]
        evr = (w[:2] / w.sum()).cpu().numpy()
        basis[name] = (mean.float(), v[:, :2].float())
        print(f"  {name} (C={cov.shape[0]}): PC1 {evr[0]:.3f}, PC2 {evr[1]:.3f} of variance")
    del acc

    # pass 2: project onto PC1/PC2, and keep the regression head's full DEM
    scores = {name: np.empty((N, 2), dtype=np.float32) for name in ROW_NAMES}
    dem = np.empty((N, N_AIA_BINS), dtype=np.float32)
    cursor = {name: 0 for name in ROW_NAMES}

    def project(name, feat):
        mean, vecs = basis[name]
        out = ((feat - mean) @ vecs).cpu().numpy()
        i = cursor[name]
        scores[name][i:i + len(out)] = out
        if name == "Regression head":
            dem[i:i + len(out)] = feat.cpu().numpy()
        cursor[name] = i + len(out)

    print("pass 2/2: projecting every pixel onto PC1/PC2")
    stream_stages(model, aia, device, project)
    assert all(c == N for c in cursor.values()), cursor

    return dict(scores=scores, dem=dem)


def cache_path(kind):
    return os.path.join(OUT_DIR, f"pc_joint_cache{'' if kind == 'base' else '_wide'}.npz")


def get_cache(kind, aia, device, recompute):
    path = cache_path(kind)
    if os.path.exists(path) and not recompute:
        print(f"loading cache <- {path}")
        d = np.load(path)
        return dict(scores={name: d[f"scores_{name}"] for name in ROW_NAMES}, dem=d["dem"])
    c = compute_cache(kind, aia, device)
    np.savez_compressed(path, dem=c["dem"], **{f"scores_{n}": c["scores"][n] for n in ROW_NAMES})
    print(f"cached -> {path}")
    return c


# ---------------------------------------------------------------- figure

def style_axes(ax, row):
    ax.set_xlim(row["extent"][0], row["extent"][1])
    ax.set_ylim(row["extent"][2], row["extent"][3])
    ax.tick_params(labelsize=FS_TICK - 6, colors=TEXT_COLOR, width=1.1, length=3.5, which="major")
    if row["use_slog"]:
        px, lx = slog_ticks(row["x_raw"].min(), row["x_raw"].max(), row["lt_x"], MAX_DECADES_X)
        py, ly = slog_ticks(row["y_raw"].min(), row["y_raw"].max(), row["lt_y"], MAX_DECADES_Y)
        ax.xaxis.set_major_locator(FixedLocator(px))
        ax.xaxis.set_major_formatter(FixedFormatter(lx))
        ax.yaxis.set_major_locator(FixedLocator(py))
        ax.yaxis.set_major_formatter(FixedFormatter(ly))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.locator_params(nbins=3)


def draw_key(ax):
    """The 2D color key. Axes are per-stage quantiles of PC1/PC2, so one key serves
    every row: each stage has its own PCs, but the same 0-1 rank scale."""
    n = 128
    g = (np.arange(n) + 0.5) / n
    uu, vv = np.meshgrid(g, g)
    ax.imshow(key_rgb(uu, vv), origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear",
              aspect="auto", zorder=0)
    ax.grid(False)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"], fontsize=FS_TICK - 7)
    ax.set_yticklabels(["0", "0.5", "1"], fontsize=FS_TICK - 7)
    ax.set_xlabel("PC1 quantile", fontsize=FS_LABEL - 4, labelpad=1, color=TEXT_COLOR)
    ax.set_ylabel("PC2 quantile", fontsize=FS_LABEL - 4, labelpad=1, color=TEXT_COLOR)
    ax.set_title("2D color key", fontsize=FS_LABEL - 3, pad=3, color=TEXT_COLOR)
    ax.tick_params(width=1.0, length=2.5, colors=TEXT_COLOR)


def hex_reduce(x, y, extent, C, fn):
    """The per-hexagon reduction of C, without drawing anything. Same x/y/extent/gridsize
    give the same hexagon ordering as a drawn hexbin, so arrays can be combined."""
    tmp = plt.figure()
    hb = tmp.add_subplot().hexbin(x, y, C=C, reduce_C_function=fn, gridsize=GRIDSIZE,
                                  extent=extent, mincnt=MINCNT)
    arr = np.asarray(hb.get_array())
    plt.close(tmp)
    return arr


def style_physical_axes(ax, xlo, xhi, ylo, yhi, xticks, label_every, yticks, yticks_minor,
                        title, xlabel, ylabels):
    """Shared axis dressing for the physical-plane panels. Every temperature bin gets a
    tick and every other one a label, so the labels stay the size of the rest of the
    figure instead of shrinking or rotating to fit 18 across a narrow panel."""
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.tick_params(labelsize=FS_TICK - 6, colors=TEXT_COLOR, width=1.1, length=3.5)
    ax.tick_params(which="minor", width=0.9, length=2.0, colors=TEXT_COLOR)
    ax.set_xticks(xticks[::label_every])
    ax.set_xticklabels([f"{t:.1f}" for t in xticks[::label_every]], fontsize=FS_TICK - 6)
    ax.xaxis.set_minor_locator(FixedLocator(xticks))
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{v:.1f}" for v in yticks] if ylabels else [], fontsize=FS_TICK - 6)
    ax.yaxis.set_minor_locator(FixedLocator(yticks_minor))
    if title:
        ax.set_title(title, fontsize=FS_TITLE - 1, pad=5, color=TEXT_COLOR)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL - 2, color=TEXT_COLOR)


def make_physical_figure(kind, rows, xvals, bright_log, xspec, out_stem):
    """The inverse of make_figure: the substrate is the PHYSICAL plane (DEM-weighted mean
    log T vs total AIA brightness), the color is the network's PC code in Paul Tol's
    diverging "sunset" scheme, centered on PC = 0 with limits set per panel.

    Because the axes no longer depend on the stage, all five rows share one plane and are
    directly comparable -- which the PC-plane figure cannot do, since each stage's PCs are
    its own arbitrary basis. A smooth monotone ramp across a panel means that stage's PC is
    a reparametrization of the two physical variables and nothing more; structure
    transverse to both axes means the PC carries something they do not.

    Color is the hexagon's MEAN PC value, shown on a signed-sqrt scale f(v) = sign(v)
    sqrt(|v|). Some compression is needed -- the PC distributions are heavy-tailed enough
    (regression head PC1: median |v| 9.6, max 442) that a linear scale would spend ~85% of
    the ramp on the outermost 10% of hexagons -- but the signed sqrt is far gentler than a
    signed log, so relative magnitude stays legible instead of collapsing to near-uniform.
    Unlike a rank transform it keeps magnitude, at the price of a scale that differs per
    stage. The panels are deliberately bare -- no colorbars -- so what they show is the
    GEOMETRY of each PC's gradient over the physical plane, not its magnitude; the per-panel
    PC range is printed to stdout when the figure is built if a number is needed.
    """
    # x spans the FULL 18-bin log T grid, not just the range the data occupies. The
    # DEM-weighted mean cannot reach the top of that grid -- a weighted mean only gets
    # there if all the emission sits in the last bin, and in practice <2% of the weight is
    # above logT 7.0 -- so the empty margin on the right is itself the point: it shows how
    # far the predicted mean temperature stays from the hot end of the grid.
    xlo, xhi, xticks, label_every, xlabel = (xspec["lim"] + (xspec["ticks"],
                                             xspec["label_every"], xspec["label"]))
    # absolute min/max, not a percentile trim: the crop has no zero or negative total
    # counts, so nothing pathological can stretch the axis, and the trimmed top end was
    # cutting off the brightest flare-core pixels (p99.8 = 3.84 vs max = 4.15).
    ypad = 0.01 * np.ptp(bright_log)
    ylo, yhi = bright_log.min() - ypad, bright_log.max() + ypad
    extent = (xlo, xhi, ylo, yhi)
    common = dict(x=xvals, y=bright_log, gridsize=GRIDSIZE, extent=extent, mincnt=MINCNT,
                  edgecolors="face", linewidths=0.2, rasterized=True)

    fig = plt.figure(figsize=(13.8, 14.5))
    grid = gridspec.GridSpec(len(rows), 4, wspace=0.12, hspace=0.26,
                             left=0.064, right=0.988, top=0.955, bottom=0.045)
    # 0.2 dex majors keep one-decimal labels; 0.05 dex minors mark every step between
    yticks = np.arange(np.ceil(ylo / 0.2) * 0.2, yhi + 1e-9, 0.2)
    yticks_minor = np.arange(np.ceil(ylo / 0.05) * 0.05, yhi + 1e-9, 0.05)
    print(f"  physical plane: x {xlo:.2f}..{xhi:.2f}, log10 counts {ylo:.2f}..{yhi:.2f}; "
          f"{len(xticks)} x ticks {xticks.min():.2f}..{xticks.max():.2f}, "
          f"{len(yticks)} y ticks {yticks.min():.1f}..{yticks.max():.1f}")
    for r, row in enumerate(rows):
        axs = [fig.add_subplot(grid[r, c]) for c in range(4)]
        for c, ax in enumerate(axs):
            k = c // 2                       # 0,1 -> PC1 ; 2,3 -> PC2
            raw = row["x_raw"] if k == 0 else row["y_raw"]
            if c % 2:
                # within-hexagon spread: how much pixels at the SAME physical state differ
                # in PC. A std is non-negative, so plain sqrt scaling and a sequential map.
                hb = ax.hexbin(C=raw, reduce_C_function=np.std, cmap=CMAP_SPREAD, **common)
                sd = np.sqrt(np.asarray(hb.get_array()))
                hb.set_array(sd)
                hb.set_norm(Normalize(*np.percentile(sd, [1, 99])))
                style_physical_axes(ax, xlo, xhi, ylo, yhi, xticks, label_every, yticks,
                                    yticks_minor, f"PC{k + 1} std" if r == 0 else None,
                                    xlabel if r == len(rows) - 1 else None, False)
                print(f"    {row['name']:16s} PC{k + 1} std: median {np.median(sd ** 2):.3g}, "
                      f"p90 {np.percentile(sd ** 2, 90):.3g}")
                continue
            # reduce FIRST, then transform: the color is each hexagon's MEAN PC value,
            # displayed on a signed-sqrt scale. Taking the mean of the transformed values
            # instead would be a slightly different quantity (sqrt is concave) whose zero
            # is not exactly where the mean PC is zero -- in this data the two agree to
            # corr > 0.993, but only this order makes the pale midpoint mean "mean PC = 0".
            hb = ax.hexbin(C=raw, reduce_C_function=np.mean, cmap=CMAP_SUNSET, **common)
            arr = ssqrt(np.asarray(hb.get_array()))
            hb.set_array(arr)
            vmin, vmax = np.percentile(arr, [1, 99])
            # sunset is diverging, so its pale midpoint must sit on PC = 0 or the colors
            # imply a sign change where there is none. Limits stay per-panel: TwoSlopeNorm
            # keeps the full range on each side rather than padding out to +-max|v|, which
            # would waste most of the ramp on the strongly asymmetric panels (Layer 4 PC1
            # runs about -102 .. +17).
            if vmin < 0 < vmax:
                hb.set_norm(TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax))
            else:
                hb.set_norm(Normalize(vmin=vmin, vmax=vmax))
                print(f"    note: {row['name']} PC{c + 1} does not straddle 0, "
                      f"sunset midpoint is not at PC = 0 in this panel")
            print(f"    {row['name']:16s} PC{c + 1}: hexagon means span PC "
                  f"{inv_ssqrt(vmin):.3g} .. {inv_ssqrt(vmax):.3g}")

            style_physical_axes(ax, xlo, xhi, ylo, yhi, xticks, label_every, yticks,
                                yticks_minor, f"PC{k + 1}" if r == 0 else None,
                                xlabel if r == len(rows) - 1 else None, c == 0)
        axs[0].set_ylabel(f"{row['name']}\n" + r"log$_{10}$ total AIA counts",
                          fontsize=FS_LABEL - 2, color=TEXT_COLOR)

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in (".png", ".pdf"):
        out = os.path.join(OUT_DIR, out_stem + ext)
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
        print(f"saved -> {out}")
    plt.close(fig)


def make_figure(kind, aia, rows, mean_logt, brightness, out_stem):
    H, W = aia.shape[1:]
    fig = plt.figure(figsize=(12.0, 13.5))
    grid = gridspec.GridSpec(len(rows), 4, wspace=0.28, hspace=0.34,
                             left=0.075, right=0.90, top=0.955, bottom=0.045)
    col_titles = [r"PC plane: mean log $T$", "PC plane: AIA brightness",
                  "PC plane: pixel density", "PC colors, on the Sun"]
    hb_t = hb_b = hb_n = None
    for r, row in enumerate(rows):
        common = dict(x=row["x"], y=row["y"], gridsize=GRIDSIZE, extent=row["extent"], mincnt=MINCNT,
                      edgecolors="face", linewidths=0.2, rasterized=True)
        axs = [fig.add_subplot(grid[r, c]) for c in range(4)]

        hb_t = axs[0].hexbin(C=mean_logt, reduce_C_function=np.mean, cmap="RdYlBu_r",
                             vmin=mean_logt.min(), vmax=mean_logt.max(), **common)
        style_axes(axs[0], row)
        axs[0].set_ylabel(f"{row['name']}\nPC2" + (" (signed log)" if row["use_slog"] else ""),
                          fontsize=FS_LABEL - 2, color=TEXT_COLOR)

        hb_b = axs[1].hexbin(C=brightness, reduce_C_function=np.mean, cmap="viridis",
                             vmin=0, vmax=1, **common)
        style_axes(axs[1], row)

        hb_n = axs[2].hexbin(bins="log", cmap="magma", **common)
        style_axes(axs[2], row)

        axs[3].imshow(key_rgb(row["u"], row["v"]).reshape(H, W, 3), origin="lower",
                      interpolation="nearest")
        axs[3].set_xticks([])
        axs[3].set_yticks([])
        axs[3].grid(False)

        for c, ax in enumerate(axs):
            if r == 0:
                ax.set_title(col_titles[c], fontsize=FS_TITLE - 2, pad=5, color=TEXT_COLOR)
            if r == len(rows) - 1 and c < 3:
                ax.set_xlabel("PC1 (signed log)" if row["use_slog"] else "PC1",
                              fontsize=FS_LABEL - 2, color=TEXT_COLOR)

    draw_key(fig.add_axes([0.928, 0.855, 0.060, 0.054]))

    for hb, label, pos, ticks, tlabels in (
            (hb_t, r"DEM-weighted mean log $T$ [K]", [0.945, 0.575, 0.013, 0.185],
             [mean_logt.min(), mean_logt.max()], [f"{mean_logt.min():.1f}", f"{mean_logt.max():.1f}"]),
            (hb_b, "Total AIA brightness (normalized)", [0.945, 0.335, 0.013, 0.185],
             [0, 1], ["low", "high"]),
            (hb_n, "Pixels per hexagon", [0.945, 0.095, 0.013, 0.185], None, None)):
        cb = fig.colorbar(hb, cax=fig.add_axes(pos))
        cb.set_label(label, fontsize=FS_LABEL - 3, color=TEXT_COLOR)
        if ticks is not None:
            cb.set_ticks(ticks)
            cb.set_ticklabels(tlabels)
        cb.ax.tick_params(labelsize=FS_TICK - 7, colors=TEXT_COLOR, width=1.0, length=3)
        cb.ax.grid(False)

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in (".png", ".pdf"):
        out = os.path.join(OUT_DIR, out_stem + ext)
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
        print(f"saved -> {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["base", "wide", "both"], default="both")
    parser.add_argument("--plane", choices=["pc", "physical", "both"], default="both",
                        help="pc = PC plane colored by physics; physical = the inverse")
    parser.add_argument("--recompute", action="store_true", help="ignore any cached activations")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    mid_crop = np.load(MID_CROP_NPZ)["mid_crop"]
    mc = mid_crop.shape[1] // 2
    aia = np.ascontiguousarray(mid_crop[:, mc - HALF:mc + HALF, mc - HALF:mc + HALF])  # [6, 512, 512]
    H, W = aia.shape[1:]
    logT = np.load(RDATA_PATH)["logT"][:N_AIA_BINS]
    print(f"crop {aia.shape}, device {args.device}")

    # total brightness: one number per pixel, shared by every model's figure
    bright_log = np.log10(np.clip(aia.sum(0).ravel(), 1e-3, None))
    brightness = stretch01(bright_log)

    for kind in (["base", "wide"] if args.model == "both" else [args.model]):
        print(f"\n===== {kind} model =====")
        cache = get_cache(kind, aia, args.device, args.recompute)
        dem = cache["dem"]

        # DEM-weighted mean log T of the model's own regression output
        wgt = np.clip(dem, 0, None)
        tot = wgt.sum(1)
        mean_logt = (wgt @ logT) / np.maximum(tot, 1e-30)
        mean_logt[tot <= 0] = logT.mean()
        # the PC-plane figure uses mean log T as a COLOR, so it wants the tails clipped;
        # the physical figure uses it as an AXIS, where clipping would pile mass on the
        # left and right edges and throw away ~0.3 dex of real range.
        lo, hi = np.percentile(mean_logt, [1, 99])
        mean_logt_clipped = np.clip(mean_logt, lo, hi)
        print(f"mean log T: full {mean_logt.min():.2f} .. {mean_logt.max():.2f}, "
              f"1-99% {lo:.2f} .. {hi:.2f}")

        rows = []
        for name in ROW_NAMES:
            s = cache["scores"][name]
            x_raw, y_raw = s[:, 0].astype(np.float64), s[:, 1].astype(np.float64)
            use_slog = name in SLOG_ROWS
            lt_x = max(float(np.median(np.abs(x_raw))), 1e-6)
            lt_y = max(float(np.median(np.abs(y_raw))), 1e-6)
            x, y = (slog(x_raw, lt_x), slog(y_raw, lt_y)) if use_slog else (x_raw, y_raw)
            padx, pady = 0.03 * np.ptp(x), 0.03 * np.ptp(y)
            rows.append(dict(name=name, x=x, y=y, use_slog=use_slog, x_raw=x_raw, y_raw=y_raw,
                             lt_x=lt_x, lt_y=lt_y, u=quantile01(x_raw), v=quantile01(y_raw),
                             extent=(x.min() - padx, x.max() + padx, y.min() - pady, y.max() + pady)))

        tag = "" if kind == "base" else "_wide"
        if args.plane in ("pc", "both"):
            make_figure(kind, aia, rows, mean_logt_clipped, brightness, "pc_joint" + tag)
        if args.plane in ("physical", "both"):
            # x = DEM-weighted mean log T: the full 5.5-7.2 bin grid, tick per bin
            bp = 0.5 * float(np.median(np.diff(logT)))
            make_physical_figure(kind, rows, mean_logt, bright_log, dict(
                lim=(float(logT.min()) - bp, float(logT.max()) + bp), ticks=logT,
                label_every=2, label=r"mean log $T$ [K]"), "pc_joint_physical" + tag)

            # x = total emission measure. Only 0.76 correlated with total AIA counts
            # despite AIA = R.DEM, so the plane is elongated but not degenerate.
            lem = np.log10(np.clip(dem.clip(0).sum(1), 1e-30, None))
            xp = 0.02 * np.ptp(lem)
            make_physical_figure(kind, rows, lem, bright_log, dict(
                lim=(lem.min() - xp, lem.max() + xp),
                ticks=np.arange(0.0, 3.5 + 1e-9, 0.25), label_every=2,
                label=r"log$_{10}$ total EM"), "pc_joint_physical_em" + tag)
            print(f"  total EM: log10 {lem.min():.2f} .. {lem.max():.2f}")


if __name__ == "__main__":
    main()
