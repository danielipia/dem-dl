"""
Same linear-probe analysis as interp_linear_probe.py (OLS input->stage and
stage->DEM, held-out R^2), but FIT on one full solar disk and TEST on another,
instead of an 80/20 split of one 512x512 crop. Standard version: FIT and TEST are
real timestamps from the wide model's OWN train/test split (train_datetimes.txt /
test_datetimes.txt in /scratch/vp2435/workspace/dem/data/bp_AIA_hofdeconv_full_DS,
the dataset the model was actually trained on), not two arbitrary same-day frames --
so this is the network's real generalization gap, in the same sense as its training
metrics, not a distribution-shift stress test picked by us.

  FIT (train set):  20140101_060356
  TEST (test set):  20150921_180014

Each disk's AIACube is loaded straight from the dataset's cached full-disk npz in
/scratch/vp2435/workspace/dem/data/bp_AIA_hofdeconv_full/<timestamp>.npz (Blosc-
compressed [6,4096,4096] float32, already Hofmeister-deconvolved and scale-corrected
-- this IS what the model was trained/evaluated on, not a re-derived approximation).

Both disks are ~17M pixels, and the wide model's activations are up to 1440-wide, so
holding all pixels' activations in memory at once is not attempted. Instead each disk
is streamed in row-chunks; for every one of the 9 regressions (Input->Layer[1-4],
each of the 5 stages->DEM) we accumulate the OLS SUFFICIENT STATISTICS per chunk
(X^T X, X^T Y, sum(Y), sum(Y^2), n, with X augmented by an intercept column) and add
them across chunks. This is algebraically exact, not an approximation: for any linear
fit y = X @ beta,
    SS_res = sum((y - X@beta)^2) = y^T y - 2 beta^T (X^T y) + beta^T (X^T X) beta
so SS_res on the TEST disk needs only the TEST disk's own (X^T X, X^T y, y^T y) plus
the beta fit on the FIT disk -- never the raw per-pixel data. Same for SS_tot against
the FIT disk's train mean. R^2 per multi-column target is still the uniform average of
the per-column R^2 (as in interp_linear_probe.py).

Pixels where every AIA channel is exactly 0 (off-array padding, not real signal) are
excluded before accumulating.

Stratified by Bright/Quiet: same convention as interp_linear_probe.py's --stratify
(paperplots' top-5%-per-channel threshold, cached in paperplots/cache/aia_thresholds.json,
"test" split -- a pixel is Bright if ANY of its 6 raw AIA channels exceeds that channel's
threshold). Each subset gets its own independent FIT/TEST accumulation -- e.g. Bright's
beta is fit only on Bright pixels of the FIT disk and scored only on Bright pixels of the
TEST disk -- exactly like the single-crop stratified version. No "All" subset here (the
unstratified run already exists as linear_probe_crossdisk.py's original output); this
script only ever reports Bright and Quiet.

Uses the WIDE model (10.13M params, current paper model as of 2026-09-28), not the
formerly-canonical BP-lrfix -- see project_paper_model memory.
"""
import json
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

from src.model import FreqClassNonReLUWide, posEncode  # noqa: E402

DATASET_DIR = "/scratch/vp2435/workspace/dem/data/bp_AIA_hofdeconv_full"
FIT_TIMESTAMP = "20140101_060356"   # in train_datetimes.txt
TEST_TIMESTAMP = "20150921_180014"  # in test_datetimes.txt
WIDE_CKPT = os.path.join(_HERE, "..", "..", "student_package", "checkpoints", "BP_5_Wide_10.1M.pth")
OUT_DIR = os.path.join(_HERE, "cache")
THRESHOLDS_JSON = os.path.join(_HERE, "cache", "aia_thresholds.json")
SUBSETS = ["Bright", "Quiet"]

N_AIA_BINS = 18
CHUNK_ROWS = 32  # rows per chunk; kept small because accumulate()'s float64 upcast of a
                 # 1440-wide stage tensor (called for each of 9 regressions per chunk)
                 # dominates peak GPU memory, not the forward pass itself -- 256 OOM'd
                 # on a 44GB L40S
SILU_INDICES = [1, 4, 7, 10]
STAGE_NAMES = ["Input", "Layer 1", "Layer 2", "Layer 3", "Layer 4"]
REGRESSIONS = [("Input", s) for s in STAGE_NAMES[1:]] + [(s, "DEM") for s in STAGE_NAMES]

TEXT_COLOR = "#000000"
FS_LABEL = 13
FS_TICK = FS_LABEL + 2


def accumulate(X, Y):
    """X [n, dx], Y [n, dy]: torch tensors (GPU or CPU), no intercept column yet. Does
    the reduction to small (dx+1)x(dy)-shaped sufficient statistics in float64 ON THE
    SAME DEVICE (cheap regardless of device: dx,dy <= 1441), then returns them as numpy
    -- only the small reduced matrices cross back to the host, never the raw per-pixel
    data, so GPU<->CPU transfer is negligible next to the forward pass itself."""
    X = X.double()
    Y = Y.double()
    ones = torch.ones((X.shape[0], 1), dtype=torch.float64, device=X.device)
    Xa = torch.cat([X, ones], dim=1)
    return dict(XtX=(Xa.T @ Xa).cpu().numpy(), XtY=(Xa.T @ Y).cpu().numpy(),
               sumY=Y.sum(0).cpu().numpy(), sumsqY=(Y ** 2).sum(0).cpu().numpy(), n=X.shape[0])


def add_acc(a, b):
    return {k: (a[k] + b[k]) for k in a}


def load_dataset_disk(timestamp):
    """Decode the dataset's cached full-disk AIACube for this timestamp (Blosc-
    compressed [6,4096,4096] float32; already Hofmeister-deconvolved and scale-
    corrected -- this is literally what the model trains/tests on)."""
    from numcodecs import Blosc
    path = os.path.join(DATASET_DIR, f"{timestamp}.npz")
    d = np.load(path)
    compressor = Blosc(cname="zstd", clevel=4, shuffle=2)
    aia = np.frombuffer(compressor.decode(d["AIACube"]), dtype=np.float32).reshape(d["AIACubeShape"])
    return aia  # [6, 4096, 4096], already in-memory (no further scaling needed)


def stream_disk(aia_full, model, label, device, thr):
    C, Hh, Ww = aia_full.shape
    accs = {sub: {key: None for key in REGRESSIONS} for sub in SUBSETS}
    subset_counts = {sub: 0 for sub in SUBSETS}
    total_valid, total_pixels = 0, 0

    activations = {}

    def make_hook(name):
        def hook(mod, inp, out):
            activations[name] = out.detach()
        return hook

    handles = [model.backbone[i].register_forward_hook(make_hook(name))
               for name, i in zip(STAGE_NAMES[1:], SILU_INDICES)]

    for r0 in range(0, Hh, CHUNK_ROWS):
        r1 = min(r0 + CHUNK_ROWS, Hh)
        chunk = np.array(aia_full[:, r0:r1, :])  # [6, rows, 4096], materialize this slice
        valid_np = (chunk != 0).any(axis=0).reshape(-1)  # [rows*4096], on CPU (cheap)
        total_pixels += valid_np.size
        if not valid_np.any():
            continue
        total_valid += int(valid_np.sum())
        valid = torch.from_numpy(valid_np).to(device)
        # Bright/Quiet on the raw (pre-sqrt) chunk, same convention as
        # interp_linear_probe.py's --stratify: any channel over its top-5% threshold.
        bright_np = (chunk >= thr[:, None, None]).any(axis=0).reshape(-1)[valid_np]
        bright = torch.from_numpy(bright_np).to(device)
        subset_masks = {"Bright": bright, "Quiet": ~bright}

        x_raw = torch.from_numpy(chunk).float().unsqueeze(0).to(device)
        x_sqrt = torch.pow(torch.clamp(x_raw, 0, None), 0.5)
        with torch.no_grad():
            backbone_out = model.backbone(posEncode(x_sqrt, 12))
            dem = model.regression_head(backbone_out)[0, :N_AIA_BINS]

        stage_vecs = {"Input": x_sqrt[0].reshape(6, -1).T[valid],
                      "DEM": dem.reshape(N_AIA_BINS, -1).T[valid]}
        for name in STAGE_NAMES[1:]:
            act = activations[name]
            stage_vecs[name] = act[0].reshape(act.shape[1], -1).T[valid]

        for sub, mask in subset_masks.items():
            subset_counts[sub] += int(mask.sum().item())
            for (x_name, y_name) in REGRESSIONS:
                a = accumulate(stage_vecs[x_name][mask], stage_vecs[y_name][mask])
                accs[sub][(x_name, y_name)] = a if accs[sub][(x_name, y_name)] is None \
                    else add_acc(accs[sub][(x_name, y_name)], a)
        print(f"  [{label}] rows {r0}-{r1}/{Hh}: {int(valid_np.sum())}/{valid_np.size} valid pixels this chunk "
              f"({total_valid} total so far)", flush=True)

    for h in handles:
        h.remove()
    print(f"[{label}] done: {total_valid}/{total_pixels} valid pixels ({100 * total_valid / total_pixels:.1f}%), "
          f"subset counts: {subset_counts}")
    return accs


RIDGE_FRAC = 1e-3  # solving beta via lstsq(XtX, XtY) (normal equations) squares the
# effective condition number relative to the raw design matrix; intermediate stages
# (1440-wide, many correlated SiLU units) have near-singular XtX, so beta picks up huge,
# effectively-unconstrained components along near-zero eigenvalue directions that fit
# FIT-disk noise and explode on the TEST disk (verified: Layer 3->DEM was R^2=-66
# unregularized, cond(XtX)~4e10, vs. well-conditioned stages like Input at cond~2e3).
# A small ridge term (excluded from the intercept row/col) fixes this; swept on cached
# sufficient statistics and this value changes well-conditioned stages by <0.03 R^2
# while bringing Layer 3->DEM to a sane 0.86, consistent with the trend either side.


def r2_crossdisk(fit_acc, test_acc):
    """beta fit on fit_acc's sufficient stats; R^2 (uniform avg over Y columns)
    evaluated purely from test_acc's sufficient stats (see module docstring)."""
    dim = fit_acc["XtX"].shape[0]
    lam = RIDGE_FRAC * np.trace(fit_acc["XtX"]) / dim
    reg = np.eye(dim)
    reg[-1, -1] = 0.0  # never regularize the intercept
    beta, *_ = np.linalg.lstsq(fit_acc["XtX"] + lam * reg, fit_acc["XtY"], rcond=None)  # [dx+1, dy]
    train_mean = fit_acc["sumY"] / fit_acc["n"]

    term2 = np.sum(beta * test_acc["XtY"], axis=0)
    term3 = np.sum(beta * (test_acc["XtX"] @ beta), axis=0)
    ss_res = test_acc["sumsqY"] - 2 * term2 + term3
    ss_tot = test_acc["sumsqY"] - 2 * train_mean * test_acc["sumY"] + test_acc["n"] * train_mean ** 2
    r2_per_col = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
    return float(np.mean(r2_per_col))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    ckpt = torch.load(WIDE_CKPT, map_location="cpu")
    state_dict = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model = FreqClassNonReLUWide(nIn=6, nOut=26, nFreq=12,
                                 n_bins=state_dict["classification_head.weight"].shape[0] // 26)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    thr = np.array(json.load(open(THRESHOLDS_JSON))["test"])  # [6], top-5%-per-channel

    print(f"FIT disk (train set): {FIT_TIMESTAMP}")
    fit_aia = load_dataset_disk(FIT_TIMESTAMP)
    print(f"  per-channel mean: {fit_aia.mean(axis=(1, 2))}")
    fit_accs = stream_disk(fit_aia, model, "FIT", device, thr)
    del fit_aia

    print(f"TEST disk (test set): {TEST_TIMESTAMP}")
    test_aia = load_dataset_disk(TEST_TIMESTAMP)
    print(f"  per-channel mean: {test_aia.mean(axis=(1, 2))}")
    test_accs = stream_disk(test_aia, model, "TEST", device, thr)
    del test_aia

    # Dump raw sufficient statistics so R^2/conditioning can be re-diagnosed without a
    # full rerun (each disk's forward pass is the expensive part, not this).
    dump = {}
    for sub in SUBSETS:
        for (x_name, y_name), a in fit_accs[sub].items():
            for k, v in a.items():
                dump[f"fit__{sub}__{x_name}__{y_name}__{k}"] = v
        for (x_name, y_name), a in test_accs[sub].items():
            for k, v in a.items():
                dump[f"test__{sub}__{x_name}__{y_name}__{k}"] = v
    out_npz = os.path.join(OUT_DIR, "linear_probe_crossdisk_stratified_accs.npz")
    np.savez(out_npz, **dump)
    print(f"saved sufficient statistics -> {out_npz}")

    r2_in_by_sub, r2_dem_by_sub = {}, {}
    for sub in SUBSETS:
        r2_in, r2_dem = [1.0], []  # Input->Input trivially 1.0, kept for x-axis alignment
        for name in STAGE_NAMES[1:]:
            r2_in.append(r2_crossdisk(fit_accs[sub][("Input", name)], test_accs[sub][("Input", name)]))
        for name in STAGE_NAMES:
            r2_dem.append(r2_crossdisk(fit_accs[sub][(name, "DEM")], test_accs[sub][(name, "DEM")]))
        r2_in_by_sub[sub], r2_dem_by_sub[sub] = r2_in, r2_dem
        for i, name in enumerate(STAGE_NAMES):
            print(f"[{sub}] {name}: R^2(input->stage)={r2_in[i]:.3f}  R^2(stage->DEM)={r2_dem[i]:.3f}")

    # R^2 can be very negative here (unlike the within-crop version, which never went
    # below 0), so the y axis is NOT clipped to [0,1] this time -- clipping would hide
    # exactly how badly a stage fails to generalize. Instead, a signed-sqrt transform
    # (sign(v)*sqrt(|v|), same trick as plot_weight_matrices.py's DISPLAY_POWER) keeps
    # the [0,1] region legible while still showing large negative outliers; tick
    # POSITIONS are placed in transformed space but LABELED with the real R^2 values
    # (evenly spaced in transformed space, like signed_sqrt_ticks there -- NOT evenly
    # spaced in original units, which would hide the compression, as found earlier).
    def signed_sqrt(v):
        v = np.asarray(v, dtype=float)
        return np.sign(v) * np.sqrt(np.abs(v))

    all_vals = np.array([v for sub in SUBSETS for v in r2_in_by_sub[sub] + r2_dem_by_sub[sub]])
    candidates = np.array([1.0, 0.5, 0.0, -0.5, -1, -2, -5, -10, -20, -50, -100, -200])
    lo, hi = all_vals.min(), all_vals.max()
    ticks = candidates[(candidates >= lo - 0.05 * abs(lo)) & (candidates <= max(hi, 1.0) + 0.05)]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    x = np.arange(len(STAGE_NAMES))
    for ax, sub in zip(axes, SUBSETS):
        ax.plot(x, signed_sqrt(r2_in_by_sub[sub]), "-o", color="#1f77b4", linewidth=2.2, markersize=8,
                markeredgecolor="black", markeredgewidth=0.8, label=r"input $\to$ stage")
        ax.plot(x, signed_sqrt(r2_dem_by_sub[sub]), "-o", color="#d62728", linewidth=2.2, markersize=8,
                markeredgecolor="black", markeredgewidth=0.8, label=r"stage $\to$ DEM")
        ax.axhline(signed_sqrt(1.0), color="0.4", linewidth=0.8, linestyle="--")
        ax.axhline(0.0, color="0.4", linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(STAGE_NAMES, fontsize=FS_TICK - 3, rotation=20)
        ax.set_title(sub, fontsize=FS_LABEL + 1, color=TEXT_COLOR, pad=6)
        ax.tick_params(labelsize=FS_TICK - 3, colors=TEXT_COLOR, width=1.4, length=5, which="major")
    axes[0].set_yticks(signed_sqrt(ticks))
    axes[0].set_yticklabels([f"{t:g}" for t in ticks])
    axes[0].set_ylabel(r"cross-disk $R^2$ (uniform avg. over output columns, signed-sqrt axis)",
                       fontsize=FS_LABEL - 1, color=TEXT_COLOR)
    axes[1].set_xlabel("network stage", fontsize=FS_LABEL, color=TEXT_COLOR)
    axes[0].legend(fontsize=FS_TICK - 3, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        out = os.path.join(OUT_DIR, "linear_probe_crossdisk_stratified" + ext)
        fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.05)
        print(f"saved -> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
