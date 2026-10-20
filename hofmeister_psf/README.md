# Hofmeister PSF deconvolution

Used by `fullBP.py --deconvolve hofmeister` (blind iterative deconvolution,
© Stefan Hofmeister). `fullBP.py` looks for this folder next to itself.

The six PSF files are **not in git** (537 MB each). Put them here as
`psf_aia_{94,131,171,193,211,335}.fits`. A copy is at
`/scratch/vp2435/workspace/dem/demdemo/optimScripts/hofmeister_psf/` on the cluster.

`fullBP.py` runs the CPU path (`use_gpu=False`), so cupy is optional.
