# Reproducibility

EspectroLab follows the principle that **raw data is sacred**: the
instrument file is the source of truth and is never overwritten. Every
result is regenerable from:

```
raw data  +  metadata  +  processing parameters  +  code version
                       ↓
                   result
```

## How parameters are captured

Each transform in `preprocessing` returns a new `Spectrum` whose
`metadata` dictionary carries the exact parameters used:

```python
spec = el.read_spectrum("data/raw/amostra01.csv", scale="percent")
spec = el.correct_baseline(spec, lam=1e5, p=0.01)
spec = el.atr_correct(spec, angle_deg=45, n_sample=1.5)
spec.metadata
# {
#   'source': 'data/raw/amostra01.csv', 'scale': 'percent', ...,
#   'baseline': {'lam': 100000.0, 'p': 0.01, 'niter': 10},
#   'atr': {'angle_deg': 45, 'n_sample': 1.5, 'n_crystal': 2.4,
#           'n_reflections': 1, 'wn_ref': 1000.0}
# }
```

Because `metadata` travels with the spectrum through every step, a
processed file saved to `data/processed/` is self-describing: you can read
it back and know exactly how it was produced.

## Repository data layout

```
data/
  raw/         immutable experimental files (do not edit, do not commit large sets)
  processed/   derived spectra regenerable from raw + params
  metadata/    sample composition, conditions, processing parameters
results/       figures, tables, reports — output only, never source
```

Large raw datasets that should not live in Git can be excluded via
`.gitignore` (already configured) and documented with an acquisition
procedure instead.

## Environment reproducibility

```bash
uv sync --extra dev     # or --extra app / --extra viz
uv run pytest
```

`pyproject.toml` pins the minimum Python (≥3.10) and the core scientific
stack (numpy, pandas, scipy). The lockfile (`uv.lock`) freezes exact
versions so a collaborator reproduces the same environment.

## Tracing a figure

A figure produced by `espectrolab.viz` carries no hidden state. To retrace
it:

1. Identify the raw file (`metadata["source"]`).
2. Re-run the same `preprocessing` steps with the recorded parameters.
3. Re-run `analysis.detect_peaks` with the same prominence/distance.
4. Call `viz.spectrum_figure` with the same `show_absorbance`/theme.

No manual editing of the figure is required or expected — if a figure
needs to change, change the code/parameters and regenerate.
