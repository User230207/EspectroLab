# EspectroLab

**Reproducible FTIR spectroscopy toolkit for research.**

EspectroLab processes, analyzes, and visualizes Fourier-transform infrared
(FTIR) spectra with an explicit, auditable pipeline:

```
instrument / raw file
        │
        ▼
   espectrolab.io          read + normalize (percent→fraction→absorbance)
        │
        ▼
   espectrolab.preprocessing   baseline (ALS), smoothing, ATR correction
        │
        ▼
   data/processed          derived spectra (regenerable from raw + params)
        │
        ▼
   espectrolab.analysis    peak detection, band assignment, integrals, ratios
        │
        ▼
   espectrolab.viz         publication-ready figures
        │
        ▼
   results/                figures, tables, reports (output, never source)
```

The project grew out of real laboratory work on polyurethane (PU) foams
loaded with zeolite and copper(I) complexes, where reproducible handling of
baseline drift, ATR distortion, and band ratios matters for comparing
formulations.

> **Design principle — raw data is sacred.** The raw spectrum is the
> primary experimental source of truth. Nothing in this pipeline overwrites
> an input file. Every processed artifact is regenerable from *raw data +
> metadata + processing parameters + code version*.

---

## Features

- **Format-agnostic IO.** Reads CSV / TXT / XLSX with automatic delimiter
  and encoding detection. The rest of the code never needs to know which
  instrument produced the file.
- **Safe unit normalization.** Raw intensity is interpreted as percent
  transmittance, fractional transmittance, or absorbance — explicitly or by
  inference — and the chosen scale is recorded for reproducibility.
- **Baseline correction (ALS).** Asymmetric Least Squares (Eilers &
  Boelens, 2003), fully parametrized (`lam`, `p`, `niter`).
- **Smoothing (Savitzky–Golay).** Parametrized window/polyorder.
- **ATR correction.** First-order Harrick compensation, documented and
  parametrized (angle, sample/crystal refractive index, reflections).
- **Peak analysis.** `scipy.signal.find_peaks` with prominence/distance;
  chemical band assignment from a curated mid-IR dictionary; band integrals
  (trapezoidal); band ratios (e.g. A₁₇₂₀/A₁₅₃₀ for PU urethan/urea).
- **Qualitative identification.** A transparent heuristic that scores
  detected peaks against reference band tables (PU, zeolite, copper
  complexes). Documented as *hypothesis-generating*, not definitive.
- **Reproducible figures.** Plotly-based, decoupled from the UI.

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/<seu-usuario>/EspectroLab.git
cd EspectroLab
uv sync --extra dev      # core + tests
uv sync --extra app      # also installs the Streamlit dashboard
```

Or with pip:

```bash
pip install -e ".[dev]"
```

## Usage

### As a library

```python
import espectrolab as el

# 1. Read raw (immutable) data — scale inferred or explicit
spec = el.read_spectrum("data/raw/amostra01.csv", scale="percent")

# 2. Preprocess (each step explicit + recorded in metadata)
spec = el.correct_baseline(spec, lam=1e5, p=0.01)
spec = el.atr_correct(spec, angle_deg=45, n_sample=1.5, n_crystal=2.4)
spec = el.smooth_spectrum(spec, window=11, polyorder=3)

# 3. Analyze
peaks = el.detect_peaks(spec, prominence_min=0.02, distance_min=10)
area  = el.band_integral(spec, 1700, 1750)         # C=O band area
ratio = el.band_ratio(spec, (1700, 1750), (1500, 1560))
print(peaks, area, ratio)

# 4. Visualize (reproducible figure)
fig = el.viz.spectrum_figure(spec, peaks=peaks, title="Amostra 01")
fig.write_image("results/amostra01.png")  # needs kaleido
```

### Command line

```bash
espectrolab data/raw/amostra01.csv --scale percent
```

### Interactive dashboard (Streamlit)

```bash
uv sync --extra app
streamlit run app.py
```

## Repository layout

```
EspectroLab/
├── pyproject.toml
├── espectrolab/          # importable scientific package (UI-free core)
│   ├── io.py             # reading, format detection, normalization
│   ├── preprocessing.py  # baseline, smoothing, ATR correction
│   ├── analysis.py       # peaks, assignment, integrals, ratios
│   ├── viz.py            # plotly figures
│   └── constants.py      # spectral windows + band assignments
├── app.py                # Streamlit dashboard (thin layer over the package)
├── data/
│   ├── raw/             # immutable experimental data (do not edit)
│   ├── processed/       # regenerable derived spectra
│   └── metadata/        # sample composition, conditions, parameters
├── tests/               # pytest suite (synthetic-data based)
├── notebooks/           # exploratory analyses calling the package
├── results/             # generated figures/reports (output only)
├── docs/                # methodology, spectral windows, reproducibility
└── legacy/              # original prototype (archived, not maintained)
```

## Supported FTIR formats

| Format | Notes |
|--------|-------|
| `.csv` / `.txt` | Auto-detected delimiter (`,`, `;`, whitespace, tab) and decimal separator. |
| `.xlsx` | First two numeric columns taken as (wavenumber, intensity). |
| pasted text | `wn<sep>value` lines, comments with `#`. |

Spectral range is trimmed to **4000–500 cm⁻¹** by default (configurable in
`espectrolab/constants.py`). Bands below 500 cm⁻¹ (some Cu–N / Cu–P / Fe–O
features) are therefore out of scope for the current configuration; extend
`WN_MIN` if needed.

## Implemented scientific methods

- **ALS baseline** — Eilers & Boelens (2003), *Baseline Correction with
  Asymmetric Least Squares Smoothing*.
- **Savitzky–Golay** — `scipy.signal.savgol_filter`.
- **ATR compensation** — first-order Harrick/Fahrenfort: scales the ATR
  signal by `n²·d_p` (penetration depth). Scalar refractive index only;
  see Limitations.
- **Peak detection** — `scipy.signal.find_peaks` (prominence + distance).
- **Band integrals** — trapezoidal rule over a wavenumber window.
- **Band ratios** — max-absorbance ratio between two windows.
- **Sample identification** — peak-vs-reference scoring heuristic.

## Limitations (read before publishing)

- **ATR correction is first-order.** It uses a scalar sample refractive
  index `n` and assumes single, weak reflection on a flat sample. For
  quantitative ATR work, supply `n(ν)` and validate against transmission
  standards. It makes spectra across samples *comparable*, not absolute.
- **Sample identification is heuristic.** It ignores peak intensity, width,
  and shape, and performs no library search. Treat its output as a
  hypothesis to confirm experimentally.
- **Normalization inference is conservative.** A spectrum with values
  entirely in 0–0.5 could be low transmittance *or* high absorbance; we
  default to transmittance to avoid producing impossible T>1. Pass
  `scale=` explicitly when unsure.
- **Band assignments are textbook mid-IR ranges** for the PU / zeolite /
  copper systems studied here, not a spectral database match.

## Testing

```bash
uv run pytest
```

Tests use synthetic spectra with known properties (e.g. a Gaussian band of
known area validates `band_integral`; a constant baseline validates
`baseline_als`). They protect against silent regressions that could
contaminate dozens of spectra at once.

## Reproducibility contract

An analysis is reproducible from:

```
raw data + metadata + processing parameters + code version  →  result
```

Processing parameters are stored in `Spectrum.metadata` at each step, so a
figure can be traced back to the exact data, transforms, and versions that
produced it.

## Contributing

Semantic commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`) and
pull requests are welcome. Keep the core package UI-free so it stays
testable.

## License

MIT — see [LICENSE](LICENSE).
