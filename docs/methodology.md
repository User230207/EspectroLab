# Methodology

This document describes the scientific methods implemented in EspectroLab,
their mathematical basis, and their limitations. It is written so a third
party can audit the pipeline.

## 1. Data ingestion and unit normalization

Raw instrument exports are read by `espectrolab.io`. Supported formats:
CSV, TXT, XLSX, and pasted text (`wn<sep>value`). Delimiters and decimal
separators are auto-detected; encoding is tried in order
utf-8 → latin-1 → cp1252 → iso-8859-1.

The measured intensity is interpreted as one of three scales:

| `scale`    | Meaning                | Transform to transmittance T |
|------------|------------------------|------------------------------|
| `percent`  | % transmittance (0–100)| T = value / 100              |
| `fraction` | transmittance (0–1)    | T = value                    |
| `absorbance` | absorbance A         | T = 10^(−A)                  |

Absorbance is then `A = −log10(T)`, with T floored at 1e-6 to avoid
`log(0)`. The chosen scale is recorded in `Spectrum.metadata["scale"]`.

**Inference caveat.** When `scale` is not given, it is inferred: max > 2 →
`percent`; all values in 0–1 → `fraction`; otherwise `absorbance`. A
spectrum whose values lie entirely in 0–0.5 is ambiguous (low
transmittance *or* high absorbance); we default to `fraction` to avoid
producing an impossible T > 1. Pass `scale=` explicitly when in doubt.

## 2. Baseline correction — Asymmetric Least Squares (ALS)

`preprocessing.baseline_als` implements Eilers & Boelens, *Baseline
Correction with Asymmetric Least Squares Smoothing* (2003).

Given absorbance `y`, it solves for a smooth baseline `z` minimizing

    Σ (yᵢ − zᵢ)² + λ Σ (Δ² z)ᵢ²

with an asymmetric weight `wᵢ` that pulls the baseline *under* peaks:
`wᵢ = p` if `yᵢ > zᵢ` else `1−p`. `λ` controls smoothness; `p` (small)
controls asymmetry.

Parameters: `lam` (default 1e5), `p` (default 0.01), `niter` (default 10).

## 3. Smoothing — Savitzky–Golay

`preprocessing.smooth_spectrum` wraps `scipy.signal.savgol_filter` with a
window forced odd and ≥ `polyorder + 2`. Short arrays (< window) are
returned unchanged.

## 4. ATR correction

`preprocessing.atr_correct` applies a first-order Harrick/Fahrenfort
compensation. The ATR penetration depth is

    d_p(ν) = λ / (2π n₂ √(sin²θ − (n₁/n₂)²)),   λ = 1/ν

Because d_p carries a 1/ν dependence with unit-dependent magnitude, we
normalize by the same factor at a reference wavenumber `wn_ref` (default
1000 cm⁻¹). The corrected absorbance is

    A_cor(ν) = A_ATR(ν) · d_p(ν) / d_p(wn_ref)

This corrects the *spectral shape* (frequency dependence of the ATR
measurement) while keeping the magnitude near the original signal, making
spectra across samples comparable.

**Limitations.**
- Scalar sample refractive index `n` (no `n(ν)` dispersion).
- Assumes a single, weak reflection on a flat, homogeneous sample.
- First-order: makes spectra comparable, not absolutely quantitative.
- Not a substitute for instrument-validated ATR. Record all parameters
  (`angle_deg`, `n_sample`, `n_crystal`, `n_reflections`, `wn_ref`) — they
  are stored in `Spectrum.metadata["atr"]`.

## 5. Peak detection

`analysis.detect_peaks` uses `scipy.signal.find_peaks` on absorbance, with
`prominence` and `distance` (in points) parameters. Each detected peak is
assigned a chemical label via `analysis.get_assignment` (narrowest
matching mid-IR range wins).

## 6. Band integrals

`analysis.band_integral` computes the trapezoidal integral of absorbance
over a wavenumber window (units: cm⁻¹). The integration variable is
wavenumber, and the input order is normalized internally, so ascending
and descending windows give identical results. Validated against the
known area of a Gaussian band
(∫ amp·exp(−(x−c)²/2σ²) dx = amp·√(2π)·σ).

## 7. Band ratios

`analysis.band_ratio` returns `max A(num_window) / max A(den_window)`.
Used for quantitative comparisons such as A₁₇₂₀/A₁₅₃₀ (urethane C=O vs
urea N–H) in PU systems.

## 8. Qualitative sample identification

`analysis.identify_sample` scores detected peaks against reference band
lists (PU, zeolite, copper complexes). Score = (#matched reference bands)
/ (#reference bands). **Heuristic only**: it ignores peak intensity,
width, and shape, and performs no library search. Treat its output as a
hypothesis to confirm experimentally.
