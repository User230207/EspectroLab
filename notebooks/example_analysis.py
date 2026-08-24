"""Example: end-to-end EspectroLab analysis (run as a script or notebook).

Generates a synthetic PU-like FTIR spectrum, runs the full pipeline
(read -> baseline -> ATR -> smooth -> peaks -> integral -> figure), and
saves outputs to results/. Demonstrates that results are regenerable from
code + parameters, with no manual steps.
"""

from __future__ import annotations

import numpy as np

import espectrolab as el


def main() -> None:
    # Synthetic data: percent transmittance with PU-like bands.
    wn = np.linspace(4000, 500, 200)
    t = 90.0 - 40.0 * np.exp(-((wn - 1725) ** 2) / (2 * 25 ** 2))
    t += 30.0 * np.exp(-((wn - 3300) ** 2) / (2 * 40 ** 2))
    t += np.random.default_rng(0).normal(0, 0.3, wn.size)

    # 1. Build spectrum (scale explicit for reproducibility)
    spec = el.Spectrum(wn, t, scale="percent")
    # Or from a file: spec = el.read_spectrum("data/raw/amostra01.csv", scale="percent")

    # 2. Preprocess (each step records its parameters in metadata)
    spec = el.correct_baseline(spec, lam=1e5, p=0.01)
    spec = el.atr_correct(spec, angle_deg=45, n_sample=1.5)
    spec = el.smooth_spectrum(spec, window=11, polyorder=3)

    # 3. Analyze
    peaks = el.detect_peaks(spec, prominence_min=0.02, distance_min=10)
    area = el.band_integral(spec, 1700, 1750)
    print(peaks[["Wavenumber", "Absorbancia", "Ligacao"]].to_string())
    print(f"C=O band integral (1700-1750 cm⁻¹): {area:.3f}")

    # 4. Visualize + save (reproducible output)
    fig = el.viz.spectrum_figure(spec, peaks=peaks, title="PU sintético")
    # Save processed data first (always works, no extra deps)
    spec.df.to_csv("data/processed/exemplo_processed.csv", index=False)
    # Save figure only if kaleido is available (optional dependency)
    try:
        fig.write_image("results/exemplo_espectro.png")
        print("Saved results/exemplo_espectro.png")
    except ValueError as e:
        print(f"Skipped PNG export ({e}). Install kaleido to write images.")
    print("Saved data/processed/exemplo_processed.csv")


if __name__ == "__main__":
    main()
