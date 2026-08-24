# Spectral windows

Centralized, auditable spectral regions for the EspectroLab FTIR pipeline.
Defined in `espectrolab/constants.py` so they are not scattered as magic
numbers across the code.

## Default analysis range

```
WN_MIN, WN_MAX = 500, 4000   # cm⁻¹  (SPECTRAL_RANGE)
```

The data loader trims every spectrum to this range. **Bands below 500
cm⁻¹ are therefore out of scope** for the current configuration: some
Cu–N (430–480 cm⁻¹), Cu–P / Fe–O (450–550 cm⁻¹) features fall outside.
Extend `WN_MIN` if such low-frequency bands are needed for a study.

## Interference / atmospheric regions

| Region | Window (cm⁻¹) | Note |
|--------|--------------|------|
| CO₂    | 2300–2380    | Atmospheric; mask or ignore. |
| H₂O vapor | 1300–1900  | Broad atmospheric water. |
| H₂O liquid | 3000–3650 | O–H stretching of adsorbed water. |

## Band assignments (mid-IR, PU / zeolite / copper systems)

Stored as `(low, high) → interpretation` in `BAND_ASSIGNMENTS`. Narrowest
matching range wins when several overlap.

| Window (cm⁻¹) | Assignment |
|--------------|------------|
| 3700–3200 | N–H / O–H (urethane/urea/hydroxyl) |
| 3000–2800 | C–H (aliphatic CH₂ / CH₃) |
| 2280–2250 | free NCO (isocyanate) |
| 1750–1700 | C=O (ester / uretdione / PU) |
| 1680–1600 | C=C / conjugated C=O (aromatic / urea) |
| 1550–1500 | N–H (bend, amide II / urea) |
| 1480–1400 | C–H (CH₂/CH₃ bend) |
| 1300–1200 | C–O–C (ether / polyol) |
| 1150–1000 | C–O (ether / alcohol / polyol) |
| 1100–1000 | Si–O–Si (silicates / zeolite) |
| 900–800 | Al–O (aluminosilicates / zeolite) |
| 650–600 | Cu–O (copper oxides) |
| 550–500 | Cu–P / Cu–I (phosphine/copper ligand) |
| 1050–950 | P–O (phosphates / trimethylphosphine) |
| 480–430 | Cu–N / Cu–Py (pyridine copper ligand) |
| 800–700 | C–O (carbonates, CO₃²⁻) |
| 550–450 | Fe–O (iron oxides) |
| 3500–3000 | O–H (adsorbed water / minerals) |
| 1650–1600 | H–O–H (hydration water) |
| 1450–1400 | C–O (carbonates, CO₃²⁻) |
| 2380–2300 | CO₂ (atmospheric) |

These are textbook mid-IR assignments for the systems studied here, not a
spectral-library match. Extend or override per-project as needed.
