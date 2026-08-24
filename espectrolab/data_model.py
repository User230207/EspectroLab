"""Dataset: a container of related spectra plus shared metadata.

This is the generalization step the design calls for: instead of the app
holding "a spectrum", it holds a *dataset* (one sample, multiple
replicates, a Raman map, etc.). The scientific core stays spectrum-centric;
Dataset is the higher-level object that the UI/CLI operate on.

It is intentionally lightweight and additive — existing single-spectrum
workflows are untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .io import Spectrum


@dataclass
class Dataset:
    """A collection of spectra sharing a technique and metadata.

    Attributes
    ----------
    technique : str
        Technique key (ftir/raman/drx/tga/...). All spectra should match.
    spectra : list[Spectrum]
        The contained spectra (replicates, map points, time series...).
    metadata : dict
        Sample/instrument/measurement metadata (see design: MeasurementMetadata).
    """

    technique: str = "ftir"
    spectra: list[Spectrum] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def add(self, spec: Spectrum) -> None:
        """Append a spectrum (keeps technique consistent if possible)."""
        if not self.spectra and self.technique == "ftir" and spec.technique != "ftir":
            self.technique = spec.technique
        self.spectra.append(spec)

    @property
    def n_spectra(self) -> int:
        return len(self.spectra)

    def __len__(self) -> int:
        return len(self.spectra)
