"""Forward optical model: molecular absorption bands -> absorbance / transmittance.

Physics used here (all standard, textbook):

* An electronic absorption band is modelled as a Gaussian **in wavenumber
  (energy) space**, not in wavelength. This matters: a band that is symmetric
  in energy is skewed in wavelength, and the skew grows toward the red.
  Modelling in nm is a common and avoidable error.
* Beer-Lambert law: ``A = eps * c * l`` with eps in M^-1 cm^-1, c in mol/L,
  l in cm. Transmittance ``T = 10**-A``. "OD" and absorbance are the same
  number here.
* Band area relates to oscillator strength, so widening a band at fixed
  oscillator strength lowers its peak. ``Band.from_oscillator_strength``
  builds a band that way; the default constructor takes a peak eps directly.

Everything in this module is deterministic physics. The uncertain parts of
Prop2Mol live in :mod:`prop2mol.predict` (structure -> band parameters), which
is where the error bars belong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Iterable, Literal, Sequence

import numpy as np

__all__ = [
    "format_nm",
    "nm_to_cm1",
    "cm1_to_nm",
    "wavelength_grid",
    "Band",
    "MeasuredSpectrum",
    "Chromophore",
    "MIN_PHYSICAL_FWHM_CM1",
]

# Solution-phase organic electronic bands are broadened by vibronic structure
# and solvent reorganisation. Even the narrowest (cyanines, some rigid
# polyenes) do not go far below this at room temperature. Used by
# prop2mol.feasibility to reject impossible "notch filter" requests.
MIN_PHYSICAL_FWHM_CM1 = 400.0

# Provenance values that count as "came from a citable source". These are not
# equally good -- see Chromophore.spectrum_caveats -- but all of them beat a
# recalled number.
SOURCED_PROVENANCES = frozenset(
    {"measured_database", "measured_absorption", "excitation_proxy"}
)

_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))

ShapeName = Literal["gaussian", "lorentzian"]


def format_nm(wavelength_nm: float) -> str:
    """Format a wavelength without inventing or destroying precision.

    Whole numbers print whole, so the common case stays readable. Anything
    else keeps up to two decimals, because rounding every boundary to the
    nearest nanometre makes the tool unusable for line spectroscopy: asking
    about 287.7-288.7 nm and being shown "288-289 nm" is a report about a
    different question, and the user has no way to tell that the number they
    typed was not the number that was used.
    """
    value = float(wavelength_nm)
    if abs(value - round(value)) < 5e-3:
        return f"{value:.0f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def nm_to_cm1(wavelength_nm: np.ndarray | float) -> np.ndarray | float:
    """Convert vacuum wavelength in nm to wavenumber in cm^-1."""
    return 1.0e7 / np.asarray(wavelength_nm, dtype=float)


def cm1_to_nm(wavenumber_cm1: np.ndarray | float) -> np.ndarray | float:
    """Convert wavenumber in cm^-1 to vacuum wavelength in nm."""
    return 1.0e7 / np.asarray(wavenumber_cm1, dtype=float)


def wavelength_grid(
    start_nm: float = 200.0, stop_nm: float = 1100.0, step_nm: float = 1.0
) -> np.ndarray:
    """Inclusive wavelength grid in nm. Default covers UV-Vis-NIR."""
    if step_nm <= 0:
        raise ValueError("step_nm must be positive")
    if stop_nm <= start_nm:
        raise ValueError("stop_nm must exceed start_nm")
    n = int(round((stop_nm - start_nm) / step_nm)) + 1
    return start_nm + step_nm * np.arange(n, dtype=float)


@dataclass(frozen=True)
class Band:
    """One electronic absorption band.

    Parameters
    ----------
    lambda_max_nm:
        Band centre, as a wavelength in nm.
    epsilon_max:
        Peak molar extinction coefficient, M^-1 cm^-1.
    fwhm_cm1:
        Full width at half maximum **in wavenumbers**. Typical ranges:
        cyanines 700-1200, xanthene dyes 1200-2000, azo dyes 2500-4000,
        polyenes and charge-transfer bands 3000-5000.
    shape:
        ``"gaussian"`` (inhomogeneous broadening, the usual choice for
        solution spectra) or ``"lorentzian"`` (homogeneous / lifetime
        broadened, heavier wings).
    label:
        Optional tag such as ``"S0->S1"`` or ``"Soret"``.
    """

    lambda_max_nm: float
    epsilon_max: float
    fwhm_cm1: float = 2000.0
    shape: ShapeName = "gaussian"
    label: str = ""

    def __post_init__(self) -> None:
        if self.lambda_max_nm <= 0:
            raise ValueError("lambda_max_nm must be positive")
        if self.epsilon_max < 0:
            raise ValueError("epsilon_max must be non-negative")
        if self.fwhm_cm1 <= 0:
            raise ValueError("fwhm_cm1 must be positive")
        if self.shape not in ("gaussian", "lorentzian"):
            raise ValueError(f"unknown band shape: {self.shape!r}")

    @property
    def center_cm1(self) -> float:
        return 1.0e7 / self.lambda_max_nm

    @property
    def fwhm_nm(self) -> float:
        """Approximate width in nm at the band centre.

        Converted via ``|d(lambda)/d(nu)| = lambda^2 / 1e7``. This is a local
        linearisation, so it is only meaningful for narrow bands; the actual
        lineshape in nm is asymmetric.
        """
        return self.fwhm_cm1 * self.lambda_max_nm**2 / 1.0e7

    def oscillator_strength(self) -> float:
        """Oscillator strength f, from the integrated band in wavenumber space.

        Uses ``f = 4.32e-9 * integral(eps d(nu))`` with eps in M^-1 cm^-1 and
        nu in cm^-1, the standard relation. For a Gaussian the integral is
        ``eps_max * sigma * sqrt(2*pi)``.
        """
        sigma = self.fwhm_cm1 * _FWHM_TO_SIGMA
        if self.shape == "gaussian":
            area = self.epsilon_max * sigma * math.sqrt(2.0 * math.pi)
        else:  # lorentzian
            area = self.epsilon_max * math.pi * (self.fwhm_cm1 / 2.0)
        return 4.32e-9 * area

    @classmethod
    def from_oscillator_strength(
        cls,
        lambda_max_nm: float,
        f: float,
        fwhm_cm1: float = 2000.0,
        shape: ShapeName = "gaussian",
        label: str = "",
    ) -> "Band":
        """Build a band of oscillator strength ``f``, solving for peak eps.

        Use this when broadening should conserve intensity: doubling
        ``fwhm_cm1`` then halves ``epsilon_max``.
        """
        if f <= 0:
            raise ValueError("f must be positive")
        sigma = fwhm_cm1 * _FWHM_TO_SIGMA
        if shape == "gaussian":
            eps_max = f / (4.32e-9 * sigma * math.sqrt(2.0 * math.pi))
        elif shape == "lorentzian":
            eps_max = f / (4.32e-9 * math.pi * (fwhm_cm1 / 2.0))
        else:
            raise ValueError(f"unknown band shape: {shape!r}")
        return cls(lambda_max_nm, eps_max, fwhm_cm1, shape, label)

    def epsilon(self, wavelength_nm: np.ndarray | float) -> np.ndarray:
        """Molar extinction coefficient at the given wavelength(s)."""
        nu = nm_to_cm1(wavelength_nm)
        dnu = np.asarray(nu, dtype=float) - self.center_cm1
        if self.shape == "gaussian":
            sigma = self.fwhm_cm1 * _FWHM_TO_SIGMA
            return self.epsilon_max * np.exp(-0.5 * (dnu / sigma) ** 2)
        half = self.fwhm_cm1 / 2.0
        return self.epsilon_max * half**2 / (dnu**2 + half**2)

    def shifted(self, delta_nm: float) -> "Band":
        """Copy of this band with its centre moved by ``delta_nm``."""
        return replace(self, lambda_max_nm=self.lambda_max_nm + delta_nm)


@dataclass
class MeasuredSpectrum:
    """A real measured absorption curve, eps(lambda) on an arbitrary grid.

    This replaces the Gaussian band model wherever a measurement exists, which
    removes the single largest source of error in the prototype: band width and
    shape were previously per-class placeholders, and width governs how much a
    dye leaks into a pass window.

    Three properties of real data are handled explicitly rather than assumed
    away:

    **Negative values.** Instrument baseline drift puts small negative
    epsilons in the published files (ZnTPP reaches -1323). Negative absorbance
    is unphysical, so values are clamped at zero on load and the count is kept
    in ``negatives_clamped`` so the cleaning is visible rather than silent.

    **Non-uniform grids.** Step size varies between files and sometimes within
    one (nile red averages ~0.28 nm). Interpolation therefore uses the actual
    abscissa and never assumes a fixed step.

    **Finite range.** Each file covers only the range that was measured --
    naphthalene stops at 340 nm. Outside it ``epsilon_at`` returns zero, which
    is the right physical guess for a dye whose band lies well inside the
    range but is still an *assumption*, not data. ``covers`` lets callers find
    out, and :mod:`prop2mol.score` warns when a spec window falls outside the
    measured range instead of quietly reporting perfect transmission.
    """

    wavelength_nm: np.ndarray
    epsilon_values: np.ndarray
    source_ref: str = ""
    doi: str | None = None
    negatives_clamped: int = 0
    raw_min_epsilon: float = 0.0
    # What was actually measured. "absorption" is what this model wants.
    # "excitation_proxy" means an EXCITATION spectrum is standing in for an
    # absorption spectrum: the two are proportional only for an ideal
    # single-emitting-species sample, and excitation spectra are routinely
    # distorted by inner filtering, detector response and the monochromator
    # bandpass. Treat the shape as indicative, not quantitative.
    kind: str = "absorption"

    def __post_init__(self) -> None:
        wl = np.asarray(self.wavelength_nm, dtype=float)
        eps = np.asarray(self.epsilon_values, dtype=float)
        if wl.ndim != 1 or eps.ndim != 1 or wl.size != eps.size:
            raise ValueError("wavelength and epsilon must be 1-D and equal length")
        if wl.size < 2:
            raise ValueError("a measured spectrum needs at least two points")
        order = np.argsort(wl)
        self.wavelength_nm = wl[order]
        self.epsilon_values = eps[order]

    # -- range -----------------------------------------------------------

    @property
    def lo_nm(self) -> float:
        return float(self.wavelength_nm[0])

    @property
    def hi_nm(self) -> float:
        return float(self.wavelength_nm[-1])

    def covers(self, lo_nm: float, hi_nm: float) -> bool:
        """True when [lo_nm, hi_nm] lies inside the measured range."""
        return lo_nm >= self.lo_nm and hi_nm <= self.hi_nm

    def coverage_fraction(self, lo_nm: float, hi_nm: float) -> float:
        """Fraction of [lo_nm, hi_nm] that was actually measured, in [0, 1].

        This is the honest denominator for any claim about that window.
        Outside the measured range ``epsilon_at`` returns zero, which for a
        *pass* window hands the candidate unearned credit: it looks perfectly
        transparent where nothing is known. Coverage is how that gets
        reported rather than hidden.
        """
        if hi_nm <= lo_nm:
            return 1.0 if self.lo_nm <= lo_nm <= self.hi_nm else 0.0
        overlap = min(hi_nm, self.hi_nm) - max(lo_nm, self.lo_nm)
        if overlap <= 0.0:
            return 0.0
        return min(1.0, overlap / (hi_nm - lo_nm))

    def uncovered(self, lo_nm: float, hi_nm: float) -> tuple[float, float] | None:
        """The part of [lo_nm, hi_nm] with no measurement, if any."""
        if self.covers(lo_nm, hi_nm):
            return None
        return (min(lo_nm, self.lo_nm), max(hi_nm, self.hi_nm))

    # -- summary ---------------------------------------------------------

    @property
    def lambda_max_nm(self) -> float:
        """Wavelength of the curve's global maximum.

        Note this can differ from a database's single tabulated maximum: some
        tabulations give a visible band rather than the global peak.
        """
        return float(self.wavelength_nm[int(np.argmax(self.epsilon_values))])

    @property
    def epsilon_max(self) -> float:
        return float(np.max(self.epsilon_values))

    def local_max(self, lo_nm: float, hi_nm: float) -> tuple[float, float] | None:
        """Largest eps and its wavelength within a window, from the data."""
        mask = (self.wavelength_nm >= lo_nm) & (self.wavelength_nm <= hi_nm)
        if not mask.any():
            return None
        wl = self.wavelength_nm[mask]
        eps = self.epsilon_values[mask]
        idx = int(np.argmax(eps))
        return float(wl[idx]), float(eps[idx])

    # -- evaluation ------------------------------------------------------

    def epsilon_at(self, wavelength_nm: np.ndarray | float) -> np.ndarray:
        """Interpolated eps. Zero outside the measured range."""
        return np.interp(
            np.asarray(wavelength_nm, dtype=float),
            self.wavelength_nm,
            self.epsilon_values,
            left=0.0,
            right=0.0,
        )

    def shifted(self, delta_nm: float) -> "MeasuredSpectrum":
        """Copy with the whole curve moved along the wavelength axis."""
        return MeasuredSpectrum(
            wavelength_nm=self.wavelength_nm + delta_nm,
            epsilon_values=self.epsilon_values,
            source_ref=self.source_ref,
            doi=self.doi,
            negatives_clamped=self.negatives_clamped,
            raw_min_epsilon=self.raw_min_epsilon,
            kind=self.kind,
        )

    @classmethod
    def from_file(
        cls,
        path,
        source_ref: str = "",
        doi: str | None = None,
        kind: str = "absorption",
    ) -> "MeasuredSpectrum":
        """Read a two-column ``wavelength<TAB>epsilon`` text file.

        Matches the PhotochemCAD ``.absorption.txt`` layout: one header line,
        then tab-separated wavelength (nm) and molar extinction coefficient.
        Unparseable lines are skipped rather than raising, since published data
        files carry occasional blanks and footers.
        """
        from pathlib import Path

        path = Path(path)
        wl: list[float] = []
        eps: list[float] = []
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            next(handle, None)  # header
            for line in handle:
                parts = line.replace(",", "\t").split("\t")
                if len(parts) < 2:
                    continue
                try:
                    w = float(parts[0])
                    e = float(parts[1])
                except ValueError:
                    continue
                if not (math.isfinite(w) and math.isfinite(e)):
                    continue
                wl.append(w)
                eps.append(e)

        if len(wl) < 2:
            raise ValueError(f"no usable data points in {path}")

        eps_array = np.asarray(eps, dtype=float)
        raw_min = float(eps_array.min())
        negatives = int((eps_array < 0).sum())
        np.clip(eps_array, 0.0, None, out=eps_array)

        return cls(
            wavelength_nm=np.asarray(wl, dtype=float),
            epsilon_values=eps_array,
            source_ref=source_ref,
            doi=doi,
            negatives_clamped=negatives,
            raw_min_epsilon=raw_min,
            kind=kind,
        )


@dataclass
class Chromophore:
    """A light-absorbing species: a set of bands plus provenance.

    ``provenance`` and ``verified`` are not decoration. A measured spectrum, a
    DFT calculation and a heuristic estimate must never be compared as if they
    were the same kind of claim, so every record carries where its numbers came
    from and whether a human has checked them.
    """

    name: str
    bands: list[Band]
    smiles: str | None = None
    cas: str | None = None
    mol_class: str = "unknown"
    solvent: str | None = None
    provenance: str = "unknown"
    doi: str | None = None
    source_ref: str | None = None
    source_url: str | None = None
    verified: bool = False
    notes: str = ""
    measured: MeasuredSpectrum | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.bands:
            raise ValueError(f"{self.name}: a chromophore needs at least one band")
        self.bands = sorted(self.bands, key=lambda b: b.lambda_max_nm)

    # -- band summary ----------------------------------------------------

    @property
    def has_measured_curve(self) -> bool:
        return self.measured is not None

    @property
    def lambda_max_nm(self) -> float:
        """Centre of the most intense band, from the curve where available."""
        if self.measured is not None:
            return self.measured.lambda_max_nm
        return max(self.bands, key=lambda b: b.epsilon_max).lambda_max_nm

    @property
    def epsilon_max(self) -> float:
        if self.measured is not None:
            return self.measured.epsilon_max
        return max(b.epsilon_max for b in self.bands)

    @property
    def tabulated_lambda_max_nm(self) -> float:
        """Centre of the strongest *tabulated* band, ignoring any curve.

        Kept separate from :attr:`lambda_max_nm` because a database's single
        tabulated maximum and its own measured curve's global peak do not
        always agree -- see :func:`cross_check_tabulated`.
        """
        return max(self.bands, key=lambda b: b.epsilon_max).lambda_max_nm

    # -- forward model ---------------------------------------------------

    def epsilon(self, wavelength_nm: np.ndarray | float) -> np.ndarray:
        """Total eps at the given wavelength(s).

        Uses the measured curve when one is attached; otherwise sums the
        Gaussian bands. Bands are summed in eps, which is correct: extinction
        coefficients of independent transitions are additive.
        """
        wl = np.asarray(wavelength_nm, dtype=float)
        if self.measured is not None:
            return self.measured.epsilon_at(wl)
        total = np.zeros_like(wl)
        for band in self.bands:
            total = total + band.epsilon(wl)
        return total

    def cross_check_tabulated(self, tolerance_nm: float = 2.0) -> dict | None:
        """Compare the tabulated maximum against the measured curve's peak.

        Returns ``None`` when there is no curve or the two agree. Otherwise a
        record of the disagreement. This is a real data-quality check: in the
        PhotochemCAD seed set, tetracene, pentacene, perylene and nile red all
        tabulate a band that is not their curve's global maximum, so a
        pipeline keyed on the tabulated number alone would search the wrong
        band.
        """
        if self.measured is None:
            return None
        tabulated = self.tabulated_lambda_max_nm
        curve_peak = self.measured.lambda_max_nm
        if abs(tabulated - curve_peak) <= tolerance_nm:
            return None
        at_tabulated = float(self.measured.epsilon_at(tabulated))
        return {
            "name": self.name,
            "tabulated_nm": tabulated,
            "curve_peak_nm": curve_peak,
            "curve_peak_epsilon": self.measured.epsilon_max,
            "curve_epsilon_at_tabulated": at_tabulated,
            "gap_nm": abs(tabulated - curve_peak),
        }

    def absorbance(
        self,
        wavelength_nm: np.ndarray | float,
        conc_M: float,
        path_cm: float = 1.0,
    ) -> np.ndarray:
        """Beer-Lambert absorbance (= optical density)."""
        if conc_M < 0 or path_cm < 0:
            raise ValueError("concentration and path length must be non-negative")
        return self.epsilon(wavelength_nm) * conc_M * path_cm

    def transmittance(
        self,
        wavelength_nm: np.ndarray | float,
        conc_M: float,
        path_cm: float = 1.0,
    ) -> np.ndarray:
        """Fraction of light transmitted, in [0, 1].

        Absorption only. Reflection at the interfaces, scattering, and any
        concentration-dependent aggregation are not modelled; see the README
        for why that matters before trusting a number for a real coating.
        """
        return np.power(10.0, -self.absorbance(wavelength_nm, conc_M, path_cm))

    def conc_for_od(
        self, wavelength_nm: float, target_od: float, path_cm: float = 1.0
    ) -> float:
        """Concentration needed to reach ``target_od`` at one wavelength.

        Returns ``inf`` where the species does not absorb enough to get there
        at any concentration worth considering.
        """
        eps = float(self.epsilon(wavelength_nm))
        if eps <= 0 or path_cm <= 0:
            return math.inf
        return target_od / (eps * path_cm)

    def areal_density_for_od(
        self, wavelength_nm: float, target_od: float, molar_mass_g_mol: float
    ) -> float:
        """Dye loading in g/cm^2 needed for ``target_od``, path length aside.

        Often the more useful engineering number for a film or a coating,
        because it is independent of how thick you make the layer.
        """
        eps = float(self.epsilon(wavelength_nm))
        if eps <= 0:
            return math.inf
        # A = eps * c * l; (c * l) in mol/L*cm = mol/1000 cm^3 * cm
        mol_per_cm2 = (target_od / eps) / 1000.0
        return mol_per_cm2 * molar_mass_g_mol

    @property
    def is_sourced(self) -> bool:
        """True when these numbers were transcribed from a citable source.

        Distinct from ``verified``, which is reserved for a second person
        checking the transcription and is false throughout the seed data.
        """
        return self.provenance in SOURCED_PROVENANCES and bool(
            self.doi or self.source_url
        )

    @property
    def partially_sourced(self) -> bool:
        """True when some bands are sourced and others only recalled."""
        return self.provenance == "mixed" and bool(self.doi or self.source_url)

    @property
    def citation(self) -> str:
        """Shortest unambiguous pointer to where these numbers came from."""
        if self.doi:
            base = f"doi:{self.doi}"
        elif self.source_url:
            base = self.source_url
        else:
            return "no source"
        return f"{base} ({self.source_ref})" if self.source_ref else base

    def coverage(self, lo_nm: float, hi_nm: float) -> float:
        """Fraction of [lo_nm, hi_nm] backed by an actual measurement.

        Zero for a molecule modelled with Gaussian bands: a band model is
        *defined* everywhere but *measured* nowhere, and conflating those two
        is exactly how invented data comes to look as credible as data. This
        single number therefore covers both biases -- a placeholder spectrum
        and a measured spectrum that stops short of the window both report
        low coverage.
        """
        if self.measured is None:
            return 0.0
        return self.measured.coverage_fraction(lo_nm, hi_nm)

    @property
    def data_rank(self) -> int:
        """How trustworthy this molecule's spectrum is. Lower is better.

        Used as a tie-break in ranking. Without it, a molecule whose epsilon
        and band width are *both* class placeholders can outrank a measured
        one, because a placeholder band is smooth and narrow and therefore
        flatters the candidate. Equal scores must not let invented data beat
        a measurement.
        """
        placeholders = set(self.extra.get("estimated_fields") or [])
        if self.measured is not None:
            return 0 if self.measured.kind == "absorption" else 2
        if self.provenance in SOURCED_PROVENANCES:
            return 1
        if self.provenance == "mixed":
            return 3
        # Recalled. Worst case is a recalled maximum with invented intensity
        # and width, which is barely a claim about the molecule at all.
        return 5 if any("epsilon" in f for f in placeholders) else 4

    def spectrum_caveats(self) -> list[str]:
        """Reasons to distrust this molecule's spectrum, worst first."""
        out: list[str] = []
        if self.measured is not None and self.measured.kind == "excitation_proxy":
            out.append(
                "the curve is an EXCITATION spectrum standing in for an "
                "absorption spectrum; shape is indicative only, and "
                "excitation spectra are routinely distorted by inner "
                "filtering and instrument response"
            )
        if self.provenance == "literature_approx":
            out.append("values recalled from no citable source")
        if self.provenance == "mixed":
            out.append(
                f"{len(self.unsourced_bands())} band(s) recalled with no source"
            )
        if self.measured is None and self.provenance in SOURCED_PROVENANCES:
            out.append(
                "band width and shape are class placeholders; only the "
                "maximum is sourced"
            )
        return out

    def unsourced_bands(self) -> list[dict]:
        """Band records whose numbers came from no citable source."""
        sources = self.extra.get("band_sources") or []
        return [s for s in sources if s.get("provenance") != "measured_database"]

    def summary(self) -> str:
        if self.measured is not None:
            label = (
                "excitation curve (PROXY)"
                if self.measured.kind == "excitation_proxy"
                else "measured curve"
            )
            curve = (
                f"{label} {self.measured.lo_nm:.0f}-"
                f"{self.measured.hi_nm:.0f} nm, peak "
                f"{self.measured.lambda_max_nm:.2f} nm "
                f"(eps={self.measured.epsilon_max:,.0f})"
            )
            solvent = f" in {self.solvent}" if self.solvent else ""
            return f"{self.name}{solvent}: {curve} [{self.citation}]"
        bands = ", ".join(
            f"{b.lambda_max_nm:.0f}nm (eps={b.epsilon_max:,.0f}, "
            f"fwhm={b.fwhm_cm1:.0f}cm-1)"
            for b in self.bands
        )
        solvent = f" in {self.solvent}" if self.solvent else ""
        if self.is_sourced:
            tag = self.citation
        elif self.partially_sourced:
            n_unsourced = len(self.unsourced_bands())
            tag = (
                f"MIXED: {self.citation} for some bands, "
                f"{n_unsourced} band(s) recalled with no source"
            )
        else:
            tag = f"{self.provenance}, NO SOURCE"
        return f"{self.name}{solvent}: {bands} [{tag}]"


def mixture_absorbance(
    components: Sequence[tuple[Chromophore, float]],
    wavelength_nm: np.ndarray | float,
    path_cm: float = 1.0,
) -> np.ndarray:
    """Absorbance of a mixture of ``(chromophore, concentration)`` pairs.

    Absorbances add, so a two-dye stack is easy to model. This is how you cover
    a wide block band with a narrow transmission window: no single molecule has
    to do all of it. Assumes the components do not interact.
    """
    wl = np.asarray(wavelength_nm, dtype=float)
    total = np.zeros_like(wl)
    for chromo, conc in components:
        total = total + chromo.absorbance(wl, conc, path_cm)
    return total


def mixture_transmittance(
    components: Sequence[tuple[Chromophore, float]],
    wavelength_nm: np.ndarray | float,
    path_cm: float = 1.0,
) -> np.ndarray:
    return np.power(10.0, -mixture_absorbance(components, wavelength_nm, path_cm))
