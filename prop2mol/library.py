"""Load the seed chromophore library from CSV.

The CSV has one row per *band*; rows are grouped into molecules by name. Any
blank ``fwhm_cm1`` or ``epsilon_max`` is filled from a per-class default and
the substitution is recorded in ``Chromophore.extra["estimated_fields"]``, so
nothing downstream can mistake a placeholder for a measurement.
"""

from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path
from typing import Iterator

from .spectrum import (
    SOURCED_PROVENANCES,
    Band,
    Chromophore,
    MeasuredSpectrum,
    format_nm,
)

# Sourced tiers from most to least trustworthy. Used to report the weakest
# tier when a molecule's bands come from different kinds of source.
_TIER_ORDER = ["measured_database", "measured_absorption", "excitation_proxy"]

__all__ = [
    "DATA_DIR",
    "DEFAULT_LIBRARY_PATH",
    "SPECTRA_DIR",
    "CLASS_FWHM_CM1",
    "CLASS_EPSILON",
    "load_library",
    "Library",
    "blind_reason",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_LIBRARY_PATH = DATA_DIR / "chromophores.csv"
SPECTRA_DIR = DATA_DIR / "spectra"


def _curve_path(source_ref: str | None, spectra_dir: Path) -> Path | None:
    """Locate a measured curve file from a row's source_ref.

    ``source_ref`` looks like ``"PhotochemCAD N13"``; the trailing token is the
    compound ID and the curve file is ``N13.absorption.txt``. A missing file is
    not an error -- the molecule simply keeps its Gaussian bands.
    """
    if not source_ref:
        return None
    token = source_ref.strip().split()[-1]
    if not token or "/" in token or "\\" in token or token in (".", ".."):
        return None
    candidate = spectra_dir / f"{token}.absorption.txt"
    return candidate if candidate.is_file() else None

# Order-of-magnitude band widths by compound class, in cm^-1. These are
# placeholders used only when the CSV leaves fwhm blank. Narrow bands belong to
# rigid chromophores with little geometry change on excitation (cyanines,
# phthalocyanines); wide bands to charge-transfer and flexible systems where
# excitation shifts a lot of nuclear coordinate.
CLASS_FWHM_CM1: dict[str, float] = {
    "cyanine": 900.0,
    "phthalocyanine": 800.0,
    "porphyrinoid": 1100.0,
    "bodipy": 900.0,
    "xanthene": 1400.0,
    "oxazine": 1300.0,
    "triarylmethane": 1700.0,
    "phenothiazine": 1500.0,
    "phenazine": 1600.0,
    "acridine": 1800.0,
    "indigoid": 2000.0,
    "arene": 2500.0,
    "oligothiophene": 3000.0,
    "coumarin": 2800.0,
    "azo": 3000.0,
    "anthraquinone": 3000.0,
    "nitroaromatic": 4000.0,
    "polyene": 3200.0,
    "ketone": 3500.0,
    "amino acid": 4000.0,
    "nucleotide": 3800.0,
    "bilin": 3000.0,
    "indole": 3500.0,
    "quinoline": 3000.0,
    "metal complex": 4500.0,
    "fullerene": 4000.0,
    "flavin": 3000.0,
    "unknown": 2500.0,
}

# Fallback peak eps by class, used only where the CSV has none. Deliberately
# conservative: guessing high would make a candidate look better than the data
# supports.
CLASS_EPSILON: dict[str, float] = {
    "cyanine": 150000.0,
    "phthalocyanine": 200000.0,
    "porphyrinoid": 150000.0,
    "bodipy": 70000.0,
    "xanthene": 80000.0,
    "oxazine": 60000.0,
    "triarylmethane": 90000.0,
    "phenothiazine": 70000.0,
    "phenazine": 40000.0,
    "acridine": 40000.0,
    "indigoid": 20000.0,
    "arene": 10000.0,
    "oligothiophene": 30000.0,
    "coumarin": 25000.0,
    "azo": 25000.0,
    "anthraquinone": 10000.0,
    "nitroaromatic": 8000.0,
    "polyene": 60000.0,
    "ketone": 1000.0,
    "amino acid": 5000.0,
    "nucleotide": 6000.0,
    "bilin": 50000.0,
    "indole": 25000.0,
    "quinoline": 10000.0,
    "metal complex": 15000.0,
    "fullerene": 40000.0,
    "flavin": 30000.0,
    "unknown": 20000.0,
}


def _as_float(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return float(value)


def _rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        # Strip the leading comment block; csv.DictReader would read it as data.
        lines = [ln for ln in handle if not ln.lstrip().startswith("#")]
    yield from csv.DictReader(lines)


def load_library(
    path: Path | str | None = None,
    spectra_dir: Path | str | None = None,
    attach_curves: bool = True,
) -> list[Chromophore]:
    """Read the CSV and return one :class:`Chromophore` per molecule.

    Where a measured curve file exists for a molecule's ``source_ref`` it is
    attached and takes precedence over the Gaussian bands. Pass
    ``attach_curves=False`` to force the band model, which is what the tests
    use to compare the two.
    """
    path = Path(path) if path is not None else DEFAULT_LIBRARY_PATH
    spectra_dir = Path(spectra_dir) if spectra_dir is not None else SPECTRA_DIR
    if not path.exists():
        raise FileNotFoundError(f"chromophore library not found: {path}")

    grouped: "OrderedDict[str, dict]" = OrderedDict()

    for row in _rows(path):
        name = (row.get("name") or "").strip()
        if not name:
            continue
        mol_class = (row.get("mol_class") or "unknown").strip() or "unknown"
        estimated: list[str] = []

        lam = _as_float(row.get("lambda_max_nm"))
        if lam is None:
            # Without a band centre there is no band. Skip rather than invent.
            continue

        eps = _as_float(row.get("epsilon_max"))
        if eps is None:
            eps = CLASS_EPSILON.get(mol_class, CLASS_EPSILON["unknown"])
            estimated.append(f"epsilon_max@{lam:.0f}nm")

        fwhm = _as_float(row.get("fwhm_cm1"))
        if fwhm is None:
            fwhm = CLASS_FWHM_CM1.get(mol_class, CLASS_FWHM_CM1["unknown"])
            estimated.append(f"fwhm_cm1@{lam:.0f}nm")

        shape = (row.get("shape") or "gaussian").strip() or "gaussian"
        band = Band(
            lambda_max_nm=lam,
            epsilon_max=eps,
            fwhm_cm1=fwhm,
            shape=shape,  # type: ignore[arg-type]
            label=(row.get("band_label") or "").strip(),
        )

        row_provenance = (row.get("provenance") or "unknown").strip()
        row_doi = (row.get("doi") or "").strip() or None
        row_source = (row.get("source_ref") or "").strip() or None
        row_url = (row.get("source_url") or "").strip() or None

        entry = grouped.setdefault(
            name,
            {
                "bands": [],
                "smiles": (row.get("smiles") or "").strip() or None,
                "cas": (row.get("cas") or "").strip() or None,
                "mol_class": mol_class,
                "solvent": (row.get("solvent") or "").strip() or None,
                "verified": (row.get("verified") or "").strip().lower() == "true",
                "notes": [],
                "estimated_fields": [],
                "band_sources": [],
            },
        )
        entry["bands"].append(band)
        entry["estimated_fields"].extend(estimated)
        # Provenance is per band: a molecule can pair a measured maximum with
        # a recalled secondary band, and the two must not be conflated.
        entry["band_sources"].append(
            {
                "label": band.label,
                "lambda_max_nm": lam,
                "provenance": row_provenance,
                "doi": row_doi,
                "source_ref": row_source,
                "source_url": row_url,
            }
        )
        note = (row.get("notes") or "").strip()
        if note and note not in entry["notes"]:
            entry["notes"].append(note)

    out: list[Chromophore] = []
    for name, entry in grouped.items():
        sources = entry["band_sources"]
        kinds = {s["provenance"] for s in sources}
        sourced_kinds = kinds & SOURCED_PROVENANCES
        if kinds and not (kinds - SOURCED_PROVENANCES):
            # Every band sourced; if they disagree on tier, report the weakest.
            provenance = sorted(sourced_kinds, key=_TIER_ORDER.index)[-1]
        elif sourced_kinds:
            provenance = "mixed"
        else:
            provenance = sorted(kinds)[0] if kinds else "unknown"
        # Carry the reference of whichever band is sourced, if any.
        doi = next((s["doi"] for s in sources if s["doi"]), None)
        source_ref = next((s["source_ref"] for s in sources if s["source_ref"]), None)
        source_url = next(
            (s["source_url"] for s in sources if s.get("source_url")), None
        )

        measured = None
        if attach_curves:
            curve_file = _curve_path(source_ref, spectra_dir)
            if curve_file is not None:
                try:
                    measured = MeasuredSpectrum.from_file(
                        curve_file,
                        source_ref=source_ref or "",
                        doi=doi,
                        kind=(
                            "excitation_proxy"
                            if "excitation_proxy" in kinds
                            else "absorption"
                        ),
                    )
                except (ValueError, OSError) as exc:
                    entry["notes"].append(
                        f"measured curve {curve_file.name} could not be read "
                        f"({exc}); falling back to the band model"
                    )

        out.append(
            Chromophore(
                name=name,
                bands=entry["bands"],
                smiles=entry["smiles"],
                cas=entry["cas"],
                mol_class=entry["mol_class"],
                solvent=entry["solvent"],
                provenance=provenance,
                doi=doi,
                source_ref=source_ref,
                source_url=source_url,
                verified=entry["verified"],
                notes="; ".join(entry["notes"]),
                measured=measured,
                extra={
                    "estimated_fields": entry["estimated_fields"],
                    "band_sources": sources,
                },
            )
        )
    return out


def blind_reason(windows: list[tuple[float, float]], library: "Library") -> str:
    """Explain a refusal caused by the library having no data in a window.

    Worded to put the blame where it belongs. The tool is not saying no
    molecule can do this; it is saying it has nothing to answer with.
    """
    lo, hi = library.modelled_range()
    listed = ", ".join(
        f"{format_nm(w_lo)}-{format_nm(w_hi)} nm" for w_lo, w_hi in windows
    )
    plural = "windows" if len(windows) > 1 else "window"
    return (
        f"No ranking is shown: the absorb {plural} at {listed} "
        f"lies outside the wavelengths this library has any data for "
        f"({lo:.0f}-{hi:.0f} nm). Every molecule in it would "
        f"score OD 0 there, which would read as 'nothing absorbs here' when "
        f"the truth is that nothing has been measured here. That is a gap in "
        f"the seed data, not a result. Add molecules covering the window, or "
        f"re-run forcing the search to see the (meaningless) zeros anyway."
    )


class Library:
    """Thin convenience wrapper over a list of chromophores."""

    def __init__(self, chromophores: list[Chromophore]):
        self.chromophores = chromophores

    @classmethod
    def load(
        cls,
        path: Path | str | None = None,
        spectra_dir: Path | str | None = None,
        attach_curves: bool = True,
    ) -> "Library":
        return cls(load_library(path, spectra_dir, attach_curves))

    def with_curves(self) -> list[Chromophore]:
        """Molecules whose eps(lambda) comes from a measurement."""
        return [c for c in self.chromophores if c.has_measured_curve]

    def cross_check_tabulated(self, tolerance_nm: float = 2.0) -> list[dict]:
        """Every molecule whose tabulated maximum disagrees with its curve."""
        out = []
        for chromo in self.chromophores:
            record = chromo.cross_check_tabulated(tolerance_nm)
            if record is not None:
                out.append(record)
        return sorted(out, key=lambda r: -r["gap_nm"])

    def __len__(self) -> int:
        return len(self.chromophores)

    def __iter__(self) -> Iterator[Chromophore]:
        return iter(self.chromophores)

    def by_name(self, name: str) -> Chromophore:
        key = name.strip().lower()
        for chromo in self.chromophores:
            if chromo.name.lower() == key:
                return chromo
        raise KeyError(f"no chromophore named {name!r}")

    def classes(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chromo in self.chromophores:
            counts[chromo.mol_class] = counts.get(chromo.mol_class, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def provenance_summary(self) -> dict[str, int]:
        """Count molecules by provenance tier."""
        counts: dict[str, int] = {}
        for chromo in self.chromophores:
            counts[chromo.provenance] = counts.get(chromo.provenance, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def unsourced(self) -> list[Chromophore]:
        """Molecules with no citable source for any band."""
        return [
            c
            for c in self.chromophores
            if not (c.is_sourced or c.partially_sourced)
        ]

    def modelled_range(self) -> tuple[float, float]:
        """The wavelength span this library says anything at all about.

        A band is counted out to +/- 2 FWHM of its centre, which is where its
        Gaussian tail stops contributing meaningfully; a measured curve is
        counted over the range that was actually measured. Outside the span
        returned here every molecule in the library evaluates to zero
        absorbance -- not because nothing absorbs there, but because the seed
        data has never looked.
        """
        los: list[float] = []
        his: list[float] = []
        for chromo in self.chromophores:
            curve = chromo.measured
            if curve is not None:
                los.append(curve.lo_nm)
                his.append(curve.hi_nm)
            for band in chromo.bands:
                reach = 2.0 * band.fwhm_nm
                los.append(band.lambda_max_nm - reach)
                his.append(band.lambda_max_nm + reach)
        if not los:
            return (0.0, 0.0)
        return (min(los), max(his))

    def blind_windows(self, spec) -> list[tuple[float, float]]:
        """Absorb windows of ``spec`` that lie wholly outside the data.

        Only absorb windows are reported. A *transmit* window out past the
        data is already handled honestly by the scorer, which credits it but
        flags the credit as unmeasured. An *absorb* window out there is not:
        every molecule returns OD 0, and the result reads as "no molecule
        absorbs here" when the truth is "this library cannot tell you".
        """
        lo, hi = self.modelled_range()
        return [
            (win.lo_nm, win.hi_nm)
            for win in spec.absorb
            if win.hi_nm < lo or win.lo_nm > hi
        ]

    def coverage_gaps(self, step_nm: float = 50.0) -> list[tuple[float, float]]:
        """Wavelength windows with no library band centre in them.

        Useful for knowing where the seed data is simply blind, rather than
        concluding "no molecule can do this" from an absence in the data.
        """
        centers = sorted(b.lambda_max_nm for c in self.chromophores for b in c.bands)
        gaps: list[tuple[float, float]] = []
        lo = 200.0
        while lo < 1100.0:
            hi = lo + step_nm
            if not any(lo <= c < hi for c in centers):
                gaps.append((lo, hi))
            lo = hi
        return gaps
