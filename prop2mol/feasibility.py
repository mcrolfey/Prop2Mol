"""Physics gate: is this spec achievable at all, before we go looking?

This runs *before* search and generation, and it is the most important module
in the prototype. Without it, an inverse-design tool answers impossible
requests with its least-bad candidate and the user cannot tell the difference
between "here is a good match" and "nothing can do this".

Three bounds are checked, all of them consequences of how molecular absorption
works rather than of what happens to be in the library:

1. **Direct contradiction.** A block window and a pass window cannot overlap.

2. **Edge steepness.** A molecular absorption band has a minimum width
   (vibronic and solvent broadening; see ``MIN_PHYSICAL_FWHM_CM1``) and tails
   that fall off smoothly. Requiring OD 4 at 540 nm and 90% transmission at
   545 nm asks for an edge no molecule in solution has. The check scans band
   widths, finds the one that best trades coverage against leakage, and
   reports the best transmission physically reachable next to the block band.

3. **Absorber strength.** Meeting a peak OD needs ``eps * c * l``. With the
   concentration ceiling and path length fixed, that implies a required
   extinction coefficient. Above roughly ``MAX_REALISTIC_EPSILON`` no known
   organic chromophore qualifies, so the answer is a thicker layer or a
   different approach, not a better molecule.

Note on the fundamental limit: absorption and refractive index are not
independent -- they are linked by the Kramers-Kronig relations, so a strong
narrow absorption band necessarily produces strong dispersion beside it. This
prototype only models absorption, so it checks the bounds above and flags the
coupling in :func:`check_feasibility` notes rather than computing n(lambda).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .spec import AbsorbWindow, TargetSpec, TransmitWindow
from .spectrum import MIN_PHYSICAL_FWHM_CM1, format_nm, nm_to_cm1

__all__ = ["FeasibilityIssue", "FeasibilityReport", "check_feasibility"]

# Peak molar extinction coefficients above this are not realised by known
# organic chromophores. Porphyrin Soret bands, among the most intense known,
# reach roughly 4.8e5 M^-1 cm^-1.
MAX_REALISTIC_EPSILON = 5.0e5

_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))

# Candidate band widths scanned when bounding the best possible edge, cm^-1.
_FWHM_SCAN = np.concatenate(
    [
        np.arange(MIN_PHYSICAL_FWHM_CM1, 2000.0, 50.0),
        np.arange(2000.0, 8000.0, 250.0),
    ]
)


@dataclass
class FeasibilityIssue:
    """One reason a spec is hard or impossible."""

    severity: str  # "impossible" | "hard" | "note"
    code: str
    message: str
    suggestion: str = ""

    def format(self) -> str:
        mark = {"impossible": "IMPOSSIBLE", "hard": "HARD", "note": "note"}[
            self.severity
        ]
        text = f"[{mark}] {self.message}"
        if self.suggestion:
            text += f"\n           -> {self.suggestion}"
        return text


@dataclass
class FeasibilityReport:
    issues: list[FeasibilityIssue] = field(default_factory=list)

    @property
    def impossible(self) -> bool:
        return any(i.severity == "impossible" for i in self.issues)

    @property
    def hard(self) -> bool:
        return any(i.severity == "hard" for i in self.issues)

    def add(self, *args, **kwargs) -> None:
        self.issues.append(FeasibilityIssue(*args, **kwargs))

    def describe(self) -> str:
        if not self.issues:
            return "Feasibility: no physical objections found."
        head = "Feasibility:"
        if self.impossible:
            head = "Feasibility: this request cannot be met by any molecule."
        elif self.hard:
            head = "Feasibility: achievable only at the edge of what is known."
        return "\n".join([head] + ["  " + i.format() for i in self.issues])


def _overlap(
    a: AbsorbWindow | TransmitWindow, b: AbsorbWindow | TransmitWindow
) -> tuple[float, float] | None:
    lo = max(a.lo_nm, b.lo_nm)
    hi = min(a.hi_nm, b.hi_nm)
    return (lo, hi) if hi > lo else None


def _gauss(nu: float, nu0: float, sigma: float) -> float:
    return math.exp(-0.5 * ((nu - nu0) / sigma) ** 2)


def _best_edge(
    block: AbsorbWindow, passes: list[TransmitWindow]
) -> tuple[float, float, float] | None:
    """Bound the best single-band edge against one block window.

    Returns ``(best_leak_transmittance, fwhm_cm1, required_peak_od)``, where
    the transmittance is the highest achievable at the worst point of any pass
    window while still meeting ``block.min_od`` across the whole block window.
    Returns ``None`` when there is no pass window to conflict with.
    """
    if not passes:
        return None

    nu_lo = nm_to_cm1(block.hi_nm)  # low wavenumber = long wavelength
    nu_hi = nm_to_cm1(block.lo_nm)
    nu0 = 0.5 * (nu_lo + nu_hi)

    # Worst (closest) point of each pass window, in wavenumber.
    probe_nu: list[float] = []
    for win in passes:
        candidates = [nm_to_cm1(win.lo_nm), nm_to_cm1(win.hi_nm)]
        # If the block centre falls inside the pass window the spec is already
        # contradictory; that is caught separately.
        probe_nu.append(min(candidates, key=lambda n: abs(n - nu0)))

    best: tuple[float, float, float] | None = None
    for fwhm in _FWHM_SCAN:
        sigma = float(fwhm) * _FWHM_TO_SIGMA
        # Worst point inside the block window is its edge, furthest from nu0.
        g_edge = _gauss(nu_hi, nu0, sigma)
        if g_edge <= 1e-12:
            continue
        peak_od = block.min_od / g_edge
        # Leakage at the nearest pass-window point.
        worst_t = 1.0
        for nu in probe_nu:
            leak_od = peak_od * _gauss(nu, nu0, sigma)
            worst_t = min(worst_t, 10.0**-leak_od)
        if best is None or worst_t > best[0]:
            best = (worst_t, float(fwhm), peak_od)
    return best


def _easiest_peak_od(block: AbsorbWindow) -> float | None:
    """Lowest peak OD any single band could get away with for this window.

    Distinct from the ``peak_od`` that :func:`_best_edge` returns, and the
    distinction matters. ``_best_edge`` picks the band that leaks least into a
    pass window, which means the *narrowest* one -- and a narrow band has
    almost no amplitude left at the edge of a wide block window, so its peak
    has to be absurd to compensate. Judging "can any absorber do this" by that
    band asks the wrong question: it measures the sharpest edge, not the
    easiest absorber. Here the band is chosen to minimise the required peak
    instead, which is the *widest* one that still fits the scan.
    """
    nu_lo = nm_to_cm1(block.hi_nm)
    nu_hi = nm_to_cm1(block.lo_nm)
    nu0 = 0.5 * (nu_lo + nu_hi)
    best: float | None = None
    for fwhm in _FWHM_SCAN:
        sigma = float(fwhm) * _FWHM_TO_SIGMA
        g_edge = _gauss(nu_hi, nu0, sigma)
        if g_edge <= 1e-12:
            continue
        peak_od = block.min_od / g_edge
        if best is None or peak_od < best:
            best = peak_od
    return best


def check_feasibility(spec: TargetSpec) -> FeasibilityReport:
    """Check a spec against physical bounds on molecular absorption."""
    report = FeasibilityReport()

    # 1. Direct contradictions.
    for blk in spec.absorb:
        for pas in spec.transmit:
            ov = _overlap(blk, pas)
            if ov:
                report.add(
                    "impossible",
                    "overlapping_windows",
                    f"{ov[0]:.0f}-{ov[1]:.0f} nm is required to both reach "
                    f"OD >= {blk.min_od:g} and transmit >= "
                    f"{100 * pas.min_transmittance:.0f}%.",
                    "Separate the windows, or decide which requirement wins "
                    "in the overlap.",
                )

    if report.impossible:
        return report

    # 2. Edge steepness, per block window.
    for blk in spec.absorb:
        bound = _best_edge(blk, spec.transmit)
        if bound is None:
            continue
        # The peak OD this band would need is deliberately ignored here: it
        # belongs to the sharpest-edge band, which is the wrong one to judge
        # absorber strength by. Check 3 works that out for itself.
        best_t, fwhm, _ = bound
        worst_required = min(
            (w.min_transmittance for w in spec.transmit), default=0.0
        )
        if best_t < worst_required:
            nearest = min(
                spec.transmit,
                key=lambda w: min(
                    abs(w.lo_nm - blk.hi_nm), abs(blk.lo_nm - w.hi_nm)
                ),
            )
            gap_nm = min(
                abs(nearest.lo_nm - blk.hi_nm), abs(blk.lo_nm - nearest.hi_nm)
            )
            report.add(
                "impossible" if best_t < 0.5 * worst_required else "hard",
                "edge_too_steep",
                f"Blocking {format_nm(blk.lo_nm)}-{format_nm(blk.hi_nm)} nm to OD "
                f"{blk.min_od:g} leaves at best "
                f"{100 * best_t:.1f}% transmission at the nearby pass window "
                f"(needed {100 * worst_required:.0f}%). The gap is only "
                f"{gap_nm:.0f} nm, and the narrowest realistic molecular band "
                f"is ~{MIN_PHYSICAL_FWHM_CM1:.0f} cm-1 wide with smooth tails.",
                "Widen the gap between the block and pass windows, accept "
                "lower transmission, or use a thin-film interference filter -- "
                "a sharp edge is a structural effect, not a molecular one.",
            )

    # 3. Absorber strength. Judged in two stages, because "no single band can
    #    do this" and "nothing can do this" are different answers and only the
    #    second justifies refusing to search. A wide window is exactly what the
    #    blend search exists for, so treating it as impossible would hide the
    #    part of the pipeline built to handle it.
    for blk in spec.absorb:
        budget = spec.max_conc_M * spec.path_cm
        # The floor: what a band would need even sitting at its own peak, with
        # the whole concentration budget. Nothing beats this -- splitting the
        # budget across a mixture only makes each component's job harder -- so
        # exceeding it is genuinely impossible rather than merely hard.
        floor_eps = blk.min_od / budget
        easiest = _easiest_peak_od(blk)
        single_eps = (easiest / budget) if easiest is not None else math.inf

        if floor_eps > MAX_REALISTIC_EPSILON:
            report.add(
                "impossible",
                "no_absorber_strong_enough",
                f"Reaching OD {blk.min_od:g} anywhere in "
                f"{format_nm(blk.lo_nm)}-{format_nm(blk.hi_nm)} nm in a "
                f"{10 * spec.path_cm:g} mm path at <= {spec.max_conc_M:g} M "
                f"needs eps ~ {floor_eps:,.0f} M-1 cm-1 even at a band's own "
                f"peak. The strongest known organic bands reach about "
                f"{MAX_REALISTIC_EPSILON:,.0f}, and splitting the "
                f"concentration budget across a blend only makes this worse.",
                "Use a longer path or thicker film, or raise the "
                "concentration ceiling.",
            )
        elif single_eps > MAX_REALISTIC_EPSILON:
            report.add(
                "hard",
                "too_wide_for_one_band",
                f"No single band can hold OD {blk.min_od:g} across "
                f"{format_nm(blk.lo_nm)}-{format_nm(blk.hi_nm)} nm: the widest "
                f"realistic "
                f"band would need eps ~ {single_eps:,.0f} M-1 cm-1 at its "
                f"peak to still reach OD {blk.min_od:g} at the window edge. "
                f"A band deep enough at the centre is too weak at the edges.",
                "This is what the blend search is for -- absorbances add, so "
                "two or three dyes side by side cover what one cannot.",
            )
        elif single_eps > 0.4 * MAX_REALISTIC_EPSILON:
            report.add(
                "hard",
                "needs_exceptional_absorber",
                f"Needs eps ~ {single_eps:,.0f} M-1 cm-1, which only the "
                f"strongest chromophore classes (porphyrin Soret bands, long "
                f"cyanines) reach.",
                "A slightly thicker layer would relax this a lot.",
            )

    # 4. Wide block windows need more than one molecule.
    for blk in spec.absorb:
        width_cm1 = abs(nm_to_cm1(blk.lo_nm) - nm_to_cm1(blk.hi_nm))
        if width_cm1 > 4000.0:
            report.add(
                "note",
                "needs_mixture",
                f"The block window {format_nm(blk.lo_nm)}-"
                f"{format_nm(blk.hi_nm)} nm spans "
                f"~{width_cm1:.0f} cm-1, wider than a single organic band. ",
                "Expect a mixture of two or three dyes; absorbances add, so "
                "the search should optimise a stack rather than one molecule.",
            )

    # 5. Dispersion coupling, always worth stating.
    if spec.absorb and spec.transmit:
        report.add(
            "note",
            "kramers_kronig",
            "A strong narrow absorption band is always accompanied by strong "
            "refractive-index dispersion beside it (Kramers-Kronig). This "
            "prototype models absorption only.",
            "If the application cares about focus, colour fringing or phase, "
            "n(lambda) has to be modelled too.",
        )

    return report
