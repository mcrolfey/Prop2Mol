"""Score a candidate absorber against a target spec.

Two design decisions worth stating, because they change what the ranking
means:

**Concentration is solved for, not assumed.** A dye is not intrinsically a
good or bad match; it is a good match *at some loading*. Raising
concentration deepens the block window but also closes the pass window, so
there is a genuine optimum. :func:`evaluate` scans concentration on a log grid
and reports the best achievable score plus the loading that achieves it. That
makes the ranking a property of the molecule, not of an arbitrary guess.

**The overall score is a weighted geometric mean, and windows are judged at
their worst point.** A candidate that nails the block window but fails the
pass window is useless, so the aggregate must not let a strong constraint
average away a violated one; a geometric mean goes to zero if any term does.
Within a window the worst point governs, because a filter that leaks at one
wavelength leaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .spec import AbsorbWindow, TargetSpec, TransmitWindow
from .spectrum import Chromophore, format_nm, wavelength_grid

__all__ = ["WindowResult", "Evaluation", "evaluate", "evaluate_mixture"]

# Concentration search grid, in M. Spans dilute staining to near-saturated dye
# solutions over 8 decades.
_N_CONC_STEPS = 65


@dataclass
class WindowResult:
    """How a candidate did on one window of the spec.

    ``satisfaction`` is what the model predicts; ``coverage`` is how much of
    that prediction rests on measurement. They are kept separate on purpose. A
    pass window that extends beyond a curve's measured range scores as if the
    dye were perfectly transparent there, so a high satisfaction at low
    coverage is a claim about nothing.
    """

    kind: str  # "absorb" | "transmit"
    lo_nm: float
    hi_nm: float
    required: float  # min OD, or min transmittance
    achieved: float  # worst-case OD, or worst-case transmittance
    satisfaction: float  # 0..1
    worst_nm: float
    coverage: float = 0.0  # fraction of the window actually measured

    @property
    def met(self) -> bool:
        """Whether the model says the requirement is met. Physics only."""
        return self.satisfaction >= 1.0

    @property
    def certified(self) -> bool:
        """Met *and* backed by measurement across the whole window."""
        return self.met and self.coverage >= 1.0 - 1e-9

    @property
    def unearned_credit(self) -> bool:
        """True when an unmeasured region is flattering this window.

        Only pass windows benefit: outside the measured range epsilon is
        assumed zero, which looks like perfect transmission. For a block
        window the same assumption reads as "no absorption", which costs the
        candidate rather than helping it, so it needs no flag.
        """
        return self.kind == "transmit" and self.coverage < 1.0 - 1e-9

    def describe(self) -> str:
        if self.kind == "absorb":
            detail = (
                f"OD {self.achieved:.2f} vs {self.required:g} required "
                f"(worst at {format_nm(self.worst_nm)} nm)"
            )
        else:
            detail = (
                f"T {100 * self.achieved:.1f}% vs "
                f"{100 * self.required:.0f}% required "
                f"(worst at {self.worst_nm:.0f} nm)"
            )
        if self.coverage >= 1.0 - 1e-9:
            mark = "OK  " if self.met else "FAIL"
        elif self.met:
            # Met on the model, but not on evidence.
            mark = "OK? " if not self.unearned_credit else "WEAK"
        else:
            mark = "FAIL"
        suffix = ""
        if self.coverage < 1.0 - 1e-9:
            suffix = f" [{100 * self.coverage:.0f}% measured]"
            if self.unearned_credit:
                suffix += " <- credit from unmeasured region"
        return (
            f"{mark} {self.kind:8s} {format_nm(self.lo_nm)}-"
            f"{format_nm(self.hi_nm)} nm: "
            f"{detail}{suffix}"
        )


@dataclass
class Evaluation:
    """Result of scoring one candidate (or mixture) against a spec."""

    name: str
    score: float
    conc_M: float
    path_cm: float
    windows: list[WindowResult] = field(default_factory=list)
    candidate: Chromophore | None = None
    notes: list[str] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    # For a blend, the molecules it was built from, in the order their ratios
    # were given. ``candidate`` is None for a mixture, so without this the
    # result cannot be re-plotted or re-costed afterwards -- the name is a
    # display string, not a handle on the chemistry.
    components: list[Chromophore] = field(default_factory=list)
    ratios: list[float] = field(default_factory=list)

    @property
    def all_met(self) -> bool:
        return bool(self.windows) and all(w.met for w in self.windows)

    @property
    def certified(self) -> bool:
        """Meets the spec *and* every window is fully measured.

        The distinction that matters: ``all_met`` is what the model predicts,
        ``certified`` is what the evidence supports. A molecule with an
        invented band shape can satisfy ``all_met`` and can never be
        ``certified``.
        """
        return bool(self.windows) and all(w.certified for w in self.windows)

    @property
    def evidence(self) -> float:
        """Weight-averaged measured coverage across the spec's windows, 0..1."""
        if not self.windows:
            return 0.0
        weights = self.weights or [1.0] * len(self.windows)
        total = sum(weights)
        if total <= 0:
            return 0.0
        return sum(w.coverage * wt for w, wt in zip(self.windows, weights)) / total

    @property
    def failures(self) -> list[WindowResult]:
        return [w for w in self.windows if not w.met]

    @property
    def unearned(self) -> list[WindowResult]:
        return [w for w in self.windows if w.unearned_credit]

    def describe(self) -> str:
        head = (
            f"{self.name}: score {self.score:.3f} "
            f"(evidence {100 * self.evidence:.0f}%) "
            f"at {self.conc_M:.3g} M over {10 * self.path_cm:g} mm"
        )
        lines = [head] + ["  " + w.describe() for w in self.windows]
        lines += ["  note: " + n for n in self.notes]
        return "\n".join(lines)


def _window_grid(lo_nm: float, hi_nm: float, step_nm: float = 1.0) -> np.ndarray:
    if hi_nm <= lo_nm:
        return np.array([lo_nm], dtype=float)
    return wavelength_grid(lo_nm, hi_nm, min(step_nm, hi_nm - lo_nm))


def _score_absorb(
    absorbance: np.ndarray,
    grid: np.ndarray,
    win: AbsorbWindow,
    coverage: float = 0.0,
) -> WindowResult:
    idx = int(np.argmin(absorbance))
    achieved = float(absorbance[idx])
    # Satisfaction in OD space, linear up to the requirement. Using the ratio
    # of logs (rather than of transmittances) keeps "OD 2 when 4 was asked"
    # scoring 0.5 rather than ~1.0, which is the honest reading: it leaks a
    # hundred times more light than specified.
    sat = min(1.0, achieved / win.min_od) if win.min_od > 0 else 1.0
    return WindowResult(
        kind="absorb",
        lo_nm=win.lo_nm,
        hi_nm=win.hi_nm,
        required=win.min_od,
        achieved=achieved,
        satisfaction=max(0.0, sat),
        worst_nm=float(grid[idx]),
        coverage=coverage,
    )


def _score_transmit(
    transmittance: np.ndarray,
    grid: np.ndarray,
    win: TransmitWindow,
    coverage: float = 0.0,
) -> WindowResult:
    idx = int(np.argmin(transmittance))
    achieved = float(transmittance[idx])
    sat = min(1.0, achieved / win.min_transmittance)
    return WindowResult(
        kind="transmit",
        lo_nm=win.lo_nm,
        hi_nm=win.hi_nm,
        required=win.min_transmittance,
        achieved=achieved,
        satisfaction=max(0.0, sat),
        worst_nm=float(grid[idx]),
        coverage=coverage,
    )


def _aggregate(windows: list[WindowResult], weights: list[float]) -> float:
    """Weighted geometric mean of satisfactions.

    Zero if any window is completely unsatisfied, which is the intent: these
    are requirements, not preferences.
    """
    if not windows:
        return 0.0
    total_w = sum(weights)
    if total_w <= 0:
        return 0.0
    log_sum = 0.0
    for win, weight in zip(windows, weights):
        # Floor keeps the log finite while still ranking hopeless candidates
        # below merely bad ones.
        sat = max(win.satisfaction, 1e-6)
        log_sum += weight * math.log(sat)
    return math.exp(log_sum / total_w)


def _evaluate_at(
    epsilon_by_window: list[np.ndarray],
    grids: list[np.ndarray],
    spec: TargetSpec,
    conc_M: float,
    coverages: list[float] | None = None,
) -> tuple[float, list[WindowResult]]:
    windows: list[WindowResult] = []
    weights: list[float] = []
    n = len(spec.absorb) + len(spec.transmit)
    cov = coverages if coverages is not None else [0.0] * n
    i = 0
    for win in spec.absorb:
        absorbance = epsilon_by_window[i] * conc_M * spec.path_cm
        windows.append(_score_absorb(absorbance, grids[i], win, cov[i]))
        weights.append(win.weight)
        i += 1
    for win in spec.transmit:
        absorbance = epsilon_by_window[i] * conc_M * spec.path_cm
        transmittance = np.power(10.0, -absorbance)
        windows.append(_score_transmit(transmittance, grids[i], win, cov[i]))
        weights.append(win.weight)
        i += 1
    return _aggregate(windows, weights), windows


def evaluate(
    candidate: Chromophore,
    spec: TargetSpec,
    conc_M: float | None = None,
    step_nm: float = 1.0,
) -> Evaluation:
    """Score ``candidate`` against ``spec``, optimising concentration.

    Pass ``conc_M`` to score at a fixed loading instead.
    """
    grids = [_window_grid(w.lo_nm, w.hi_nm, step_nm) for w in spec.absorb]
    grids += [_window_grid(w.lo_nm, w.hi_nm, step_nm) for w in spec.transmit]
    epsilon_by_window = [candidate.epsilon(g) for g in grids]
    all_windows = list(spec.absorb) + list(spec.transmit)
    coverages = [candidate.coverage(w.lo_nm, w.hi_nm) for w in all_windows]
    weights = [w.weight for w in all_windows]

    if conc_M is not None:
        score, windows = _evaluate_at(
            epsilon_by_window, grids, spec, conc_M, coverages
        )
        best = (score, windows, conc_M)
    else:
        lo = math.log10(spec.max_conc_M) - 8.0
        hi = math.log10(spec.max_conc_M)
        best = (-1.0, [], 0.0)
        for exponent in np.linspace(lo, hi, _N_CONC_STEPS):
            conc = float(10.0**exponent)
            score, windows = _evaluate_at(
                epsilon_by_window, grids, spec, conc, coverages
            )
            if score > best[0]:
                best = (score, windows, conc)

    score, windows, conc = best
    notes: list[str] = []
    if candidate.measured is not None:
        curve = candidate.measured
        notes.append(
            f"band shape from the measured curve "
            f"({curve.lo_nm:.0f}-{curve.hi_nm:.0f} nm), not a Gaussian "
            f"placeholder"
        )
        if curve.negatives_clamped:
            notes.append(
                f"{curve.negatives_clamped} negative eps points in the source "
                f"file (min {curve.raw_min_epsilon:,.0f}) were clamped to "
                f"zero as baseline drift"
            )
        # The critical caveat: outside the measured range eps is assumed zero,
        # so an uncovered pass window looks perfectly transparent when in
        # truth nothing is known about it.
        outside: list[str] = []
        for win in list(spec.absorb) + list(spec.transmit):
            if not curve.covers(win.lo_nm, win.hi_nm):
                outside.append(
                    f"{format_nm(win.lo_nm)}-{format_nm(win.hi_nm)} nm"
                )
        if outside:
            notes.append(
                "WARNING: these spec windows fall partly outside the measured "
                "range, where eps is ASSUMED zero rather than known: "
                + ", ".join(outside)
            )
    for caveat in candidate.spectrum_caveats():
        notes.append("CAVEAT: " + caveat)
    if candidate.is_sourced:
        notes.append(
            f"band data from {candidate.citation}; "
            "transcription not independently checked"
        )
    elif candidate.partially_sourced:
        unsourced = ", ".join(
            f"{s['lambda_max_nm']:.0f} nm" for s in candidate.unsourced_bands()
        )
        notes.append(
            f"MIXED provenance: some bands from {candidate.citation}, "
            f"but these are recalled with no source: {unsourced}"
        )
    else:
        notes.append(
            f"band data is {candidate.provenance} with NO citable source; "
            "treat this ranking as a shortlist, not a result"
        )
    # Placeholder widths and intensities only matter when the Gaussian band
    # model is actually in use; a measured curve supersedes them entirely.
    estimated = candidate.extra.get("estimated_fields") or []
    if estimated and candidate.measured is None:
        notes.append("placeholder values used for: " + ", ".join(estimated))
    if candidate.solvent:
        notes.append(
            f"spectrum measured in {candidate.solvent}; lambda_max shifts with "
            "solvent, and a solid film is a different environment again"
        )
    if conc_M is None and conc >= 0.9 * spec.max_conc_M:
        notes.append(
            "optimum sits at the concentration ceiling, so the real limit is "
            "dye solubility and aggregation, not the spectrum"
        )

    return Evaluation(
        name=candidate.name,
        score=score,
        conc_M=conc,
        path_cm=spec.path_cm,
        windows=windows,
        candidate=candidate,
        notes=notes,
        weights=weights,
    )


def evaluate_mixture(
    components: list[Chromophore],
    spec: TargetSpec,
    concentrations: list[float] | None = None,
    step_nm: float = 1.0,
) -> Evaluation:
    """Score a stack of absorbers, optimising a shared concentration scale.

    Absorbances add, so a mixture can cover a block window wider than any one
    band. This optimises a single multiplier across the given (or equal)
    relative concentrations -- a coarse but useful stand-in for the real
    per-component optimisation a production version would do.
    """
    if not components:
        raise ValueError("a mixture needs at least one component")
    ratios = concentrations or [1.0] * len(components)
    if len(ratios) != len(components):
        raise ValueError("concentrations must match components")

    grids = [_window_grid(w.lo_nm, w.hi_nm, step_nm) for w in spec.absorb]
    grids += [_window_grid(w.lo_nm, w.hi_nm, step_nm) for w in spec.transmit]
    # Effective eps of the blend at unit total concentration.
    blended = []
    total_ratio = sum(ratios)
    for grid in grids:
        acc = np.zeros_like(grid)
        for chromo, ratio in zip(components, ratios):
            acc = acc + chromo.epsilon(grid) * (ratio / total_ratio)
        blended.append(acc)

    # A blend's window is only measured where EVERY component was measured:
    # absorbances add, so one unmeasured component leaves the total unknown.
    all_windows = list(spec.absorb) + list(spec.transmit)
    coverages = [
        min(c.coverage(w.lo_nm, w.hi_nm) for c in components)
        for w in all_windows
    ]
    weights = [w.weight for w in all_windows]

    lo = math.log10(spec.max_conc_M) - 8.0
    hi = math.log10(spec.max_conc_M)
    best = (-1.0, [], 0.0)
    for exponent in np.linspace(lo, hi, _N_CONC_STEPS):
        conc = float(10.0**exponent)
        score, windows = _evaluate_at(blended, grids, spec, conc, coverages)
        if score > best[0]:
            best = (score, windows, conc)

    score, windows, conc = best
    return Evaluation(
        name=" + ".join(c.name for c in components),
        score=score,
        conc_M=conc,
        path_cm=spec.path_cm,
        windows=windows,
        candidate=None,
        notes=[
            "mixture assumes the components do not interact; real blends can "
            "aggregate, quench or shift each other's bands",
            "total concentration optimised at fixed ratio "
            + ":".join(f"{r:g}" for r in ratios),
            "window coverage is the minimum across components, since one "
            "unmeasured component leaves the summed absorbance unknown",
        ],
        weights=weights,
        components=list(components),
        ratios=list(ratios),
    )
