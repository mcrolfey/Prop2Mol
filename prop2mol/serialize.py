"""Turn pipeline results into JSON-able dictionaries for the web UI.

Kept apart from the server on purpose: this module has no sockets in it, so
the payload the browser will receive can be asserted on directly in the tests.

The one judgement call worth stating is what the payload *emphasises*. A chart
is more persuasive than a wall of terminal text, so the risk in giving this
project a UI is that it launders placeholder data into something that looks
authoritative. Every candidate therefore carries its provenance tier, its
measured coverage per window, and the wavelength span that was actually
measured -- not as an afterthought but as fields the front end is built around,
so a region where epsilon is *assumed* zero can be drawn differently from one
where it was measured to be zero. Those two look identical on a naive plot and
mean entirely different things.
"""

from __future__ import annotations

import numpy as np

from .feasibility import FeasibilityReport, check_feasibility
from .generate import generate_candidates
from .library import Library, blind_reason
from .score import Evaluation
from .search import placeholder_bias_warning, search_library, search_mixtures
from .spec import TargetSpec, parse_spec
from .spectrum import Chromophore, wavelength_grid

__all__ = [
    "spec_to_dict",
    "feasibility_to_dict",
    "evaluation_to_dict",
    "run_design",
    "PROVENANCE_TIERS",
]

# Plot sampling. 2 nm over the default 250-900 nm range is ~325 points per
# candidate -- enough to show a shoulder, small enough to keep the response
# well under a megabyte for a full result set.
PLOT_STEP_NM = 2.0

# How each data_rank should be presented. The label is what the user reads, so
# it says what the data *is* rather than giving a grade: "no source" is a fact,
# "poor" would be an opinion.
PROVENANCE_TIERS: dict[int, dict[str, str]] = {
    0: {
        "label": "measured absorption curve",
        "tone": "measured",
        "detail": "epsilon(lambda) read from a measured absorption spectrum",
    },
    1: {
        "label": "sourced peak, modelled shape",
        "tone": "sourced",
        "detail": (
            "lambda_max and epsilon from a citable source, but the band "
            "shape is a Gaussian placeholder"
        ),
    },
    2: {
        "label": "excitation spectrum proxy",
        "tone": "proxy",
        "detail": (
            "the curve is an EXCITATION spectrum standing in for absorption; "
            "related but not the same measurement"
        ),
    },
    3: {
        "label": "mixed provenance",
        "tone": "mixed",
        "detail": "some bands sourced, others recalled with no source",
    },
    4: {
        "label": "no citable source",
        "tone": "unsourced",
        "detail": "values recalled rather than looked up; treat as a shortlist",
    },
    5: {
        "label": "no source, placeholder intensity",
        "tone": "unsourced",
        "detail": (
            "no source, and epsilon itself is a class placeholder -- the "
            "band is smooth and narrow because it was invented, which "
            "flatters it against measured rivals"
        ),
    },
}


def _round(value: float, digits: int = 4) -> float:
    """Round for transport, keeping JSON small and diffs stable."""
    if value is None:
        return 0.0
    out = round(float(value), digits)
    # Avoid "-0.0" in the payload.
    return 0.0 if out == 0 else out


def _window_to_dict(win, weight: float = 1.0) -> dict:
    return {
        "kind": win.kind,
        # Carried so the UI can re-aggregate the score itself when the user
        # overrides the concentration. Without the weights it could only
        # recompute the per-window numbers, not the single figure they roll
        # up into, and the two would drift apart on screen.
        "weight": _round(weight, 4),
        "lo_nm": _round(win.lo_nm, 2),
        "hi_nm": _round(win.hi_nm, 2),
        "required": _round(win.required, 4),
        "achieved": _round(win.achieved, 4),
        "satisfaction": _round(win.satisfaction, 4),
        "worst_nm": _round(win.worst_nm, 2),
        "coverage": _round(win.coverage, 4),
        "met": bool(win.met),
        "certified": bool(win.certified),
        "unearned_credit": bool(win.unearned_credit),
        "describe": win.describe(),
    }


def spec_to_dict(spec: TargetSpec) -> dict:
    return {
        "raw_request": spec.raw_request,
        "path_cm": _round(spec.path_cm, 4),
        "max_conc_M": _round(spec.max_conc_M, 8),
        "grid_lo_nm": _round(spec.grid_lo_nm, 2),
        "grid_hi_nm": _round(spec.grid_hi_nm, 2),
        "describe": spec.describe(),
        "warnings": list(spec.warnings),
        "absorb": [
            {
                "lo_nm": _round(w.lo_nm, 2),
                "hi_nm": _round(w.hi_nm, 2),
                "min_od": _round(w.min_od, 4),
                "weight": _round(w.weight, 4),
                "describe": w.describe(),
            }
            for w in spec.absorb
        ],
        "transmit": [
            {
                "lo_nm": _round(w.lo_nm, 2),
                "hi_nm": _round(w.hi_nm, 2),
                "min_transmittance": _round(w.min_transmittance, 4),
                "weight": _round(w.weight, 4),
                "describe": w.describe(),
            }
            for w in spec.transmit
        ],
    }


def feasibility_to_dict(report: FeasibilityReport) -> dict:
    return {
        "impossible": bool(report.impossible),
        "hard": bool(report.hard),
        "describe": report.describe(),
        "issues": [
            {
                "severity": issue.severity,
                "code": issue.code,
                "message": issue.message,
                "suggestion": issue.suggestion,
            }
            for issue in report.issues
        ],
    }


def _measured_spans(result: Evaluation) -> list[list[float]]:
    """Wavelength spans where epsilon rests on measurement, not assumption.

    For a blend this is the *intersection* of its components' ranges, matching
    how coverage is scored: absorbances add, so a single unmeasured component
    leaves the total unknown even where the others were measured.
    """
    members: list[Chromophore] = []
    if result.candidate is not None:
        members = [result.candidate]
    elif result.components:
        members = list(result.components)
    if not members:
        return []
    lo = -np.inf
    hi = np.inf
    for chromo in members:
        if chromo.measured is None:
            return []
        lo = max(lo, chromo.measured.lo_nm)
        hi = min(hi, chromo.measured.hi_nm)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return []
    return [[_round(lo, 2), _round(hi, 2)]]


def _absorbance_curve(
    result: Evaluation, grid: np.ndarray
) -> np.ndarray | None:
    """Absorbance of this candidate or blend at its optimised loading."""
    if result.candidate is not None:
        return result.candidate.absorbance(grid, result.conc_M, result.path_cm)
    if not result.components:
        return None
    ratios = result.ratios or [1.0] * len(result.components)
    total = sum(ratios) or 1.0
    acc = np.zeros_like(grid)
    for chromo, ratio in zip(result.components, ratios):
        acc = acc + chromo.epsilon(grid) * (ratio / total)
    return acc * result.conc_M * result.path_cm


def _provenance_for(result: Evaluation) -> dict:
    """Provenance of a candidate, or the weakest link of a blend.

    A blend is only as trustworthy as its worst component, so the tier
    reported is the maximum data_rank among them. Averaging would let one
    measured dye disguise an invented partner.
    """
    members: list[Chromophore] = []
    if result.candidate is not None:
        members = [result.candidate]
    elif result.components:
        members = list(result.components)
    if not members:
        return dict(PROVENANCE_TIERS[5], rank=5, citation="")

    worst = max(members, key=lambda c: c.data_rank)
    tier = PROVENANCE_TIERS.get(worst.data_rank, PROVENANCE_TIERS[5])
    citations = []
    for chromo in members:
        if chromo.citation and chromo.citation not in citations:
            citations.append(chromo.citation)
    return {
        **tier,
        "rank": worst.data_rank,
        "citation": "; ".join(citations),
        "limiting_component": worst.name if len(members) > 1 else "",
    }


def _verdict(result: Evaluation) -> dict:
    """Separate what the model predicts from what the data supports."""
    if not result.all_met:
        return {"label": "does not meet spec", "tone": "partial"}
    if result.certified:
        return {"label": "CERTIFIED", "tone": "certified"}
    return {
        "label": f"UNVERIFIED ({100 * result.evidence:.0f}% measured)",
        "tone": "unverified",
    }


def evaluation_to_dict(
    result: Evaluation,
    spec: TargetSpec,
    include_curve: bool = True,
) -> dict:
    payload = {
        "name": result.name,
        "score": _round(result.score, 4),
        "conc_M": _round(result.conc_M, 10),
        "path_cm": _round(result.path_cm, 4),
        "all_met": bool(result.all_met),
        "certified": bool(result.certified),
        "evidence": _round(result.evidence, 4),
        "verdict": _verdict(result),
        "provenance": _provenance_for(result),
        "windows": [
            _window_to_dict(w, wt)
            for w, wt in zip(
                result.windows,
                result.weights or [1.0] * len(result.windows),
            )
        ],
        "max_conc_M": _round(spec.max_conc_M, 10),
        "notes": list(result.notes),
        "measured_spans": _measured_spans(result),
        "is_mixture": result.candidate is None and bool(result.components),
        "components": [c.name for c in result.components],
    }

    chromo = result.candidate
    if chromo is not None:
        payload["molecule"] = {
            "smiles": chromo.smiles,
            "cas": chromo.cas,
            "mol_class": chromo.mol_class,
            "solvent": chromo.solvent,
            "lambda_max_nm": _round(chromo.lambda_max_nm, 2),
            "epsilon_max": _round(chromo.epsilon_max, 1),
            "doi": chromo.doi,
            "source_url": chromo.source_url,
            "notes": chromo.notes,
            "has_measured_curve": bool(chromo.has_measured_curve),
        }

    if include_curve:
        grid = wavelength_grid(spec.grid_lo_nm, spec.grid_hi_nm, PLOT_STEP_NM)
        absorbance = _absorbance_curve(result, grid)
        if absorbance is not None:
            transmittance = np.power(10.0, -absorbance)
            payload["curve"] = {
                "wavelength_nm": [_round(x, 1) for x in grid.tolist()],
                "absorbance": [_round(x, 4) for x in absorbance.tolist()],
                "transmittance": [
                    _round(x, 5) for x in transmittance.tolist()
                ],
            }

    return payload


def run_design(
    request: str,
    path_cm: float | None = None,
    top_k: int = 5,
    top_k_mixtures: int = 3,
    sourced_only: bool = False,
    force: bool = False,
    generate: bool = False,
    generate_threshold: float = 0.999,
    library: Library | None = None,
) -> dict:
    """Run the full design pipeline and return a JSON-able payload.

    Mirrors ``prop2mol design`` exactly, including its refusal: an impossible
    spec returns ``stopped: True`` with no ranking, because a ranked list for a
    spec no molecule can satisfy is worse than no list at all.
    """
    spec = parse_spec(request, path_cm=path_cm)
    report = check_feasibility(spec)

    out: dict = {
        "spec": spec_to_dict(spec),
        "feasibility": feasibility_to_dict(report),
        "stopped": False,
        "stop_kind": None,
        "candidates": [],
        "mixtures": [],
        "designs": [],
        "bias_warning": None,
        "searched": 0,
        "sourced_only": bool(sourced_only),
    }

    if report.impossible and not force:
        out["stopped"] = True
        out["stop_kind"] = "impossible"
        out["stop_reason"] = (
            "No molecule can meet this spec, so no ranking is shown -- a "
            "least-bad list would read as an answer. Adjust the spec, or "
            "re-run allowing physically impossible specs to see the closest "
            "options anyway."
        )
        return out

    if library is None:
        library = Library.load()

    blind = library.blind_windows(spec)
    if blind and not force:
        out["stopped"] = True
        out["stop_kind"] = "no_data"
        out["stop_reason"] = blind_reason(blind, library)
        return out

    max_rank = 2 if sourced_only else None
    pool = [c for c in library if max_rank is None or c.data_rank <= max_rank]
    out["searched"] = len(pool)

    hits = search_library(
        spec, library, top_k=top_k, max_data_rank=max_rank
    )
    out["candidates"] = [evaluation_to_dict(h, spec) for h in hits]
    out["bias_warning"] = placeholder_bias_warning(hits)

    best = hits[0].score if hits else 0.0

    if not hits or not hits[0].all_met:
        blends = search_mixtures(
            spec, library, top_k=top_k_mixtures, max_data_rank=max_rank
        )
        out["mixtures"] = [evaluation_to_dict(b, spec) for b in blends]
        if blends:
            best = max(best, blends[0].score)

    if generate or best < generate_threshold:
        designs = generate_candidates(spec, top_k=top_k)
        out["designs"] = [
            {
                "label": d.design.label if d.design else d.nominal.name,
                "score": _round(d.score, 4),
                "nominal_score": _round(d.nominal.score, 4),
                "worst_case_score": _round(d.worst_case.score, 4),
                "shift_nm": _round(d.shift_nm, 2),
                "fragile": bool(d.fragile),
                "describe": d.describe(),
                "mol_class": d.design.mol_class if d.design else "",
                "smiles_sketch": d.design.smiles_sketch if d.design else "",
                "rationale": d.design.rationale if d.design else "",
                "risks": list(d.risks),
                "lambda_max_nm": _round(
                    d.design.prediction.lambda_max_nm, 2
                )
                if d.design
                else 0.0,
                "uncertainty_nm": _round(d.design.uncertainty_nm, 2)
                if d.design
                else 0.0,
            }
            for d in designs
        ]

    return out
