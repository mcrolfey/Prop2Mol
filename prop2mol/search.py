"""Search the known library, then search blends of it.

Retrieval before generation, always. Proposing a new molecule when a
catalogue dye already does the job is the expensive wrong answer, so
:func:`search_library` runs first and :func:`search_mixtures` covers the wide
block windows no single band can reach.
"""

from __future__ import annotations

from itertools import combinations

from .library import Library
from .score import Evaluation, evaluate, evaluate_mixture
from .spec import TargetSpec
from .spectrum import Chromophore

__all__ = ["search_library", "search_mixtures", "placeholder_bias_warning"]

# data_rank at or above this means the spectrum is recalled, not sourced.
UNSOURCED_RANK = 4


def placeholder_bias_warning(hits: list[Evaluation]) -> str | None:
    """Warn when placeholder-data candidates outrank measured ones.

    A real spectrum's shoulders and tails cost it points that an invented
    Gaussian never pays. So when the leaders rest on recalled data and a
    measured candidate sits below them, the ordering may be an artefact of
    data quality rather than chemistry -- and the user needs telling.
    """
    if not hits:
        return None
    leaders = [
        h
        for h in hits
        if h.candidate is not None and h.candidate.data_rank >= UNSOURCED_RANK
    ]
    measured_below = [
        h
        for h in hits
        if h.candidate is not None and h.candidate.data_rank <= 2
    ]
    if not leaders or not measured_below:
        return None
    best_unsourced = min(
        leaders, key=lambda h: hits.index(h)
    )
    best_measured = min(measured_below, key=lambda h: hits.index(h))
    if hits.index(best_unsourced) >= hits.index(best_measured):
        return None
    return (
        f"RANKING BIAS: '{best_unsourced.name}' outranks the best measured\n"
        f"  candidate '{best_measured.name}' "
        f"({best_unsourced.score:.3f} vs {best_measured.score:.3f}), but its\n"
        f"  band shape is a placeholder. Real spectra have shoulders and tails\n"
        f"  that leak into pass windows; invented Gaussians do not, so they\n"
        f"  score better for free. Re-run with --sourced-only to compare only\n"
        f"  measured spectra."
    )


def search_library(
    spec: TargetSpec,
    library: Library | list[Chromophore] | None = None,
    top_k: int = 10,
    step_nm: float = 1.0,
    max_data_rank: int | None = None,
) -> list[Evaluation]:
    """Rank every known chromophore against the spec, best first.

    ``max_data_rank`` filters by data quality before ranking (see
    :attr:`~prop2mol.spectrum.Chromophore.data_rank`). Use it to compare like
    with like, because **measured data makes a candidate look worse**: a real
    spectrum has shoulders and tails that leak into pass windows, while a
    placeholder Gaussian is smooth and narrow and leaks nothing. Ranking
    measured and invented spectra in one list is therefore biased *toward the
    invented ones*. ``max_data_rank=2`` keeps only sourced spectra.
    """
    if library is None:
        library = Library.load()
    candidates = list(library)
    if max_data_rank is not None:
        candidates = [c for c in candidates if c.data_rank <= max_data_rank]
    results = [evaluate(c, spec, step_nm=step_nm) for c in candidates]
    # Ranking key, in order:
    #   1. score -- how well it meets the spec;
    #   2. evidence -- at equal score, prefer the candidate whose windows were
    #      actually measured. A pass window outside a curve's range scores as
    #      perfect transparency, so without this a narrow measurement range is
    #      rewarded for the gap in its own data;
    #   3. data_rank -- at equal score and evidence, a measured spectrum beats
    #      a recalled one. A candidate whose epsilon AND band width are both
    #      placeholders gets a smooth, narrow, flattering band, so invented
    #      data must never win a tie;
    #   4. concentration -- less dye means less aggregation risk and cost.
    results.sort(
        key=lambda e: (
            -e.score,
            -e.evidence,
            e.candidate.data_rank if e.candidate is not None else 9,
            e.conc_M,
            e.name,
        )
    )
    return results[:top_k]


def search_mixtures(
    spec: TargetSpec,
    library: Library | list[Chromophore] | None = None,
    max_components: int = 2,
    top_k: int = 5,
    prefilter: int = 18,
    step_nm: float = 1.0,
    max_data_rank: int | None = None,
) -> list[Evaluation]:
    """Rank blends of library dyes against the spec.

    Combinatorics are controlled by prefiltering on single-dye performance:
    only the ``prefilter`` best individual absorbers enter the pairing. That is
    a greedy approximation -- it can miss a pair of individually mediocre dyes
    that complement each other perfectly -- and a production version would
    instead optimise per-component concentrations over the full set.
    """
    if library is None:
        library = Library.load()
    if max_components < 2:
        raise ValueError("max_components must be at least 2")

    singles = search_library(
        spec,
        library,
        top_k=prefilter,
        step_nm=step_nm,
        max_data_rank=max_data_rank,
    )
    pool = [e.candidate for e in singles if e.candidate is not None]

    results: list[Evaluation] = []
    for size in range(2, max_components + 1):
        for combo in combinations(pool, size):
            results.append(evaluate_mixture(list(combo), spec, step_nm=step_nm))
    results.sort(key=lambda e: (-e.score, e.name))
    return results[:top_k]
