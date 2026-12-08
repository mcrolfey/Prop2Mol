"""Propose new candidates when the library has nothing good enough.

What this module produces are **design hypotheses**, not molecules. Each one
is a chromophore family plus a substitution pattern whose absorption maximum
an empirical rule predicts. It is deliberately not dressed up as a finished
structure, because the gap between "a rule says this family absorbs near
610 nm" and "here is a molecule you can make that does" is where an inverse
design tool either earns trust or loses it.

Two things here matter more than the enumeration itself:

:func:`evaluate_robust`
    Scores a candidate at its predicted lambda_max **and at the edges of its
    uncertainty**, reporting the worst case. A candidate that only works if
    the prediction is exactly right is not a real candidate. For narrow pass
    windows this routinely demotes the naive top hit, which is the correct
    behaviour and the reason to carry error bars through scoring at all.

:func:`design_risk_notes`
    States plainly what has not been checked -- synthesis, stability,
    photobleaching, toxicity, aggregation. In a production system these become
    real filters (retrosynthesis search, a photostability model, tox
    screening). Here they are named rather than silently omitted, so nobody
    mistakes a shortlist for a recommendation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

from .predict import (
    OutOfDomain,
    Prediction,
    cyanine_chain,
    oligomer_fit,
    to_chromophore,
    woodward_fieser_diene,
    woodward_fieser_enone,
)
from .score import Evaluation, evaluate
from .spec import TargetSpec
from .spectrum import Chromophore

__all__ = [
    "DesignHypothesis",
    "enumerate_designs",
    "evaluate_robust",
    "generate_candidates",
    "design_risk_notes",
]


@dataclass
class DesignHypothesis:
    """A proposed chromophore family and substitution pattern."""

    label: str
    chromophore: Chromophore
    prediction: Prediction
    mol_class: str
    smiles_sketch: str | None = None
    rationale: str = ""

    @property
    def uncertainty_nm(self) -> float:
        return self.prediction.uncertainty_nm


def _diene_patterns() -> list[tuple[str, dict[str, int]]]:
    out: list[tuple[str, dict[str, int]]] = []
    for base, alkyl, extended, auxochrome in product(
        ("acyclic", "heteroannular", "homoannular"),
        (0, 2, 4),
        (0, 1, 2),
        (None, "OR", "SR", "NR2"),
    ):
        subs: dict[str, int] = {}
        if alkyl:
            subs["alkyl"] = alkyl
        if extended:
            subs["extended_conjugation"] = extended
        if auxochrome:
            subs[auxochrome] = 1
        label_bits = [base]
        if alkyl:
            label_bits.append(f"{alkyl}x alkyl")
        if extended:
            label_bits.append(f"+{extended} C=C")
        if auxochrome:
            label_bits.append(auxochrome)
        out.append((f"diene[{', '.join(label_bits)}]", subs))
    return out


def _enone_patterns() -> list[tuple[str, dict[str, int]]]:
    out: list[tuple[str, dict[str, int]]] = []
    for base, extended, donor in product(
        ("six_ring_ketone", "acyclic_ketone", "aldehyde"),
        (0, 1, 2),
        (None, "beta_OR", "beta_NR2"),
    ):
        subs: dict[str, int] = {}
        if extended:
            subs["extended_conjugation"] = extended
        if donor:
            subs[donor] = 1
        label_bits = [base]
        if extended:
            label_bits.append(f"+{extended} C=C")
        if donor:
            label_bits.append(donor)
        out.append((f"enone[{', '.join(label_bits)}]", subs))
    return out


def enumerate_designs() -> list[DesignHypothesis]:
    """Enumerate every in-domain design hypothesis the predictors support.

    Out-of-domain combinations are dropped, not clamped. The predictors raise
    :class:`~prop2mol.predict.OutOfDomain` and those candidates simply never
    enter the list.
    """
    designs: list[DesignHypothesis] = []

    # Cyanines: the workhorse family for visible and NIR absorption.
    for n in range(1, 6):
        try:
            pred = cyanine_chain(n)
        except OutOfDomain:
            continue
        smiles = None
        for note in pred.domain_notes:
            if note.startswith("SMILES sketch: "):
                smiles = note.removeprefix("SMILES sketch: ")
        label = f"symmetric streptocyanine, n={n} vinylene"
        designs.append(
            DesignHypothesis(
                label=label,
                chromophore=to_chromophore(
                    pred, label, mol_class="cyanine", smiles=smiles
                ),
                prediction=pred,
                mol_class="cyanine",
                smiles_sketch=smiles,
                rationale=(
                    "Cyanines give the strongest, narrowest visible/NIR bands "
                    "available from organics, and chain length tunes the "
                    "maximum almost linearly."
                ),
            )
        )

    # Oligothiophenes: conjugation-length tuning in a stable backbone.
    for n in range(2, 9):
        try:
            pred = oligomer_fit("oligothiophene", n)
        except OutOfDomain:
            continue
        label = f"oligothiophene, n={n}"
        designs.append(
            DesignHypothesis(
                label=label,
                chromophore=to_chromophore(
                    pred, label, mol_class="oligothiophene"
                ),
                prediction=pred,
                mol_class="oligothiophene",
                rationale=(
                    "Thiophene oligomers are photochemically robust and "
                    "processable; the band shifts smoothly with chain length."
                ),
            )
        )

    # Dienes and enones: in-domain for the Woodward-Fieser rules, which means
    # these land in the UV. Included because a UV-blocking spec is a real ask.
    for label, subs in _diene_patterns():
        try:
            pred = woodward_fieser_diene(
                base=label.split("[")[1].split(",")[0].strip("] "), substituents=subs
            )
        except (OutOfDomain, IndexError):
            continue
        designs.append(
            DesignHypothesis(
                label=label,
                chromophore=to_chromophore(pred, label, mol_class="polyene"),
                prediction=pred,
                mol_class="polyene",
                rationale="Additive Woodward-Fieser increments on a diene core.",
            )
        )

    for label, subs in _enone_patterns():
        base = label.split("[")[1].split(",")[0].strip("] ")
        try:
            pred = woodward_fieser_enone(base=base, substituents=subs)
        except (OutOfDomain, IndexError):
            continue
        designs.append(
            DesignHypothesis(
                label=label,
                chromophore=to_chromophore(pred, label, mol_class="ketone"),
                prediction=pred,
                mol_class="ketone",
                rationale=(
                    "Enone cores with donor substituents, the classic route "
                    "to a tuned UV absorber."
                ),
            )
        )

    return designs


@dataclass
class RobustEvaluation:
    """A candidate's score at its prediction and across its error bar."""

    nominal: Evaluation
    worst_case: Evaluation
    shift_nm: float
    design: DesignHypothesis | None = None
    risks: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Worst-case score. This is what candidates are ranked on."""
        return self.worst_case.score

    @property
    def fragile(self) -> bool:
        """True when the error bar costs most of the nominal performance."""
        return self.nominal.score > 0.25 and self.worst_case.score < 0.5 * (
            self.nominal.score
        )

    def describe(self) -> str:
        lines = [
            f"{self.nominal.name}",
            f"  score {self.worst_case.score:.3f} worst-case "
            f"({self.nominal.score:.3f} if the prediction is exact, "
            f"+/-{self.shift_nm:.0f} nm)",
            f"  loading {self.nominal.conc_M:.3g} M over "
            f"{10 * self.nominal.path_cm:g} mm",
        ]
        for win in self.nominal.windows:
            lines.append("  " + win.describe())
        if self.fragile:
            lines.append(
                "  ! fragile: performance depends on the predicted "
                "lambda_max being nearly exact"
            )
        for risk in self.risks:
            lines.append(f"  unchecked: {risk}")
        return "\n".join(lines)


def evaluate_robust(
    candidate: Chromophore,
    spec: TargetSpec,
    shift_nm: float | None = None,
    step_nm: float = 1.0,
) -> RobustEvaluation:
    """Score a candidate at its prediction and at both edges of its error bar.

    The reported score is the **worst** of the three. A predicted lambda_max
    carries real uncertainty, and a candidate whose pass window only stays
    open if the prediction is exact would fail in the lab.
    """
    if shift_nm is None:
        shift_nm = float(candidate.extra.get("lambda_uncertainty_nm") or 0.0)

    nominal = evaluate(candidate, spec, step_nm=step_nm)
    worst = nominal

    if shift_nm > 0:
        for delta in (-shift_nm, shift_nm):
            shifted = Chromophore(
                name=candidate.name,
                bands=[b.shifted(delta) for b in candidate.bands],
                smiles=candidate.smiles,
                mol_class=candidate.mol_class,
                solvent=candidate.solvent,
                provenance=candidate.provenance,
                doi=candidate.doi,
                source_ref=candidate.source_ref,
                verified=candidate.verified,
                notes=candidate.notes,
                # A measured curve must shift too, or the robustness check
                # would silently fall back to the Gaussian placeholders.
                measured=(
                    candidate.measured.shifted(delta)
                    if candidate.measured is not None
                    else None
                ),
                extra=candidate.extra,
            )
            trial = evaluate(shifted, spec, step_nm=step_nm)
            if trial.score < worst.score:
                worst = trial

    return RobustEvaluation(
        nominal=nominal,
        worst_case=worst,
        shift_nm=shift_nm,
        risks=design_risk_notes(candidate),
    )


def design_risk_notes(candidate: Chromophore) -> list[str]:
    """What this prototype has not checked about a candidate.

    Named explicitly rather than omitted. Each line is a filter a production
    system would actually run.
    """
    notes = [
        "synthesisability -- no retrosynthesis search was run, so there is no "
        "evidence this can be made (a real version would call AiZynthFinder "
        "or ASKCOS)",
        "photostability -- strong visible absorbers bleach under the very "
        "light they are meant to block",
        "solubility and aggregation at the loading proposed, which can split "
        "or shift the band entirely",
        "toxicity and regulatory status",
    ]
    if candidate.mol_class == "cyanine":
        notes.append(
            "cyanine-specific: counterion and terminal heterocycle shift "
            "lambda_max by tens of nm, which the chain rule does not capture; "
            "cyanines are also among the least photostable dye classes"
        )
    if candidate.mol_class == "oligothiophene":
        notes.append(
            "oligothiophene-specific: solid-state packing red-shifts and "
            "broadens the band relative to the solution fit used here"
        )
    return notes


def generate_candidates(
    spec: TargetSpec, top_k: int = 10, step_nm: float = 1.0
) -> list[RobustEvaluation]:
    """Enumerate design hypotheses and rank them by worst-case score."""
    results: list[RobustEvaluation] = []
    for design in enumerate_designs():
        robust = evaluate_robust(design.chromophore, spec, step_nm=step_nm)
        robust.design = design
        results.append(robust)
    results.sort(key=lambda r: (-r.score, -r.nominal.score, r.nominal.name))
    return results[:top_k]
