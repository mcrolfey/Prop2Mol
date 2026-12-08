"""Structure -> absorption maximum. The uncertain half of the pipeline.

This module is where a production Prop2Mol would call a trained model or a
TD-DFT job. The prototype instead implements three *real, citable* empirical
rules plus one two-point fit, each with a declared domain of validity and an
error bar. The point is the interface, not the accuracy: every predictor
returns a :class:`Prediction` carrying its uncertainty and provenance, and
**refuses out-of-domain input instead of extrapolating**.

That refusal is the part worth keeping. The failure mode of a generative
materials tool is a model that answers confidently everywhere, including for
structures nothing in its training set resembles. A predictor that says "this
is outside my domain" is what makes a candidate list trustworthy.

Rules implemented
-----------------
``woodward_fieser_diene``, ``woodward_fieser_enone``
    The Woodward-Fieser rules: additive substituent increments on a base
    value, standard in organic spectroscopy teaching and good to roughly
    +/- 5-10 nm inside their domain (simple dienes and alpha,beta-unsaturated
    carbonyls). They do not transfer to dyes, and the code enforces that.

``cyanine_chain``
    The empirical cyanine rule: each extra vinylene unit in a symmetric
    cyanine red-shifts lambda_max by roughly 100 nm. Holds well from about
    n = 1 to 4, then breaks down as the chain starts to localise
    (the symmetry-breaking / Peierls-like distortion limit).

``oligomer_fit``
    A two-parameter ``E(n) = E_inf + k/n`` fit in energy space, calibrated on
    exactly two library points for oligothiophenes. Two points means no
    residual and no real validation -- it is included to show the shape of the
    conjugation-length trend, with an error bar wide enough to say so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .library import CLASS_EPSILON, CLASS_FWHM_CM1
from .spectrum import Band, Chromophore

__all__ = [
    "Prediction",
    "OutOfDomain",
    "woodward_fieser_diene",
    "woodward_fieser_enone",
    "cyanine_chain",
    "oligomer_fit",
    "to_chromophore",
    "DIENE_INCREMENTS",
    "ENONE_INCREMENTS",
]


class OutOfDomain(ValueError):
    """Raised when a predictor is asked for something it cannot support."""


@dataclass
class Prediction:
    """A predicted absorption maximum, with its uncertainty and basis."""

    lambda_max_nm: float
    uncertainty_nm: float
    method: str
    provenance: str  # "woodward_fieser" | "empirical_rule" | "fitted" | ...
    terms: list[str] = field(default_factory=list)
    domain_notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        head = (
            f"{self.lambda_max_nm:.0f} +/- {self.uncertainty_nm:.0f} nm "
            f"({self.method}, {self.provenance})"
        )
        lines = [head]
        if self.terms:
            lines.append("  terms: " + " ".join(self.terms))
        for note in self.domain_notes:
            lines.append(f"  caveat: {note}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Woodward-Fieser: dienes
# --------------------------------------------------------------------------

# Base values and increments in nm. Textbook Woodward-Fieser values.
DIENE_BASE = {
    "heteroannular": 214.0,  # acyclic or two-ring (transoid) diene
    "homoannular": 253.0,  # both double bonds in one ring (cisoid)
    "acyclic": 217.0,  # butadiene itself
}

DIENE_INCREMENTS = {
    "alkyl": 5.0,  # alkyl group or ring residue
    "exocyclic_double_bond": 5.0,
    "extended_conjugation": 30.0,  # each further conjugated C=C
    "OAc": 0.0,
    "OR": 6.0,
    "SR": 30.0,
    "Cl": 5.0,
    "Br": 5.0,
    "NR2": 60.0,
}


def woodward_fieser_diene(
    base: str = "acyclic", substituents: dict[str, int] | None = None
) -> Prediction:
    """Woodward-Fieser estimate for a conjugated diene.

    Parameters
    ----------
    base:
        ``"acyclic"``, ``"heteroannular"`` or ``"homoannular"``.
    substituents:
        Counts keyed by :data:`DIENE_INCREMENTS`, e.g.
        ``{"alkyl": 3, "extended_conjugation": 1}``.
    """
    if base not in DIENE_BASE:
        raise OutOfDomain(
            f"unknown diene base {base!r}; expected one of "
            f"{sorted(DIENE_BASE)}"
        )
    substituents = substituents or {}
    unknown = set(substituents) - set(DIENE_INCREMENTS)
    if unknown:
        raise OutOfDomain(
            f"no Woodward-Fieser increment for {sorted(unknown)}. The rules "
            "cover a fixed substituent set; anything else needs a real "
            "calculation."
        )

    lam = DIENE_BASE[base]
    terms = [f"base({base})={lam:.0f}"]
    extended = substituents.get("extended_conjugation", 0)
    for key, count in substituents.items():
        if count < 0:
            raise OutOfDomain(f"negative count for {key!r}")
        delta = DIENE_INCREMENTS[key] * count
        lam += delta
        if count:
            terms.append(f"{count}x{key}={delta:+.0f}")

    notes = [
        "Woodward-Fieser rules apply to simple conjugated dienes; they do not "
        "transfer to aromatic or dye chromophores."
    ]
    uncertainty = 8.0
    if extended > 2:
        uncertainty = 25.0
        notes.append(
            f"{extended} extended-conjugation increments: beyond about two "
            "the additive rules degrade, since long polyenes saturate rather "
            "than shifting linearly."
        )
    if lam > 400.0:
        notes.append(
            f"predicted {lam:.0f} nm is far outside the range the rules were "
            "built on (roughly 215-320 nm); treat as a trend, not a value."
        )
        uncertainty = max(uncertainty, 40.0)

    return Prediction(
        lambda_max_nm=lam,
        uncertainty_nm=uncertainty,
        method="Woodward-Fieser diene",
        provenance="woodward_fieser",
        terms=terms,
        domain_notes=notes,
    )


# --------------------------------------------------------------------------
# Woodward-Fieser: enones
# --------------------------------------------------------------------------

ENONE_BASE = {
    "acyclic_ketone": 215.0,
    "six_ring_ketone": 215.0,
    "five_ring_ketone": 202.0,
    "aldehyde": 210.0,
    "acid_or_ester": 195.0,
}

ENONE_INCREMENTS = {
    "alpha_alkyl": 10.0,
    "beta_alkyl": 12.0,
    "gamma_or_higher_alkyl": 18.0,
    "extended_conjugation": 30.0,
    "homodiene_component": 39.0,
    "exocyclic_double_bond": 5.0,
    "alpha_OH": 35.0,
    "beta_OH": 30.0,
    "beta_OR": 30.0,
    "alpha_Cl": 15.0,
    "beta_Cl": 12.0,
    "beta_NR2": 95.0,
}


def woodward_fieser_enone(
    base: str = "six_ring_ketone", substituents: dict[str, int] | None = None
) -> Prediction:
    """Woodward-Fieser estimate for an alpha,beta-unsaturated carbonyl."""
    if base not in ENONE_BASE:
        raise OutOfDomain(
            f"unknown enone base {base!r}; expected one of {sorted(ENONE_BASE)}"
        )
    substituents = substituents or {}
    unknown = set(substituents) - set(ENONE_INCREMENTS)
    if unknown:
        raise OutOfDomain(f"no enone increment for {sorted(unknown)}")

    lam = ENONE_BASE[base]
    terms = [f"base({base})={lam:.0f}"]
    for key, count in substituents.items():
        if count < 0:
            raise OutOfDomain(f"negative count for {key!r}")
        delta = ENONE_INCREMENTS[key] * count
        lam += delta
        if count:
            terms.append(f"{count}x{key}={delta:+.0f}")

    notes = [
        "Values are for ethanol; Woodward-Fieser enone predictions need a "
        "solvent correction (roughly +11 nm for water, -11 nm for hexane)."
    ]
    uncertainty = 10.0
    if lam > 400.0:
        uncertainty = 40.0
        notes.append("well outside the calibration range of the rules.")

    return Prediction(
        lambda_max_nm=lam,
        uncertainty_nm=uncertainty,
        method="Woodward-Fieser enone",
        provenance="woodward_fieser",
        terms=terms,
        domain_notes=notes,
    )


# --------------------------------------------------------------------------
# Cyanine chain rule
# --------------------------------------------------------------------------

# Symmetric streptocyanine R2N-(CH=CH)n-CH=NR2+ anchor, nm.
CYANINE_BASE_NM = 313.0
CYANINE_PER_VINYLENE_NM = 100.0
CYANINE_MAX_N = 4


def cyanine_chain(n_vinylene: int, terminal: str = "dimethylamino") -> Prediction:
    """Empirical cyanine rule: ~100 nm red shift per vinylene unit.

    Domain: symmetric cyanines, ``n_vinylene`` from 1 to about 4. Beyond that
    the chain undergoes symmetry breaking and the linear rule fails, so this
    refuses rather than predicting a 1200 nm dye that does not exist.
    """
    if n_vinylene < 1:
        raise OutOfDomain("cyanine chain rule needs at least one vinylene unit")
    if n_vinylene > CYANINE_MAX_N:
        raise OutOfDomain(
            f"n={n_vinylene} is outside the rule's domain (n <= "
            f"{CYANINE_MAX_N}). Long cyanines localise their charge and the "
            "linear shift breaks down, so extrapolating here would invent a "
            "dye that does not exist."
        )

    lam = CYANINE_BASE_NM + CYANINE_PER_VINYLENE_NM * n_vinylene
    uncertainty = 15.0 + 10.0 * max(0, n_vinylene - 2)
    notes = [
        "Terminal heterocycle and counterion shift this by tens of nm; "
        "the rule gives the chain-length trend, not a specific dye.",
        "Long cyanines aggregate strongly in water, which splits the band "
        "into H- and J-aggregate features the model does not represent.",
    ]
    # Simple streptocyanine SMILES for the symmetric dimethylamino series.
    smiles = None
    if terminal == "dimethylamino":
        smiles = "CN(C)" + ("C=C" * n_vinylene) + "C=[N+](C)C"

    return Prediction(
        lambda_max_nm=lam,
        uncertainty_nm=uncertainty,
        method=f"cyanine chain rule (n={n_vinylene})",
        provenance="empirical_rule",
        terms=[
            f"base={CYANINE_BASE_NM:.0f}",
            f"{n_vinylene}x vinylene={CYANINE_PER_VINYLENE_NM * n_vinylene:+.0f}",
        ],
        domain_notes=notes + ([f"SMILES sketch: {smiles}"] if smiles else []),
    )


# --------------------------------------------------------------------------
# Conjugation-length fit
# --------------------------------------------------------------------------

# Calibrated on exactly two points from the seed library: terthiophene
# (n=3, 354 nm) and sexithiophene (n=6, 435 nm), fitted as E = E_inf + k/n
# in wavenumbers. Two points, two parameters: zero degrees of freedom, so
# this has not been validated at all. The wide error bar says so.
_OLIGOMER_FITS = {
    "oligothiophene": {"E_inf_cm1": 17729.0, "k_cm1": 31560.0, "n_min": 2, "n_max": 8},
}


def oligomer_fit(family: str, n_units: int) -> Prediction:
    """Conjugation-length extrapolation for a linear oligomer family."""
    if family not in _OLIGOMER_FITS:
        raise OutOfDomain(
            f"no fit for family {family!r}; have {sorted(_OLIGOMER_FITS)}"
        )
    fit = _OLIGOMER_FITS[family]
    if not fit["n_min"] <= n_units <= fit["n_max"]:
        raise OutOfDomain(
            f"n={n_units} outside the fitted range "
            f"{fit['n_min']}-{fit['n_max']} for {family}"
        )
    energy = fit["E_inf_cm1"] + fit["k_cm1"] / n_units
    lam = 1.0e7 / energy
    return Prediction(
        lambda_max_nm=lam,
        uncertainty_nm=35.0,
        method=f"{family} 1/n fit (n={n_units})",
        provenance="fitted_two_points",
        terms=[
            f"E_inf={fit['E_inf_cm1']:.0f}cm-1",
            f"k/n={fit['k_cm1'] / n_units:.0f}cm-1",
        ],
        domain_notes=[
            "Fitted on two library points with two parameters: no residual, "
            "no validation. Shows the trend only.",
            "Film and solution values differ substantially for oligomers; "
            "solid-state packing red-shifts and broadens the band.",
        ],
    )


# --------------------------------------------------------------------------
# Prediction -> Chromophore
# --------------------------------------------------------------------------


def to_chromophore(
    prediction: Prediction,
    name: str,
    mol_class: str = "unknown",
    epsilon_max: float | None = None,
    fwhm_cm1: float | None = None,
    smiles: str | None = None,
) -> Chromophore:
    """Wrap a prediction as a scoreable :class:`Chromophore`.

    Intensity and width are **not predicted** by any rule here -- they come
    from class placeholders. That is recorded in ``extra["estimated_fields"]``
    so scoring can flag it, because a candidate's rank depends on eps just as
    much as on lambda_max.
    """
    estimated: list[str] = []
    if epsilon_max is None:
        epsilon_max = CLASS_EPSILON.get(mol_class, CLASS_EPSILON["unknown"])
        estimated.append("epsilon_max")
    if fwhm_cm1 is None:
        fwhm_cm1 = CLASS_FWHM_CM1.get(mol_class, CLASS_FWHM_CM1["unknown"])
        estimated.append("fwhm_cm1")

    return Chromophore(
        name=name,
        bands=[
            Band(
                lambda_max_nm=prediction.lambda_max_nm,
                epsilon_max=epsilon_max,
                fwhm_cm1=fwhm_cm1,
                label="predicted S0-S1",
            )
        ],
        smiles=smiles,
        mol_class=mol_class,
        provenance=f"predicted:{prediction.provenance}",
        verified=False,
        notes="; ".join([prediction.method] + prediction.domain_notes),
        extra={
            "estimated_fields": estimated,
            "lambda_uncertainty_nm": prediction.uncertainty_nm,
            "prediction": prediction,
        },
    )
