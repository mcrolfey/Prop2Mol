"""Prop2Mol -- inverse design of optical materials, prototype.

Pipeline: a plain-language request becomes an auditable spec, the spec is
checked against physical bounds, the known library is searched, blends are
searched, and only then are new candidates proposed -- each carrying its
provenance and error bar.

    from prop2mol import parse_spec, check_feasibility, search_library

    spec = parse_spec("absorb 520-545 nm to OD 4, transmit above 600 nm "
                      "at 80%, 2 mm thick")
    print(spec.describe())
    print(check_feasibility(spec).describe())
    for hit in search_library(spec, top_k=5):
        print(hit.describe())

Nothing in this package is validated against experiment. See the README for
what is real physics, what is a textbook rule, and what is a placeholder.
"""

from .feasibility import FeasibilityReport, check_feasibility
from .generate import evaluate_robust, generate_candidates
from .library import Library, load_library
from .score import Evaluation, evaluate, evaluate_mixture
from .search import search_library, search_mixtures
from .spec import AbsorbWindow, TargetSpec, TransmitWindow, parse_spec
from .spectrum import Band, Chromophore, MeasuredSpectrum, wavelength_grid

__version__ = "0.1.0"

__all__ = [
    "Band",
    "Chromophore",
    "MeasuredSpectrum",
    "wavelength_grid",
    "Library",
    "load_library",
    "AbsorbWindow",
    "TransmitWindow",
    "TargetSpec",
    "parse_spec",
    "check_feasibility",
    "FeasibilityReport",
    "evaluate",
    "evaluate_mixture",
    "Evaluation",
    "search_library",
    "search_mixtures",
    "generate_candidates",
    "evaluate_robust",
    "__version__",
]
