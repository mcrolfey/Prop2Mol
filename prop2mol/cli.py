"""Command-line interface.

    python -m prop2mol design "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%, 2 mm thick"
    python -m prop2mol serve
    python -m prop2mol library
    python -m prop2mol spectrum "rhodamine 6G" --conc 1e-5
    python -m prop2mol rules
"""

from __future__ import annotations

import argparse
import sys
import textwrap

import numpy as np

from .feasibility import check_feasibility
from .generate import generate_candidates
from .library import Library, blind_reason
from .score import evaluate
from .search import placeholder_bias_warning, search_library, search_mixtures
from .spec import SpecParseError, parse_spec
from .spectrum import wavelength_grid

_RULE = "-" * 72


def _wrap(text: str) -> str:
    """Fill a paragraph to the width of the rule, for the longer messages."""
    return textwrap.fill(text, width=len(_RULE))


def _ascii_spectrum(
    wl: np.ndarray, values: np.ndarray, height: int = 14, label: str = ""
) -> str:
    """Crude terminal plot. Keeps the prototype dependency-free."""
    width = min(68, len(wl))
    idx = np.linspace(0, len(wl) - 1, width).astype(int)
    sampled = values[idx]
    vmax = float(np.nanmax(sampled)) if len(sampled) else 0.0
    if vmax <= 0:
        return "(no signal in this range)"
    rows = []
    for row in range(height, 0, -1):
        threshold = vmax * row / height
        line = "".join("#" if v >= threshold else " " for v in sampled)
        tick = f"{threshold:6.2f} |"
        rows.append(tick + line)
    axis = " " * 7 + "+" + "-" * width
    ticks = " " * 8 + f"{wl[idx[0]]:.0f}".ljust(width // 2) + f"{wl[idx[-1]]:.0f}"
    head = f"  {label}" if label else ""
    return "\n".join([head] + rows + [axis, ticks])


def _verdict(result) -> str:
    """Verdict label that distinguishes prediction from evidence.

    CERTIFIED means the spec is met and every window was fully measured.
    UNVERIFIED means the model says it is met but the claim rests partly on
    unmeasured wavelengths, so it is a prediction, not a result.
    """
    if not result.all_met:
        return "partial"
    if result.certified:
        return "CERTIFIED"
    return f"UNVERIFIED ({100 * result.evidence:.0f}% measured)"


def _cmd_design(args: argparse.Namespace) -> int:
    try:
        spec = parse_spec(args.request, path_cm=args.path_cm)
    except SpecParseError as exc:
        print(f"Could not read that request.\n{exc}", file=sys.stderr)
        return 2

    print(_RULE)
    print(spec.describe())
    print(_RULE)

    report = check_feasibility(spec)
    print(report.describe())
    print(_RULE)

    if report.impossible and not args.force:
        print(
            "Stopping here. No molecule can meet this spec, so a ranked list\n"
            "would be misleading. Adjust the spec, or pass --force to see the\n"
            "least-bad options anyway."
        )
        return 1

    library = Library.load(args.library)

    blind = library.blind_windows(spec)
    if blind and not args.force:
        print(_wrap(blind_reason(blind, library)))
        return 1

    max_rank = 2 if args.sourced_only else None
    pool = [c for c in library if max_rank is None or c.data_rank <= max_rank]
    scope = " with sourced spectra" if args.sourced_only else ""
    print(f"Searching {len(pool)} known chromophores{scope}...\n")
    hits = search_library(spec, library, top_k=args.top_k, max_data_rank=max_rank)
    for i, hit in enumerate(hits, 1):
        print(f"{i}. [{_verdict(hit)}] {hit.describe()}\n")

    bias = placeholder_bias_warning(hits)
    if bias:
        print(bias + "\n")

    best_single = hits[0].score if hits else 0.0

    if not hits or not hits[0].all_met:
        print(_RULE)
        print("No single dye meets the spec. Searching two-dye blends...\n")
        blends = search_mixtures(
            spec,
            library,
            top_k=args.top_k_mixtures,
            max_data_rank=max_rank,
        )
        for i, blend in enumerate(blends, 1):
            print(f"{i}. [{_verdict(blend)}] {blend.describe()}\n")
        if blends:
            best_single = max(best_single, blends[0].score)

    if args.generate or best_single < args.generate_threshold:
        print(_RULE)
        print(
            "Proposing new design hypotheses.\n"
            "These are chromophore families with a predicted lambda_max, not\n"
            "molecules anyone has made. Ranked by WORST-CASE score across the\n"
            "prediction's error bar.\n"
        )
        designs = generate_candidates(spec, top_k=args.top_k)
        for i, design in enumerate(designs, 1):
            print(f"{i}. {design.describe()}")
            if design.design and design.design.rationale:
                print(f"  why this family: {design.design.rationale}")
            if design.design and design.design.smiles_sketch:
                print(f"  SMILES sketch: {design.design.smiles_sketch}")
            print()

    print(_RULE)
    print(
        "Reminder: the seed library is approximate and unverified, band widths\n"
        "and intensities are class placeholders, and nothing here has been\n"
        "measured. Treat every result as a shortlist for the lab."
    )
    return 0


def _cmd_library(args: argparse.Namespace) -> int:
    library = Library.load(args.library)
    print(f"{len(library)} chromophores\n")
    for chromo in library:
        print("  " + chromo.summary())
    print("\nBy provenance:")
    for name, count in library.provenance_summary().items():
        print(f"  {count:3d}  {name}")
    unsourced = library.unsourced()
    if unsourced:
        print(
            f"\n{len(unsourced)} molecules have NO citable source "
            f"(recalled values, placeholders):"
        )
        print("  " + ", ".join(c.name for c in unsourced))
    print("\nBy class:")
    for name, count in library.classes().items():
        print(f"  {count:3d}  {name}")
    gaps = library.coverage_gaps()
    if gaps:
        print("\nWavelength windows with no band centre in the library:")
        print(
            "  "
            + ", ".join(f"{lo:.0f}-{hi:.0f}" for lo, hi in gaps)
            + " nm"
        )
        print(
            "  (the library is blind here -- absence of a hit in these ranges\n"
            "   says nothing about whether a molecule exists)"
        )
    return 0


def _cmd_spectrum(args: argparse.Namespace) -> int:
    library = Library.load(args.library)
    try:
        chromo = library.by_name(args.name)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(chromo.summary())
    if chromo.notes:
        print(f"notes: {chromo.notes}")
    estimated = chromo.extra.get("estimated_fields") or []
    if estimated and chromo.measured is None:
        print("placeholder values: " + ", ".join(estimated))
    if chromo.measured is not None:
        curve = chromo.measured
        print(
            f"eps(lambda) from the measured curve; tabulated band parameters "
            f"(including the placeholder width) are unused"
        )
        if curve.negatives_clamped:
            print(
                f"{curve.negatives_clamped} negative points "
                f"(min {curve.raw_min_epsilon:,.0f}) clamped to zero"
            )
    wl = wavelength_grid(args.lo, args.hi, 1.0)
    absorbance = chromo.absorbance(wl, args.conc, args.path_cm)
    print()
    print(
        _ascii_spectrum(
            wl,
            absorbance,
            label=f"absorbance at {args.conc:g} M over "
            f"{10 * args.path_cm:g} mm",
        )
    )
    transmittance = chromo.transmittance(wl, args.conc, args.path_cm)
    print()
    print(_ascii_spectrum(wl, transmittance, label="transmittance (0-1)"))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """Cross-check tabulated maxima against the measured curves."""
    library = Library.load(args.library)
    curves = library.with_curves()
    print(
        f"{len(curves)} of {len(library)} molecules have a measured curve "
        f"driving eps(lambda).\n"
    )

    clamped = [
        c
        for c in curves
        if c.measured is not None and c.measured.negatives_clamped
    ]
    if clamped:
        print(
            f"{len(clamped)} curves contained negative eps (instrument "
            f"baseline drift), clamped to zero on load:"
        )
        for chromo in sorted(
            clamped, key=lambda c: c.measured.raw_min_epsilon  # type: ignore[union-attr]
        )[:8]:
            curve = chromo.measured
            assert curve is not None
            print(
                f"  {chromo.name:34s} {curve.negatives_clamped:5d} points, "
                f"min {curve.raw_min_epsilon:>10,.0f}"
            )
        print()

    mismatches = library.cross_check_tabulated()
    if not mismatches:
        print("Every tabulated maximum agrees with its measured curve peak.")
        return 0

    print(
        f"{len(mismatches)} molecules where the TABULATED maximum is not the\n"
        f"curve's global peak. A pipeline keyed on the tabulated number alone\n"
        f"would search the wrong band for these:\n"
    )
    print(
        f"  {'molecule':30s} {'tabulated':>10s} {'curve peak':>11s} "
        f"{'peak eps':>10s} {'eps at tab.':>12s}"
    )
    for record in mismatches:
        print(
            f"  {record['name']:30s} "
            f"{record['tabulated_nm']:>8.2f}nm "
            f"{record['curve_peak_nm']:>9.2f}nm "
            f"{record['curve_peak_epsilon']:>10,.0f} "
            f"{record['curve_epsilon_at_tabulated']:>12,.0f}"
        )
    print(
        "\nThis is why the curves matter: the tabulated field is sometimes the\n"
        "visible band and sometimes the global maximum, and only the full\n"
        "spectrum tells you which."
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the local web UI."""
    from .webui import serve

    library = Library.load(args.library)
    return serve(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        library=library,
    )


def _cmd_rules(args: argparse.Namespace) -> int:
    from .predict import DIENE_INCREMENTS, ENONE_INCREMENTS

    print("Woodward-Fieser diene increments (nm):")
    for key, value in DIENE_INCREMENTS.items():
        print(f"  {key:26s} {value:+6.0f}")
    print("\nWoodward-Fieser enone increments (nm):")
    for key, value in ENONE_INCREMENTS.items():
        print(f"  {key:26s} {value:+6.0f}")
    print(
        "\nThese are textbook rules for simple dienes and enones only.\n"
        "They are not valid for dyes, aromatics or metal complexes."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prop2mol",
        description="Inverse design of optical materials (prototype).",
    )
    parser.add_argument(
        "--library", default=None, help="path to a chromophore CSV"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    design = sub.add_parser("design", help="run a spec through the pipeline")
    design.add_argument("request", help="plain-language optical requirement")
    design.add_argument(
        "--path-cm", type=float, default=None, dest="path_cm",
        help="path length in cm (overrides any thickness in the request)",
    )
    design.add_argument("--top-k", type=int, default=5)
    design.add_argument("--top-k-mixtures", type=int, default=3)
    design.add_argument(
        "--generate", action="store_true",
        help="always propose new designs, even if a known dye fits",
    )
    design.add_argument(
        "--generate-threshold", type=float, default=0.999,
        help="propose new designs when the best known score is below this",
    )
    design.add_argument(
        "--force", action="store_true",
        help="rank candidates even for a physically impossible spec",
    )
    design.add_argument(
        "--sourced-only", action="store_true", dest="sourced_only",
        help="rank only molecules with a sourced spectrum, so measured data "
             "is not competing against flattering placeholders",
    )
    design.set_defaults(func=_cmd_design)

    web = sub.add_parser("serve", help="open the local web UI")
    web.add_argument(
        "--port", type=int, default=8765, help="port to listen on"
    )
    web.add_argument(
        "--host", default="127.0.0.1",
        help="interface to bind. Leave this alone unless you mean it: there "
             "is no authentication, so a non-loopback address publishes the "
             "whole library to anyone who can reach the port",
    )
    web.add_argument(
        "--no-browser", action="store_true", dest="no_browser",
        help="do not open a browser window",
    )
    web.set_defaults(func=_cmd_serve)

    lib = sub.add_parser("library", help="list the seed library")
    lib.set_defaults(func=_cmd_library)

    spec = sub.add_parser("spectrum", help="plot one chromophore")
    spec.add_argument("name")
    spec.add_argument("--conc", type=float, default=1e-5, help="mol/L")
    spec.add_argument("--path-cm", type=float, default=1.0, dest="path_cm")
    spec.add_argument("--lo", type=float, default=250.0)
    spec.add_argument("--hi", type=float, default=900.0)
    spec.set_defaults(func=_cmd_spectrum)

    validate = sub.add_parser(
        "validate", help="cross-check tabulated maxima against measured curves"
    )
    validate.set_defaults(func=_cmd_validate)

    rules = sub.add_parser("rules", help="show the empirical increment tables")
    rules.set_defaults(func=_cmd_rules)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
