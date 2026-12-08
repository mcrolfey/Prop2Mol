"""Target specification: what the user wants light to do, as numbers.

A spec is a set of windows on the spectrum, each with a requirement:

* :class:`AbsorbWindow` -- block this range, to at least some optical density.
* :class:`TransmitWindow` -- pass this range, to at least some transmittance.

The natural-language parser here is deliberately **rule-based**, not an LLM.
The spec is the contract everything downstream optimises against, so it has to
be auditable: the user must be able to read back exactly what was understood
and correct it. An LLM is a good front-end for messy phrasing, but it should
emit this structure and show it for confirmation, never hold the requirement
implicitly. :func:`parse_spec` returns its own ``warnings`` list for anything
it had to assume.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .spectrum import format_nm

__all__ = [
    "AbsorbWindow",
    "TransmitWindow",
    "TargetSpec",
    "parse_spec",
    "SpecParseError",
]


class SpecParseError(ValueError):
    """Raised when a request contains no interpretable optical requirement."""


# Default half-width applied to "absorb at 532 nm" when no range is given.
# Chosen to be comparable to a real narrow dye band rather than a laser line.
DEFAULT_ABSORB_HALFWIDTH_NM = 10.0

# Default requirements when the user states a window but no strength.
DEFAULT_MIN_OD = 2.0
DEFAULT_MIN_TRANSMITTANCE = 0.7


@dataclass(frozen=True)
class AbsorbWindow:
    """Require absorbance >= ``min_od`` everywhere in [lo_nm, hi_nm]."""

    lo_nm: float
    hi_nm: float
    min_od: float = DEFAULT_MIN_OD
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.hi_nm < self.lo_nm:
            raise ValueError("absorb window: hi_nm must be >= lo_nm")
        if self.min_od <= 0:
            raise ValueError("absorb window: min_od must be positive")

    @property
    def center_nm(self) -> float:
        return 0.5 * (self.lo_nm + self.hi_nm)

    def describe(self) -> str:
        span = (
            f"{format_nm(self.lo_nm)} nm"
            if self.lo_nm == self.hi_nm
            else f"{format_nm(self.lo_nm)}-{format_nm(self.hi_nm)} nm"
        )
        pct = 100.0 * (1.0 - 10.0**-self.min_od)
        return f"absorb {span} to OD >= {self.min_od:g} (blocks {pct:.4g}%)"


@dataclass(frozen=True)
class TransmitWindow:
    """Require transmittance >= ``min_transmittance`` across [lo_nm, hi_nm]."""

    lo_nm: float
    hi_nm: float
    min_transmittance: float = DEFAULT_MIN_TRANSMITTANCE
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.hi_nm < self.lo_nm:
            raise ValueError("transmit window: hi_nm must be >= lo_nm")
        if not 0.0 < self.min_transmittance <= 1.0:
            raise ValueError("transmit window: min_transmittance must be in (0, 1]")

    @property
    def center_nm(self) -> float:
        return 0.5 * (self.lo_nm + self.hi_nm)

    def describe(self) -> str:
        return (
            f"transmit {format_nm(self.lo_nm)}-{format_nm(self.hi_nm)} nm "
            f"to T >= {100.0 * self.min_transmittance:.0f}%"
        )


@dataclass
class TargetSpec:
    """A full optical requirement, plus the geometry it must be met in."""

    absorb: list[AbsorbWindow] = field(default_factory=list)
    transmit: list[TransmitWindow] = field(default_factory=list)
    path_cm: float = 0.1
    max_conc_M: float = 0.05
    grid_lo_nm: float = 200.0
    grid_hi_nm: float = 1100.0
    raw_request: str = ""
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.absorb and not self.transmit:
            raise SpecParseError("a spec needs at least one absorb or transmit window")
        if self.path_cm <= 0:
            raise ValueError("path_cm must be positive")
        if self.max_conc_M <= 0:
            raise ValueError("max_conc_M must be positive")

    def describe(self) -> str:
        lines = ["Target specification:"]
        for win in self.absorb:
            lines.append(f"  - {win.describe()}")
        for win in self.transmit:
            lines.append(f"  - {win.describe()}")
        lines.append(
            f"  geometry: path {self.path_cm:g} cm, "
            f"concentration ceiling {self.max_conc_M:g} M"
        )
        for warn in self.warnings:
            lines.append(f"  ! assumption: {warn}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_NUM = r"(\d+(?:\.\d+)?)"

_VERB = (
    r"absorb\w*|block\w*|attenuat\w*|reject\w*|transmit\w*|pass\w*|open\b"
)

# The gap between a verb and its number must not run past another verb, or
# "absorb 520-545 nm, transmit above 600 nm" lets `absorb` capture `above
# 600`. A tempered pattern keeps each verb bound to its own clause even if
# clause splitting misses a separator.
# A decimal point is allowed inside the gap for the same reason it is not a
# clause separator: "block to OD 2.5 at 589.0 nm" must not lose its window
# because an unrelated number earlier in the clause happened to be fractional.
_GAP = rf"(?:(?!{_VERB})(?:[^.;,]|\.(?=\d)))*?"

# "absorb at 532 nm", "block 532nm", "attenuate at 1064 nm"
_RE_AT = re.compile(
    rf"\b(?P<verb>{_VERB})\b{_GAP}\bat\s+{_NUM}\s*"
    rf"(?P<unit>nm|um|µm|micron\w*)?",
    re.IGNORECASE,
)

# "absorb between 500 and 560 nm", "transmit from 600 to 700 nm",
# "block 500-560 nm"
_RE_RANGE = re.compile(
    rf"\b(?P<verb>{_VERB})\b{_GAP}"
    rf"(?:between|from|over|across|in)?\s*{_NUM}\s*(?:nm|um|µm)?\s*"
    rf"(?:-|–|to|and|through|thru)\s*{_NUM}\s*"
    rf"(?P<unit>nm|um|µm|micron\w*)?",
    re.IGNORECASE,
)

# "transmit above 600 nm", "block below 400 nm", "transmit beyond 700nm"
_RE_SIDED = re.compile(
    rf"\b(?P<verb>{_VERB})\b{_GAP}\b(?P<side>above|below|over|under|beyond|"
    rf"longer than|shorter than|up to|past)\s+{_NUM}\s*"
    rf"(?P<unit>nm|um|µm|micron\w*)?",
    re.IGNORECASE,
)

# Clause separators. " and " is split only when a verb follows it, so
# "between 3 and 4 um" stays intact while "absorb at 532 nm and transmit
# above 600 nm" is split into two requirements.
#
# A full stop separates clauses ONLY when it is not a decimal point. Without
# the digit guards, "absorb 287.5-289 nm to OD 3" split into "absorb 287" and
# "5-289 nm to OD 3": neither fragment parses as a window, so the requirement
# vanished silently and the spec was scored on whatever clauses survived. That
# is the worst failure this parser can have -- not a refusal but a confident
# answer to a question nobody asked -- and spectral lines are quoted to a
# decimal almost universally (Mg 285.2 nm, Na 589.0 nm), so it was not an
# exotic input either.
# Looking only at what FOLLOWS the dot is what distinguishes the two cases:
# in "287.5" a digit follows, in "OD 4. transmit" a space does. Guarding on
# the preceding character instead would keep "OD 4. transmit" joined and lose
# the second requirement -- the same silent-loss failure, just moved.
_DOT = r"\.(?!\d)"
_RE_CLAUSE_SPLIT = re.compile(
    rf"[,;]|{_DOT}|\s+but\s+|\s+while\s+"
    rf"|\s+and\s+(?=[^,;]*\b(?:{_VERB}))",
    re.IGNORECASE,
)

_RE_OD = re.compile(rf"\bOD\s*(?:of|>=|>|=|at least)?\s*{_NUM}", re.IGNORECASE)
_RE_TRANSMIT_PCT = re.compile(
    rf"(?:transmit\w*|transmission|T)\s*(?:of|>=|>|=|at least|above)?\s*{_NUM}\s*%",
    re.IGNORECASE,
)
_RE_PCT_TRANSMIT = re.compile(
    rf"{_NUM}\s*%\s*(?:transmission|transmittance|transmit\w*|clear|open)",
    re.IGNORECASE,
)
_RE_PATH = re.compile(
    rf"{_NUM}\s*(?P<unit>nm|um|µm|micron\w*|mm|cm)\s*(?:thick|path|"
    rf"pathlength|path length|film|layer|coating|cuvette)",
    re.IGNORECASE,
)
_RE_PATH_REV = re.compile(
    rf"(?:thickness|path ?length|path)\s*(?:of|=|:)?\s*{_NUM}\s*"
    rf"(?P<unit>nm|um|µm|micron\w*|mm|cm)",
    re.IGNORECASE,
)

_ABSORB_VERBS = ("absorb", "block", "attenuat", "reject")
_TRANSMIT_VERBS = ("transmit", "pass", "open")


def _to_nm(value: float, unit: str | None) -> float:
    """Normalise a length to nm. Unitless numbers are assumed to be nm."""
    if unit is None:
        return value
    u = unit.lower()
    if u.startswith(("um", "µm", "micron")):
        return value * 1000.0
    if u == "mm":
        return value * 1.0e6
    if u == "cm":
        return value * 1.0e7
    return value


def _path_to_cm(value: float, unit: str) -> float:
    u = unit.lower()
    if u == "cm":
        return value
    if u == "mm":
        return value / 10.0
    if u.startswith(("um", "µm", "micron")):
        return value / 10_000.0
    if u == "nm":
        return value / 1.0e7
    return value


def _is_absorb(verb: str) -> bool:
    v = verb.lower()
    return any(v.startswith(p) for p in _ABSORB_VERBS)


def _is_transmit(verb: str) -> bool:
    v = verb.lower()
    return any(v.startswith(p) for p in _TRANSMIT_VERBS)


def parse_spec(
    request: str,
    path_cm: float | None = None,
    grid_lo_nm: float = 200.0,
    grid_hi_nm: float = 1100.0,
) -> TargetSpec:
    """Turn a plain-language optical request into a :class:`TargetSpec`.

    Handles the phrasings that actually show up in filter and eyewear
    requirements: "absorb at X", "transmit above Y", "block 500-560 nm",
    "OD 4", "70% transmission", "2 mm thick".

    Always inspect ``spec.warnings`` and ``spec.describe()``. Anything the
    parser could not read is reported there rather than quietly dropped.
    """
    if not request or not request.strip():
        raise SpecParseError("empty request")

    text = request.strip()
    warnings: list[str] = []

    # Global strength requirements, used as the fallback for any clause that
    # does not state its own.
    od_match = _RE_OD.search(text)
    global_min_od = float(od_match.group(1)) if od_match else None

    t_match = _RE_TRANSMIT_PCT.search(text) or _RE_PCT_TRANSMIT.search(text)
    min_t = float(t_match.group(1)) / 100.0 if t_match else None
    if min_t is not None and not 0.0 < min_t <= 1.0:
        warnings.append(
            f"transmittance target {100 * min_t:.0f}% is out of range; "
            f"using {100 * DEFAULT_MIN_TRANSMITTANCE:.0f}%"
        )
        min_t = None
    global_min_t = min_t

    # Path length.
    if path_cm is None:
        pm = _RE_PATH.search(text) or _RE_PATH_REV.search(text)
        if pm:
            path_cm = _path_to_cm(float(pm.group(1)), pm.group("unit"))
        else:
            path_cm = 0.1
            warnings.append("no thickness given; assuming a 1 mm path")

    absorb: list[AbsorbWindow] = []
    transmit: list[TransmitWindow] = []

    # Parse clause by clause. Each clause carries at most one requirement, so
    # a verb can never capture a number belonging to a different clause.
    for clause in _RE_CLAUSE_SPLIT.split(text):
        if not clause or not clause.strip():
            continue
        clause = clause.strip()
        if not re.search(_VERB, clause, re.IGNORECASE):
            continue

        # A strength stated inside the clause wins over the global one.
        c_od = _RE_OD.search(clause)
        min_od = float(c_od.group(1)) if c_od else global_min_od
        c_t = _RE_TRANSMIT_PCT.search(clause) or _RE_PCT_TRANSMIT.search(clause)
        clause_t = float(c_t.group(1)) / 100.0 if c_t else None
        if clause_t is not None and not 0.0 < clause_t <= 1.0:
            clause_t = None
        min_t = clause_t if clause_t is not None else global_min_t

        # Most specific reading first: an explicit range, then a one-sided
        # bound, then a single wavelength.
        m = _RE_RANGE.search(clause)
        if m:
            lo = _to_nm(float(m.group(2)), m.group("unit"))
            hi = _to_nm(float(m.group(3)), m.group("unit"))
            if hi < lo:
                lo, hi = hi, lo
            if _is_absorb(m.group("verb")):
                absorb.append(AbsorbWindow(lo, hi, min_od or DEFAULT_MIN_OD))
                continue
            if _is_transmit(m.group("verb")):
                transmit.append(
                    TransmitWindow(lo, hi, min_t or DEFAULT_MIN_TRANSMITTANCE)
                )
                continue

        m = _RE_SIDED.search(clause)
        if m:
            edge = _to_nm(float(m.group(3)), m.group("unit"))
            side = m.group("side").lower()
            upward = side in ("above", "over", "beyond", "longer than", "past")
            lo, hi = (edge, grid_hi_nm) if upward else (grid_lo_nm, edge)
            if _is_absorb(m.group("verb")):
                absorb.append(AbsorbWindow(lo, hi, min_od or DEFAULT_MIN_OD))
                continue
            if _is_transmit(m.group("verb")):
                transmit.append(
                    TransmitWindow(lo, hi, min_t or DEFAULT_MIN_TRANSMITTANCE)
                )
                continue

        m = _RE_AT.search(clause)
        if m:
            center = _to_nm(float(m.group(2)), m.group("unit"))
            lo = center - DEFAULT_ABSORB_HALFWIDTH_NM
            hi = center + DEFAULT_ABSORB_HALFWIDTH_NM
            if _is_absorb(m.group("verb")):
                absorb.append(AbsorbWindow(lo, hi, min_od or DEFAULT_MIN_OD))
                warnings.append(
                    f"'at {center:.0f} nm' read as a "
                    f"{2 * DEFAULT_ABSORB_HALFWIDTH_NM:.0f} nm wide block "
                    f"window ({lo:.0f}-{hi:.0f} nm)"
                )
            elif _is_transmit(m.group("verb")):
                transmit.append(
                    TransmitWindow(lo, hi, min_t or DEFAULT_MIN_TRANSMITTANCE)
                )

    if not absorb and not transmit:
        raise SpecParseError(
            "could not find an optical requirement in: "
            f"{request!r}\nTry phrasing such as "
            "'absorb 520-545 nm to OD 4, transmit above 600 nm at 70%'."
        )

    if od_match is None and absorb:
        warnings.append(
            f"no OD stated; requiring OD >= {DEFAULT_MIN_OD:g} in block windows"
        )
    if t_match is None and transmit:
        warnings.append(
            f"no transmission level stated; requiring T >= "
            f"{100 * DEFAULT_MIN_TRANSMITTANCE:.0f}% in pass windows"
        )

    return TargetSpec(
        absorb=absorb,
        transmit=transmit,
        path_cm=path_cm,
        grid_lo_nm=grid_lo_nm,
        grid_hi_nm=grid_hi_nm,
        raw_request=request.strip(),
        warnings=warnings,
    )
