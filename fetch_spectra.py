#!/usr/bin/env python3
"""Download the measured absorption curves Prop2Mol uses.

The curves are **not** redistributed in this repository. PhotochemCAD states no
data-reuse licence, and FPbase's terms are self-contradictory (see
``data/spectra/SOURCE.md``), so republishing them here would be redistribution
without clear permission. This script fetches them from the original sources
instead, which is the normal arrangement for third-party datasets.

    python fetch_spectra.py

Nothing else in the project needs changing afterwards: the loader finds each
curve from the ``source_ref`` column of ``data/chromophores.csv``, so the files
simply start being used once they are present. Without them Prop2Mol still
runs, falling back to its Gaussian band model, and the curve-dependent tests
skip.

Stdlib only -- no dependencies beyond a Python 3.10+ interpreter.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIBRARY_CSV = ROOT / "data" / "chromophores.csv"
SPECTRA_DIR = ROOT / "data" / "spectra"

PHOTOCHEMCAD_URL = (
    "http://www.photochemcad.com/downloads/databases/common-compounds/"
    "{cid}/{cid}.absorption.txt"
)
FPBASE_GRAPHQL = "https://www.fpbase.org/graphql/"

# A plain, generic client string. Deliberately carries no personal details.
USER_AGENT = "Prop2Mol-fetch-spectra/1.0 (research prototype)"

TIMEOUT = 60


def _rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        lines = [ln for ln in handle if not ln.lstrip().startswith("#")]
    return list(csv.DictReader(lines))


def targets(path: Path) -> list[tuple[str, str, str]]:
    """Collect ``(source, id, molecule)`` triples from the library CSV.

    The CSV is the single source of truth: anything with a ``source_ref`` of
    ``PhotochemCAD <id>`` or ``FPbase <id>`` gets fetched, so adding a curve
    needs no change here.
    """
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in _rows(path):
        ref = (row.get("source_ref") or "").strip()
        if not ref:
            continue
        parts = ref.split()
        if len(parts) != 2:
            continue
        source, cid = parts[0], parts[1]
        if source not in ("PhotochemCAD", "FPbase"):
            continue
        key = (source, cid)
        if key in seen:
            continue
        seen.add(key)
        out.append((source, cid, (row.get("name") or "").strip()))
    return out


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read()


def _post_json(url: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_photochemcad(cid: str, dest: Path) -> str:
    """PhotochemCAD serves epsilon directly; save the file as-is."""
    data = _get(PHOTOCHEMCAD_URL.format(cid=cid))
    text = data.decode("utf-8", errors="replace")
    if "Wavelength" not in text.splitlines()[0]:
        raise ValueError("unexpected file layout (no Wavelength header)")
    # Written as bytes, so the file on disk is exactly what the server sent --
    # no newline translation, which would make it differ from the source.
    dest.write_bytes(data)
    return f"{len(text.splitlines()) - 1} points"


def fetch_fpbase(cid: str, dest: Path, name: str = "") -> str:
    """FPbase stores normalised spectra; multiply by scaleFactor to get eps.

    The normalised peak is verified to be 1.0 before converting, so a change
    in FPbase's storage convention fails loudly instead of silently rescaling
    every epsilon in the library.
    """
    query = "{ spectrum(id: %s) { subtype scaleFactor data } }" % cid
    payload = _post_json(FPBASE_GRAPHQL, {"query": query})
    if "errors" in payload:
        raise ValueError(f"GraphQL error: {payload['errors']}")
    spectrum = (payload.get("data") or {}).get("spectrum")
    if not spectrum:
        raise ValueError("no spectrum returned")

    scale = spectrum.get("scaleFactor")
    if not scale:
        raise ValueError(
            "no scaleFactor, so the curve cannot be put on an absolute "
            "epsilon scale"
        )
    scale = float(scale)
    points = spectrum.get("data") or []
    if len(points) < 2:
        raise ValueError("too few data points")

    peak = max(float(p[1]) for p in points)
    if abs(peak - 1.0) > 1e-6:
        raise ValueError(
            f"expected a peak of 1.0 in the normalised data, got {peak:.6f}; "
            "FPbase's storage convention may have changed"
        )

    subtype = spectrum.get("subtype") or "?"
    label = f"FPbase {cid} {name} {subtype}" if name else f"FPbase {cid} {subtype}"
    lines = [f"Wavelength (nm)\t{label} x scaleFactor {scale:g}"]
    for wavelength, value in points:
        lines.append(f"{float(wavelength):.2f}\t{float(value) * scale:.4f}")
    # Bytes again: LF endings on every platform, so a checksum of a fetched
    # curve does not depend on the OS it was fetched on.
    dest.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    note = f"{len(points)} points, subtype {subtype}"
    if subtype != "AB":
        note += " -- NOT an absorption spectrum; used as a flagged proxy"
    return note


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="re-download files that exist"
    )
    parser.add_argument(
        "--library", default=str(LIBRARY_CSV), help="path to chromophores.csv"
    )
    args = parser.parse_args(argv)

    library = Path(args.library)
    if not library.is_file():
        print(f"library CSV not found: {library}", file=sys.stderr)
        return 2

    SPECTRA_DIR.mkdir(parents=True, exist_ok=True)
    jobs = targets(library)
    if not jobs:
        print("no curve references found in the library CSV", file=sys.stderr)
        return 1

    print(
        f"{len(jobs)} curves referenced by {library.name}\n"
        f"writing to {SPECTRA_DIR}\n"
        "Sources: PhotochemCAD (doi:10.1111/php.12860) and FPbase\n"
        "(fpbase.org). See data/spectra/SOURCE.md for terms -- neither "
        "source\nhas granted redistribution rights, so these files are "
        "fetched, not shipped.\n"
    )

    fetched = skipped = 0
    failures: list[tuple[str, str, str]] = []

    for source, cid, name in jobs:
        dest = SPECTRA_DIR / f"{cid}.absorption.txt"
        if dest.exists() and not args.force:
            skipped += 1
            continue
        try:
            if source == "PhotochemCAD":
                detail = fetch_photochemcad(cid, dest)
            else:
                detail = fetch_fpbase(cid, dest, name)
        except (urllib.error.URLError, ValueError, OSError, KeyError) as exc:
            failures.append((source, cid, str(exc)))
            print(f"  FAIL {source:14s} {cid:6s} {name:28s} {exc}")
            continue
        fetched += 1
        print(f"  ok   {source:14s} {cid:6s} {name:28s} {detail}")

    print(f"\nfetched {fetched}, already present {skipped}, failed {len(failures)}")
    if failures:
        print(
            "\nSome curves are missing. Prop2Mol still runs -- those molecules\n"
            "fall back to the Gaussian band model, which is flagged in every\n"
            "result -- but the curve-dependent tests will skip."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
