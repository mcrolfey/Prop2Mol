# Licence scope

This note is not part of the MIT licence terms in [`LICENSE`](LICENSE). It
exists because an MIT file sitting next to a `data/` directory invites exactly
the wrong inference.

## What the MIT licence covers

The Prop2Mol source code, tests and documentation, and the parts of
`data/chromophores.csv` original to this project (the schema, the provenance
tiers, the band assignments, the cross-check notes).

## What it does not cover

**The measured absorption curves** (`data/spectra/*.txt`) are not distributed
with this repository at all. `fetch_spectra.py` downloads them from
PhotochemCAD and FPbase, and they remain subject to whatever terms those
sources impose:

- **PhotochemCAD** — © 1998–2026 Lindsey, Taniguchi & Du, Lindsey Lab, NC
  State. The site carries a software warranty disclaimer but **no data-reuse
  licence**. Cite `doi:10.1111/php.12860`.
- **FPbase** — terms that contradict each other: the Policy section declares
  the data free of copyright restrictions for commercial and non-commercial
  use, the License section places the site under CC BY-SA 4.0, and the
  disclaimer says it cannot grant unrestricted permission regarding use of the
  data. Those cannot all hold at once.

`data/spectra/SOURCE.md` records the full provenance, the per-file source, and
the known defects in that data.

**The literature values in `data/chromophores.csv`** are individual measured
physical constants, each cited to its source by DOI. Facts of nature are not
themselves copyrightable, but the compilations they were read from may be, and
PhotochemCAD grants no data-reuse licence.

## If you are doing this commercially

Clear the data terms with the original sources. Do not rely on this file or on
`LICENSE` as permission — neither this project nor its author is in a position
to grant rights over someone else's dataset, and the contradictions in FPbase's
own terms are not something a downstream licence can resolve.
