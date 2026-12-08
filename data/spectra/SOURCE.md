# Measured absorption curves — provenance and terms

## What these files are

38 spectra, one per file. Two sources, and they are **not** equivalent:

| Files | Source | Kind |
|---|---|---|
| 35 files named by PhotochemCAD ID (`N13`, `Q08`, …) | PhotochemCAD | measured absorption, ε directly |
| `7752`, `7753` | FPbase | measured absorption, normalised × scaleFactor |
| `254` | FPbase | **excitation spectrum used as an absorption proxy** |

Format in all cases: one header line, then tab-separated `wavelength (nm)` and
molar extinction coefficient in M⁻¹cm⁻¹.

## Source 2 — FPbase (cyanines)

Cy3 (`7752`), Cy5 (`7753`) and Cy7 (`254`) come from FPbase, which
PhotochemCAD does not cover. FPbase stores spectra **normalised to 1.0 at the
peak** plus a `scaleFactor`; these files are `normalised value × scaleFactor`,
which recovers ε. The normalised peak was verified to be exactly 1.0 for all
three, so the peak ε equals the scaleFactor.

Retrieved via the FPbase GraphQL API at `https://www.fpbase.org/graphql/`:

```graphql
{ spectrum(id: 7752) { subtype scaleFactor data } }
```

Dye pages: [Cy3](https://www.fpbase.org/dye/cy3-default/),
[Cy5](https://www.fpbase.org/dye/cy5-default/),
[Cy7](https://www.fpbase.org/dye/cy7-default/).

**FPbase records no upstream primary reference for these spectra** — the
`reference` and `source` fields are empty, so FPbase itself is the source.
There is no DOI, which is why these rows cite a URL instead.

### Cy7 is an excitation spectrum, not an absorption spectrum

FPbase has no `AB` spectrum for Cy7, only `EX`. File `254.absorption.txt` is
that excitation spectrum. Excitation and absorption are proportional only for
an ideal single-species sample; real excitation spectra are distorted by inner
filtering, detector response and monochromator bandpass. It is carried with
provenance `excitation_proxy`, and scoring emits a CAVEAT on every result that
uses it. **Do not treat its band shape as quantitative.**

### Indocyanine green could not be sourced

FPbase has an ICG entry (`indocyanine-green-default`) but only an excitation
spectrum and **no extinction coefficient**, so no absolute curve could be
built. ICG remains a recalled Gaussian.

### FPbase licence — contradictory, needs resolving

The FPbase terms page states both:

- *"The data contained in the FPbase are free of all copyright restrictions
  and made fully and freely available for both non-commercial and commercial
  use"*, with a request to attribute the original authors; and
- *"FPbase is created by Talley Lambert and is licensed under a Creative
  Commons Attribution-ShareAlike 4.0 International License"*.

The page does not say which applies to spectra specifically, and its
disclaimer adds that it *"cannot provide unrestricted permission regarding the
use of the data"*. **Resolve this with FPbase before redistributing.** Note
CC BY-SA 4.0 is a share-alike licence, which would have implications for any
product built on it.

### Vendor cross-check (Lumiprobe)

Independently, Lumiprobe's product pages for the non-activated free carboxylic
acids give:

| Dye | Lumiprobe λabs | Lumiprobe ε | FPbase λ | FPbase ε |
|---|---|---|---|---|
| Cyanine3 | 555 nm | 150,000 | 554 nm | **136,000** |
| Cyanine5 | 646 nm | 250,000 | 644 nm | 250,000 |
| Cyanine7 | 750 nm | 199,000 | 749 nm | 200,000 |

Maxima agree within 1–2 nm. **Cy3's ε disagrees by 10%** between the two
sources, which is a useful reminder that ε is the less reliable quantity even
when both sources look authoritative. Lumiprobe states **no solvent** for any
of these values, so the cyanine rows record solvent as `not stated`. Lumiprobe
values are logged in the CSV notes as a cross-check; they are not the numbers
used.

## Source 1 — PhotochemCAD

Downloaded from the PhotochemCAD database, Lindsey Lab, NC State University:

    http://www.photochemcad.com/downloads/databases/common-compounds/{ID}/{ID}.absorption.txt

Cite as:

> Taniguchi, M.; Lindsey, J. S. "Database of Absorption and Fluorescence
> Spectra of >300 Common Compounds for use in PhotochemCAD",
> *Photochemistry and Photobiology* **2018**, 94, 290–327.
> doi:[10.1111/php.12860](https://doi.org/10.1111/php.12860)

Site copyright: © 1998–2026 Lindsey, J. S.; Taniguchi, M.; Du, H.

## Terms — unresolved, read before shipping

PhotochemCAD publishes a **software** warranty disclaimer but **no explicit
data-reuse licence**, and the hosting page lists its licence as "Unknown".
These files are therefore redistributed here **without established
permission**, on the basis that this is a local research prototype that cites
the source.

**Before this goes into anything shipped, published or redistributed,
permission must be cleared with the authors** (contact listed on the site as
jslindse@ncsu.edu). Treat that as a blocker, not a formality.

## Known characteristics of the data

Handled explicitly in `prop2mol/spectrum.py`; see `MeasuredSpectrum`.

- **Negative ε values.** 19 of the 35 files contain negative points from
  instrument baseline drift, down to −1323 for ZnTPP. Negative absorbance is
  unphysical, so values are clamped to zero on load and the count is retained
  and reported.
- **Non-uniform grids.** Step size varies between files (1.0 nm, 0.25 nm) and
  within some (nile red averages ~0.28 nm). Interpolation uses the actual
  abscissa.
- **Finite, varying ranges.** From 230–340 nm (naphthalene) to 200–800 nm
  (methylene blue). Outside its range a curve returns ε = 0, which is an
  *assumption*, not a measurement — scoring warns when a spec window falls
  outside the measured range.
- **Tabulated maximum ≠ curve peak.** For tetracene, pentacene, perylene and
  nile red, the database's single tabulated maximum is not the curve's global
  peak. Run `python -m prop2mol validate` for the comparison.
- **Solvents vary** and are recorded per compound in `../chromophores.csv`.
  None of these is a solid film, which is what an actual filter would be.

## Re-downloading

The IDs are in the `source_ref` column of `../chromophores.csv`. The loader
derives each filename from that column, so adding a curve means dropping
`{ID}.absorption.txt` into this directory — no code change needed.
