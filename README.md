# Prop2Mol

Inverse design of optical materials: you state what you want light to do, and
the tool finds a molecule that does it — or tells you no molecule can.

This is a **working prototype of the pipeline**, not a validated scientific
tool. It runs end to end on real physics, with 38 of its 60 chromophores
driven by full measured absorption curves from a citable database, and it is
explicit at every step about which numbers are measured, which are textbook
rules, and which are placeholders.

```powershell
python -m prop2mol design "block 525-545 nm to OD 4, transmit above 620 nm at 75%, 2 mm thick"
```

```
Target specification:
  - absorb 525-545 nm to OD >= 4 (blocks 99.99%)
  - transmit 620-1100 nm to T >= 75%
  geometry: path 0.2 cm, concentration ceiling 0.05 M

1. [MEETS SPEC] rhodamine B: score 1.000 at 0.000375 M over 2 mm
  OK   absorb   525-545 nm: OD 4.46 vs 4 required (worst at 525 nm)
  OK   transmit 620-1100 nm: T 93.2% vs 75% required (worst at 669 nm)
  note: band shape from the measured curve (220-700 nm), not a Gaussian placeholder
  note: band data measured, from PhotochemCAD N11 (doi:10.1111/php.12860);
        transcription not independently checked
  note: WARNING: these spec windows fall partly outside the measured range,
        where eps is ASSUMED zero rather than known: 620-1100 nm
```

There is also a local web UI for the same pipeline, which plots candidates
against the spec and hatches the wavelengths where no data exists:

```powershell
python -m prop2mol serve
```

## Why this shape

The hard part of an inverse-design product is not generating candidates. It is
not answering confidently when the answer should be "that is impossible" or "I
don't know". Four design choices follow from that, and they are the parts of
this prototype worth keeping:

**1. A physics gate runs before any search.** `feasibility.py` checks the spec
against bounds that hold for every molecule, not just the ones in the library:

- A block window and a pass window cannot overlap.
- A molecular absorption band has a minimum width (~400 cm⁻¹ in solution, from
  vibronic and solvent broadening) and smooth tails. So **OD 4 at 540 nm with
  90 % transmission 5 nm away is unachievable by any molecule** — and the right
  answer is a thin-film interference filter, because a sharp spectral edge is a
  structural effect, not a molecular one. The gate says exactly that.
- Reaching a target OD needs ε·c·l. With a thickness and concentration ceiling
  fixed, that implies a required ε; above ~5×10⁵ M⁻¹cm⁻¹ no known organic
  chromophore qualifies, so the fix is a thicker layer, not a better molecule.

Try it:

```powershell
python -m prop2mol design "block 535-540 nm to OD 4, transmit above 545 nm at 90%, 2 mm thick"
```

It refuses to rank anything and exits non-zero. Without this gate, the tool
would have returned its least-bad dye and looked just as confident as it does
on the solvable spec above.

**2. Error bars propagate into the ranking.** A predicted λmax has real
uncertainty. `generate.py` scores every candidate at its prediction *and at
both edges of its error bar*, then ranks on the **worst case**. A candidate
whose pass window only stays open if the prediction is exact is not a real
candidate, and this routinely demotes the naive top hit.

**3. Predictors refuse to extrapolate.** The cyanine chain rule raises
`OutOfDomain` above n = 4 rather than inventing a 1200 nm dye, because that is
where the linear rule actually breaks down. Every prediction carries its
method, its provenance and its domain caveats.

**4. The library distinguishes "nothing absorbs there" from "nobody looked".**
Ask for absorption at 2.3 µm — the Mg-OH band that identifies chrysotile — and
every molecule in the seed set returns OD 0, because the reddest one is
indocyanine green at 780 nm and no measured curve reaches past 847 nm. Scored
naively that comes back as sixty molecules failing the spec, which reads as a
result about molecules. It is not; it is a hole in the data. `blind_windows()`
compares each absorb window against the span the library actually covers
(~200–890 nm) and refuses, naming the gap. `--force` still shows the zeros.

The asymmetry is deliberate: a *pass* window out past the data is **not**
refused. There, "probably transparent, nobody checked" is a useful answer, and
the scorer already credits it while flagging the credit as unmeasured —
refusing it would reject legitimate specs like a visible blocker with an open
NIR window.

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Spec | `spec.py` | Plain language → auditable `TargetSpec`. Rule-based, not an LLM. |
| Gate | `feasibility.py` | Physical bounds. Stops impossible specs here. |
| Forward model | `spectrum.py` | Measured curves where available, else Gaussian bands → ε(λ) → Beer–Lambert. |
| Coverage gate | `library.py` | Refuses absorb windows outside the data's reach, instead of scoring them zero. |
| Retrieval | `search.py` | Rank 60 known chromophores; then two-dye blends. |
| Prediction | `predict.py` | Structure → λmax, with uncertainty and a declared domain. |
| Generation | `generate.py` | Propose design hypotheses; rank on worst case. |
| Scoring | `score.py` | Solve for the best concentration; aggregate strictly; report measured coverage. |
| Transport | `serialize.py` | Results → JSON, provenance and coverage as first-class fields. |
| UI | `webui.py` + `static/` | Local web page; stdlib server, hand-written SVG, no network. |

Two scoring details that change what the ranking means:

- **Concentration is solved for, not assumed.** A dye is not intrinsically good
  or bad; it is good *at some loading*. Raising concentration deepens the block
  window but also closes the pass window, so there is a genuine optimum. Each
  candidate is scored at its own best loading, which makes the ranking a
  property of the molecule.
- **The aggregate is a weighted geometric mean, and each window is judged at
  its worst point.** These are requirements, not preferences: a candidate that
  blacks out the pass window must score near zero, not get half marks for the
  window it did satisfy. A filter that leaks at one wavelength leaks.

## Physics that is actually right here

- Bands are Gaussian **in wavenumber (energy) space**, not wavelength. A band
  symmetric in energy is skewed in wavelength, and the skew grows toward the
  red. Modelling in nm is a common and avoidable error; there is a test
  pinning the asymmetry.
- Beer–Lambert: `A = ε·c·l`, `T = 10^-A`. Absorbances of independent species
  add, which is why `evaluate_mixture` can cover a block window wider than any
  single band.
- Band area ↔ oscillator strength, so `Band.from_oscillator_strength`
  conserves intensity: double the width, halve the peak.
- Woodward–Fieser rules for dienes and enones, implemented with their real
  increments and confined to their real domain.
- The absorber-strength bound asks two separate questions, because *"no single
  band can do this"* and *"nothing can do this"* deserve different answers.
  The floor — what a band would need sitting at its own peak with the whole
  concentration budget — is genuinely impossible to beat, since splitting that
  budget across a blend only makes each component's job harder. A window that
  merely exceeds what one band can hold is reported as hard and handed to the
  blend search, which is what that search is for.

## Data provenance

`data/chromophores.csv` holds 60 chromophores in two tiers, tracked **per
band** rather than per molecule:

| Tier | Count | Meaning |
|---|---|---|
| `measured_database` | 30 | PhotochemCAD: measured absorption, ε directly |
| `measured_absorption` | 2 | FPbase: measured absorption, normalised × scaleFactor |
| `excitation_proxy` | 1 | FPbase: an **excitation** spectrum standing in for absorption |
| `mixed` | 5 | Measured maximum + a recalled secondary band |
| `literature_approx` | 22 | Recalled, **no citable source**. Placeholders. |

Sources:

- **PhotochemCAD** (Lindsey Lab, NC State) — Taniguchi, M.; Lindsey, J. S.,
  *Photochem. Photobiol.* **2018**, 94, 290–327,
  [doi:10.1111/php.12860](https://doi.org/10.1111/php.12860). 30 compounds.
- **FPbase** ([fpbase.org](https://www.fpbase.org/)) — the cyanines, which
  PhotochemCAD does not cover. No DOI exists for these spectra, so those rows
  cite a URL; `Chromophore.citation` falls back to it automatically.

Every sourced row carries its reference and it surfaces in search results.

`verified` is `false` on **every** row including the measured ones — it is
reserved for a second person checking the transcription, which has not
happened. A test enforces that.

### Sourcing the data changed the answers

This is the concrete argument for doing it. Recalled values vs measured:

| Compound | Recalled | Measured (PhotochemCAD) | Error |
|---|---|---|---|
| Anthracene | 375 nm, ε 7,900 | **356.25 nm, ε 9,700** | 19 nm |
| Nile red (both in dioxane) | 552 nm | **519.4 nm** | 33 nm |
| Fluorescein | 490 nm, ε 76,900 | **500.25 nm, ε 92,300** | 10 nm, 20 % |
| Crystal violet | ε 100,000 | **ε 75,800** | 32 % |
| Malachite green | ε 149,000 | **ε 77,200** | 93 % |
| Rhodamine B | 554 nm | **542.75 nm** | 11 nm |
| Coumarin 343 | CAS 55804-67-1 | **CAS 55804-65-4** | wrong compound |

On the 532 nm laser-blocker spec, the top three went from Cy3 / acridine
orange / β-carotene (all recalled) to **rhodamine 6G / eosin Y / rhodamine B**
(all measured) — and rhodamine 6G does it at 0.00028 M where the old answer
needed 0.0021 M, a 7.5× lower dye loading. The recalled data was not merely
imprecise; it pointed at the wrong molecules.

## Measured curves, not Gaussian placeholders

`data/spectra/` holds the **full measured absorption curve** for each of the 35
sourced compounds, downloaded from PhotochemCAD. Where a curve exists it drives
ε(λ) directly and the Gaussian band model is not used. See
[data/spectra/SOURCE.md](data/spectra/SOURCE.md) for provenance and the
unresolved licence question.

This mattered more than the λmax corrections did:

- **The Gaussian model was systematically over-optimistic.** On the 532 nm
  blocker spec, placeholder bands reported **100 %** transmission in the pass
  window. The measured curves give **92 %** — real spectra have vibronic tails
  and secondary features that a single Gaussian cannot represent.
- **The limiting wavelength is not where a smooth band says it is.** With
  Gaussians, the worst point in a pass window was always its nearest edge. With
  real data, rhodamine B's worst point is **669 nm**, deep inside the window, on
  a secondary feature.
- **Band width is no longer a placeholder**, which removes what had become the
  largest single source of error.

Three properties of real data are handled explicitly rather than assumed away
(`MeasuredSpectrum` in [spectrum.py](prop2mol/spectrum.py)):

| Reality | Handling |
|---|---|
| Negative ε from baseline drift (19 of 35 files, down to −1323) | Clamped to zero on load; count and raw minimum retained and reported |
| Non-uniform grids (1.0 nm, 0.25 nm, nile red ~0.28 nm) | Interpolation uses the actual abscissa, never an assumed step |
| Ranges vary (230–340 nm to 200–800 nm) | ε = 0 outside the range, but scoring **warns** that it is assumed, not known |

That last one is the important one. Outside a curve's measured range, an
uncovered pass window would otherwise look perfectly transparent when in truth
nothing is known about it. Every result naming such a window says so.

### A trap the curves resolved: the tabulated maximum is not the curve's peak

PhotochemCAD tabulates **one band per compound**, and it is *not* consistently
the most intense one. The curves settle it:

```
molecule                        tabulated  curve peak   peak eps  eps at tab.
pentacene                        578.00nm    301.00nm    509,200        7,200
nile red                         519.40nm    262.22nm     38,835       37,976
tetracene                        475.00nm    280.00nm    215,720       10,000
perylene                         435.75nm    252.75nm     52,299       38,500
```

For these four the tabulated field is the *visible* band; for acridine orange
(270.5 nm), alizarin (248 nm) and pyrene (241 nm) it is the UV global maximum
instead. A pipeline keyed on "the λmax" would rank dyes by UV absorption while
claiming to design a visible filter — and would have no way to notice.

`python -m prop2mol validate` prints this comparison and the clamped-negatives
report. The `eps at tab.` column also confirms the transcription: the curve's ε
at the tabulated wavelength matches the tabulated ε, so the mismatch is a real
property of the database, not a transcription error.

### The cyanines, and a measurement that is not the one we want

Cy3, Cy5 and Cy7 were the library's weakest data *and* the family the
generator proposes most often, so they were sourced separately from FPbase.
Two things came out of it worth keeping:

**Cy7 has no absorption spectrum anywhere in the source** — FPbase holds only
an *excitation* spectrum. Excitation and absorption are proportional only for
an ideal single-species sample; real excitation spectra are distorted by inner
filtering, detector response and monochromator bandpass. Rather than quietly
substituting one for the other, Cy7 gets its own provenance tier
(`excitation_proxy`) and every result that uses it carries a CAVEAT. The shape
is indicative, not quantitative.

**Two authoritative sources disagree on ε by 10 %.** Cross-checking FPbase
against Lumiprobe's product data:

| Dye | Lumiprobe λabs | Lumiprobe ε | FPbase λ | FPbase ε |
|---|---|---|---|---|
| Cyanine3 | 555 nm | 150,000 | 554 nm | **136,000** |
| Cyanine5 | 646 nm | 250,000 | 644 nm | 250,000 |
| Cyanine7 | 750 nm | 199,000 | 749 nm | 200,000 |

Maxima agree within 1–2 nm; Cy3's ε does not. ε is the less reliable quantity
even when both sources look authoritative — and since scoring solves for
concentration, a 10 % ε error is a 10 % error in the dye loading the tool
recommends. Lumiprobe states **no solvent** for any of these, so the cyanine
rows record solvent as `not stated`.

Incidentally, my recalled cyanine values were *good* — Cy3 550 vs 554, Cy5 649
vs 644, Cy7 750 vs 749. Unlike anthracene (19 nm out) or nile red (33 nm out),
recall happened to be fine here. That is not a reason to trust recall; it is a
reminder that you cannot tell which case you are in without checking.

### The bias that sourcing exposed

Sourcing the cyanines surfaced a defect that had been invisible while all the
data was equally bad. On a red-blocking spec:

```
1. [MEETS SPEC] brilliant blue FCF: score 1.000   <- band shape entirely a placeholder
   ...
   best measured candidate: Cy5, score 0.844      <- fails the pass window
```

Cy5 fails because its **real** blue shoulder drops transmission at 560 nm to
49.9 %. Brilliant blue FCF "passes" at 76.6 % because its band is an invented
Gaussian — smooth, narrow, and leaking nothing.

**Measured data makes a candidate look worse.** A real spectrum has shoulders
and tails that cost it points; a placeholder never pays that price. So ranking
measured and invented spectra in one list is biased *toward the invented ones*,
and the better your data gets, the worse your sourced candidates score.

The fix is not to force measured data to the top — the score gap is real given
the data, and reordering would falsify the result. Instead:

- `placeholder_bias_warning` detects when placeholder-led candidates outrank
  the best measured one and says so explicitly in the output.
- `--sourced-only` ranks only sourced spectra, so you compare like with like.

Run with `--sourced-only` and the honest answer appears: **no measured dye
meets that spec.** The apparent success was an artefact of invented data.

### Evidence: what the model predicts vs what the data supports

The same bias has a subtler form. Outside a curve's measured range ε is
assumed zero — which for a *pass* window reads as perfect transparency. So a
candidate whose spectrum stops early gets free credit for the gap in its own
data. Cy3's curve ends at 590 nm, so on a "transmit above 620 nm" spec it was
scoring a flawless pass window on **zero** measurements, and ranking first.

Every window now carries a **coverage** fraction: how much of it was actually
measured. A Gaussian band model reports 0.0 — defined everywhere, measured
nowhere — so one number covers both biases. Aggregated per candidate, that is
its **evidence**.

Two consequences:

- **Verdicts separate prediction from proof.** `CERTIFIED` means the spec is
  met *and* every window was fully measured. `UNVERIFIED (58% measured)` means
  the model says it is met but part of the claim rests on unmeasured
  wavelengths. A placeholder-band candidate can never be certified.
- **Evidence breaks ties in ranking**, ahead of data tier and concentration.
  This is where Cy3 gets demoted: at equal score, rhodamine B measures to
  700 nm and Cy3 to 590 nm, so rhodamine B leads.

```
1. [UNVERIFIED (58% measured)] rhodamine B: score 1.000 (evidence 58%)
  OK   absorb   525-545 nm: OD 4.46 vs 4 required (worst at 525 nm)
  WEAK transmit 620-1100 nm: T 93.2% vs 75% required [17% measured]
                                        <- credit from unmeasured region
```

Narrow the pass window to 620–690 nm, inside the measured range, and the same
dye comes back `[CERTIFIED] … (evidence 100%)`. Nothing about the chemistry
changed; the difference is whether anyone has looked.

For mixtures, coverage is the **minimum** across components: absorbances add,
so one unmeasured component leaves the total unknown.

Note this deliberately does *not* multiply the score by coverage. Unknown is
not the same as bad — a dye genuinely transparent at 800 nm shouldn't be
punished because nobody measured there. The score stays the physics
prediction; evidence reports separately how much to trust it.

### What is still unsourced

22 molecules have no citable source:

- **Indocyanine green** — FPbase has an entry but only an excitation spectrum
  and **no extinction coefficient**, so no absolute curve could be built.
- **Not in PhotochemCAD at all:** indigo, safranin O, brilliant blue FCF,
  azulene, coronene, CuPc, NADH, bilirubin.
- **In separate PhotochemCAD databases not yet ingested:** chlorophyll a
  (Natural Chlorophylls), lycopene (Carotenoids, 121 entries).
- **Others recalled:** BODIPY, DAPI, quinine, methyl red, tartrazine, C60,
  PCBM, terthiophene, sexithiophene, N719, acetone, azobenzene.

`python -m prop2mol library` prints this list.

### Licensing caveat

PhotochemCAD's pages carry a software warranty disclaimer but **no explicit
data-reuse licence**; the site is © 1998–2026 Lindsey, Taniguchi & Du, Lindsey
Lab, NC State. Redistributing these values in a product would need permission
clarified with the authors.

FPbase is worse, because its terms disagree with themselves: the Policy section
says the data are free of copyright restrictions for both non-commercial and
commercial use, the License section puts the site under CC BY-SA 4.0, and the
disclaimer says it cannot grant unrestricted permission regarding use of the
data. Those cannot all be true at once.

**This is why the curves are not in this repository.** Publishing them here
would be redistribution under terms nobody has actually granted, so
`data/spectra/*.txt` is gitignored and `fetch_spectra.py` downloads them from
the original sources on demand — the normal arrangement for third-party data.
What *is* committed is `data/spectra/SOURCE.md`, the provenance record: the
licence position belongs in the repo even though the data does not.

Note that the tabulated λmax and ε values in `data/chromophores.csv` *are*
committed, with DOIs. Individual measured constants cited to their source are a
different matter from redistributing whole datasets, but if this ever becomes a
product rather than a prototype, that distinction is worth putting to a lawyer
rather than to me.

### This project's own licence

The code, tests and docs are [MIT](LICENSE). That covers what this project
wrote; it cannot and does not grant rights over the third-party data described
above, which is precisely why the curves are fetched rather than shipped.
[`NOTICE.md`](NOTICE.md) spells out that boundary, so nobody reads the MIT
grant as permission over PhotochemCAD's or FPbase's data.

## What is still not real, stated plainly

- **The 25 unsourced molecules still use Gaussian placeholders** for width, and
  often for ε, with all the over-optimism the curves just exposed. They are
  ranked in the same list as measured compounds — flagged, but not penalised. A
  production version should either penalise them or refuse to rank them against
  measured data at all.
- **Generated candidates are still Gaussians**, necessarily: there is no
  measured curve for a molecule nobody has made. So the generator's output is
  not directly comparable to the measured library, and it carries the same
  optimism the curves just corrected in the library.
- **Unmeasured regions of a *block* window are not penalised beyond scoring
  zero there.** That direction is conservative, so it needs no correction —
  but it does mean a spec reaching past every curve is unsatisfiable rather
  than merely uncertain.
- **ε is a class placeholder on unsourced rows.** Where the CSV is blank, the
  loader substitutes a default and records it in `extra["estimated_fields"]`,
  which surfaces in every result. A candidate's rank depends on ε as much as on
  λmax.
- **Solvent mismatch is unmodelled.** Measured values come in whatever solvent
  the measurement used — ethanol, PBS, pyridine, cyclohexane. A real filter is
  a solid film, which is a different environment again, typically red-shifted
  and broadened. The solvent is recorded and reported, but no correction is
  applied.
- **Generated candidates are design hypotheses, not molecules.** A chromophore
  family plus a substitution pattern with a predicted λmax. The SMILES sketches
  for the streptocyanine series are real structures for that class; nothing
  else is a concrete structure.
- **Nothing is checked for synthesisability, photostability, solubility or
  toxicity.** `design_risk_notes` names each of these on every candidate rather
  than omitting them.
- **Absorption only.** No refractive index, no reflection, no scattering, no
  aggregation. Absorption and n(λ) are linked by the Kramers–Kronig relations,
  so a strong narrow band always brings strong dispersion beside it — flagged
  in every report, not modelled.
- **No RDKit.** Not installed here, so SMILES are carried as strings and never
  validated or used for structure-based featurisation.

## Install and run

Needs Python 3.10+ and numpy (3.13.12 and numpy 2.4.4 here).

### Fetch the measured spectra first

The 38 measured absorption curves are **not committed**. PhotochemCAD grants no
data-reuse licence and FPbase's terms contradict themselves (see
[Licensing caveat](#licensing-caveat)), so this repository does not republish
them. Download them from the original sources:

```powershell
python fetch_spectra.py
```

Standard library only — no extra dependencies. The script reads the
`source_ref` column of `data/chromophores.csv`, so it needs no list of its own,
and it verifies that each FPbase curve really is normalised to 1.0 before
applying the `scaleFactor` that puts it back on an absolute ε scale. If that
convention ever changes, the fetch fails loudly rather than silently rescaling
every ε in the library.

Without the curves Prop2Mol still runs: the 38 affected molecules fall back to
the Gaussian band model, which every result already flags as `0% measured`, and
the 20 curve-dependent tests skip rather than fail. That fallback is less
accurate in a way the output states — it is not a silent degradation.

### The web UI

```powershell
python -m prop2mol serve
```

Opens a local page on `127.0.0.1:8765` for the `design` command. Standard
library only: `http.server` plus hand-written SVG, so there is no framework
and no charting bundle, and the page loads nothing from the network — no CDN,
no fonts, no analytics. A test asserts that, because a tool whose entire
argument is provenance has no business posting the user's spec to a third
party in order to draw a chart.

The plot is a filter-specification chart rather than a generic line chart,
and three choices in it carry most of the value:

- **Both requirement types live on one axis.** A block window says
  transmittance must be *below* a line; a pass window says *above*. Each is
  drawn as a shaded forbidden region, so a curve straying into one is visibly
  failing rather than failing in a number somewhere.
- **The y axis is logarithmic**, because OD 4 is 0.01% transmission and would
  sit indistinguishably on the zero line of a linear axis.
- **Wavelengths with no measured data are hatched.** This is the point of the
  whole exercise. Outside a measured curve's range ε is *assumed* zero, which
  draws as perfect transparency — pixel-identical to a wavelength that was
  measured and found transparent, and meaning something entirely different.
  Without the hatching a clean chart would quietly launder an absence of data
  into an apparent result.

Every candidate carries its provenance tier and per-window measured coverage
as a chip in the card, not in a tooltip. A blend reports the tier of its
*weakest* component, since one measured dye must not disguise an invented
partner.

**The dye-loading slider** overrides the concentration the ranking solved for,
and shows what the override costs. Taking rhodamine 6G off its optimum of
500 µM:

| Loading | Score | Block 520–545 | Pass 600–1100 |
|---|---|---|---|
| 79 µM (1/6.3×) | 0.436 | OD 0.76 **fails** | T 98.8% ok |
| 500 µM (optimum) | 1.000 | OD 4.79 ok | T 92.9% ok |
| 3.97 mM (7.9×) | 0.835 | OD 38.1 ok | T 55.8% **fails** |

That is the whole reason concentration is solved for rather than assumed: the
optimum is a genuine balance point with a different failure on each side, and
the slider makes it something you can feel rather than take on trust. The
optimum stays on the chart as a dotted ghost curve while you drag, because the
override is only informative as a comparison.

It recomputes in the browser with no round trip, which is legitimate only
because Beer–Lambert is linear in concentration: absorbance scales by a
constant, and the worst wavelength in a window cannot move, since scaling by a
positive constant does not change which point is the extremum. Both
properties are pinned in `TestConcentrationScaling`, along with a test that
reimplements the browser's arithmetic in Python and holds it against real
`evaluate()` calls across five decades — the slider's maths lives in
JavaScript, where the suite cannot otherwise reach it.

`--host` exists and is a foot-gun: there is no authentication, so binding
anything but loopback publishes the whole library to whoever can reach the
port.

### Run the tests

```powershell
python -m unittest discover -s tests -v
```

147 tests, all passing (127 passing and 20 skipped before you fetch the
curves). The three worth reading are
`TestFeasibility.test_impossible_edge_is_rejected`,
`TestBlindWindows.test_blind_refusal_is_not_the_impossible_refusal` and
`TestRobustness.test_error_bar_demotes_fragile_candidate` — they pin the
behaviours that make the tool honest rather than merely plausible.

Other commands:

```powershell
python -m prop2mol library
```

```powershell
python -m prop2mol spectrum "methylene blue" --conc 1e-5
```

```powershell
python -m prop2mol validate
```

```powershell
python -m prop2mol rules
```

`library` also prints the wavelength windows where the seed data has no band
at all — so an empty result can be read as "the library is blind here" rather
than "no such molecule exists".

## Continuing the data work

Done: `doi`/`source_ref` columns, per-band provenance tiers, 35 of 60
molecules sourced to PhotochemCAD with solvents recorded.

Done: full measured curves ingested for all 35 sourced compounds; band width
and shape now come from measurement rather than class placeholders.

Also done: cyanines sourced from FPbase with absorption curves (Cy3, Cy5), an
explicitly flagged excitation proxy (Cy7), and a vendor cross-check.
Also done: measured-coverage weighting, so partially-measured windows no
longer score as if they were fully known.

Next, in order of value:

1. **Clear the data licences — both of them.** PhotochemCAD states no
   data-reuse terms; FPbase's terms page contradicts itself (public-domain
   wording in one section, CC BY-SA 4.0 in another). Share-alike in particular
   would have product implications. This is a blocker for anything shipped,
   not a formality — see [data/spectra/SOURCE.md](data/spectra/SOURCE.md).
2. **Resolve the Cy3 ε disagreement** and find a real absorption spectrum for
   Cy7 and an ε for indocyanine green. Primary literature or a measured
   spectrum from a supplier that states its solvent.
3. **Add the adjacent PhotochemCAD databases**: Natural Chlorophylls (fixes
   chlorophyll a), Carotenoids (121 entries, fixes lycopene).
4. **Set `verified=true` properly** — a second person checks each
   transcription. The test asserting all-false will then need to become a
   per-row provenance check.
5. **Scale beyond curated sets.** PubChem and the NIST Chemistry WebBook for
   breadth; the dye/chromophore collections curated for ML work hold tens of
   thousands of λmax/ε records with solvent.
6. **The proprietary move:** a vision model that digitises spectra from plots
   in papers and patents, with an LLM extracting the measurement conditions.
   Millions of spectra exist only as figures. That database is a better moat
   than any model — and note that the PhotochemCAD authors themselves have
   published on how unreliable retrieved spectral values are, which is the
   problem such a pipeline has to beat.

## Honest next steps, in order of value

1. **Real data** (above). Everything downstream is limited by it.
2. **Swap the predictor.** `predict.py` is a clean seam: anything exposing
   `structure -> Prediction(λmax, uncertainty, provenance)` drops in. Options,
   cheapest first: a trained ML model on SMILES (milliseconds), semi-empirical
   sTDA-xTB (seconds), TD-DFT (minutes to hours). Keep the uncertainty — the
   worst-case ranking depends on it.
3. **Real generation.** Replace `enumerate_designs` with a generative model
   over molecular graphs, scored by the fast predictor. This is where RDKit
   becomes a hard dependency.
4. **Synthesisability as a filter, not a note.** AiZynthFinder or ASKCOS, with
   candidates lacking a route demoted rather than flagged.
5. **Per-component mixture optimisation.** `search_mixtures` currently
   optimises one shared concentration scale over a greedy prefilter, so it can
   miss a pair of individually mediocre dyes that complement each other. The
   real version optimises per-component loadings over the full set.
6. **Then the second property tier.** Refractive index, Tg, melting point,
   thermal stability — bulk properties, predictable with lower confidence.
   Mechanical and manufacturing properties need data on a specific processed
   material and do not belong to a molecule at all.

## Where an LLM belongs

Not in inventing molecules or recalling their spectra — it will confidently
make both up. The spec parser here is deliberately rule-based so the
requirement stays auditable and correctable. An LLM is a good **front end**
(messy phrasing → this structure, shown back for confirmation), a good
**orchestrator** (sequencing retrieval, prediction, validation), and a good
**explainer** of results. The VLM job — digitising spectra from published
figures — is the highest-value AI piece in the whole design.



