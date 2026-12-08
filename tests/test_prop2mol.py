"""Tests for Prop2Mol.

Run with:  python -m unittest discover -s tests -v

The physics tests check against values that can be computed by hand or looked
up, not against the code's own output. The ones worth reading are
``TestFeasibility.test_impossible_edge_is_rejected`` and
``TestRobustness.test_error_bar_demotes_fragile_candidate`` -- they pin the two
behaviours that make the tool honest rather than merely plausible.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prop2mol.feasibility import check_feasibility
from prop2mol.generate import enumerate_designs, evaluate_robust
from prop2mol.library import SPECTRA_DIR, Library
from prop2mol.predict import (
    OutOfDomain,
    cyanine_chain,
    oligomer_fit,
    to_chromophore,
    woodward_fieser_diene,
    woodward_fieser_enone,
)
from prop2mol.score import evaluate, evaluate_mixture
from prop2mol.search import placeholder_bias_warning, search_library
from prop2mol.serialize import PROVENANCE_TIERS, run_design
from prop2mol.webui import STATIC_DIR, build_handler
from prop2mol.spec import (
    AbsorbWindow,
    SpecParseError,
    TargetSpec,
    TransmitWindow,
    parse_spec,
)
from prop2mol.spectrum import (
    Band,
    Chromophore,
    MeasuredSpectrum,
    cm1_to_nm,
    nm_to_cm1,
    wavelength_grid,
)

# The measured curves are third-party data and are not committed (see
# .gitignore and data/spectra/SOURCE.md). Tests that need them skip rather
# than fail on a fresh clone; `python fetch_spectra.py` downloads them.
#
# This gates only the tests that genuinely read a downloaded curve -- the
# physics, parsing, feasibility and predictor tests, and the MeasuredSpectrum
# tests built on temp files, all run regardless, so a clone with no data still
# exercises most of the suite.
SPECTRA_AVAILABLE = any(SPECTRA_DIR.glob("*.absorption.txt"))

requires_curves = unittest.skipUnless(
    SPECTRA_AVAILABLE,
    "measured spectra not downloaded; run `python fetch_spectra.py`",
)


class TestSpectrumPhysics(unittest.TestCase):
    def test_wavenumber_roundtrip(self):
        self.assertAlmostEqual(float(nm_to_cm1(500.0)), 20000.0, places=6)
        self.assertAlmostEqual(float(cm1_to_nm(20000.0)), 500.0, places=6)

    def test_band_peaks_at_lambda_max(self):
        band = Band(500.0, 100000.0, fwhm_cm1=1500.0)
        self.assertAlmostEqual(float(band.epsilon(500.0)), 100000.0, places=3)
        self.assertLess(float(band.epsilon(450.0)), 100000.0)
        self.assertLess(float(band.epsilon(560.0)), 100000.0)

    def test_fwhm_is_half_height_in_wavenumber_space(self):
        band = Band(500.0, 1.0, fwhm_cm1=2000.0)
        nu0 = nm_to_cm1(500.0)
        half_lo = cm1_to_nm(nu0 - 1000.0)
        half_hi = cm1_to_nm(nu0 + 1000.0)
        self.assertAlmostEqual(float(band.epsilon(half_lo)), 0.5, places=6)
        self.assertAlmostEqual(float(band.epsilon(half_hi)), 0.5, places=6)

    def test_band_is_asymmetric_in_wavelength(self):
        # A band symmetric in energy must be skewed in wavelength, with the
        # longer-wavelength side wider. This is the reason for modelling in
        # wavenumbers.
        band = Band(700.0, 1.0, fwhm_cm1=2000.0)
        nu0 = nm_to_cm1(700.0)
        red_half = float(cm1_to_nm(nu0 - 1000.0))
        blue_half = float(cm1_to_nm(nu0 + 1000.0))
        self.assertGreater(red_half - 700.0, 700.0 - blue_half)

    def test_beer_lambert(self):
        chromo = Chromophore("test", [Band(500.0, 10000.0, 2000.0)])
        # A = eps * c * l = 10000 * 1e-4 * 1 = 1.0 -> T = 0.1
        self.assertAlmostEqual(
            float(chromo.absorbance(500.0, 1e-4, 1.0)), 1.0, places=6
        )
        self.assertAlmostEqual(
            float(chromo.transmittance(500.0, 1e-4, 1.0)), 0.1, places=6
        )

    def test_od_target_inverts_beer_lambert(self):
        chromo = Chromophore("test", [Band(532.0, 125000.0, 1000.0)])
        conc = chromo.conc_for_od(532.0, 4.0, path_cm=0.2)
        self.assertAlmostEqual(
            float(chromo.absorbance(532.0, conc, 0.2)), 4.0, places=6
        )

    def test_bands_add_in_epsilon(self):
        chromo = Chromophore(
            "two-band",
            [Band(400.0, 1000.0, 2000.0), Band(400.0, 3000.0, 2000.0)],
        )
        self.assertAlmostEqual(float(chromo.epsilon(400.0)), 4000.0, places=3)

    def test_oscillator_strength_conserved_under_broadening(self):
        narrow = Band.from_oscillator_strength(500.0, 0.8, fwhm_cm1=1000.0)
        wide = Band.from_oscillator_strength(500.0, 0.8, fwhm_cm1=4000.0)
        self.assertAlmostEqual(narrow.oscillator_strength(), 0.8, places=6)
        self.assertAlmostEqual(wide.oscillator_strength(), 0.8, places=6)
        # Same intensity spread over four times the width -> quarter the peak.
        self.assertAlmostEqual(
            narrow.epsilon_max / wide.epsilon_max, 4.0, places=3
        )

    def test_rejects_bad_band_parameters(self):
        with self.assertRaises(ValueError):
            Band(-10.0, 1000.0)
        with self.assertRaises(ValueError):
            Band(500.0, 1000.0, fwhm_cm1=0.0)
        with self.assertRaises(ValueError):
            Band(500.0, 1000.0, shape="square")  # type: ignore[arg-type]


class TestSpecParser(unittest.TestCase):
    def test_decimal_wavelengths_survive_clause_splitting(self):
        """A decimal point is not a sentence break.

        The clause splitter used to treat every "." as a separator, so
        "absorb 287.5-289 nm to OD 3" broke into "absorb 287" and
        "5-289 nm to OD 3". Neither fragment parses as a window, so the
        requirement disappeared *without any warning* and the spec was scored
        on the clauses that happened to survive -- returning CERTIFIED for a
        filter that had never been asked to block anything.

        Silent loss of a requirement is the worst failure mode this parser
        has: a refusal is safe, a confident answer to a different question is
        not. Spectral lines are quoted to a decimal as a matter of course
        (Mg I 285.2 nm, Na I 589.0 nm), so this was not an exotic input.
        """
        spec = parse_spec(
            "transmit 284-286 nm at 80%, absorb 287.5-289 nm to OD 3"
        )
        self.assertEqual(len(spec.absorb), 1, "the block window was dropped")
        self.assertEqual(len(spec.transmit), 1)
        self.assertAlmostEqual(spec.absorb[0].lo_nm, 287.5)
        self.assertAlmostEqual(spec.absorb[0].hi_nm, 289.0)

    def test_decimal_in_both_windows(self):
        spec = parse_spec(
            "absorb 285.0-285.4 nm to OD 3, transmit 288.0-288.4 nm at 80%"
        )
        self.assertAlmostEqual(spec.absorb[0].lo_nm, 285.0)
        self.assertAlmostEqual(spec.absorb[0].hi_nm, 285.4)
        self.assertAlmostEqual(spec.transmit[0].lo_nm, 288.0)
        self.assertAlmostEqual(spec.transmit[0].hi_nm, 288.4)

    def test_full_stop_still_separates_clauses(self):
        """The fix must not swing the other way and join real sentences.

        Guarding on the character *before* the dot would keep "OD 4. transmit"
        as one clause and lose the second requirement -- the same silent loss,
        merely relocated. Only a following digit makes a dot a decimal point.
        """
        spec = parse_spec(
            "absorb 520-545 nm to OD 4. transmit above 600 nm at 80%"
        )
        self.assertEqual(len(spec.absorb), 1)
        self.assertEqual(len(spec.transmit), 1, "the pass window was dropped")

    def test_decimal_elsewhere_in_the_clause(self):
        spec = parse_spec(
            "block to OD 2.5 at 589.0 nm, transmit above 700 nm at 90%"
        )
        self.assertEqual(len(spec.absorb), 1)
        self.assertAlmostEqual(spec.absorb[0].min_od, 2.5)
        self.assertEqual(len(spec.transmit), 1)

    def test_range_and_sided(self):
        spec = parse_spec(
            "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%, "
            "2 mm thick"
        )
        self.assertEqual(len(spec.absorb), 1)
        self.assertEqual(len(spec.transmit), 1)
        self.assertAlmostEqual(spec.absorb[0].lo_nm, 520.0)
        self.assertAlmostEqual(spec.absorb[0].hi_nm, 545.0)
        self.assertAlmostEqual(spec.absorb[0].min_od, 4.0)
        self.assertAlmostEqual(spec.transmit[0].lo_nm, 600.0)
        self.assertAlmostEqual(spec.transmit[0].min_transmittance, 0.8)
        self.assertAlmostEqual(spec.path_cm, 0.2)

    def test_single_wavelength_gets_a_width_and_a_warning(self):
        spec = parse_spec("block at 1064 nm to OD 5")
        self.assertEqual(len(spec.absorb), 1)
        self.assertLess(spec.absorb[0].lo_nm, 1064.0)
        self.assertGreater(spec.absorb[0].hi_nm, 1064.0)
        self.assertTrue(
            any("read as a" in w for w in spec.warnings),
            "widening a single wavelength must be reported as an assumption",
        )

    def test_micron_units(self):
        spec = parse_spec("absorb between 3 and 4 um to OD 2, 1 mm thick")
        self.assertAlmostEqual(spec.absorb[0].lo_nm, 3000.0)
        self.assertAlmostEqual(spec.absorb[0].hi_nm, 4000.0)

    def test_defaults_are_warned_about(self):
        spec = parse_spec("absorb 400-500 nm")
        self.assertTrue(any("no OD stated" in w for w in spec.warnings))
        self.assertTrue(any("thickness" in w for w in spec.warnings))

    def test_unparseable_request_raises(self):
        with self.assertRaises(SpecParseError):
            parse_spec("make me something really cool and shiny")
        with self.assertRaises(SpecParseError):
            parse_spec("")

    def test_reversed_range_is_normalised(self):
        spec = parse_spec("absorb 560-520 nm to OD 3")
        self.assertLess(spec.absorb[0].lo_nm, spec.absorb[0].hi_nm)


class TestFeasibility(unittest.TestCase):
    def test_overlapping_windows_are_impossible(self):
        spec = TargetSpec(
            absorb=[AbsorbWindow(500.0, 600.0, 4.0)],
            transmit=[TransmitWindow(550.0, 650.0, 0.8)],
        )
        report = check_feasibility(spec)
        self.assertTrue(report.impossible)
        self.assertTrue(
            any(i.code == "overlapping_windows" for i in report.issues)
        )

    def test_impossible_edge_is_rejected(self):
        # OD 4 at 540 nm with 90% transmission 5 nm away is a steeper edge
        # than any molecular band provides.
        spec = TargetSpec(
            absorb=[AbsorbWindow(535.0, 540.0, 4.0)],
            transmit=[TransmitWindow(545.0, 700.0, 0.9)],
            path_cm=0.2,
        )
        report = check_feasibility(spec)
        self.assertTrue(
            report.impossible or report.hard,
            "a 5 nm guard band at OD 4 must be flagged",
        )
        self.assertTrue(any(i.code == "edge_too_steep" for i in report.issues))

    def test_generous_guard_band_is_feasible(self):
        spec = TargetSpec(
            absorb=[AbsorbWindow(520.0, 545.0, 4.0)],
            transmit=[TransmitWindow(640.0, 800.0, 0.8)],
            path_cm=0.2,
        )
        report = check_feasibility(spec)
        self.assertFalse(report.impossible)
        self.assertFalse(
            any(i.code == "edge_too_steep" for i in report.issues),
            "a ~100 nm guard band should not trip the edge check",
        )

    def test_absorber_strength_bound(self):
        # OD 6 through a 1 micron film at micromolar: no chromophore is that
        # strong.
        spec = TargetSpec(
            absorb=[AbsorbWindow(530.0, 540.0, 6.0)],
            transmit=[TransmitWindow(700.0, 900.0, 0.8)],
            path_cm=1e-4,
            max_conc_M=1e-6,
        )
        report = check_feasibility(spec)
        self.assertTrue(report.impossible)
        self.assertTrue(
            any(i.code == "no_absorber_strong_enough" for i in report.issues)
        )

    def test_wide_window_suggests_a_mixture(self):
        spec = TargetSpec(
            absorb=[AbsorbWindow(400.0, 700.0, 2.0)],
            transmit=[TransmitWindow(900.0, 1100.0, 0.8)],
        )
        report = check_feasibility(spec)
        self.assertTrue(any(i.code == "needs_mixture" for i in report.issues))

    def test_kramers_kronig_is_always_noted(self):
        spec = TargetSpec(
            absorb=[AbsorbWindow(500.0, 520.0, 2.0)],
            transmit=[TransmitWindow(700.0, 900.0, 0.8)],
        )
        report = check_feasibility(spec)
        self.assertTrue(
            any(i.code == "kramers_kronig" for i in report.issues)
        )


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.spec = TargetSpec(
            absorb=[AbsorbWindow(525.0, 540.0, 3.0)],
            transmit=[TransmitWindow(650.0, 800.0, 0.8)],
            path_cm=0.2,
        )

    def test_well_placed_absorber_meets_spec(self):
        good = Chromophore(
            "well-placed", [Band(532.0, 200000.0, 900.0)], verified=True
        )
        result = evaluate(good, self.spec)
        self.assertTrue(result.all_met, result.describe())
        self.assertGreater(result.score, 0.99)

    def test_misplaced_absorber_fails(self):
        bad = Chromophore("misplaced", [Band(700.0, 200000.0, 900.0)])
        result = evaluate(bad, self.spec)
        self.assertFalse(result.all_met)
        self.assertLess(result.score, 0.5)

    def test_broad_absorber_cannot_satisfy_both_windows(self):
        # A band wide enough to cover the block window also closes the pass
        # window, so the optimiser can only trade one off against the other
        # and no concentration satisfies both.
        broad = Chromophore("too broad", [Band(560.0, 200000.0, 9000.0)])
        result = evaluate(broad, self.spec)
        self.assertFalse(result.all_met)
        sats = [w.satisfaction for w in result.windows]
        self.assertLessEqual(
            result.score,
            max(sats) + 1e-9,
            "an aggregate must never exceed its best component",
        )
        self.assertTrue(
            all(s < 1.0 for s in sats),
            "neither window should be fully met at the compromise optimum",
        )

    def test_violated_window_drags_aggregate_below_the_mean(self):
        # This is the reason for a geometric rather than arithmetic mean: a
        # candidate that blacks out the pass window must score near zero, not
        # get half marks for the window it did satisfy.
        opaque = Chromophore("opaque", [Band(700.0, 300000.0, 6000.0)])
        result = evaluate(opaque, self.spec, conc_M=1e-3)
        sats = [w.satisfaction for w in result.windows]
        arithmetic_mean = sum(sats) / len(sats)
        self.assertLess(min(sats), 0.01, "the pass window should be shut")
        self.assertLess(result.score, arithmetic_mean)
        self.assertLess(result.score, 0.05)

    def test_concentration_is_optimised_not_assumed(self):
        chromo = Chromophore("tunable", [Band(532.0, 150000.0, 1000.0)])
        optimised = evaluate(chromo, self.spec)
        too_dilute = evaluate(chromo, self.spec, conc_M=1e-9)
        too_concentrated = evaluate(chromo, self.spec, conc_M=0.05)
        self.assertGreaterEqual(optimised.score, too_dilute.score)
        self.assertGreaterEqual(optimised.score, too_concentrated.score)

    def test_unsourced_data_is_flagged_in_notes(self):
        chromo = Chromophore(
            "guesswork",
            [Band(532.0, 150000.0, 1000.0)],
            provenance="literature_approx",
            verified=False,
        )
        result = evaluate(chromo, self.spec)
        self.assertTrue(any("NO citable source" in n for n in result.notes))

    def test_sourced_data_cites_its_doi_in_notes(self):
        chromo = Chromophore(
            "measured thing",
            [Band(532.0, 150000.0, 1000.0)],
            provenance="measured_database",
            doi="10.1111/php.12860",
            source_ref="PhotochemCAD X01",
        )
        result = evaluate(chromo, self.spec)
        self.assertTrue(any("10.1111/php.12860" in n for n in result.notes))
        self.assertTrue(any("PhotochemCAD X01" in n for n in result.notes))

    def test_worst_point_governs_a_window(self):
        chromo = Chromophore("edge-fail", [Band(525.0, 200000.0, 700.0)])
        result = evaluate(chromo, self.spec, conc_M=1e-4)
        absorb_win = next(w for w in result.windows if w.kind == "absorb")
        # The far edge of the block window, not the centre, must be reported.
        self.assertGreater(absorb_win.worst_nm, 530.0)

    def test_mixture_beats_components_on_a_wide_window(self):
        wide = TargetSpec(
            absorb=[AbsorbWindow(450.0, 650.0, 2.0)],
            transmit=[TransmitWindow(850.0, 1050.0, 0.7)],
            path_cm=0.2,
        )
        blue = Chromophore("blue absorber", [Band(470.0, 120000.0, 2000.0)])
        red = Chromophore("red absorber", [Band(630.0, 120000.0, 2000.0)])
        mix = evaluate_mixture([blue, red], wide)
        self.assertGreater(mix.score, evaluate(blue, wide).score)
        self.assertGreater(mix.score, evaluate(red, wide).score)


class TestLibrary(unittest.TestCase):
    def setUp(self):
        self.library = Library.load()

    def test_library_loads(self):
        self.assertGreater(len(self.library), 40)

    def test_multi_band_molecules_are_grouped(self):
        chlorophyll = self.library.by_name("chlorophyll a")
        self.assertGreaterEqual(len(chlorophyll.bands), 2)
        centers = sorted(b.lambda_max_nm for b in chlorophyll.bands)
        self.assertLess(centers[0], 500.0)  # Soret
        self.assertGreater(centers[-1], 600.0)  # Qy

    def test_bands_are_sorted(self):
        for chromo in self.library:
            centers = [b.lambda_max_nm for b in chromo.bands]
            self.assertEqual(centers, sorted(centers))

    def test_every_seed_row_is_marked_unverified(self):
        # verified is reserved for a second person checking the transcription,
        # which has not happened for any row -- including the measured ones.
        # If this fails, someone marked data verified without that check.
        for chromo in self.library:
            self.assertFalse(
                chromo.verified,
                f"{chromo.name} claims to be verified; it is not",
            )

    def test_sourced_rows_carry_a_doi(self):
        # The whole point of the provenance tiers: anything claiming to be
        # measured must say where from.
        for chromo in self.library:
            if chromo.provenance in ("measured_database", "mixed"):
                self.assertTrue(
                    chromo.doi,
                    f"{chromo.name} claims measured provenance but has no DOI",
                )
                self.assertTrue(chromo.is_sourced or chromo.partially_sourced)

    def test_unsourced_rows_claim_no_doi(self):
        for chromo in self.library:
            if chromo.provenance == "literature_approx":
                self.assertIsNone(
                    chromo.doi,
                    f"{chromo.name} is recalled but carries a DOI",
                )
                self.assertFalse(chromo.is_sourced)

    def test_most_of_the_library_is_now_sourced(self):
        sourced = [
            c for c in self.library if c.is_sourced or c.partially_sourced
        ]
        self.assertGreaterEqual(
            len(sourced), 30, "expected at least 30 molecules with a source"
        )

    def test_mixed_provenance_is_tracked_per_band(self):
        # Pyrene pairs a measured UV maximum with a recalled near-UV band.
        # The two must not be reported as equally trustworthy.
        pyrene = self.library.by_name("pyrene")
        self.assertEqual(pyrene.provenance, "mixed")
        self.assertTrue(pyrene.partially_sourced)
        self.assertFalse(pyrene.is_sourced)
        unsourced = pyrene.unsourced_bands()
        self.assertTrue(unsourced)
        self.assertTrue(all(s["doi"] is None for s in unsourced))
        # And the sourced band is still identified.
        sources = pyrene.extra["band_sources"]
        self.assertTrue(
            any(s["provenance"] == "measured_database" for s in sources)
        )

    def test_sourced_values_match_the_database(self):
        # Spot-checks transcribed from PhotochemCAD (doi:10.1111/php.12860).
        # These are the values that corrected recalled figures, so a silent
        # regression here would undo the sourcing work.
        expected = {
            "anthracene": (356.25, 9700.0),
            "fluorescein": (500.25, 92300.0),
            "crystal violet": (590.5, 75800.0),
            "rhodamine B": (542.75, 106000.0),
            "rhodamine 6G": (529.75, 116000.0),
            "L-tryptophan": (278.0, 5579.0),
            "zinc phthalocyanine": (674.0, 281800.0),
        }
        for name, (lam, eps) in expected.items():
            chromo = self.library.by_name(name)
            band = max(chromo.bands, key=lambda b: b.epsilon_max)
            self.assertAlmostEqual(band.lambda_max_nm, lam, places=2)
            self.assertAlmostEqual(band.epsilon_max, eps, places=1)
            self.assertEqual(chromo.doi, "10.1111/php.12860")

    def test_scoring_reports_source_for_sourced_candidates(self):
        spec = parse_spec("absorb 520-540 nm to OD 3, transmit above 650 nm")
        result = evaluate(self.library.by_name("rhodamine 6G"), spec)
        self.assertTrue(
            any("10.1111/php.12860" in n for n in result.notes),
            "a measured candidate should cite its source in the result",
        )

    def test_scoring_flags_unsourced_candidates(self):
        # Indocyanine green is still recalled: FPbase has only an excitation
        # spectrum for it and no extinction coefficient, so no curve could be
        # built.
        spec = parse_spec("absorb 770-790 nm to OD 3, transmit above 900 nm")
        result = evaluate(self.library.by_name("indocyanine green"), spec)
        self.assertTrue(
            any("NO citable source" in n for n in result.notes),
            "a recalled candidate must be flagged as unsourced",
        )

    def test_placeholder_fields_are_recorded(self):
        # Rows with a blank epsilon must carry the substitution in extra.
        flagged = [
            c for c in self.library if c.extra.get("estimated_fields")
        ]
        self.assertTrue(flagged, "placeholder substitutions must be recorded")

    def test_known_landmark_values(self):
        # Sanity anchors, now at their measured values rather than the
        # recalled ones they replaced (methylene blue was 664 in the recalled
        # seed; PhotochemCAD measures 656 in ethanol).
        self.assertAlmostEqual(
            self.library.by_name("methylene blue").lambda_max_nm, 656.0, delta=1
        )
        self.assertAlmostEqual(
            self.library.by_name("beta-carotene").lambda_max_nm, 451.0, delta=1
        )
        self.assertAlmostEqual(
            self.library.by_name("L-tryptophan").lambda_max_nm, 278.0, delta=1
        )

    def test_search_finds_a_green_blocker(self):
        spec = parse_spec(
            "absorb 525-545 nm to OD 3, transmit above 650 nm at 70%, "
            "2 mm thick"
        )
        hits = search_library(spec, self.library, top_k=5)
        self.assertTrue(hits)
        self.assertGreater(hits[0].score, 0.0)
        # The best hit should absorb somewhere near the block window.
        best = hits[0].candidate
        assert best is not None
        self.assertTrue(
            any(500.0 <= b.lambda_max_nm <= 580.0 for b in best.bands),
            f"top hit {best.name} does not absorb near the target",
        )

    def test_results_are_ordered(self):
        spec = parse_spec("absorb 600-650 nm to OD 3, transmit above 750 nm")
        hits = search_library(spec, self.library, top_k=10)
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestMeasuredSpectra(unittest.TestCase):
    def setUp(self):
        self.library = Library.load()

    def _write_curve(self, text: str) -> Path:
        import tempfile

        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".absorption.txt", delete=False, encoding="utf-8"
        )
        handle.write(text)
        handle.close()
        self.addCleanup(lambda: Path(handle.name).unlink(missing_ok=True))
        return Path(handle.name)

    def test_parses_tab_separated_file(self):
        path = self._write_curve(
            "Wavelength (nm)\tX01 abs e\n"
            "400.00\t1000\n410.00\t5000\n420.00\t2000\n"
        )
        curve = MeasuredSpectrum.from_file(path)
        self.assertAlmostEqual(curve.lo_nm, 400.0)
        self.assertAlmostEqual(curve.hi_nm, 420.0)
        self.assertAlmostEqual(curve.lambda_max_nm, 410.0)
        self.assertAlmostEqual(curve.epsilon_max, 5000.0)

    def test_negative_epsilon_is_clamped_and_counted(self):
        # Published files contain small negative values from baseline drift.
        # Negative absorbance is unphysical; clamping must be recorded, not
        # silent.
        path = self._write_curve(
            "Wavelength (nm)\tX01 abs e\n"
            "400.00\t-50\n410.00\t5000\n420.00\t-10\n"
        )
        curve = MeasuredSpectrum.from_file(path)
        self.assertEqual(curve.negatives_clamped, 2)
        self.assertAlmostEqual(curve.raw_min_epsilon, -50.0)
        self.assertGreaterEqual(float(curve.epsilon_at(400.0)), 0.0)
        self.assertTrue(np.all(curve.epsilon_values >= 0.0))

    def test_skips_unparseable_lines(self):
        path = self._write_curve(
            "Wavelength (nm)\tX01 abs e\n"
            "400.00\t1000\n"
            "\n"
            "garbage line\n"
            "410.00\t5000\n"
            "420.00\tNaN\n"
        )
        curve = MeasuredSpectrum.from_file(path)
        self.assertEqual(curve.wavelength_nm.size, 2)

    def test_zero_outside_measured_range(self):
        path = self._write_curve(
            "Wavelength (nm)\tX01 abs e\n400.00\t1000\n410.00\t5000\n"
        )
        curve = MeasuredSpectrum.from_file(path)
        self.assertEqual(float(curve.epsilon_at(300.0)), 0.0)
        self.assertEqual(float(curve.epsilon_at(900.0)), 0.0)
        self.assertFalse(curve.covers(350.0, 500.0))
        self.assertTrue(curve.covers(402.0, 408.0))

    def test_handles_non_uniform_grid(self):
        # Real files are not evenly spaced; interpolation must use the actual
        # abscissa rather than assuming a step.
        path = self._write_curve(
            "Wavelength (nm)\tX01 abs e\n"
            "400.00\t0\n400.25\t100\n401.00\t200\n405.00\t1000\n"
        )
        curve = MeasuredSpectrum.from_file(path)
        self.assertAlmostEqual(float(curve.epsilon_at(403.0)), 600.0, places=6)

    def test_shifting_moves_the_whole_curve(self):
        path = self._write_curve(
            "Wavelength (nm)\tX01 abs e\n400.00\t1000\n410.00\t5000\n"
        )
        curve = MeasuredSpectrum.from_file(path)
        shifted = curve.shifted(20.0)
        self.assertAlmostEqual(shifted.lambda_max_nm, 430.0)
        self.assertAlmostEqual(shifted.epsilon_max, curve.epsilon_max)

    @requires_curves
    def test_curves_are_attached_to_the_library(self):
        curves = self.library.with_curves()
        self.assertGreaterEqual(
            len(curves), 30, "expected measured curves for the sourced set"
        )
        for chromo in curves:
            self.assertTrue(chromo.has_measured_curve)
            self.assertIsNotNone(chromo.measured)

    @requires_curves
    def test_curve_takes_precedence_over_bands(self):
        r6g = self.library.by_name("rhodamine 6G")
        self.assertTrue(r6g.has_measured_curve)
        # The published curve peaks at 529.75 nm with eps 116000, which is
        # also the tabulated value -- so the two agree here.
        self.assertAlmostEqual(r6g.lambda_max_nm, 529.75, places=2)
        self.assertAlmostEqual(r6g.epsilon_max, 116000.0, delta=1.0)
        # And eps now comes from the measurement, so it has vibronic
        # structure a single Gaussian cannot reproduce.
        band_only = Library.load(attach_curves=False).by_name("rhodamine 6G")
        self.assertFalse(band_only.has_measured_curve)
        wl = wavelength_grid(480.0, 580.0, 1.0)
        self.assertFalse(
            np.allclose(r6g.epsilon(wl), band_only.epsilon(wl), rtol=0.05),
            "measured curve should differ from the Gaussian placeholder",
        )

    @requires_curves
    def test_cross_check_finds_tabulation_mismatches(self):
        # Tetracene, pentacene, perylene and nile red tabulate a band that is
        # NOT their curve's global peak. This is a real data trap and the
        # check must surface it.
        mismatches = {r["name"] for r in self.library.cross_check_tabulated()}
        for name in ("tetracene", "pentacene", "perylene", "nile red"):
            self.assertIn(name, mismatches)

    def test_cross_check_passes_where_they_agree(self):
        for name in ("rhodamine 6G", "methylene blue", "crystal violet"):
            chromo = self.library.by_name(name)
            self.assertIsNone(
                chromo.cross_check_tabulated(),
                f"{name} tabulation should match its curve",
            )

    @requires_curves
    def test_tabulated_lambda_max_still_available(self):
        tetracene = self.library.by_name("tetracene")
        self.assertAlmostEqual(tetracene.tabulated_lambda_max_nm, 475.0, places=2)
        # The curve's global peak is the strong UV band instead.
        self.assertLess(tetracene.lambda_max_nm, 350.0)

    @requires_curves
    def test_scoring_warns_outside_the_measured_range(self):
        # Naphthalene's curve stops at 340 nm, so a NIR pass window is an
        # assumption, not a measurement. The result must say so.
        spec = parse_spec(
            "absorb 270-280 nm to OD 2, transmit above 800 nm at 80%"
        )
        result = evaluate(self.library.by_name("naphthalene"), spec)
        self.assertTrue(
            any("ASSUMED zero" in n for n in result.notes),
            "an uncovered window must be flagged, not silently passed",
        )

    @requires_curves
    def test_scoring_notes_measured_band_shape(self):
        spec = parse_spec("absorb 520-540 nm to OD 3, transmit above 640 nm")
        result = evaluate(self.library.by_name("rhodamine 6G"), spec)
        self.assertTrue(any("measured curve" in n for n in result.notes))

    def test_robustness_shift_keeps_using_the_curve(self):
        spec = TargetSpec(
            absorb=[AbsorbWindow(525.0, 535.0, 3.0)],
            transmit=[TransmitWindow(620.0, 690.0, 0.8)],
            path_cm=0.2,
        )
        r6g = self.library.by_name("rhodamine 6G")
        robust = evaluate_robust(r6g, spec, shift_nm=20.0)
        self.assertLessEqual(robust.worst_case.score, robust.nominal.score)


class TestCoverage(unittest.TestCase):
    """Measured coverage: separating what the model predicts from what the
    evidence supports."""

    def setUp(self):
        self.library = Library.load()

    def _curve(self, lo: float, hi: float) -> MeasuredSpectrum:
        wl = np.linspace(lo, hi, 50)
        eps = np.full_like(wl, 1000.0)
        return MeasuredSpectrum(wl, eps)

    def test_coverage_fraction_arithmetic(self):
        curve = self._curve(400.0, 600.0)
        self.assertAlmostEqual(curve.coverage_fraction(450.0, 550.0), 1.0)
        self.assertAlmostEqual(curve.coverage_fraction(500.0, 700.0), 0.5)
        self.assertAlmostEqual(curve.coverage_fraction(700.0, 900.0), 0.0)
        self.assertAlmostEqual(curve.coverage_fraction(300.0, 500.0), 0.5)
        # Degenerate zero-width window.
        self.assertAlmostEqual(curve.coverage_fraction(500.0, 500.0), 1.0)
        self.assertAlmostEqual(curve.coverage_fraction(900.0, 900.0), 0.0)

    def test_band_model_has_zero_coverage(self):
        # A Gaussian band is defined everywhere but measured nowhere. That
        # distinction is the whole point.
        gaussian = Chromophore("placeholder", [Band(500.0, 100000.0, 2000.0)])
        self.assertEqual(gaussian.coverage(480.0, 520.0), 0.0)
        self.assertEqual(gaussian.coverage(800.0, 900.0), 0.0)

    @requires_curves
    def test_measured_candidate_reports_partial_coverage(self):
        # Rhodamine B's curve stops at 700 nm, so a window to 1100 nm is
        # mostly unmeasured.
        rhob = self.library.by_name("rhodamine B")
        full = rhob.coverage(600.0, 700.0)
        partial = rhob.coverage(620.0, 1100.0)
        self.assertAlmostEqual(full, 1.0, places=6)
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, 0.25)

    @requires_curves
    def test_certified_requires_full_coverage(self):
        spec_inside = parse_spec(
            "block 525-545 nm to OD 4, transmit 620-690 nm at 75%, 2 mm thick"
        )
        spec_beyond = parse_spec(
            "block 525-545 nm to OD 4, transmit above 620 nm at 75%, 2 mm thick"
        )
        rhob = self.library.by_name("rhodamine B")

        inside = evaluate(rhob, spec_inside)
        self.assertTrue(inside.all_met)
        self.assertTrue(inside.certified)
        self.assertAlmostEqual(inside.evidence, 1.0, places=6)

        beyond = evaluate(rhob, spec_beyond)
        self.assertTrue(
            beyond.all_met, "the model still predicts the spec is met"
        )
        self.assertFalse(
            beyond.certified, "but it must not be certified on partial data"
        )
        self.assertLess(beyond.evidence, 1.0)

    def test_placeholder_candidate_can_never_be_certified(self):
        spec = parse_spec(
            "block 625-635 nm to OD 3, transmit 450-500 nm at 70%, 2 mm thick"
        )
        result = evaluate(self.library.by_name("brilliant blue FCF"), spec)
        self.assertEqual(result.evidence, 0.0)
        self.assertFalse(result.certified)

    def test_unearned_credit_flags_pass_windows_only(self):
        # Outside the measured range eps is assumed zero. For a pass window
        # that reads as perfect transmission (unearned credit); for a block
        # window it reads as no absorption, which costs the candidate.
        spec = parse_spec(
            "block 900-1000 nm to OD 3, transmit above 620 nm at 75%, 2 mm thick"
        )
        result = evaluate(self.library.by_name("rhodamine B"), spec)
        absorb_win = next(w for w in result.windows if w.kind == "absorb")
        transmit_win = next(w for w in result.windows if w.kind == "transmit")
        self.assertFalse(absorb_win.unearned_credit)
        self.assertTrue(transmit_win.unearned_credit)
        # And the unmeasured block window is penalised, not rewarded.
        self.assertFalse(absorb_win.met)

    @requires_curves
    def test_evidence_demotes_a_narrow_measurement_range(self):
        # The bug this was built to fix. Cy3's curve ends at 590 nm, so its
        # coverage of a 620-1100 nm pass window is zero and it used to rank
        # first on free credit. Rhodamine B measures to 700 nm and should now
        # lead at equal score.
        spec = parse_spec(
            "block 525-545 nm to OD 4, transmit above 620 nm at 75%, 2 mm thick"
        )
        hits = search_library(spec, self.library, top_k=6, max_data_rank=2)
        names = [h.name for h in hits]
        self.assertTrue(hits)
        self.assertNotIn(
            "Cy3", names, f"Cy3 should be demoted on evidence; got {names}"
        )
        cy3 = evaluate(self.library.by_name("Cy3"), spec)
        self.assertEqual(cy3.evidence, cy3.evidence)  # defined
        self.assertAlmostEqual(
            self.library.by_name("Cy3").coverage(620.0, 1100.0), 0.0
        )
        # Equal scores, so evidence is what separates them.
        self.assertAlmostEqual(hits[0].score, cy3.score, places=6)
        self.assertGreater(hits[0].evidence, cy3.evidence)

    def test_mixture_coverage_is_the_minimum_across_components(self):
        spec = parse_spec(
            "block 525-545 nm to OD 3, transmit 620-690 nm at 70%, 2 mm thick"
        )
        measured = self.library.by_name("rhodamine B")  # curve to 700 nm
        placeholder = self.library.by_name("brilliant blue FCF")  # no curve
        blend = evaluate_mixture([measured, placeholder], spec)
        # One unmeasured component leaves the summed absorbance unknown.
        self.assertEqual(blend.evidence, 0.0)
        self.assertFalse(blend.certified)

    def test_evidence_is_weight_averaged(self):
        spec = TargetSpec(
            absorb=[AbsorbWindow(525.0, 545.0, 3.0, weight=1.0)],
            transmit=[TransmitWindow(620.0, 690.0, 0.7, weight=1.0)],
            path_cm=0.2,
        )
        rhob = self.library.by_name("rhodamine B")
        result = evaluate(rhob, spec)
        expected = sum(w.coverage for w in result.windows) / len(result.windows)
        self.assertAlmostEqual(result.evidence, expected, places=9)


class TestCyanines(unittest.TestCase):
    """The cyanines were the weakest data in the library and the family the
    generator proposes most often, so they get their own checks."""

    def setUp(self):
        self.library = Library.load()

    @requires_curves
    def test_cy3_and_cy5_have_absorption_curves(self):
        for name, peak_eps in (("Cy3", 136000.0), ("Cy5", 250000.0)):
            chromo = self.library.by_name(name)
            self.assertTrue(chromo.has_measured_curve, f"{name} needs a curve")
            assert chromo.measured is not None
            self.assertEqual(chromo.measured.kind, "absorption")
            self.assertEqual(chromo.provenance, "measured_absorption")
            self.assertTrue(chromo.is_sourced)
            # scaleFactor conversion: the normalised peak becomes eps_max.
            self.assertAlmostEqual(
                chromo.measured.epsilon_max, peak_eps, delta=1.0
            )

    @requires_curves
    def test_cy7_is_marked_as_an_excitation_proxy(self):
        # FPbase has no absorption spectrum for Cy7, only excitation. Using it
        # as a stand-in is defensible but must never be silent.
        cy7 = self.library.by_name("Cy7")
        self.assertTrue(cy7.has_measured_curve)
        assert cy7.measured is not None
        self.assertEqual(cy7.measured.kind, "excitation_proxy")
        self.assertEqual(cy7.provenance, "excitation_proxy")
        caveats = cy7.spectrum_caveats()
        self.assertTrue(
            any("EXCITATION" in c for c in caveats),
            "the proxy substitution must appear in the caveats",
        )

    @requires_curves
    def test_excitation_proxy_warning_reaches_the_result(self):
        spec = parse_spec("absorb 740-760 nm to OD 3, transmit below 600 nm")
        result = evaluate(self.library.by_name("Cy7"), spec)
        self.assertTrue(
            any("EXCITATION" in n for n in result.notes),
            "a proxy spectrum must be flagged in the ranking output",
        )

    def test_absorption_curves_carry_no_proxy_warning(self):
        spec = parse_spec("absorb 640-660 nm to OD 3, transmit below 500 nm")
        result = evaluate(self.library.by_name("Cy5"), spec)
        self.assertFalse(
            any("EXCITATION" in n for n in result.notes),
            "a true absorption curve must not be labelled a proxy",
        )

    def test_cyanines_cite_a_source_url(self):
        for name in ("Cy3", "Cy5", "Cy7"):
            chromo = self.library.by_name(name)
            self.assertIsNotNone(chromo.source_url)
            self.assertIn("fpbase.org", chromo.source_url or "")
            # No DOI exists for these, so citation must fall back to the URL.
            self.assertIsNone(chromo.doi)
            self.assertIn("fpbase.org", chromo.citation)

    @requires_curves
    def test_cy5_curve_peak_differs_from_tabulated_max(self):
        # FPbase lists exMax 644 nm but its AB curve peaks near 652 nm. The
        # cross-check must surface that rather than averaging it away.
        cy5 = self.library.by_name("Cy5")
        record = cy5.cross_check_tabulated(tolerance_nm=2.0)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertGreater(record["gap_nm"], 2.0)

    def test_indocyanine_green_stays_unsourced(self):
        icg = self.library.by_name("indocyanine green")
        self.assertFalse(icg.is_sourced)
        self.assertFalse(icg.has_measured_curve)
        self.assertEqual(icg.provenance, "literature_approx")

    @requires_curves
    def test_measured_data_is_penalised_by_being_real(self):
        # The important finding. At the loading needed for OD 3 at 640-660 nm,
        # Cy5's REAL blue shoulder drops transmission at 560 nm to ~50%, so it
        # fails the pass window. Brilliant blue FCF, whose band is entirely a
        # placeholder, is smooth and narrow and "passes" at ~77%.
        #
        # The score gap is genuine given the data, so the fix is NOT to force
        # measured data to the top -- that would falsify the result. It is to
        # make the bias visible and offer a like-for-like comparison.
        spec = parse_spec(
            "block 640-660 nm to OD 3, transmit below 560 nm at 70%, 2 mm thick"
        )
        cy5 = evaluate(self.library.by_name("Cy5"), spec)
        placeholder = evaluate(self.library.by_name("brilliant blue FCF"), spec)
        self.assertLess(cy5.score, placeholder.score)
        cy5_transmit = next(w for w in cy5.windows if w.kind == "transmit")
        self.assertFalse(
            cy5_transmit.met, "Cy5's real blue shoulder should fail this window"
        )

    @requires_curves
    def test_bias_warning_fires_when_placeholders_lead(self):
        spec = parse_spec(
            "block 640-660 nm to OD 3, transmit below 560 nm at 70%, 2 mm thick"
        )
        hits = search_library(spec, self.library, top_k=8)
        warning = placeholder_bias_warning(hits)
        self.assertIsNotNone(
            warning, "placeholder-led ranking must be flagged"
        )
        assert warning is not None
        self.assertIn("RANKING BIAS", warning)

    def test_sourced_only_filter_compares_like_with_like(self):
        spec = parse_spec(
            "block 640-660 nm to OD 3, transmit below 560 nm at 70%, 2 mm thick"
        )
        hits = search_library(spec, self.library, top_k=5, max_data_rank=2)
        self.assertTrue(hits)
        for hit in hits:
            assert hit.candidate is not None
            self.assertLessEqual(hit.candidate.data_rank, 2)
        # With placeholders excluded there is no bias left to warn about.
        self.assertIsNone(placeholder_bias_warning(hits))

    @requires_curves
    def test_data_rank_orders_the_tiers(self):
        rank = lambda n: self.library.by_name(n).data_rank  # noqa: E731
        # measured absorption curve < excitation proxy < recalled
        self.assertLess(rank("Cy5"), rank("Cy7"))
        self.assertLess(rank("Cy7"), rank("indigo"))
        # Pyrene's tabulated provenance is "mixed", but a measured curve is
        # attached and that is what eps(lambda) actually comes from, so it
        # ranks as a measured absorption spectrum.
        self.assertEqual(rank("pyrene"), 0)
        self.assertEqual(self.library.by_name("pyrene").provenance, "mixed")
        # A recalled molecule with an invented epsilon is the worst case,
        # worse than one whose recalled epsilon at least has a stated value.
        self.assertGreater(rank("brilliant blue FCF"), rank("indigo"))


class TestPredictors(unittest.TestCase):
    def test_woodward_fieser_butadiene_base(self):
        pred = woodward_fieser_diene("acyclic")
        self.assertAlmostEqual(pred.lambda_max_nm, 217.0, places=3)

    def test_woodward_fieser_additivity(self):
        # 253 homoannular + 3 alkyl (15) + 1 extended C=C (30) = 298
        pred = woodward_fieser_diene(
            "homoannular", {"alkyl": 3, "extended_conjugation": 1}
        )
        self.assertAlmostEqual(pred.lambda_max_nm, 298.0, places=3)

    def test_woodward_fieser_enone_additivity(self):
        # 215 + beta_NR2 (95) = 310
        pred = woodward_fieser_enone("six_ring_ketone", {"beta_NR2": 1})
        self.assertAlmostEqual(pred.lambda_max_nm, 310.0, places=3)

    def test_unknown_increment_is_refused(self):
        with self.assertRaises(OutOfDomain):
            woodward_fieser_diene("acyclic", {"fluorine": 1})
        with self.assertRaises(OutOfDomain):
            woodward_fieser_diene("spiro", {})

    def test_cyanine_rule_shifts_100nm_per_vinylene(self):
        a = cyanine_chain(1).lambda_max_nm
        b = cyanine_chain(2).lambda_max_nm
        self.assertAlmostEqual(b - a, 100.0, places=3)

    def test_cyanine_refuses_to_extrapolate(self):
        with self.assertRaises(OutOfDomain):
            cyanine_chain(9)
        with self.assertRaises(OutOfDomain):
            cyanine_chain(0)

    def test_cyanine_uncertainty_grows_with_chain(self):
        self.assertGreater(
            cyanine_chain(4).uncertainty_nm, cyanine_chain(1).uncertainty_nm
        )

    def test_oligomer_fit_reproduces_its_anchors(self):
        # Fitted on terthiophene (354 nm) and sexithiophene (435 nm).
        self.assertAlmostEqual(
            oligomer_fit("oligothiophene", 3).lambda_max_nm, 354.0, delta=2.0
        )
        self.assertAlmostEqual(
            oligomer_fit("oligothiophene", 6).lambda_max_nm, 435.0, delta=2.0
        )

    def test_oligomer_fit_is_monotonic(self):
        values = [
            oligomer_fit("oligothiophene", n).lambda_max_nm for n in range(2, 9)
        ]
        self.assertEqual(values, sorted(values))

    def test_oligomer_refuses_out_of_range(self):
        with self.assertRaises(OutOfDomain):
            oligomer_fit("oligothiophene", 40)
        with self.assertRaises(OutOfDomain):
            oligomer_fit("polyacetylene", 4)

    def test_far_extrapolation_widens_the_error_bar(self):
        tight = woodward_fieser_diene("acyclic", {"alkyl": 1})
        loose = woodward_fieser_diene("acyclic", {"extended_conjugation": 5})
        self.assertGreater(loose.uncertainty_nm, tight.uncertainty_nm)

    def test_to_chromophore_records_placeholders(self):
        chromo = to_chromophore(cyanine_chain(3), "test", mol_class="cyanine")
        self.assertIn("epsilon_max", chromo.extra["estimated_fields"])
        self.assertIn("fwhm_cm1", chromo.extra["estimated_fields"])
        self.assertFalse(chromo.verified)
        self.assertGreater(chromo.extra["lambda_uncertainty_nm"], 0.0)


class TestRobustness(unittest.TestCase):
    def test_error_bar_demotes_fragile_candidate(self):
        # A pass window just 25 nm from the band centre: fine if the predicted
        # lambda_max is exact, bad if it is off by its stated uncertainty.
        spec = TargetSpec(
            absorb=[AbsorbWindow(525.0, 535.0, 3.0)],
            transmit=[TransmitWindow(560.0, 700.0, 0.85)],
            path_cm=0.2,
        )
        chromo = Chromophore(
            "fragile",
            [Band(530.0, 200000.0, 1200.0)],
            extra={"lambda_uncertainty_nm": 35.0},
        )
        robust = evaluate_robust(chromo, spec)
        self.assertLess(
            robust.worst_case.score,
            robust.nominal.score,
            "shifting within the error bar must cost something here",
        )
        self.assertEqual(robust.score, robust.worst_case.score)

    def test_no_uncertainty_means_no_penalty(self):
        spec = TargetSpec(
            absorb=[AbsorbWindow(525.0, 540.0, 3.0)],
            transmit=[TransmitWindow(650.0, 800.0, 0.8)],
            path_cm=0.2,
        )
        chromo = Chromophore("exact", [Band(532.0, 200000.0, 900.0)])
        robust = evaluate_robust(chromo, spec, shift_nm=0.0)
        self.assertAlmostEqual(robust.worst_case.score, robust.nominal.score)

    def test_risks_are_always_listed(self):
        chromo = to_chromophore(cyanine_chain(3), "c3", mol_class="cyanine")
        spec = TargetSpec(
            absorb=[AbsorbWindow(600.0, 620.0, 3.0)],
            transmit=[TransmitWindow(750.0, 900.0, 0.8)],
        )
        robust = evaluate_robust(chromo, spec)
        self.assertTrue(robust.risks)
        self.assertTrue(any("synthesis" in r for r in robust.risks))


class TestGeneration(unittest.TestCase):
    def test_designs_enumerate_and_stay_in_domain(self):
        designs = enumerate_designs()
        self.assertGreater(len(designs), 20)
        for design in designs:
            self.assertGreater(design.chromophore.lambda_max_nm, 150.0)
            self.assertFalse(design.chromophore.verified)
            self.assertGreater(design.uncertainty_nm, 0.0)

    def test_cyanine_designs_cover_the_red_and_nir(self):
        designs = enumerate_designs()
        cyanines = [d for d in designs if d.mol_class == "cyanine"]
        self.assertTrue(cyanines)
        self.assertTrue(
            any(d.chromophore.lambda_max_nm > 650.0 for d in cyanines)
        )
        # And the rule must not have been extrapolated past its domain.
        self.assertTrue(
            all(d.chromophore.lambda_max_nm < 800.0 for d in cyanines)
        )

    def test_generation_ranks_by_worst_case(self):
        from prop2mol.generate import generate_candidates

        spec = parse_spec(
            "absorb 600-630 nm to OD 3, transmit above 780 nm at 70%, "
            "2 mm thick"
        )
        results = generate_candidates(spec, top_k=5)
        self.assertTrue(results)
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for result in results:
            self.assertLessEqual(result.score, result.nominal.score + 1e-9)


class TestEndToEnd(unittest.TestCase):
    def test_laser_eyewear_request_runs(self):
        spec = parse_spec(
            "block 525-540 nm to OD 4, transmit above 620 nm at 75%, "
            "2 mm thick"
        )
        report = check_feasibility(spec)
        self.assertFalse(report.impossible, report.describe())
        hits = search_library(spec, top_k=3)
        self.assertTrue(hits)
        self.assertIsNotNone(hits[0].describe())

    def test_cli_design_runs(self):
        from prop2mol.cli import main

        code = main(
            [
                "design",
                "absorb 525-545 nm to OD 3, transmit above 650 nm at 70%, "
                "2 mm thick",
                "--top-k",
                "2",
                "--top-k-mixtures",
                "1",
            ]
        )
        self.assertIn(code, (0, 1))

    def test_cli_rejects_impossible_spec_without_force(self):
        from prop2mol.cli import main

        code = main(
            ["design", "absorb 500-600 nm to OD 4, transmit 550-650 nm at 90%"]
        )
        self.assertEqual(code, 1, "an impossible spec must not return success")


class TestAbsorberStrengthBound(unittest.TestCase):
    """The two-stage absorber-strength check.

    These pin a bug that made most wide specs unreachable. The strength check
    used to borrow its peak OD from the edge-steepness check, which picks the
    NARROWEST band (least leakage into a pass window). A narrow band has
    almost no amplitude at the edge of a wide block window, so its peak had to
    be astronomical to compensate -- the report demanded epsilon of 14 billion
    for a spec that a 600 would satisfy, and refused to search at all. The
    blend search, which exists precisely for windows wider than one band, was
    therefore nearly unreachable from the CLI and the UI.
    """

    def test_wide_window_at_modest_depth_is_not_impossible(self):
        spec = parse_spec(
            "absorb 430-470 nm to OD 3, transmit 550-700 nm at 90%"
        )
        report = check_feasibility(spec)
        strength = [
            i for i in report.issues if i.code == "no_absorber_strong_enough"
        ]
        self.assertFalse(
            strength,
            "OD 3 at the 0.05 M ceiling over 1 mm needs eps ~600, which is "
            "ordinary; this must not be called impossible",
        )

    def test_impossible_depth_is_still_refused(self):
        """A 1 um coating asked for OD 6: eps 1.2e6, beyond any known band.

        The realistic version of this failure is geometry, not greed. OD 6 is
        unremarkable in a cuvette; in a micron-thick film there is simply not
        enough material in the path, and no molecule fixes that.
        """
        spec = parse_spec(
            "absorb 500-520 nm to OD 6, transmit 700-800 nm at 90%",
            path_cm=1e-4,
        )
        report = check_feasibility(spec)
        self.assertTrue(report.impossible)
        self.assertTrue(
            any(i.code == "no_absorber_strong_enough" for i in report.issues)
        )

    def test_too_wide_for_one_band_is_hard_not_impossible(self):
        """A window one band cannot hold is the blend search's job, not a refusal."""
        spec = parse_spec("absorb 300-900 nm to OD 6, transmit 1000-1100 nm at 90%")
        report = check_feasibility(spec)
        codes = {i.code: i.severity for i in report.issues}
        if "too_wide_for_one_band" in codes:
            self.assertEqual(codes["too_wide_for_one_band"], "hard")
            self.assertFalse(
                any(
                    i.code == "too_wide_for_one_band"
                    and i.severity == "impossible"
                    for i in report.issues
                )
            )

    def test_floor_uses_the_concentration_budget(self):
        """The same optical density is impossible in a film and easy in a cell."""
        thin = parse_spec(
            "absorb 500-520 nm to OD 6, transmit 700-800 nm at 90%",
            path_cm=1e-4,
        )
        thick = parse_spec(
            "absorb 500-520 nm to OD 6, transmit 700-800 nm at 90%",
            path_cm=1.0,
        )
        self.assertTrue(check_feasibility(thin).impossible)
        self.assertFalse(
            any(
                i.code == "no_absorber_strong_enough"
                for i in check_feasibility(thick).issues
            ),
            "a 1 m path makes the same optical density easy; the bound must "
            "depend on the geometry, not just the OD",
        )


class TestConcentrationScaling(unittest.TestCase):
    """The invariants the UI's concentration slider relies on.

    The slider recomputes everything in the browser instead of asking the
    server, which is only legitimate because Beer-Lambert is linear in
    concentration: A = eps*c*l. Two consequences are load-bearing, and if
    either ever stopped holding the slider would quietly start lying.

    1. Absorbance scales exactly with concentration, so a curve computed at
       one loading can be rescaled to any other without re-evaluating eps.
    2. The worst wavelength in a window does not move. Scaling by a positive
       constant cannot change which point is the extremum, so the slider never
       has to re-search the window -- it just rescales the value already
       found.
    """

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.chromo = cls.library.by_name("rhodamine 6G")
        cls.spec = parse_spec(
            "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%"
        )

    def test_absorbance_scales_linearly(self):
        base = evaluate(self.chromo, self.spec, conc_M=1e-5)
        doubled = evaluate(self.chromo, self.spec, conc_M=2e-5)
        for low, high in zip(base.windows, doubled.windows):
            if low.kind != "absorb":
                continue
            self.assertAlmostEqual(high.achieved, 2.0 * low.achieved, places=6)

    def test_worst_wavelength_does_not_move_with_concentration(self):
        concentrations = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
        reference = evaluate(self.chromo, self.spec, conc_M=concentrations[0])
        for conc in concentrations[1:]:
            result = evaluate(self.chromo, self.spec, conc_M=conc)
            for ref_win, win in zip(reference.windows, result.windows):
                self.assertAlmostEqual(
                    win.worst_nm, ref_win.worst_nm, places=6,
                    msg=(
                        "the extremum moved with concentration; the UI's "
                        "slider assumes it cannot"
                    ),
                )

    def test_transmittance_follows_from_the_scaled_absorbance(self):
        """T = 10^-A at the new loading, which is what the browser computes."""
        base = evaluate(self.chromo, self.spec, conc_M=1e-5)
        factor = 3.0
        scaled = evaluate(self.chromo, self.spec, conc_M=3e-5)
        for low, high in zip(base.windows, scaled.windows):
            if low.kind != "transmit":
                continue
            od_low = -math.log10(max(low.achieved, 1e-300))
            predicted = 10.0 ** (-od_low * factor)
            self.assertAlmostEqual(high.achieved, predicted, places=6)

    def test_browser_rescaling_matches_the_server(self):
        """Mirror of the JS ``rescale()``, checked against real evaluation.

        The slider's arithmetic lives in app.js, so it is duplicated logic in
        a language the test suite cannot run. This reimplements it exactly and
        holds it against ``evaluate`` at a fixed loading across five decades.
        If someone changes the scoring in Python and not in the browser, the
        page would keep drawing confident numbers that no longer match what
        the ranking means -- this is what catches that.
        """
        optimum = evaluate(self.chromo, self.spec)
        weights = optimum.weights or [1.0] * len(optimum.windows)

        for conc in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            factor = conc / optimum.conc_M
            server = evaluate(self.chromo, self.spec, conc_M=conc)

            log_sum = 0.0
            total_weight = 0.0
            for win, base, weight in zip(server.windows, optimum.windows, weights):
                if base.kind == "absorb":
                    achieved = base.achieved * factor
                else:
                    od = -math.log10(max(base.achieved, 1e-300))
                    achieved = 10.0 ** (-od * factor)
                self.assertAlmostEqual(
                    achieved, win.achieved, places=6,
                    msg=f"{base.kind} window diverged at {conc:g} M",
                )
                satisfaction = (
                    min(1.0, achieved / base.required)
                    if base.required > 0 else 1.0
                )
                log_sum += weight * math.log(max(satisfaction, 1e-6))
                total_weight += weight

            predicted_score = math.exp(log_sum / total_weight)
            self.assertAlmostEqual(
                predicted_score, server.score, places=6,
                msg=f"aggregate score diverged at {conc:g} M",
            )

    def test_windows_carry_their_weight_in_the_payload(self):
        payload = run_design(
            "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%",
            library=self.library,
        )
        for candidate in payload["candidates"]:
            self.assertEqual(
                len(candidate["windows"]), len(self.spec.absorb) + len(self.spec.transmit)
            )
            for window in candidate["windows"]:
                self.assertIn("weight", window)
                self.assertGreater(window["weight"], 0)
            self.assertIn("max_conc_M", candidate)


class TestBlindWindows(unittest.TestCase):
    """Refusing specs the library has no data for.

    This is a distinct failure from "impossible". An impossible spec is one
    physics forbids; a blind spec is one the seed data cannot speak to. Both
    must stop the ranking, but for opposite reasons, and conflating them
    would let an empty library look like a proof of impossibility.
    """

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()

    def test_modelled_range_is_visible_and_finite(self):
        lo, hi = self.library.modelled_range()
        self.assertGreater(hi, lo)
        # The seed set is UV-vis-to-NIR dyes. If this ever reaches past ~2 um
        # the library has changed enough that the SWIR tests below are stale.
        self.assertLess(hi, 2000.0)
        self.assertLessEqual(lo, 300.0)

    def test_swir_absorb_window_is_blind(self):
        """The asbestos case: 2.3 um is far past anything in the library."""
        spec = parse_spec("absorb 2295-2365 nm to OD 2, transmit 400-700 nm at 85%")
        self.assertEqual(self.library.blind_windows(spec), [(2295.0, 2365.0)])

    def test_window_just_past_the_data_is_blind(self):
        """Not only absurd windows -- 1000 nm is already past every band."""
        spec = parse_spec("absorb 1000-1050 nm to OD 2, transmit 400-500 nm at 85%")
        self.assertEqual(self.library.blind_windows(spec), [(1000.0, 1050.0)])

    def test_in_range_window_is_not_blind(self):
        spec = parse_spec("absorb 500-550 nm to OD 3, transmit 600-700 nm at 85%")
        self.assertEqual(self.library.blind_windows(spec), [])

    def test_transmit_window_past_the_data_is_not_refused(self):
        """A pass window out there is already handled honestly by the scorer.

        It is credited, but flagged as unmeasured, which is the right answer:
        "probably transparent, nobody checked". Refusing it would reject
        legitimate specs such as a visible blocker with an open NIR window.
        """
        spec = parse_spec("absorb 500-550 nm to OD 3, transmit 1500-1600 nm at 85%")
        self.assertEqual(self.library.blind_windows(spec), [])

    def test_blind_spec_returns_no_ranking(self):
        payload = run_design(
            "absorb 1000-1050 nm to OD 2, transmit 400-500 nm at 85%",
            library=self.library,
        )
        self.assertTrue(payload["stopped"])
        self.assertEqual(payload["candidates"], [])
        self.assertEqual(payload["mixtures"], [])

    def test_refusal_blames_the_data_not_the_molecules(self):
        """The wording matters: this is the bug the guard exists to fix."""
        payload = run_design(
            "absorb 1000-1050 nm to OD 2, transmit 400-500 nm at 85%",
            library=self.library,
        )
        reason = payload["stop_reason"]
        self.assertIn("1000-1050 nm", reason)
        self.assertIn("measured", reason)
        self.assertIn("seed data", reason)

    def test_blind_refusal_is_not_the_impossible_refusal(self):
        """A blind spec must not be reported as physically impossible."""
        payload = run_design(
            "absorb 1000-1050 nm to OD 2, transmit 400-500 nm at 85%",
            library=self.library,
        )
        self.assertFalse(payload["feasibility"]["impossible"])
        self.assertNotIn("No molecule can meet", payload["stop_reason"])

    def test_stop_kind_separates_the_two_refusals(self):
        """The front end picks its panel off this field, so it must be exact."""
        blind = run_design(
            "absorb 1000-1050 nm to OD 2, transmit 400-500 nm at 85%",
            library=self.library,
        )
        impossible = run_design(
            "absorb 500-520 nm to OD 3, transmit 510-530 nm at 90%",
            library=self.library,
        )
        ok = run_design(
            "absorb 500-550 nm to OD 3, transmit 600-700 nm at 85%",
            library=self.library,
        )
        self.assertEqual(blind["stop_kind"], "no_data")
        self.assertEqual(impossible["stop_kind"], "impossible")
        self.assertIsNone(ok["stop_kind"])

    def test_coverage_panel_is_separate_from_the_physics_panel(self):
        """A data gap must not be presented under the physics heading."""
        page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="coverage-panel"', page)
        self.assertIn("renderCoverage", script)
        # The physics panel must opt out of the no_data case explicitly.
        self.assertIn('payload.stop_kind !== "no_data"', script)

    def test_force_overrides_the_blind_refusal(self):
        """--force must still show the zeros, consistent with --force elsewhere."""
        payload = run_design(
            "absorb 1000-1050 nm to OD 2, transmit 400-500 nm at 85%",
            library=self.library,
            force=True,
        )
        self.assertFalse(payload["stopped"])
        self.assertTrue(payload["candidates"])


class TestSerialization(unittest.TestCase):
    """The payload the browser receives."""

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()

    def test_payload_is_json_serialisable(self):
        """NaN or numpy scalars would be silently accepted then break the page."""
        payload = run_design(
            "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%",
            library=self.library,
        )
        # allow_nan=False is what the server uses; NaN is not valid JSON and
        # some parsers reject it outright.
        text = json.dumps(payload, allow_nan=False)
        self.assertGreater(len(text), 1000)

    def test_impossible_spec_returns_no_ranking(self):
        """The UI must not be able to show a ranked list for a refused spec."""
        payload = run_design(
            "absorb 500-520 nm to OD 3, transmit 510-530 nm at 90%",
            library=self.library,
        )
        self.assertTrue(payload["stopped"])
        self.assertEqual(payload["candidates"], [])
        self.assertEqual(payload["mixtures"], [])
        self.assertIn("stop_reason", payload)

    def test_force_overrides_the_refusal(self):
        payload = run_design(
            "absorb 500-520 nm to OD 3, transmit 510-530 nm at 90%",
            library=self.library,
            force=True,
        )
        self.assertFalse(payload["stopped"])
        self.assertTrue(payload["candidates"])

    def test_curve_arrays_are_the_same_length(self):
        payload = run_design(
            "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%",
            library=self.library,
        )
        curve = payload["candidates"][0]["curve"]
        self.assertEqual(
            len(curve["wavelength_nm"]), len(curve["absorbance"])
        )
        self.assertEqual(
            len(curve["wavelength_nm"]), len(curve["transmittance"])
        )

    def test_every_candidate_carries_a_provenance_tier(self):
        """No result may reach the screen without saying where it came from."""
        payload = run_design(
            "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%",
            library=self.library,
        )
        for candidate in payload["candidates"]:
            provenance = candidate["provenance"]
            self.assertIn("label", provenance)
            self.assertIn("tone", provenance)
            self.assertIn(provenance["rank"], PROVENANCE_TIERS)

    def test_verdict_separates_prediction_from_evidence(self):
        payload = run_design(
            "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%",
            library=self.library,
        )
        for candidate in payload["candidates"]:
            if candidate["all_met"] and not candidate["certified"]:
                self.assertIn("UNVERIFIED", candidate["verdict"]["label"])
                self.assertIn("measured", candidate["verdict"]["label"])
                return
        self.skipTest("no met-but-unverified candidate in this result")


@requires_curves
class TestMixtureSerialization(unittest.TestCase):
    """Blends need their components kept, or they cannot be re-plotted."""

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.payload = run_design(
            "absorb 350-750 nm to OD 5, transmit above 820 nm at 95%",
            library=cls.library,
        )

    def test_blend_search_is_reachable(self):
        """Guards the bug above: this spec used to be refused outright."""
        self.assertFalse(self.payload["stopped"])
        self.assertTrue(
            self.payload["mixtures"],
            "a window wider than one band should reach the blend search",
        )

    def test_mixture_keeps_its_components(self):
        mixture = self.payload["mixtures"][0]
        self.assertTrue(mixture["is_mixture"])
        self.assertEqual(len(mixture["components"]), 2)
        self.assertIn("curve", mixture)

    def test_mixture_provenance_reports_the_weakest_component(self):
        """One measured dye must not launder an invented partner."""
        for mixture in self.payload["mixtures"]:
            names = mixture["components"]
            ranks = [
                self.library.by_name(n).data_rank for n in names
            ]
            self.assertEqual(mixture["provenance"]["rank"], max(ranks))

    def test_mixture_measured_span_is_the_intersection(self):
        """Absorbances add, so one unmeasured component leaves the sum unknown."""
        for mixture in self.payload["mixtures"]:
            members = [self.library.by_name(n) for n in mixture["components"]]
            if any(m.measured is None for m in members):
                self.assertEqual(mixture["measured_spans"], [])
                continue
            lo = max(m.measured.lo_nm for m in members)
            hi = min(m.measured.hi_nm for m in members)
            self.assertAlmostEqual(mixture["measured_spans"][0][0], lo, places=1)
            self.assertAlmostEqual(mixture["measured_spans"][0][1], hi, places=1)


class TestWebServer(unittest.TestCase):
    """The HTTP layer, exercised over a real socket on an ephemeral port."""

    @classmethod
    def setUpClass(cls):
        handler = build_handler(Library.load())
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(
            target=cls.httpd.serve_forever, daemon=True
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def get(self, path):
        with urllib.request.urlopen(self.url(path), timeout=30) as response:
            return response.status, response.read()

    def post(self, path, payload):
        request = urllib.request.Request(
            self.url(path),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read())

    def test_index_is_served(self):
        status, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Prop2Mol", body)

    def test_static_assets_are_served(self):
        for path in ("/static/app.js", "/static/style.css"):
            status, body = self.get(path)
            self.assertEqual(status, 200)
            self.assertTrue(body)

    def test_page_requests_nothing_external(self):
        """Offline by construction: no CDN, no fonts, no analytics.

        A tool whose argument is provenance should not be posting the user's
        spec to a third party in order to draw a chart.
        """
        # Things that actually cause a fetch. A bare URL in a comment does
        # not, and neither does the SVG namespace string, which is an
        # identifier rather than an address -- the browser never requests it.
        fetching = (
            'src="http', "src='http",
            'href="http', "href='http",
            "url(http", "@import",
            'fetch("http', "fetch('http",
        )
        allowed = ("doi.org",)  # a link the user clicks, not a page resource
        for path in ("/", "/static/app.js", "/static/style.css"):
            _, body = self.get(path)
            for line in body.decode("utf-8").splitlines():
                if any(a in line for a in allowed):
                    continue
                for marker in fetching:
                    self.assertNotIn(
                        marker, line,
                        f"external resource in {path}: {line.strip()}",
                    )

    def test_path_traversal_is_refused(self):
        try:
            status, _ = self.get("/static/../../README.md")
        except urllib.error.HTTPError as exc:
            self.assertIn(exc.code, (403, 404))
            return
        self.assertNotEqual(status, 200, "must not serve outside static/")

    def test_unknown_path_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/nope")
        self.assertEqual(ctx.exception.code, 404)

    def test_design_endpoint_returns_a_ranking(self):
        status, payload = self.post(
            "/api/design",
            {"request": "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["candidates"])
        self.assertIn("spec", payload)
        self.assertIn("feasibility", payload)

    def test_unparseable_spec_returns_a_message_not_a_crash(self):
        status, payload = self.post(
            "/api/design", {"request": "make me something nice and shiny"}
        )
        self.assertEqual(status, 200)
        self.assertIn("parse_error", payload)

    def test_empty_spec_is_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/api/design", {"request": "   "})
        self.assertEqual(ctx.exception.code, 400)

    def test_malformed_json_is_rejected(self):
        request = urllib.request.Request(
            self.url("/api/design"),
            data=b"{not json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request, timeout=30)
        self.assertEqual(ctx.exception.code, 400)

    def test_oversized_body_is_rejected(self):
        request = urllib.request.Request(
            self.url("/api/design"),
            data=b"x" * (70 * 1024),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request, timeout=30)
        self.assertEqual(ctx.exception.code, 413)

    def test_top_k_is_clamped(self):
        """A caller cannot ask the server to score the library 10,000 times."""
        _, payload = self.post(
            "/api/design",
            {
                "request": "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%",
                "top_k": 10_000,
            },
        )
        self.assertLessEqual(len(payload["candidates"]), 25)

    def test_library_endpoint_reports_provenance(self):
        status, payload = self.get("/api/library")
        self.assertEqual(status, 200)
        data = json.loads(payload)
        self.assertEqual(data["count"], 60)
        for row in data["molecules"]:
            self.assertIn("provenance_label", row)
            self.assertIn("data_rank", row)

    def test_examples_endpoint_offers_starting_points(self):
        status, payload = self.get("/api/examples")
        self.assertEqual(status, 200)
        data = json.loads(payload)
        self.assertTrue(data["examples"])
        for example in data["examples"]:
            self.assertIn("request", example)
            self.assertIn("why", example)


if __name__ == "__main__":
    unittest.main(verbosity=2)
