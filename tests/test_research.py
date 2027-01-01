import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phy_discover as engine
from examples.cern_dimuon_investigation import (
    mass_histogram,
    prepare_dataset as prepare_cern_dimuons,
    render_mass_histogram_svg,
)
from phy_research import (
    ArxivSearch,
    NasaExoplanetArchive,
    ResearchRepository,
    _experiment_plan,
    _residual_association_screen,
    continue_investigation,
    main,
    render_markdown,
    run_investigation,
)


class _Response:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        return self.value[:size]


class KnowledgeBaseTests(unittest.TestCase):
    def test_cern_example_records_raw_provenance_and_marks_derived_mass_dependent(self):
        events = [
            {"sample": "data", "nMuon": 2, "Muons": [
                {"E": 5, "px": 3, "py": 0, "pz": 0, "charge": 1},
                {"E": 5, "px": -3, "py": 0, "pz": 0, "charge": -1},
            ]},
            {"sample": "data", "nMuon": 2, "Muons": [
                {"E": 5, "px": 3, "py": 0, "pz": 0, "charge": 1},
                {"E": 5, "px": -3, "py": 0, "pz": 0, "charge": 1},
            ]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data_0.json"
            path.write_text(json.dumps(events), encoding="utf-8")
            columns, provenance = prepare_cern_dimuons([path])

        self.assertEqual(columns["M2"].tolist(), [100.0])
        self.assertEqual(provenance["selected_opposite_charge_dimuons"], 1)
        self.assertEqual(len(provenance["raw_files_sha256"]), 64)
        self.assertFalse(provenance["independent_validation"])
        self.assertIn("same total four-momentum", provenance["independence_reason"])

    def test_cern_example_histogram_is_descriptive_and_reproducible(self):
        histogram = mass_histogram({"M2": np.square([90.1, 90.2, 91.1, 120.0])})
        svg = render_mass_histogram_svg(histogram)

        self.assertEqual(histogram["events_in_range"], 3)
        self.assertEqual(histogram["peak_bin_center"], 90.25)
        self.assertEqual(histogram["peak_bin_count"], 2)
        self.assertIn("Invariant mass (GeV)", svg)
        self.assertIn("Events / 0.5 GeV", svg)

    def test_in_memory_database_is_supported(self):
        repo = ResearchRepository(":memory:")
        self.assertTrue(repo.search("ohm", "electromagnetism"))

    def test_seeded_equations_retain_assumptions_and_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = ResearchRepository(Path(directory) / "knowledge.sqlite3")
            claims = repo.search("kepler", "astrophysics")
            material = repo.search("stress", "materials and condensed matter physics")[0]
            invariant_mass = repo.search("invariant mass", "particle physics")[0]
            with repo.connect() as db:
                revisions = db.execute(
                    "SELECT count(*) FROM claim_versions WHERE claim_id='kepler-third-law'"
                ).fetchone()[0]

        self.assertEqual(len(claims), 1)
        claim = claims[0]
        self.assertIn("two-body", claim["title"])
        self.assertIn("isolated two-body system", claim["assumptions"])
        self.assertIn("openstax.org", claim["source"]["url"])
        self.assertIn("G", claim["variables"])
        self.assertEqual(material["source"]["title"], "OpenStax University Physics Volume 1")
        self.assertIn("M^2", invariant_mass["equation"])
        self.assertEqual(invariant_mass["source"]["organization"], "University of Padua")
        self.assertEqual(invariant_mass["source"]["type"], "course notebook")
        self.assertEqual(revisions, 1)

    def test_investigation_without_data_does_not_invent_a_gap_or_hypothesis(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            report = run_investigation(
                "Why do orbital periods differ?", field="astrophysics", database=db,
            )
            stored = ResearchRepository(db).get_investigation(report["id"])

        self.assertEqual(report["status"], "inconclusive")
        self.assertEqual(report["gap"]["status"], "not_assessed")
        self.assertIsNone(report["gap"]["unexplained"])
        self.assertEqual(report["hypotheses"], [])
        self.assertEqual(stored["id"], report["id"])

    def test_network_failure_without_fallback_is_inconclusive(self):
        from urllib.error import URLError

        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", side_effect=URLError("offline")):
                report = run_investigation(
                    "Explore exoplanet orbital periods.", field="astrophysics",
                    source="nasa-exoplanets",
                    database=Path(directory) / "research.sqlite3",
                )

        self.assertEqual(report["status"], "inconclusive")
        self.assertEqual(report["hypotheses"], [])
        self.assertTrue(any(event["stage"] == "evidence_retrieval"
                            and event["status"] == "unavailable"
                            for event in report["events"]))

    def test_nasa_network_failure_uses_and_labels_saved_dataset_cache(self):
        from urllib.error import URLError

        rng = np.random.default_rng(882)
        a = np.exp(rng.uniform(np.log(0.1), np.log(8), 45))
        mass = np.exp(rng.uniform(np.log(0.4), np.log(2), 45))
        data = {"P": 365.2568983 * np.sqrt(a**3 / mass), "a": a, "M": mass}
        source_info = {
            "source": "NASA Exoplanet Archive synthetic cache fixture, not live data",
            "source_type": "nasa_exoplanet_archive",
            "url": "memory://cached-fixture",
            "retrieved_at": "fixture time",
            "rows": len(a),
            "columns": {"P": "day", "a": "AU", "M": "solar mass"},
        }

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            with patch.object(NasaExoplanetArchive, "fetch", return_value=(data, source_info)):
                original = run_investigation(
                    "Test cached exoplanet data.", field="astrophysics",
                    source="nasa-exoplanets", database=db, seed=5,
                )
            with patch.object(NasaExoplanetArchive, "fetch", side_effect=URLError("offline")):
                cached = run_investigation(
                    "Test cached exoplanet data.", field="astrophysics",
                    source="nasa-exoplanets", database=db, seed=5,
                )
                cached_again = run_investigation(
                    "Test cached exoplanet data.", field="astrophysics",
                    source="nasa-exoplanets", database=db, seed=5,
                )

        retrieval = next(event for event in cached["events"]
                         if event["stage"] == "evidence_retrieval")
        self.assertEqual(retrieval["status"], "cached_fallback")
        self.assertEqual(cached["dataset"]["sha256"], original["dataset"]["sha256"])
        self.assertTrue(cached["dataset"]["provenance"]["cache_fallback"])
        self.assertEqual(
            cached["dataset"]["provenance"]["cached_from_investigation"], original["id"]
        )
        self.assertEqual(cached["dataset"]["provenance"]["retrieved_at"], "fixture time")
        self.assertTrue(any("archive was not refreshed" in note for note in cached["notes"]))
        self.assertFalse(cached["validation"]["independent_dataset_validation"])
        self.assertEqual(
            cached_again["dataset"]["provenance"]["cached_from_investigation"], original["id"]
        )
        self.assertEqual(
            cached_again["dataset"]["provenance"]["cache_reused_from_investigation"],
            cached["id"],
        )

    def test_nasa_source_rejects_unsupported_response_before_network_access(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", side_effect=AssertionError("network must not run")):
                with self.assertRaisesRegex(ValueError, "supports output variable P only"):
                    run_investigation(
                        "Explore exoplanet orbital periods.", field="astrophysics",
                        source="nasa-exoplanets", outputs=["a"],
                        database=Path(directory) / "research.sqlite3",
                    )

    def test_nasa_tap_client_parses_only_finite_positive_records(self):
        rows = ["pl_name,pl_orbper,pl_orbpererr1,pl_orbpererr2,"
                "pl_orbsmax,pl_orbsmaxerr1,pl_orbsmaxerr2,st_mass,st_masserr1,st_masserr2"]
        rows.extend(
            f"planet-{i},{10 + i},0.01,-0.02,{0.1 + i / 20},0.003,-0.004,"
            f"{0.5 + i / 10},0.05,-0.06" for i in range(16)
        )
        rows.append("bad,NaN,,,,,,,,")
        with patch("urllib.request.urlopen", return_value=_Response("\n".join(rows).encode())):
            data, metadata = NasaExoplanetArchive().fetch()

        self.assertEqual(len(data["P"]), 16)
        self.assertEqual(len(metadata["records"]), 16)
        self.assertIn("TAP/sync", metadata["url"])
        self.assertEqual(metadata["columns"]["a"], "pl_orbsmax (AU)")
        self.assertTrue(metadata["limitations"])
        self.assertEqual(metadata["reported_uncertainties"]["P"][0],
                         {"upper": 0.01, "lower": 0.02})

    def test_arxiv_integration_returns_attributed_metadata_not_claims(self):
        atom = b"""<feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>https://arxiv.org/abs/2501.12345</id>
            <title>  Test   paper title </title>
            <summary>Abstract metadata only.</summary>
            <published>2025-01-15T00:00:00Z</published>
            <author><name>Example Author</name></author>
          </entry>
        </feed>"""
        with patch("urllib.request.urlopen", return_value=_Response(atom)):
            result = ArxivSearch().search("oscillations")

        self.assertEqual(result["papers"][0]["title"], "Test paper title")
        self.assertEqual(result["papers"][0]["authors"], ["Example Author"])
        self.assertIn("not reviewed", result["papers"][0]["source"])


class IntegratedResearchTests(unittest.TestCase):
    def test_noise_only_investigation_does_not_claim_a_research_gap(self):
        rng = np.random.default_rng(5150)
        n = 120
        data = {
            "x": np.exp(rng.uniform(-2, 2, n)),
            "z": np.exp(rng.uniform(-2, 2, n)),
            "Y": np.exp(rng.uniform(-2, 2, n)),
        }

        with tempfile.TemporaryDirectory() as directory:
            report = run_investigation(
                "Check whether independent measurements show a relation.",
                field="general", dataset=data,
                database=Path(directory) / "research.sqlite3", seed=4,
            )

        self.assertEqual(report["status"], "inconclusive")
        self.assertEqual(report["gap"]["status"], "inconclusive")
        self.assertFalse(any(
            hypothesis["classification"] in ("supported_candidate", "promising_hypothesis")
            for hypothesis in report["hypotheses"]
        ))

    def test_known_model_residual_screen_flags_unadjusted_training_leads(self):
        x = np.linspace(0.5, 2.0, 40)
        resistance = np.linspace(2.0, 4.0, 40)
        temperature = np.linspace(100.0, 300.0, 40)
        voltage = x * resistance * (1 + 0.001 * temperature)
        relation = engine.Relation(
            engine.Feature.mono({"V": 1}),
            [(1, engine.Feature.mono({"I": 1, "R": 1}))],
        )
        bundle = SimpleNamespace(
            train=SimpleNamespace(cols={
                "V": voltage, "I": x, "R": resistance, "T": temperature,
            })
        )

        leads = _residual_association_screen(relation, bundle)

        self.assertEqual([lead["variable"] for lead in leads], ["T"])
        self.assertAlmostEqual(leads[0]["spearman_rho"], 1.0)
        self.assertIn("training observations only", leads[0]["screen"])
        self.assertIn("causality were not assessed", leads[0]["interpretation"])

    def test_experiment_design_ranks_settings_that_separate_competing_models(self):
        x = np.linspace(1, 10, 100)
        linear = engine.Relation(
            engine.Feature.mono({"y": 1}),
            [(2, engine.Feature.mono({"x": 1}))],
        )
        curved = engine.Relation(
            engine.Feature.mono({"y": 1}),
            [(2, engine.Feature.mono({"x": 1})),
             (0.1, engine.Feature.mono({"x": 2}))],
        )
        entries = [
            SimpleNamespace(rel=relation, stats={"test": 0.001}, dim="consistent",
                            cls="NOVEL", source="controlled test")
            for relation in (linear, curved)
        ]
        bundle = SimpleNamespace(
            full=SimpleNamespace(cols={"x": x, "fixed_control": np.ones_like(x)})
        )

        plan = _experiment_plan(entries, bundle, threshold=0.02)

        self.assertEqual(plan["controls_to_set"], ["x"])
        self.assertEqual(
            plan["discrimination_status"], "candidate_models_separated_at_screened_settings"
        )
        spreads = [setting["relative_prediction_spread"] for setting in plan["settings"]]
        self.assertEqual(spreads, sorted(spreads, reverse=True))
        self.assertGreater(spreads[0], 0.05)
        self.assertFalse(any(setting["measurement_performed"] for setting in plan["settings"]))
        self.assertIn("10th–90th percentiles", plan["screening_range"])

    def test_experiment_design_does_not_claim_discrimination_without_competitors(self):
        x = np.linspace(1, 10, 30)
        relation = engine.Relation(
            engine.Feature.mono({"y": 1}),
            [(2, engine.Feature.mono({"x": 1}))],
        )
        entry = SimpleNamespace(rel=relation, stats={"test": 0.001}, dim="consistent",
                                cls="NOVEL", source="controlled test")
        bundle = SimpleNamespace(full=SimpleNamespace(cols={"x": x}))

        plan = _experiment_plan([entry], bundle, threshold=0.02)

        self.assertEqual(plan["discrimination_status"], "no_competing_hypotheses")
        self.assertTrue(all(s["relative_prediction_spread"] is None for s in plan["settings"]))

    def test_thermodynamic_and_electromagnetic_regression_fixtures(self):
        rng = np.random.default_rng(77)
        n = 90
        current = np.exp(rng.uniform(np.log(0.01), np.log(4), n))
        resistance = np.exp(rng.uniform(np.log(1), np.log(500), n))
        voltage = current * resistance * (1 + rng.normal(0, 0.001, n))
        amount = np.exp(rng.uniform(np.log(0.02), np.log(5), n))
        temperature = rng.uniform(220, 700, n)
        volume = np.exp(rng.uniform(np.log(0.003), np.log(0.2), n))
        pressure = amount * 8.314462618 * temperature / volume * (
            1 + rng.normal(0, 0.001, n)
        )

        with tempfile.TemporaryDirectory() as directory:
            ohm = run_investigation(
                "Check Ohm-law recovery.", field="electromagnetism",
                dataset={"V": voltage, "I": current, "R": resistance},
                units={"V": "V", "I": "A", "R": "ohm"},
                database=Path(directory) / "ohm.sqlite3", seed=7,
            )
            gas = run_investigation(
                "Check ideal-gas law recovery.", field="thermodynamics",
                dataset={"P": pressure, "V": volume, "n": amount, "T": temperature},
                units={"P": "Pa", "V": "m^3", "n": "mol", "T": "K"},
                database=Path(directory) / "gas.sqlite3", seed=8,
            )

        for report in (ohm, gas):
            recovered = [h for h in report["hypotheses"]
                         if h["classification"] == "rediscovered_relationship"]
            self.assertTrue(recovered)
            self.assertLess(recovered[0]["validation"]["held_out_median_relative_error"], 0.02)
            self.assertFalse(recovered[0]["validation"]["dimensions"].startswith("INCONSISTENT"))
            self.assertTrue(recovered[0]["known_law_matches"])

    def test_known_model_residuals_become_a_cautious_research_question(self):
        rng = np.random.default_rng(92)
        n = 100
        current = np.exp(rng.uniform(np.log(0.03), np.log(1), n))
        resistance = np.exp(rng.uniform(np.log(1), np.log(30), n))
        voltage = (current * resistance + 2.5) * (1 + rng.normal(0, 0.001, n))

        with tempfile.TemporaryDirectory() as directory:
            report = run_investigation(
                "Check whether Ohm's law describes the measured voltage.",
                field="electromagnetism",
                dataset={"V": voltage, "I": current, "R": resistance},
                units={"V": "V", "I": "A", "R": "ohm"},
                database=Path(directory) / "research.sqlite3", seed=7,
            )

        self.assertEqual(report["gap"]["status"], "known_model_mismatch_requires_investigation")
        self.assertIn("not evidence of new physics", report["gap"]["summary"])
        self.assertEqual(report["validation"]["catalog_model_comparisons"][0]["id"], "ohms-law")
        self.assertGreater(
            report["validation"]["catalog_model_comparisons"][0]["held_out_error"], 0.02
        )
        self.assertIn("testable_question", report["gap"])

    def test_gap_report_surfaces_temperature_as_an_exploratory_residual_lead(self):
        rng = np.random.default_rng(77)
        n = 120
        current = np.exp(rng.uniform(np.log(0.1), np.log(3), n))
        resistance = np.exp(rng.uniform(np.log(2), np.log(20), n))
        temperature = rng.uniform(100, 300, n)
        voltage = current * resistance * (1 + 0.001 * temperature) * (
            1 + rng.normal(0, 0.001, n)
        )

        with tempfile.TemporaryDirectory() as directory:
            report = run_investigation(
                "Check whether Ohm-law residuals co-vary with temperature.",
                field="electromagnetism",
                dataset={"V": voltage, "I": current, "R": resistance, "T": temperature},
                units={"V": "V", "I": "A", "R": "ohm", "T": "K"},
                database=Path(directory) / "research.sqlite3", seed=9,
            )

        comparison = next(
            item for item in report["validation"]["catalog_model_comparisons"]
            if item["id"] == "ohms-law"
        )
        self.assertEqual(report["gap"]["status"], "known_model_mismatch_requires_investigation")
        self.assertEqual(
            comparison["residual_association_leads"][0]["variable"], "T"
        )
        self.assertEqual(
            comparison["residual_association_screen_settings"]["minimum_complete_rows"], 10
        )
        self.assertEqual(
            comparison["residual_association_screen_settings"]["minimum_absolute_spearman_rho"],
            0.5,
        )
        self.assertIn(
            "training observations only",
            comparison["residual_association_leads"][0]["screen"],
        )
        self.assertIn("not evidence of new physics", report["gap"]["summary"])
        self.assertIn("independently collected repeat", report["gap"]["testable_question"])
        self.assertIn("T", report["gap"]["testable_question"])

    def test_investigation_continues_from_its_saved_snapshot(self):
        rng = np.random.default_rng(216)
        mass = np.exp(rng.uniform(np.log(0.1), np.log(12), 60))
        acceleration = np.exp(rng.uniform(np.log(0.5), np.log(20), 60))
        force = mass * acceleration
        force[0] = np.nan
        data = {"F": force, "m": mass, "a": acceleration}
        units = {"F": "N", "m": "kg", "a": "m/s^2"}
        provenance = {
            "citation": "Controlled computational fixture; not a measurement source.",
            "source_url": "https://example.invalid/synthetic-fixture",
            "independent_validation": False,
            "independence_reason": "the force values were computed from mass times acceleration",
        }

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            first = run_investigation(
                "Test Newtonian force scaling.", field="classical mechanics",
                dataset=data, units=units, database=db, seed=7, outputs=["F"],
                dataset_provenance=provenance,
            )
            second = continue_investigation(first["id"], database=db)
            repository = ResearchRepository(db)
            history = repository.history(5)
            searchable = repository.search_investigations(
                "newton", field="classical mechanics", limit=10
            )
            equation_search = repository.search_investigations(
                "=", field="classical mechanics", limit=10
            )
            classification_search = repository.search_investigations(
                "known_relationship", field="classical mechanics", limit=10
            )
            wrong_field = repository.search_investigations(
                "newton", field="thermodynamics", limit=10
            )

        self.assertEqual(second["parent_run_id"], first["id"])
        self.assertIn("reused snapshot", second["dataset"]["source"])
        self.assertEqual(second["dataset"]["sha256"], first["dataset"]["sha256"])
        self.assertEqual(second["dataset"]["units"], units)
        self.assertEqual(second["dataset"]["rows"], first["dataset"]["rows"])
        self.assertEqual(
            second["reproducibility"]["input_configuration"]["outputs"], ["F"]
        )
        self.assertEqual(
            second["reproducibility"]["input_configuration"]["memory_path"],
            first["reproducibility"]["input_configuration"]["memory_path"],
        )
        self.assertEqual(second["dataset"]["provenance"]["external_provenance"], provenance)
        self.assertFalse(second["research_memory"]["updated"])
        self.assertEqual(second["hypotheses"][0]["classification"], "known_relationship")
        self.assertEqual(
            second["validation"]["catalog_model_comparisons"][0]
            ["independent_dataset_validation"], False
        )
        self.assertEqual(
            second["validation"]["catalog_model_comparisons"][0]["classification"],
            "known_relationship_consistency_only",
        )
        self.assertIn(
            "not independent: the force values were computed",
            second["hypotheses"][0]["validation"]["data_independence"],
        )
        self.assertEqual(second["gap"]["status"], "known_relation_consistency_only")
        self.assertEqual(second["experiment_plan"]["status"], "blocked")
        self.assertEqual(next(row for row in history if row["run_id"] == second["id"])
                         ["parent_run_id"], first["id"])
        self.assertEqual(
            {row["run_id"] for row in searchable}, {first["id"], second["id"]}
        )
        self.assertIn(first["id"], {row["run_id"] for row in equation_search})
        self.assertIn(first["id"], {row["run_id"] for row in classification_search})
        self.assertEqual(wrong_field, [])

    def test_non_independent_data_demotes_a_supported_candidate(self):
        rng = np.random.default_rng(42)
        x = np.exp(rng.uniform(-1, 2, 100))
        z = np.exp(rng.uniform(-1, 2, 100))
        y = 2 * x + 3 * z + rng.normal(0, 0.005, 100)
        data = {"Y": y, "X": x, "Z": z}

        with tempfile.TemporaryDirectory() as directory:
            baseline_db = Path(directory) / "baseline.sqlite3"
            dependent_db = Path(directory) / "dependent.sqlite3"
            disabled_db = Path(directory) / "disabled.sqlite3"
            baseline = run_investigation(
                "Check a synthetic response relation.", field="general",
                dataset=data, outputs=["Y"], database=baseline_db,
            )
            dependent = run_investigation(
                "Check a synthetic response relation.", field="general",
                dataset=data, outputs=["Y"],
                dataset_provenance={
                    "independent_validation": False,
                    "independence_reason": "the response was derived from the input variables",
                },
                database=dependent_db,
            )
            disabled = run_investigation(
                "Check a synthetic response relation.", field="general",
                dataset=data, outputs=["Y"], database=disabled_db, memory=False,
            )
            continued = continue_investigation(baseline["id"], database=baseline_db)
            continued_disabled = continue_investigation(disabled["id"], database=disabled_db)
            self.assertTrue(Path(baseline["research_memory"]["path"]).exists())
            self.assertFalse(Path(dependent["research_memory"]["path"]).exists())
            self.assertFalse(Path(disabled_db.parent / "disabled.general.memory.json").exists())

        baseline_hypothesis = next(
            item for item in baseline["hypotheses"] if item["relation"] == "Y = 2*X + 3*Z"
        )
        dependent_hypothesis = next(
            item for item in dependent["hypotheses"] if item["relation"] == "Y = 2*X + 3*Z"
        )
        self.assertEqual(baseline_hypothesis["classification"], "supported_candidate")
        self.assertEqual(dependent_hypothesis["classification"], "promising_hypothesis")
        self.assertEqual(dependent_hypothesis["confidence"]["level"], "low")
        self.assertEqual(dependent["experiment_plan"]["status"], "blocked")
        self.assertFalse(dependent["research_memory"]["updated"])
        self.assertEqual(
            continued["research_memory"]["path"], baseline["research_memory"]["path"]
        )
        self.assertIsNone(disabled["research_memory"]["path"])
        self.assertFalse(disabled["research_memory"]["updated"])
        self.assertIsNone(continued_disabled["research_memory"]["path"])
        self.assertFalse(continued_disabled["research_memory"]["updated"])

    def test_continuation_rejects_a_modified_original_file(self):
        rng = np.random.default_rng(2160)
        mass = np.exp(rng.uniform(np.log(0.1), np.log(12), 45))
        acceleration = np.exp(rng.uniform(np.log(0.5), np.log(20), 45))

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            csv_path = Path(directory) / "readings.csv"
            np.savetxt(csv_path, np.column_stack([mass * acceleration, mass, acceleration]),
                       delimiter=",", header="F,m,a", comments="")
            first = run_investigation(
                "Check force scaling.", field="classical mechanics",
                dataset=csv_path, units={"F": "N", "m": "kg", "a": "m/s^2"},
                database=db, seed=2,
            )
            csv_path.write_text(csv_path.read_text() + "100,5,20\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                continue_investigation(first["id"], database=db)

    def test_deleted_csv_experiments_resume_from_bounded_snapshot(self):
        rng = np.random.default_rng(918)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for index in range(3):
                mass = np.exp(rng.uniform(np.log(0.2), np.log(10), 36))
                acceleration = np.exp(rng.uniform(np.log(0.1), np.log(20), 36))
                force = mass * acceleration * (1 + rng.normal(0, 0.001, 36))
                path = root / f"experiment-{index}.csv"
                np.savetxt(
                    path, np.column_stack([force, mass, acceleration]),
                    delimiter=",", header="F,m,a", comments="",
                )
                paths.append(path)
            db = root / "research.sqlite3"
            first = run_investigation(
                "Check whether repeated force measurements agree.",
                field="classical mechanics", dataset=paths,
                units={"F": "N", "m": "kg", "a": "m/s^2"},
                outputs=["F"], database=db, memory=False, seed=6,
            )
            self.assertEqual(first["dataset"]["snapshot_status"], "available")
            self.assertEqual(len(first["dataset"]["snapshot"]["experiments"]), 3)
            self.assertEqual(
                first["dataset"]["provenance"]["source_file_sha256"],
                first["dataset"]["sha256"],
            )
            for path in paths:
                path.unlink()

            resumed = continue_investigation(first["id"], database=db)

        self.assertEqual(resumed["dataset"]["experiments"], 3)
        self.assertEqual(resumed["validation"]["strategy"], "held-out experiment")
        self.assertEqual(resumed["dataset"]["snapshot_status"], "available")
        self.assertEqual(
            resumed["dataset"]["provenance"]["source_file_sha256"],
            first["dataset"]["sha256"],
        )

    def test_simulated_regression_fixture_runs_pipeline_and_persists_validation(self):
        # This controlled fixture tests software behavior only; it is not evidence
        # of a physical result and is never exported as an empirical dataset.
        rng = np.random.default_rng(815)
        n = 90
        mass = np.exp(rng.uniform(np.log(0.1), np.log(20), n))
        acceleration = np.exp(rng.uniform(np.log(0.2), np.log(50), n))
        force = mass * acceleration * (1 + rng.normal(0, 0.001, n))
        units = {"F": "N", "m": "kg", "a": "m/s^2"}

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            csv_path = Path(directory) / "measurements.csv"
            np.savetxt(csv_path, np.column_stack([force, mass, acceleration]),
                       delimiter=",", header="F,m,a", comments="")
            report = run_investigation(
                "Does net force scale with mass and acceleration?",
                field="classical mechanics", dataset=csv_path, units=units,
                database=db, seed=10, accept_err=0.02, outputs=["F"],
            )
            stored = ResearchRepository(db).get_investigation(report["id"])

        self.assertEqual(report["status"], "analysis_complete")
        self.assertEqual(report["dataset"]["rows"], n)
        self.assertEqual(len(report["dataset"]["sha256"]), 64)
        self.assertIn("raw local file bytes", report["dataset"]["digest_scope"])
        self.assertEqual(report["dataset"]["units"], units)
        self.assertEqual(report["reproducibility"]["input_configuration"]["outputs"], ["F"])
        self.assertFalse(report["validation"]["final_holdout_used_for_selection"])
        self.assertTrue(any(h["classification"] == "rediscovered_relationship"
                            and h["validation"]["held_out_median_relative_error"] < 0.02
                            for h in report["hypotheses"]))
        self.assertTrue(any(
            match["id"] == "newton-second-law"
            for hypothesis in report["hypotheses"]
            for match in hypothesis["known_law_matches"]
        ))
        self.assertEqual(stored["dataset"]["sha256"], report["dataset"]["sha256"])
        self.assertEqual(report["experiment_plan"]["status"], "proposed")
        self.assertTrue(report["experiment_plan"]["settings"])
        self.assertFalse(any(
            setting["measurement_performed"]
            for setting in report["experiment_plan"]["settings"]
        ))
        markdown = render_markdown(report)
        self.assertIn("Candidate separation: `no_competing_hypotheses`", markdown)
        self.assertIn("Saved input snapshot: `available`", markdown)
        self.assertIn("- Set `", markdown)

    def test_local_response_uncertainties_are_aligned_and_diagnostic_only(self):
        rng = np.random.default_rng(2027)
        mass = np.exp(rng.uniform(np.log(0.5), np.log(8), 50))
        acceleration = np.exp(rng.uniform(np.log(0.2), np.log(20), 50))
        force = mass * acceleration + rng.normal(0, 0.02, 50)
        force[0] = np.nan
        data = {"F": force, "m": mass, "a": acceleration}
        uncertainty = {"F": np.full(50, 0.1)}

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            first = run_investigation(
                "Check force scaling with reported response errors.",
                field="classical mechanics", dataset=data,
                units={"F": "N", "m": "kg", "a": "m/s^2"},
                outputs=["F"], measurement_uncertainties=uncertainty,
                database=db, memory=False, seed=13,
            )
            second = continue_investigation(first["id"], database=db)
            without_uncertainties = run_investigation(
                "Check force scaling with reported response errors.",
                field="classical mechanics", dataset=data,
                units={"F": "N", "m": "kg", "a": "m/s^2"},
                outputs=["F"], database=Path(directory) / "baseline.sqlite3",
                memory=False, seed=13,
            )

        diagnostic = first["validation"]["measurement_uncertainty"]
        force_diagnostic = next(
            item for item in diagnostic["hypotheses"]
            if item["response_variable"] == "F" and item["status"] == "diagnostic_only"
        )
        self.assertEqual(diagnostic["status"], "diagnostic_only")
        self.assertFalse(diagnostic["used_for_fit_or_acceptance"])
        self.assertEqual(force_diagnostic["rows_with_uncertainties"], 49)
        self.assertEqual(len(first["dataset"]["measurement_uncertainties"]["F"]), 50)
        self.assertEqual(
            first["dataset"]["measurement_uncertainties_sha256"],
            second["dataset"]["measurement_uncertainties_sha256"],
        )
        self.assertEqual(
            second["validation"]["measurement_uncertainty"]["hypotheses"][0]
            ["rows_with_uncertainties"], 49
        )
        self.assertEqual(
            [(item["relation"], item["classification"]) for item in first["hypotheses"]],
            [(item["relation"], item["classification"])
             for item in without_uncertainties["hypotheses"]],
        )
        self.assertEqual(
            [item["validation"] for item in first["hypotheses"]],
            [item["validation"] for item in without_uncertainties["hypotheses"]],
        )
        self.assertIn(
            "Full-dataset residual diagnostic",
            render_markdown(first),
        )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            run_investigation(
                "Reject zero uncertainty values.", dataset=data, outputs=["F"],
                measurement_uncertainties={"F": [0.0] * 50},
                database=Path(tempfile.gettempdir()) / "invalid-uncertainty.sqlite3",
            )
        with self.assertRaisesRegex(ValueError, "align with the raw dataset rows"):
            run_investigation(
                "Reject misaligned uncertainty values.", dataset=data, outputs=["F"],
                measurement_uncertainties={"F": [0.1] * 49},
                database=Path(tempfile.gettempdir()) / "invalid-uncertainty.sqlite3",
            )

    def test_cli_accepts_and_exports_local_response_uncertainties(self):
        x = np.linspace(1, 4, 30)
        dataset = {"F": 3 * x + 0.4, "x": x}
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "measurements.csv"
            uncertainty_path = Path(directory) / "uncertainties.json"
            output_path = Path(directory) / "reports"
            np.savetxt(
                data_path, np.column_stack([dataset["F"], dataset["x"]]),
                delimiter=",", header="F,x", comments="",
            )
            uncertainty_path.write_text(
                json.dumps({"F": [0.2] * len(x)}), encoding="utf-8"
            )
            args = [
                "research", "start", "--question", "Check a measured response.",
                "--field", "mechanics", "--dataset", str(data_path),
                "--outputs", "F", "--uncertainties", str(uncertainty_path),
                "--db", str(Path(directory) / "research.sqlite3"),
                "--no-memory", "--out-dir", str(output_path),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                return_code = main(args)
            reports = list(output_path.glob("*.json"))
            self.assertEqual(return_code, 0)
            self.assertEqual(len(reports), 1)
            report = json.loads(reports[0].read_text(encoding="utf-8"))
            self.assertEqual(
                report["validation"]["measurement_uncertainty"]["status"],
                "diagnostic_only",
            )
            self.assertEqual(
                report["dataset"]["measurement_uncertainties_sha256"],
                report["reproducibility"]["input_configuration"]
                ["measurement_uncertainties_sha256"],
            )

    def test_continuation_rechecks_saved_equations_without_refitting(self):
        def measurements(seed, scale=1.0):
            rng = np.random.default_rng(seed)
            mass = np.exp(rng.uniform(np.log(0.2), np.log(20), 90))
            acceleration = np.exp(rng.uniform(np.log(0.1), np.log(30), 90))
            force = scale * mass * acceleration * (1 + rng.normal(0, 0.0005, 90))
            return {"F": force, "m": mass, "a": acceleration}

        provenance = {
            "citation": "Separately generated synthetic test fixture; not measured evidence.",
            "independent_validation": True,
            "independence_reason": "Independent synthetic sample for software regression testing.",
        }
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            first = run_investigation(
                "Check force scaling across new evidence.", field="classical mechanics",
                dataset=measurements(31), units={"F": "N", "m": "kg", "a": "m/s^2"},
                outputs=["F"], database=db, memory=False, seed=7,
            )
            parent_law = next(
                hypothesis for hypothesis in first["hypotheses"]
                if hypothesis["relation"] == "F = a*m"
            )
            reproduced = continue_investigation(
                first["id"], dataset=measurements(32),
                dataset_provenance=provenance, database=db,
            )
            reused = continue_investigation(
                first["id"], dataset=measurements(31),
                dataset_provenance=provenance, database=db,
            )
            contradicted = continue_investigation(
                first["id"], dataset=measurements(33, scale=5),
                dataset_provenance=provenance, database=db,
            )

        passing = next(
            item for item in reproduced["validation"]["prior_hypothesis_rechecks"]["hypotheses"]
            if item["relation"] == parent_law["relation"]
        )
        failing = next(
            item for item in contradicted["validation"]["prior_hypothesis_rechecks"]["hypotheses"]
            if item["relation"] == parent_law["relation"]
        )
        self.assertEqual(
            reproduced["validation"]["prior_hypothesis_rechecks"]["independence_status"],
            "caller_declared_independent",
        )
        self.assertTrue(reproduced["validation"]["independent_dataset_validation"])
        self.assertEqual(
            reproduced["validation"]["independence_basis"],
            "Caller-supplied provenance metadata.",
        )
        self.assertFalse(
            reproduced["validation"]["prior_hypothesis_rechecks"]["same_dataset_digest"]
        )
        self.assertTrue(
            reused["validation"]["prior_hypothesis_rechecks"]["same_dataset_digest"]
        )
        self.assertEqual(
            reused["validation"]["prior_hypothesis_rechecks"]["independence_status"],
            "same_dataset_reused",
        )
        self.assertFalse(reused["validation"]["independent_dataset_validation"])
        self.assertEqual(
            reused["validation"]["independence_basis"],
            "The continuation reuses the parent dataset digest.",
        )
        self.assertFalse(passing["coefficients_refit"])
        self.assertEqual(passing["status"], "held_out_screen_pass")
        self.assertLess(passing["held_out_median_relative_error"], 0.02)
        self.assertEqual(failing["status"], "held_out_screen_fail")
        self.assertGreater(failing["held_out_median_relative_error"], 0.02)
        self.assertIn(
            "Prior equation coefficients were not refit",
            render_markdown(reproduced),
        )

    def test_mocked_source_run_labels_proposals_not_as_measurements(self):
        rng = np.random.default_rng(44)
        a = np.exp(rng.uniform(np.log(0.1), np.log(20), 90))
        mass = np.exp(rng.uniform(np.log(0.4), np.log(2.0), 90))
        period = 365.2568983 * np.sqrt(a**3 / mass) * (1 + rng.normal(0, 0.001, len(a)))
        data = {"P": period, "a": a, "M": mass}
        source_info = {
            "source_type": "nasa_exoplanet_archive",
            "source": "controlled test fixture (not NASA data)", "url": "memory://test-fixture",
            "retrieved_at": "test", "rows": len(a), "records": ["simulated"],
            "reported_uncertainties": {
                key: [{"upper": value, "lower": value} for _ in range(len(a))]
                for key, value in (("P", 0.01), ("a", 0.001), ("M", 0.01))
            },
            "limitations": ["synthetic software test fixture"],
        }

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            with patch.object(NasaExoplanetArchive, "fetch", return_value=(data, source_info)):
                report = run_investigation(
                    "Does orbital period follow the two-body Kepler scaling?",
                    field="astrophysics", source="nasa-exoplanets",
                    database=db, seed=12, accept_err=0.02,
                )

        self.assertEqual(report["dataset"]["provenance"]["source"],
                         "controlled test fixture (not NASA data)")
        self.assertEqual(report["dataset"]["snapshot"]["units"], {})
        self.assertFalse(report["validation"]["independent_dataset_validation"])
        self.assertEqual(report["validation"]["measurement_uncertainty"]["status"],
                         "diagnostic_only")
        self.assertFalse(report["validation"]["measurement_uncertainty"]["used_for_fit_or_acceptance"])
        self.assertEqual(report["experiment_plan"]["status"], "blocked")
        self.assertTrue(any(h["classification"] == "known_relationship"
                            for h in report["hypotheses"]))
        for setting in report["experiment_plan"].get("settings", []):
            self.assertFalse(setting["measurement_performed"])


if __name__ == "__main__":
    unittest.main()
