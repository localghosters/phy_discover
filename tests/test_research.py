import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from phy_research import (
    ArxivSearch,
    NasaExoplanetArchive,
    ResearchRepository,
    continue_investigation,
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
    def test_in_memory_database_is_supported(self):
        repo = ResearchRepository(":memory:")
        self.assertTrue(repo.search("ohm", "electromagnetism"))

    def test_seeded_equations_retain_assumptions_and_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = ResearchRepository(Path(directory) / "knowledge.sqlite3")
            claims = repo.search("kepler", "astrophysics")
            material = repo.search("stress", "materials and condensed matter physics")[0]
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

    def test_investigation_continues_from_its_saved_snapshot(self):
        rng = np.random.default_rng(216)
        mass = np.exp(rng.uniform(np.log(0.1), np.log(12), 60))
        acceleration = np.exp(rng.uniform(np.log(0.5), np.log(20), 60))
        force = mass * acceleration
        force[0] = np.nan
        data = {"F": force, "m": mass, "a": acceleration}
        units = {"F": "N", "m": "kg", "a": "m/s^2"}

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "research.sqlite3"
            first = run_investigation(
                "Test Newtonian force scaling.", field="classical mechanics",
                dataset=data, units=units, database=db, seed=7,
            )
            second = continue_investigation(first["id"], database=db)
            history = ResearchRepository(db).history(5)

        self.assertEqual(second["parent_run_id"], first["id"])
        self.assertIn("reused snapshot", second["dataset"]["source"])
        self.assertEqual(second["dataset"]["sha256"], first["dataset"]["sha256"])
        self.assertEqual(second["dataset"]["units"], units)
        self.assertEqual(second["dataset"]["rows"], first["dataset"]["rows"])
        self.assertEqual(next(row for row in history if row["run_id"] == second["id"])
                         ["parent_run_id"], first["id"])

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
                database=db, seed=10, accept_err=0.02,
            )
            stored = ResearchRepository(db).get_investigation(report["id"])

        self.assertEqual(report["status"], "analysis_complete")
        self.assertEqual(report["dataset"]["rows"], n)
        self.assertEqual(len(report["dataset"]["sha256"]), 64)
        self.assertIn("raw local file bytes", report["dataset"]["digest_scope"])
        self.assertEqual(report["dataset"]["units"], units)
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
        self.assertIn(report["experiment_plan"]["status"], ("proposed", "not_generated"))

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
        self.assertTrue(any(h["classification"] == "known_relationship"
                            for h in report["hypotheses"]))
        for setting in report["experiment_plan"].get("settings", []):
            self.assertFalse(setting["measurement_performed"])


if __name__ == "__main__":
    unittest.main()
