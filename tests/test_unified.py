import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from phy_unified import CancelledTask, UnifiedStore
from phy_unified_runtime import (
    EXECUTORS, create_investigation, replan_investigation, resume_investigation, run_project,
)
from phy_unified_tasks import (
    EVIDENCE_CLASSES, TaskValidationError, evaluate_task_completion, evidence_gate,
    evidence_is_independent_experimental, normalise_evidence_class, task_catalogue,
    validate_task_input,
)


def _question_output(question="q"):
    return {"status": "complete", "question": question, "analysis": {"testable": True},
            "testable": True, "evidence": []}


class UnifiedStoreLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = str(self.root / "unified.sqlite3")
        self.store = UnifiedStore(self.db)

    def tearDown(self):
        self.temp.cleanup()

    def _project_with_task(self, task_type="question_analysis", inputs=None, deps=(), **kwargs):
        project = self.store.create_project(kwargs.pop("question", "Test question"), kwargs.pop("field", "general"))
        if task_type == "question_analysis":
            inputs = inputs or {"question": project["question"]}
        else:
            inputs = inputs or {"project_id": project["project_id"]}
        task_id = self.store.add_task(project["project_id"], task_type, inputs=inputs,
                                      depends_on=deps, **kwargs)
        return project["project_id"], task_id

    def test_typed_contracts_cover_task_types_and_validate(self):
        catalogue = task_catalogue()
        names = {item["name"] for item in catalogue}
        for required in (
            "question_analysis", "literature_discovery", "literature_analysis",
            "knowledge_graph_ingestion", "dataset_discovery", "dataset_retrieval",
            "dataset_validation", "hypothesis_generation", "model_construction",
            "symbolic_derivation", "numerical_computation", "simulation",
            "parameter_estimation", "sensitivity_analysis", "falsification",
            "independent_evidence_assessment", "evidence_synthesis", "report_generation",
            "follow_up_question_generation",
        ):
            self.assertIn(required, names)
        categories = {item["category"] for item in catalogue}
        self.assertTrue({"required", "optional", "validation", "experimental", "structural"} <= categories)
        self.assertTrue(validate_task_input("numerical_computation", {}))
        self.assertTrue(validate_task_input("question_analysis", {}))
        with self.assertRaises(TaskValidationError):
            self._project_with_task("literature_analysis", inputs={})
        ok, errors = evaluate_task_completion("numerical_computation", {"status": "analysis_complete"})
        self.assertFalse(ok)
        self.assertTrue(any("model_id" in item for item in errors))
        ok, _ = evaluate_task_completion("evidence_synthesis", {"scientific_status": "not_testable",
                                                                 "reasons": [], "requirements": []})
        self.assertFalse(ok)  # missing status output contract
        ok, _ = evaluate_task_completion("evidence_synthesis", {
            "status": "complete", "scientific_status": "not_testable",
            "reasons": ["none"], "requirements": []})
        self.assertTrue(ok)

    def test_dependency_graph_cycle_and_scheduling_explanations(self):
        pid, t1 = self._project_with_task("question_analysis")
        t2 = self.store.add_task(pid, "hypothesis_generation", inputs={"question": "Test question"},
                                 depends_on=[t1])
        t3 = self.store.add_task(pid, "model_construction", inputs={"question": "Test question"},
                                 depends_on=[t2])
        with self.assertRaises(Exception):
            self.store.add_dependency(t1, t3)  # cycle
        schedule = self.store.schedule(pid)
        self.assertEqual([item["task_id"] for item in schedule["ready"]], [t1])
        self.assertEqual(len(schedule["waiting"]), 2)
        self.assertIn("waiting on dependencies", schedule["waiting"][0]["reason"])
        self.assertTrue(self.store.validate_task_graph(pid)["valid"])
        # Add a cycle directly to verify detection.
        with self.store.connect() as db:
            db.execute("INSERT INTO unified_task_dependencies(task_id,depends_on_task_id) VALUES (?,?)",
                       (t1, t3))
        validation = self.store.validate_task_graph(pid)
        self.assertFalse(validation["valid"])
        self.assertTrue(validation["cycles"])

    def test_atomic_claim_leases_recovery_and_resume(self):
        pid, task_id = self._project_with_task("question_analysis")
        claimed = self.store.claim_task(task_id, owner="worker-a", lease_seconds=0)
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["status"], "running")
        self.assertIsNone(self.store.claim_task(task_id, owner="worker-b"))
        self.assertFalse(self.store.heartbeat(task_id, owner="worker-b", lease_seconds=60))
        # Simulate a crashed worker: lease expired; recovery marks interrupted.
        recovered = self.store.recover_project(pid, force=True)
        self.assertEqual(recovered["recovered_task_ids"], [task_id])
        self.assertEqual(self.store.get_task(task_id)["status"], "interrupted")
        self.assertIn(task_id, recovered["must_restart"])
        resumed = self.store.resume_project(pid)
        self.assertIn(task_id, resumed["requeued_task_ids"])
        self.assertEqual(self.store.get_task(task_id)["status"], "queued")
        # Completed work is preserved and never executed again.
        claimed = self.store.claim_task(task_id, owner="worker-a")
        result = self.store.execute_claimed_task(
            task_id, lambda task, ctx: _question_output(), context={"project_id": pid})
        self.assertEqual(result["status"], "completed")
        self.assertIsNone(self.store.claim_task(task_id, owner="worker-a"))
        recovered_again = self.store.recover_project(pid, force=True)
        self.assertEqual(recovered_again["completed_task_ids"], [task_id])

    def test_cancellation_safe_boundaries(self):
        pid, task_id = self._project_with_task("question_analysis")
        self.store.claim_task(task_id, owner="w")
        cancelled = self.store.cancel_task(task_id, reason="user stop")
        self.assertEqual(cancelled["status"], "cancellation_requested")
        result = self.store.execute_claimed_task(
            task_id, lambda task, ctx: _question_output(), context={"project_id": pid})
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(self.store.get_task(task_id)["status"], "cancelled")
        # Executor that checks cancellation during work also stops safely.
        qid, tid = self._project_with_task("question_analysis")

        def executor(task, context):
            if context["is_cancelled"]():
                raise CancelledTask("cancelled inside executor")
            return _question_output()

        claimed = self.store.claim_task(tid, owner="w")
        self.store.cancel_task(tid, reason="during work")
        result = self.store.execute_claimed_task(tid, executor, context={"project_id": qid})
        self.assertEqual(result["status"], "cancelled")
        # Queued task cancellation is immediate.
        q2, t2 = self._project_with_task("question_analysis")
        self.assertEqual(self.store.cancel_task(t2)["status"], "cancelled")

    def test_retry_classification_and_permanent_failure(self):
        pid, task_id = self._project_with_task(
            "hypothesis_generation", inputs={"question": "Test question"}, max_attempts=2)
        calls = []

        def flaky(task, context):
            calls.append(1)
            raise RuntimeError("temporary connection reset")

        claimed = self.store.claim_task(task_id, owner="w")
        first = self.store.execute_claimed_task(task_id, flaky, context={"project_id": pid})
        self.assertEqual(first["status"], "queued")
        self.assertTrue(first["retry"])
        self.assertEqual(first["failure_class"], "provider")
        claimed = self.store.claim_task(task_id, owner="w")
        second = self.store.execute_claimed_task(task_id, flaky, context={"project_id": pid})
        self.assertEqual(second["status"], "failed")
        self.assertEqual(self.store.get_task(task_id)["failure_class"], "provider")
        # Permanent validation failure fails without retry.
        q2, t2 = self._project_with_task("question_analysis", max_attempts=3)

        def bad(task, context):
            raise ValueError("contract validation failed")

        self.store.claim_task(t2, owner="w")
        result = self.store.execute_claimed_task(t2, bad, context={"project_id": q2})
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure_class"], "permanent")
        self.assertEqual(self.store.get_task(t2)["attempts"], 1)

    def test_checkpoint_and_cancellation_resume_does_not_duplicate_evidence(self):
        pid, task_id = self._project_with_task(
            "hypothesis_generation", inputs={"question": "Test question"})
        self.store.claim_task(task_id, owner="w")

        def interrupted(task, context):
            context["save_checkpoint"]({"step": 2}, key="work")
            raise RuntimeError("provider timeout")

        result = self.store.execute_claimed_task(task_id, interrupted, context={"project_id": pid})
        self.assertEqual(result["status"], "queued")
        self.assertEqual(self.store.get_checkpoint(task_id, "work")["checkpoint"], {"step": 2})
        self.store.cancel_task(task_id)
        # New task with deterministic evidence: adding twice keeps one record.
        q2, t2 = self._project_with_task("question_analysis")
        evidence = {"evidence_class": "unverified_inference", "label": "hyp", "source_url": "https://example.invalid/x"}
        r1 = self.store.add_evidence(q2, t2, evidence)
        r2 = self.store.add_evidence(q2, t2, evidence)
        self.assertTrue(r1["inserted"])
        self.assertFalse(r2["inserted"])
        self.assertEqual(len(self.store.list_evidence(q2)), 1)

    def test_run_project_resume_and_replan_new_evidence_no_duplicate_work(self):
        opts = {"parameters": {"m": 1, "k": 4, "b": 0.2, "x0": 1, "v0": 0},
                "out_dir": str(self.root / "out"), "seed": 7}
        plan = create_investigation(
            self.store, "What is the motion of a damped oscillator with m=1 k=4 b=0.2 x0=1 v0=0?",
            "classical mechanics", options=opts)
        pid = plan["project"]["project_id"]
        summary = run_project(self.store, pid, options=opts, max_tasks=30, runtime_seconds=120)
        self.assertEqual(summary["project_status"], "completed")
        self.assertEqual(summary["scientific_status"], "computationally_validated_only")
        self.assertTrue((self.root / "out" / f"unified_project_{pid}.json").exists())
        # Running again executes nothing and does not duplicate evidence.
        evidence_before = len(self.store.list_evidence(pid))
        again = run_project(self.store, pid, options=opts, max_tasks=30, runtime_seconds=60)
        self.assertEqual(again["executed"], [])
        self.assertEqual(len(self.store.list_evidence(pid)), evidence_before)
        # Duplicate evidence does not reopen completed synthesis tasks.
        duplicate = self.store.list_evidence(pid)[0]["record"]
        replan_dup = replan_investigation(self.store, pid, reason="duplicate evidence", new_evidence=[duplicate])
        self.assertEqual(replan_dup["reopened_task_ids"], [])
        # Genuinely new independent evidence reopens synthesis and stays provenance-linked.
        independent = {
            "evidence_class": "experimental_observation", "label": "Independent lab measurement",
            "source_url": "https://example.invalid/lab.csv", "retrieved_at": "2026-01-01T00:00:00+00:00",
            "independent_validation": True, "derived_from_model": False,
            "provenance": {"source": "Independent lab", "url": "https://example.invalid/lab.csv",
                           "retrieved_at": "2026-01-01T00:00:00+00:00", "sha256": "abc"},
            "outcome": "supporting", "dataset_sha256": "abc",
        }
        resumed = resume_investigation(self.store, pid, new_evidence=[independent],
                                       options=opts, max_tasks=10, runtime_seconds=60)
        self.assertTrue(resumed["reopened_task_ids"])
        self.assertTrue(any(item.get("inserted") for item in resumed["new_evidence"]))
        self.assertTrue(any(e["evidence_class"] == "experimental_observation"
                            for e in self.store.list_evidence(pid)))
        # The newly synthesized conclusion still needs two independent sources for "supported".
        status = resumed["scientific_status"]
        self.assertEqual(status, "insufficient_independent_evidence")

    def test_missing_parameters_block_model_while_project_reports_inconclusive(self):
        opts = {"out_dir": str(self.root / "missing"), "seed": 1}
        plan = create_investigation(self.store, "What is the period of a simple pendulum?",
                                    "classical mechanics", options=opts)
        pid = plan["project"]["project_id"]
        summary = run_project(self.store, pid, options=opts, max_tasks=40, runtime_seconds=120)
        tasks = {t["task_type"]: t for t in summary["tasks"]}
        self.assertEqual(tasks["model_construction"]["status"], "blocked")
        self.assertEqual(tasks["numerical_computation"]["status"], "blocked")
        self.assertEqual(tasks["evidence_synthesis"]["status"], "completed")
        self.assertEqual(tasks["report_generation"]["status"], "completed")
        self.assertEqual(summary["project_status"], "inconclusive")
        self.assertEqual(summary["scientific_status"], "not_testable")
        self.assertIn("missing_parameters", tasks["model_construction"]["output"])

    def test_evidence_class_restrictions_and_scientific_gates(self):
        pid, task_id = self._project_with_task(
            "numerical_computation", inputs={"project_id": "placeholder"})
        self.store.claim_task(task_id, owner="w")

        def fake_model(task, ctx):
            return {
                "status": "analysis_complete", "model_id": "fake", "solver": {"method": "rk4"},
                "validation": {"checks": []}, "evidence": [
                    {"evidence_class": "experimental_observation", "label": "upgraded simulation",
                     "independent_validation": True}],
            }

        # Rename project id in input is checked at add time; task input project_id
        # must point at this project for evidence linkage.  Use a fresh valid task.
        self.store.cancel_task(task_id)
        pid2 = self.store.create_project("Evidence gate question")["project_id"]
        tid2 = self.store.add_task(pid2, "numerical_computation", inputs={"project_id": pid2})
        self.store.claim_task(tid2, owner="w")
        result = self.store.execute_claimed_task(tid2, fake_model, context={"project_id": pid2})
        self.assertEqual(result["status"], "failed")
        self.assertIn("not allowed", result["error"])
        # Gate ignores simulated data even if input claims independent_validation.
        gate = evidence_gate(evidence=[
            {"evidence_class": "simulated_result", "independent_validation": True, "outcome": "supporting"},
            {"evidence_class": "computational_result", "computational_evidence": True},
        ], has_model_validation=True)
        self.assertEqual(gate["scientific_status"], "computationally_validated_only")
        self.assertFalse(gate["new_physics_claimed"])
        self.assertTrue(any("not proof" in reason.lower() for reason in gate["reasons"]))
        # Unknown independence remains unknown; shared-source support is not independent.
        unknown = evidence_gate(evidence=[{
            "evidence_class": "published_observational", "independent_validation": False,
            "source_url": "https://example.invalid/data", "retrieved_at": "2026-01-01T00:00:00+00:00"}])
        self.assertEqual(unknown["scientific_status"], "insufficient_independent_evidence")
        shared = {
            "evidence_class": "experimental_observation", "independent_validation": True,
            "derived_from_model": False, "source_url": "https://example.invalid/one",
            "retrieved_at": "2026-01-01T00:00:00+00:00", "outcome": "supporting",
            "dataset_sha256": "same", "provenance": {"source": "lab", "url": "https://example.invalid/one",
                                                     "retrieved_at": "2026-01-01T00:00:00+00:00"},
        }
        shared_gate = evidence_gate(evidence=[shared, {**shared, "label": "copy"}])
        self.assertEqual(shared_gate["scientific_status"], "insufficient_independent_evidence")
        two_sources = evidence_gate(evidence=[shared,
                                              {**shared, "dataset_sha256": "other",
                                               "source_url": "https://example.invalid/two"}])
        self.assertEqual(two_sources["scientific_status"], "supported")
        contradictory = evidence_gate(evidence=[shared,
                                               {**shared, "dataset_sha256": "other", "outcome": "contradicting"}])
        self.assertEqual(contradictory["scientific_status"], "inconclusive")
        fixture = normalise_evidence_class({"data_kind": "observed", "limitations": ["Synthetic test fixture"]})
        self.assertIn(fixture, EVIDENCE_CLASSES)
        self.assertFalse(evidence_is_independent_experimental({
            "evidence_class": "generated_fixture", "independent_validation": True,
            "source_url": "https://example.invalid/x"})[0])
        # Missing statuses validate poorly; non-dicts rejected.
        self.assertFalse(evaluate_task_completion("evidence_synthesis", {})[0])

    def test_reproducibility_records_compare_and_changed_inputs(self):
        pid, task_id = self._project_with_task("question_analysis")
        self.store.record_fingerprint(pid, "model", "osc", {"version": 1})
        record = self.store.add_reproducibility(pid, task_id, {
            "model_id": "mechanics.harmonic_oscillator",
            "parameters": {"m": 1, "k": 4}, "solver": {"method": "rk45"},
            "units": {"x": "m"}, "input_fingerprints": [["model", "osc", {"version": 1}]],
            "environment": {"python_version": "3.x"},
        }, output={"status": "analysis_complete", "observables": {"final_state": {"x": 0.1}}})
        self.assertEqual(len(record["input_hash"]), 64)
        self.assertEqual(len(record["output_hash"]), 64)
        comparison = self.store.compare_reproducibility(record["record_id"], {
            "model_id": "mechanics.harmonic_oscillator",
            "parameters": {"m": 1, "k": 5}, "solver": {"method": "rk45"},
            "units": {"x": "m"},
        })
        self.assertFalse(comparison["reproducible"])
        self.assertIn("parameters", comparison["changed_fields"])
        self.assertTrue(self.store.check_reproducible(pid)["not_reproducible"] == [])
        changed = self.store.record_fingerprint(pid, "model", "osc", {"version": 2})
        self.assertTrue(changed["changed"])
        report = self.store.check_reproducible(pid)
        self.assertTrue(report["not_reproducible"])
        self.assertIn("model:osc", report["not_reproducible"][0]["changed_inputs"])

    def test_stale_conclusion_invalidation_keeps_audit_record(self):
        pid, task_id = self._project_with_task("question_analysis")
        self.store.record_fingerprint(pid, "dataset", "d1", {"sha256": "aaa"})
        ev = self.store.add_evidence(pid, None, {
            "evidence_class": "experimental_observation", "label": "obs", "source_url": "https://example.invalid/d",
            "retrieved_at": "2026-01-01T00:00:00+00:00", "independent_validation": True,
            "derived_from_model": False, "dataset_sha256": "aaa",
            "provenance": {"source": "lab", "url": "https://example.invalid/d",
                           "retrieved_at": "2026-01-01T00:00:00+00:00", "sha256": "aaa"},
        })["evidence"]
        conclusion = self.store.store_conclusion(pid, task_id, "Test conclusion", "insufficient_independent_evidence", {
            "evidence_ids": [ev["evidence_id"]],
            "evidence_hashes": {ev["evidence_id"]: self.store_evidence_hash(ev)},
            "fingerprints": [["dataset", "d1", {"sha256": "aaa"}]],
        })
        self.assertFalse(conclusion["stale"])
        self.store.record_fingerprint(pid, "dataset", "d1", {"sha256": "bbb"})
        old = self.store.get_conclusion(conclusion["conclusion_id"])
        self.assertTrue(old["stale"])
        self.assertIn("changed", old["stale_reason"])
        # Audit history keeps the stale conclusion rather than deleting it.
        self.assertEqual(len(self.store.list_conclusions(pid)), 1)
        self.assertEqual(self.store.list_conclusions(pid, include_stale=False), [])

    @staticmethod
    def store_evidence_hash(record):
        import json as _json
        return hashlib.sha256(_json.dumps(record, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()

    def test_cross_project_memory_isolation_and_reuse_note(self):
        p1, _ = self._project_with_task("question_analysis", question="Oscillator memory question")
        p2, _ = self._project_with_task("question_analysis", question="Another oscillator question")
        self.store.remember(p1, "failed_approach", "damping-fit", {"reason": "insufficient data"})
        self.assertEqual(len(self.store.memory(p1)), 1)
        self.assertEqual(self.store.memory(p2), [])
        reused = self.store.reuse_memory("oscillator damping", exclude_project_id=p2)
        self.assertEqual(len(reused), 1)
        self.assertEqual(reused[0]["project_id"], p1)
        self.assertIn("not established truth", reused[0]["reuse_note"])
        self.assertEqual(self.store.reuse_memory("oscillator", exclude_project_id=p1), [])

    def test_resource_bounds_and_bounded_simulation(self):
        with self.assertRaises(ValueError):
            run_project(self.store, "missing", max_tasks=0)
        pid, _ = self._project_with_task("question_analysis")
        with self.assertRaises(ValueError):
            run_project(self.store, pid, max_tasks=1000)
        with self.assertRaises(ValueError):
            run_project(self.store, pid, runtime_seconds=999999)
        # Bounded parameter sweep with a deterministic fake model output.
        p = self.store.create_project("RC circuit sweep question", "electromagnetism")
        # Add tasks directly; execution is tested against the real runtime model separately.
        task_id = self.store.add_task(p["project_id"], "simulation", inputs={"project_id": p["project_id"]})
        self.assertEqual(self.store.get_task(task_id)["max_attempts"], 2)
        self.assertEqual(self.store.get_task(task_id)["timeout_seconds"], 180.0)
        self.store.cancel_task(task_id)

    def test_rc_circuit_bounded_sweep_and_reproducibility(self):
        opts = {"parameters": {"R": 1000, "C": 1e-6, "V0": 5},
                "simulation_sweep": {"R": [500, 1000, 2000]},
                "max_sweep_evaluations": 2, "out_dir": str(self.root / "rc"), "seed": 3}
        plan = create_investigation(
            self.store, "How does capacitor voltage evolve in an RC circuit with R=1000 C=1e-6 V0=5?",
            "electromagnetism", options=opts)
        pid = plan["project"]["project_id"]
        summary = run_project(self.store, pid, options=opts, max_tasks=40, runtime_seconds=120)
        tasks = {t["task_type"]: t for t in summary["tasks"]}
        self.assertEqual(tasks["numerical_computation"]["status"], "completed")
        numerical = tasks["numerical_computation"]["output"]
        checks = numerical["validation"]["checks"]
        self.assertTrue(any(c["name"] == "independent_solver_rk4_vs_rk45" and c["status"] == "passed"
                            for c in checks))
        self.assertTrue(any(c["name"] == "analytical_reference" and c["status"] == "passed"
                            for c in checks))
        sweep = tasks["simulation"]["output"]["sweep"]
        self.assertEqual(sweep["evaluated"], 2)
        self.assertFalse(sweep["bounded"])
        self.assertEqual(tasks["sensitivity_analysis"]["status"], "completed")
        self.assertTrue(tasks["sensitivity_analysis"]["output"]["sensitivities"])
        reproductions = self.store.list_reproducibility(pid)
        self.assertTrue(reproductions)
        record = self.store.get_reproducibility(reproductions[0]["record_id"])["record"]
        self.assertIn("environment", record)
        self.assertIn("solver", record)
        self.assertEqual(record["parameters"], {"R": 1000, "C": 1e-6, "V0": 5})
        self.assertEqual(summary["scientific_status"], "computationally_validated_only")


class LegacyMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = str(self.root / "legacy.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def _create_both(self, same_question=False):
        from phy_project import ResearchProjectRepository
        from phy_workflow_project import ProjectStore
        research = ResearchProjectRepository(self.db)
        workflow = ProjectStore.from_path(self.db)
        q_research = "How does voltage relate to current?"
        q_workflow = (q_research if same_question else
                      "Does a mass on a spring obey simple harmonic motion with m=1 k=4 x0=1 v0=0?")
        rp = research.create_project(q_research, "electromagnetism")
        wpid, _, tids = workflow.plan_from_question(
            q_workflow, "electromagnetism" if same_question else "classical mechanics")

        def research_executor(task, context):
            return {"status": "complete",
                    "research": {"searches": [{"method": "local", "provider": "fixture",
                                               "retrieved_at": "2026-01-01T00:00:00+00:00"}],
                                 "knowledge": [], "literature": [], "datasets": [], "coverage_notes": ["test"]},
                    "evidence": [], "missing_evidence": []}

        workflow.execute_task(tids["research"][0], research_executor)
        return research, workflow, rp, wpid, tids

    def test_migration_both_namespaces_preserves_maps_dependencies_and_is_idempotent(self):
        research, workflow, rp, wpid, tids = self._create_both()
        legacy_research_projects = len(research.list_projects())
        legacy_workflow_tasks = len(workflow.list_tasks(wpid))
        store = UnifiedStore(self.db)
        report = store.migrate_legacy(backup=True)
        self.assertIn(report["status"], ("completed", "completed_with_issues"))
        self.assertEqual(report["migrated_projects"], legacy_research_projects + 1)
        self.assertEqual(report["migrated_tasks"], legacy_workflow_tasks + len(
            research.get_project(rp.project_id).tasks))
        self.assertTrue(report["validation"]["ok"])
        self.assertTrue(Path(report["backup_path"]).exists())
        projects = store.list_projects()
        sources = {p["source_namespace"] for p in projects}
        self.assertEqual(sources, {"legacy_research", "legacy_workflow"})
        # Stable legacy lookup works.
        self.assertIsNotNone(store.get_project(wpid))
        self.assertIsNotNone(store.get_project(rp.project_id))
        workflow_project = store.get_project(wpid)
        tasks = store.list_tasks(workflow_project["project_id"])
        self.assertEqual(len(tasks), legacy_workflow_tasks)
        self.assertTrue(any(t["task_type"] == "legacy_research" for t in tasks))
        self.assertTrue(store.validate_task_graph(workflow_project["project_id"])["valid"])
        # Legacy tables remain intact for compatibility.
        self.assertEqual(len(research.list_projects()), legacy_research_projects)
        self.assertEqual(len(workflow.list_tasks(wpid)), legacy_workflow_tasks)
        again = store.migrate_legacy(backup=False)
        self.assertEqual(again["status"], "already_migrated")
        self.assertEqual(len(store.list_projects()), len(projects))
        self.assertEqual(len(store.list_tasks(workflow_project["project_id"])), len(tasks))
        doctor = store.doctor()
        self.assertTrue(doctor["healthy"])
        self.assertEqual(doctor["legacy_records_unmigrated"], 0)

    def test_cross_namespace_duplicate_preserved_and_reported_ambiguous(self):
        self._create_both(same_question=True)
        store = UnifiedStore(self.db)
        report = store.migrate_legacy(backup=False)
        duplicates = [i for i in report["issues"] if i["type"] == "possible_cross_namespace_duplicate"]
        self.assertTrue(duplicates)
        self.assertTrue(report["ambiguities"])
        projects = store.list_projects()
        self.assertEqual(len(projects), 2)
        self.assertTrue(any(p.get("duplicate_of") for p in projects))

    def test_interrupted_migration_recovers_and_resumes(self):
        self._create_both()
        store = UnifiedStore(self.db)
        partial = store.migrate_legacy(backup=False, namespace="workflow")
        self.assertEqual(partial["status"], "completed")
        # Simulate a process that inserted an in-progress run and stopped after
        # migrating only one namespace.
        with store.connect() as db:
            db.execute(
                "INSERT INTO migration_runs(run_id,started_at,status,report_json) VALUES (?,?,?,?)",
                ("interrupted_run", "2026-01-01T00:00:00+00:00", "in_progress", "{}"),
            )
        db_path = self.db
        # The next call must mark the old run interrupted, finish the missing
        # research namespace, and remain idempotent.
        recovered = UnifiedStore(db_path).migrate_legacy(backup=False)
        self.assertEqual(recovered["status"], "completed")
        self.assertEqual(recovered["migrated_projects"], 1)
        with store.connect() as db:
            old = db.execute("SELECT status FROM migration_runs WHERE run_id='interrupted_run'").fetchone()
            self.assertEqual(old["status"], "interrupted")
        sources = {p["source_namespace"] for p in store.list_projects()}
        self.assertEqual(sources, {"legacy_research", "legacy_workflow"})
        self.assertEqual(store.migrate_legacy(backup=False)["status"], "already_migrated")

    def test_migration_dry_run_and_backup_recovery_file(self):
        self._create_both()
        store = UnifiedStore(self.db)
        dry = store.migrate_legacy(backup=True, dry_run=True)
        self.assertEqual(dry["status"], "dry_run")
        self.assertGreater(dry["pending"], 0)
        self.assertEqual(store.list_projects(), [])
        report = store.migrate_legacy(backup=True)
        self.assertTrue(Path(report["backup_path"]).is_file())
        backup = sqlite3.connect(report["backup_path"])
        try:
            count = backup.execute("SELECT COUNT(*) FROM workflow_projects").fetchone()[0]
            self.assertEqual(count, 1)
        finally:
            backup.close()


class SyntheticDatasetAndCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = str(self.root / "cli.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_cli_unified_project_plan_list_graph_doctor_and_compatibility_list(self):
        env = None
        cmd = [sys.executable, "phy_discover.py"]
        planned = subprocess.run(cmd + [
            "project", "question", "--question",
            "What is the motion of a damped oscillator with m=1 k=4 b=0.2 x0=1 v0=0?",
            "--field", "classical mechanics", "--params",
            '{"m":1,"k":4,"b":0.2,"x0":1,"v0":0}', "--plan-only",
            "--db", self.db, "--out-dir", str(self.root / "out"), "--json",
        ], capture_output=True, text=True, timeout=90)
        self.assertEqual(planned.returncode, 0, planned.stderr)
        plan = json.loads(planned.stdout)
        pid = plan["project_id"]
        listed = subprocess.run(cmd + ["project", "list", "--db", self.db, "--json"],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(listed.returncode, 0, listed.stderr)
        rows = json.loads(listed.stdout)
        self.assertEqual(rows[0]["project_id"], pid)
        self.assertEqual(rows[0]["source_namespace"], "unified")
        graph = subprocess.run(cmd + ["project", "graph", pid, "--db", self.db, "--json"],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(graph.returncode, 0, graph.stderr)
        graph_data = json.loads(graph.stdout)
        self.assertTrue(graph_data["validation"]["valid"])
        self.assertTrue(graph_data["schedule"]["ready"])
        doctor = subprocess.run(cmd + ["project", "doctor", "--db", self.db, "--json"],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(doctor.returncode, 0, doctor.stderr)
        self.assertTrue(json.loads(doctor.stdout)["healthy"])
        # Old workflow list command now shows the same unified project list.
        workflow_list = subprocess.run(cmd + ["workflow", "projects", "--db", self.db, "--json"],
                                       capture_output=True, text=True, timeout=60)
        self.assertEqual(workflow_list.returncode, 0, workflow_list.stderr)
        workflow_rows = json.loads(workflow_list.stdout)
        self.assertEqual([r["project_id"] for r in workflow_rows], [pid])
        # Old research list command also uses the unified store.
        research_list = subprocess.run(cmd + ["research", "project", "list", "--db", self.db],
                                       capture_output=True, text=True, timeout=60)
        self.assertEqual(research_list.returncode, 0, research_list.stderr)
        self.assertIn(pid, research_list.stdout)
        # Task types and evidence/provenance commands.
        tt = subprocess.run(cmd + ["project", "task-types", "--json"],
                            capture_output=True, text=True, timeout=60)
        self.assertEqual(tt.returncode, 0, tt.stderr)
        self.assertGreater(len(json.loads(tt.stdout)), 18)
        ev = subprocess.run(cmd + ["project", "evidence", pid, "--db", self.db, "--json"],
                            capture_output=True, text=True, timeout=60)
        self.assertEqual(ev.returncode, 0, ev.stderr)
        self.assertIn("evidence", json.loads(ev.stdout))

    def test_synthetic_fixture_is_visible_classified_and_not_live_observation(self):
        import phy_datasets as datasets
        from phy_unified import UnifiedStore
        from phy_unified_runtime import create_investigation, run_project

        class FixtureRegistry:
            def providers(self):
                return [{"provider_id": "fixture-provider"}]

            def search(self, query, limit=None, **kwargs):
                return {"query": {}, "errors": [], "candidates": [{
                    "candidate": {
                        "provider_id": "fixture-provider", "dataset_id": "fixture-1",
                        "title": "Synthetic fixture dataset", "description": "Synthetic test fixture; not real observations.",
                        "url": "https://example.invalid/fixture.csv", "license": "CC0",
                        "attribution": "Fixture", "variables": {"x": {"unit": "m"}, "y": {"unit": "m"}},
                        "measurement_type": "observed", "keywords": ["fixture"], "reliability": "low",
                        "has_uncertainties": False, "derived": False, "metadata": {},
                    },
                    "assessment": {"decision": "accepted", "score": 0.8, "reasons": ["fixture"],
                                   "warnings": ["synthetic"], "matched_terms": ["fixture"]},
                }]}

            def fetch(self, candidate, cache_dir=None):
                raw = b"x,y\n1,2\n2,4\n"
                return datasets.DatasetPayload(
                    dataset={"x": [1.0, 2.0], "y": [2.0, 4.0]}, units={"x": "m", "y": "m"},
                    content_sha256=hashlib.sha256(raw).hexdigest(),
                    retrieved_at="2026-01-01T00:00:00+00:00", url=candidate["url"],
                    raw_bytes=raw, data_kind="observed", license="CC0", attribution="Fixture",
                    limitations=["Synthetic test fixture; not real observations."],
                )

        store = UnifiedStore(str(self.root / "fixture.sqlite3"))
        registry = FixtureRegistry()
        opts = {"discover_datasets": True, "dataset_registry": registry,
                "out_dir": str(self.root / "fixture_out"), "seed": 2}
        plan = create_investigation(
            store, "How does displacement relate to extension in a spring with m=1 k=4 x0=1 v0=0?",
            "classical mechanics", options=opts)
        summary = run_project(store, plan["project"]["project_id"], options=opts,
                              max_tasks=40, runtime_seconds=120)
        tasks = {t["task_type"]: t for t in summary["tasks"]}
        ds = tasks["dataset_retrieval"]["output"]["datasets"]
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds[0]["evidence_class"], "generated_fixture")
        self.assertEqual(len(ds[0]["content_sha256"]), 64)
        validation = tasks["dataset_validation"]["output"]["validations"][0]
        self.assertTrue(validation["valid"])
        self.assertFalse(validation["suitable_for_independent_evidence"])
        assessments = tasks["independent_evidence_assessment"]["output"]["assessments"]
        self.assertTrue(any(a["evidence_class"] == "generated_fixture" and not a["qualifies_independent_experimental"]
                            for a in assessments))
        self.assertIn(summary["scientific_status"],
                      ("computationally_validated_only", "insufficient_independent_evidence"))
        self.assertNotEqual(summary["scientific_status"], "supported")


if __name__ == "__main__":
    unittest.main()
