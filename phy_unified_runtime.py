"""Planner, scheduler runner and typed executors for the unified research architecture."""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import phy_datasets as datasets
import phy_evidence
import phy_knowledge_graph as kg
import phy_literature_engine as literature_engine
import phy_models as models
import phy_workflow_project as question_analysis
from phy_unified import CancelledTask, UnifiedStore
from phy_unified_tasks import (
    evidence_gate, evidence_is_independent_experimental,
    get_spec, normalise_evidence_class,
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _raw(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _hash(value):
    return hashlib.sha256(_raw(value).encode("utf-8")).hexdigest()


def _options(context: dict) -> dict:
    """Merge persisted project run options with in-process context objects."""
    store: UnifiedStore = context["store"]
    project = store.get_project(context["project_id"]) or {}
    persisted = dict((project.get("metadata") or {}).get("run_options") or {})
    merged = {**persisted, **{k: v for k, v in context.items() if k not in ("store", "deadline")}}
    return merged


def _task_output(context: dict, task_type: str) -> dict:
    store: UnifiedStore = context["store"]
    tasks = store.list_tasks(context["project_id"])
    matches = [t for t in tasks if t["task_type"] == task_type and t.get("output")]
    return matches[-1]["output"] if matches else {}


def _task_by_type(context: dict) -> dict[str, dict]:
    store: UnifiedStore = context["store"]
    return {t["task_type"]: t for t in store.list_tasks(context["project_id"])}


def _analysis(context: dict) -> dict:
    store: UnifiedStore = context["store"]
    project = store.get_project(context["project_id"]) or {}
    return project.get("analysis") or {}


def _reproducible_record(context: dict, output: dict, extra=None) -> dict:
    store: UnifiedStore = context["store"]
    project_id = context["project_id"]
    options = _options(context)
    record = {
        "seed": options.get("seed", 42),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "numpy_version": _numpy_version(),
            "software": "phy-discover",
        },
        "task_id": context.get("task_id"),
        "input_fingerprints": [
            [row["kind"], row["key"], json.loads(row["value_json"])]
            for row in store.connect().__enter__().execute(
                "SELECT kind,key,value_json FROM unified_fingerprints WHERE project_id=?", (project_id,)
            ).fetchall()
        ] if False else _current_fingerprints(store, project_id),
        "warnings_and_limitations": list(output.get("limitations") or []) + [
            "Bitwise reproducibility is not guaranteed for adaptive solvers or different software environments.",
        ],
        "recorded_at": _utc_now(),
    }
    if extra:
        record.update(extra)
    return record


def _current_fingerprints(store, project_id):
    with store.connect() as db:
        rows = db.execute(
            "SELECT kind,key,value_json FROM unified_fingerprints WHERE project_id=?", (project_id,)
        ).fetchall()
    return [[row["kind"], row["key"], json.loads(row["value_json"])] for row in rows]


def _model_units(model):
    quantities = model.to_dict().get("quantities") or []
    if isinstance(quantities, dict):
        items = quantities.values()
    else:
        items = quantities
    result = {}
    for q in items:
        if isinstance(q, dict):
            result[str(q.get("symbol") or q.get("name") or "quantity")] = q.get("unit")
    return result


def _numpy_version():
    try:
        import numpy
        return numpy.__version__
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

def create_investigation(store: UnifiedStore, question: str, field: str = "general",
                         options: dict | None = None, *, metadata: dict | None = None,
                         project_id: str | None = None) -> dict:
    """Create a unified project and a typed, dependency-aware investigation graph.

    The planner distinguishes required, optional, validation, structural and
    experimental tasks.  Optional computational branches are blocked rather than
    silently completed when missing parameters prevent model construction.
    """
    options = dict(options or {})
    if not str(question or "").strip():
        raise ValueError("question must not be empty")
    try:
        analysis = question_analysis.analyze_question(question, field, repository=store.repository)
    except Exception as exc:
        analysis = {"question": question, "field": field, "error": str(exc),
                    "subquestions": [], "candidate_models": []}
    persisted_options = {}
    for key, value in options.items():
        if key in ("dataset_registry", "literature_client", "progress", "opener"):
            continue
        try:
            json.dumps(value)
            persisted_options[key] = value
        except TypeError:
            pass
    meta = {
        "created_by": "unified_planner",
        "run_options": persisted_options,
        "planner_tasks": [],
        "limitations": [
            "Plan and priorities are heuristic; they do not measure objective scientific importance.",
            "The planner cannot conduct physical experiments or obtain unavailable facilities.",
        ],
    }
    if metadata:
        meta.update(metadata)
    project = store.create_project(question, field, analysis=analysis, metadata=meta, project_id=project_id)
    project_id = project["project_id"]
    parameters = options.get("parameters") or {}
    discovered_options = {
        "live": bool(options.get("live_literature")),
        "max_results": int(options.get("max_papers", 2)),
    }
    ids, task_ids = {}, []

    def add(task_type, *, inputs, depends=(), priority_factors=None, dedupe=None):
        deps = [ids[name] for name in depends if name in ids]
        if dedupe is None:
            dedupe = task_type
        task_id = store.add_task(
            project_id, task_type, title=None, question=question, inputs=inputs,
            depends_on=deps, dedupe_key=dedupe, priority_factors=priority_factors or {
                "scientific_value": 0.85 if task_type in (
                    "question_analysis", "evidence_synthesis", "report_generation") else 0.6,
                "feasibility": 0.75, "uncertainty": 0.65,
                "cost": 0.2 if task_type in ("question_analysis", "evidence_synthesis") else 0.45,
            },
        )
        ids[task_type] = task_id
        task_ids.append(task_id)
        return task_id

    add("question_analysis", inputs={"question": question, "field": field},
        priority_factors={"scientific_value": 1.0, "feasibility": 0.95, "uncertainty": 0.8, "cost": 0.05})
    add("literature_discovery", inputs={"question": question, "field": field, **discovered_options},
        depends=("question_analysis",), dedupe="literature_discovery")
    add("literature_analysis", inputs={"papers": []}, depends=("literature_discovery",),
        dedupe="literature_analysis")
    add("dataset_discovery", inputs={"question": question, "field": field,
                                     "discover": bool(options.get("discover_datasets"))},
        depends=("question_analysis",), dedupe="dataset_discovery")
    add("dataset_retrieval", inputs={"project_id": project_id}, depends=("dataset_discovery",),
        dedupe="dataset_retrieval")
    add("dataset_validation", inputs={"project_id": project_id}, depends=("dataset_retrieval",),
        dedupe="dataset_validation")
    add("knowledge_graph_ingestion", inputs={"project_id": project_id, "field": field},
        depends=("question_analysis", "literature_analysis", "dataset_validation"),
        priority_factors={"scientific_value": 0.65, "feasibility": 0.85, "uncertainty": 0.4, "cost": 0.25},
        dedupe="knowledge_graph_ingestion")
    add("hypothesis_generation", inputs={"question": question, "field": field},
        depends=("question_analysis",), dedupe="hypothesis_generation")
    add("model_construction", inputs={"question": question, "field": field,
                                      "parameters": parameters or {}},
        depends=("hypothesis_generation",), dedupe="model_construction")
    add("symbolic_derivation", inputs={"project_id": project_id},
        depends=("model_construction",), dedupe="symbolic_derivation")
    add("numerical_computation", inputs={"project_id": project_id},
        depends=("model_construction", "symbolic_derivation"), dedupe="numerical_computation",
        priority_factors={"scientific_value": 0.8, "feasibility": 0.8, "uncertainty": 0.7, "cost": 0.35})
    add("simulation", inputs={"project_id": project_id},
        depends=("numerical_computation",), dedupe="simulation",
        priority_factors={"scientific_value": 0.55, "feasibility": 0.7, "uncertainty": 0.6, "cost": 0.55})
    add("parameter_estimation", inputs={"project_id": project_id},
        depends=("model_construction", "dataset_validation"), dedupe="parameter_estimation")
    add("sensitivity_analysis", inputs={"project_id": project_id},
        depends=("numerical_computation",), dedupe="sensitivity_analysis")
    add("falsification", inputs={"project_id": project_id},
        depends=("dataset_validation",), dedupe="falsification")
    add("independent_evidence_assessment", inputs={"project_id": project_id},
        depends=("dataset_validation",), dedupe="independent_evidence_assessment",
        priority_factors={"scientific_value": 0.9, "feasibility": 0.45, "uncertainty": 0.9, "cost": 0.3})
    add("evidence_synthesis", inputs={"project_id": project_id},
        depends=("falsification", "independent_evidence_assessment",
                 "numerical_computation", "sensitivity_analysis"), dedupe="evidence_synthesis",
        priority_factors={"scientific_value": 0.95, "feasibility": 0.9, "uncertainty": 0.8, "cost": 0.1})
    add("report_generation", inputs={"project_id": project_id},
        depends=("evidence_synthesis",), dedupe="report_generation",
        priority_factors={"scientific_value": 0.8, "feasibility": 0.95, "uncertainty": 0.3, "cost": 0.05})
    add("follow_up_question_generation", inputs={"project_id": project_id},
        depends=("evidence_synthesis",), dedupe="follow_up_question_generation")
    meta["planner_tasks"] = [
        {"task_id": task_id, "task_type": store.get_task(task_id)["task_type"]}
        for task_id in task_ids
    ]
    store.update_project(project_id, metadata=meta)
    store._event_for_project = None
    with store.connect() as db:
        store._event(db, project_id, None, "investigation_planned", {
            "tasks": len(task_ids), "required": sum(
                1 for t in task_ids if store.get_task(t)["category"] == "required"),
            "optional": sum(1 for t in task_ids if store.get_task(t)["category"] == "optional"),
            "validation": sum(1 for t in task_ids if store.get_task(t)["category"] == "validation"),
            "experimental": sum(1 for t in task_ids if store.get_task(t)["category"] == "experimental"),
        })
    return {"project": store.get_project(project_id), "task_ids": task_ids,
            "analysis": analysis, "graph": store.validate_task_graph(project_id)}


# ---------------------------------------------------------------------------
# Executors (each takes the claimed task dict and shared execution context)
# ---------------------------------------------------------------------------

def exec_question_analysis(task, context):
    store = context["store"]
    project = store.get_project(context["project_id"])
    options = _options(context)
    analysis = project.get("analysis") or {}
    if not analysis or analysis.get("error"):
        analysis = question_analysis.analyze_question(task["question"], project["field"],
                                                      repository=store.repository)
    store.update_project(context["project_id"], analysis=analysis)
    return {
        "status": "complete" if analysis.get("testable", True) else "untestable",
        "question": task["question"], "field": project["field"], "analysis": analysis,
        "testable": bool(analysis.get("testable", False)),
        "evidence": [],
        "limitations": ["Question analysis is deterministic/heuristic and may omit relevant physics."],
    }


def exec_literature_discovery(task, context):
    store = context["store"]
    options = _options(context)
    project = store.get_project(context["project_id"])
    live = bool(options.get("live_literature") or options.get("live"))
    max_results = int(options.get("max_papers", task["input"].get("max_results", 2)))
    engine = literature_engine.LiteratureEngine(
        graph=kg.KnowledgeGraph(store.repository), search_client=options.get("literature_client"))
    result = engine.search(task["question"], max_results=max_results, live=live, field=project["field"])
    evidence = []
    if result.get("status") == "complete":
        for paper in result.get("papers") or []:
            evidence.append({
                "evidence_class": "retrieved_metadata", "label": paper.get("title"),
                "source_url": paper.get("url"), "url": paper.get("url"),
                "retrieved_at": paper.get("retrieved_at"), "access": "metadata_only",
                "verification_status": "retrieved_metadata", "paper_id": paper.get("id"),
                "independence_assessment": {"status": "unknown", "reason": "Literature metadata is not observation evidence."},
            })
    # Offline context: classify local curated knowledge separately; never claim
    # that a paper was retrieved.
    context_records = []
    if result.get("status") == "not_requested":
        try:
            claims = store.repository.search(task["question"][:120], project["field"], limit=5)
            context_records = [{
                "evidence_class": "curated_knowledge", "label": c.get("title") or c.get("statement") or c.get("id"),
                "record": c, "source": "local curated knowledge base",
                "note": "Local curated equation record, not a live literature result.",
            } for c in claims or []]
        except Exception as exc:
            context_records = [{"error": str(exc)}]
    result = dict(result)
    result["context_records"] = context_records
    result["task_status"] = "blocked" if result.get("status") == "unavailable" else "completed"
    result["evidence"] = evidence
    result["limitations"] = [
        "Metadata-only records are not verified claims or full paper analysis.",
        "Absence of retrieved literature is not evidence of novelty.",
    ]
    if result.get("error"):
        result["error"] = result["error"]
    return result


def exec_literature_analysis(task, context):
    store = context["store"]
    options = _options(context)
    project = store.get_project(context["project_id"])
    discovery = _task_output(context, "literature_discovery")
    papers = discovery.get("papers") or []
    if not papers:
        return {"status": "not_requested" if discovery.get("status") == "not_requested" else "complete",
                "analyses": [], "evidence": [],
                "note": "No retrieved paper text was analysed; no paper contents are claimed."}
    engine = literature_engine.LiteratureEngine(
        graph=kg.KnowledgeGraph(store.repository), search_client=options.get("literature_client"))
    live = bool(options.get("live_literature") or options.get("live"))
    analyses, evidence = [], []
    for paper in papers[:4]:
        try:
            if context.get("is_cancelled") and context["is_cancelled"]():
                raise CancelledTask("Cancelled before literature analysis")
            analysis = engine.analyze_paper(paper, field=project["field"], live=live, ingest=False)
        except CancelledTask:
            raise
        except Exception as exc:
            analyses.append({"paper": paper, "access": "metadata_only", "error": str(exc),
                             "claims": [], "note": "Analysis failed; no content claimed."})
            continue
        analyses.append(analysis)
        for claim in (analysis.get("claims") or [])[:10]:
            text = claim.get("text") if isinstance(claim, dict) else str(claim)
            evidence.append({
                "evidence_class": "extracted_claim", "label": text, "claim": text,
                "source_url": analysis.get("paper", {}).get("url") or analysis.get("url"),
                "access": analysis.get("access"),
                "verification_status": "automatically_extracted",
                "extraction_method": "rule_based_extraction",
                "independence_assessment": {"status": "unknown",
                                            "reason": "Automatically extracted claim is not independent experimental evidence."},
            })
    return {"status": "complete", "analyses": analyses, "evidence": evidence,
            "access_summary": {a.get("access", "unknown") for a in analyses},
            "limitations": ["Claims are automatically extracted and unreviewed; extracted text may be partial."]}


def exec_dataset_discovery(task, context):
    store = context["store"]
    options = _options(context)
    project = store.get_project(context["project_id"])
    if not (options.get("discover_datasets") or task["input"].get("discover")):
        return {"status": "not_requested", "candidates": [], "errors": [],
                "note": "Dataset provider search was not requested; no external data was retrieved."}
    registry = options.get("dataset_registry")
    cache_dir = options.get("dataset_cache_dir")
    if registry is None:
        try:
            from phy_research import default_dataset_registry
            registry = default_dataset_registry(cache_dir=cache_dir)
        except Exception as exc:
            return {"status": "provider_unavailable", "candidates": [], "errors": [{"error": str(exc)}],
                    "note": "No dataset provider is available; no synthetic data was substituted."}
    if registry is None:
        return {"status": "provider_unavailable", "candidates": [], "errors": [{"error": "no registry"}],
                "note": "No dataset provider is available; no synthetic data was substituted."}
    tokens = [w for w in re.findall(r"[a-z][a-z0-9-]{2,}", task["question"].lower()) if w not in {
        "does", "what", "how", "relationship", "between", "with", "from", "that", "this", "question"}]
    query = datasets.DatasetQuery(
        question=task["question"], field=project["field"], keywords=tokens[:12],
        max_results=int(options.get("dataset_limit", 3)),
    )
    try:
        result = registry.search(query, limit=int(options.get("dataset_limit", 3)))
    except Exception as exc:
        return {"status": "provider_unavailable", "candidates": [],
                "errors": [{"error": f"{type(exc).__name__}: {exc}"}],
                "note": "Provider search failed; no dataset was substituted."}
    candidates = []
    for item in result.get("candidates") or []:
        candidates.append({
            "candidate": item.get("candidate"), "assessment": item.get("assessment"),
        })
    errors = result.get("errors") or []
    status = "complete" if candidates else ("provider_unavailable" if errors else "complete")
    return {"status": status, "candidates": candidates, "errors": errors,
            "providers_queried": list(registry.providers()) if hasattr(registry, "providers") else [],
            "task_status": "blocked" if status == "provider_unavailable" else "completed",
            "note": "Downloaded datasets are not automatically independent experimental evidence.",
            "limitations": ["Dataset suitability assessments are heuristic screening decisions."]}


def exec_dataset_retrieval(task, context):
    store = context["store"]
    options = _options(context)
    discovery = _task_output(context, "dataset_discovery")
    if discovery.get("status") == "not_requested":
        return {"status": "not_requested", "datasets": [], "errors": [],
                "note": "No dataset retrieval requested."}
    if discovery.get("status") == "provider_unavailable":
        return {"status": "provider_unavailable", "datasets": [], "errors": discovery.get("errors") or [],
                "task_status": "blocked", "note": "Dataset provider unavailable; no synthetic replacement used."}
    registry = options.get("dataset_registry")
    cache_dir = options.get("dataset_cache_dir")
    if registry is None:
        try:
            from phy_research import default_dataset_registry
            registry = default_dataset_registry(cache_dir=cache_dir)
        except Exception as exc:
            return {"status": "provider_unavailable", "datasets": [], "errors": [{"error": str(exc)}],
                    "task_status": "blocked", "note": "No provider registry available."}
    accepted = [c for c in (discovery.get("candidates") or [])
                if (c.get("assessment") or {}).get("decision") == "accepted"]
    if not accepted:
        return {"status": "no_accepted_candidates", "datasets": [], "errors": [],
                "note": "No candidate passed heuristic suitability screening; no data was fetched."}
    max_downloads = max(1, min(int(options.get("dataset_limit", 3)), 5))
    max_bytes = int(options.get("max_download_bytes", 10_000_000))
    dataset_outputs, errors = [], []
    checkpoint = context.get("checkpoint", lambda key="datasets": None)("datasets") if context.get("checkpoint") else None
    done = (checkpoint or {}).get("datasets", [])
    dataset_outputs.extend(done)
    for entry in accepted[:max_downloads]:
        if len(dataset_outputs) >= max_downloads:
            break
        if context.get("is_cancelled") and context["is_cancelled"]():
            raise CancelledTask("Cancelled before dataset download")
        candidate = entry.get("candidate") or {}
        if any(d.get("provider_id") == candidate.get("provider_id")
               and d.get("dataset_id") == candidate.get("dataset_id") for d in dataset_outputs):
            continue
        try:
            payload = registry.fetch(candidate, cache_dir=cache_dir)
            sha = payload.content_sha256
            raw_size = len(payload.raw_bytes) if isinstance(payload.raw_bytes, (bytes, bytearray)) else None
            if raw_size is not None and raw_size > max_bytes:
                raise ValueError(f"downloaded dataset exceeds {max_bytes}-byte limit")
            limitations = list(payload.limitations or [])
            fixture = any("synthetic" in str(x).lower() or "fixture" in str(x).lower() for x in limitations)
            if fixture:
                evidence_class = "generated_fixture"
            elif str(payload.data_kind).lower() in ("observed", "observational", "experimental", "published_observational"):
                evidence_class = "published_observational"
            else:
                evidence_class = "retrieved_metadata"
            columns = {}
            for name, values in (payload.dataset or {}).items():
                try:
                    arr = list(values)
                    numeric = sum(1 for v in arr if isinstance(v, (int, float)) and v == v)
                    columns[str(name)] = {"length": len(arr), "numeric_count": numeric}
                except Exception:
                    columns[str(name)] = {"length": None}
            record = {
                "provider_id": candidate.get("provider_id"),
                "dataset_id": candidate.get("dataset_id"),
                "title": candidate.get("title"),
                "url": payload.url or candidate.get("url"),
                "license": payload.license or candidate.get("license"),
                "attribution": payload.attribution or candidate.get("attribution"),
                "retrieved_at": payload.retrieved_at,
                "content_sha256": sha,
                "content_bytes": raw_size,
                "cache_hit": bool(payload.cache_hit),
                "data_kind": payload.data_kind,
                "units": dict(payload.units or {}),
                "columns": columns,
                "limitations": limitations,
                "candidate_assessment": entry.get("assessment"),
                "evidence_class": evidence_class,
            }
            dataset_outputs.append(record)
            if context.get("save_checkpoint"):
                context["save_checkpoint"]({"datasets": dataset_outputs}, key="datasets")
        except Exception as exc:
            errors.append({"provider_id": candidate.get("provider_id"),
                           "dataset_id": candidate.get("dataset_id"),
                           "error": f"{type(exc).__name__}: {exc}"})
    evidence = []
    for d in dataset_outputs:
        evidence.append({
            "evidence_class": d["evidence_class"], "label": d.get("title"),
            "dataset": d, "dataset_id": d.get("dataset_id"), "provider_id": d.get("provider_id"),
            "content_sha256": d.get("content_sha256"),
            "source_url": d.get("url"), "url": d.get("url"),
            "retrieved_at": d.get("retrieved_at"),
            "independent_validation": False,
            "derived_from_model": False,
            "provenance": {
                "source": d.get("attribution") or d.get("provider_id"),
                "url": d.get("url"), "retrieved_at": d.get("retrieved_at"),
                "sha256": d.get("content_sha256"), "license": d.get("license"),
                "dataset_id": d.get("dataset_id"), "provider_id": d.get("provider_id"),
                "method": "provider_download",
            },
            "limitations": d.get("limitations") or [],
            "independence_assessment": {
                "status": "unknown",
                "reason": "Downloaded dataset provenance is recorded, but independence is not automatically established.",
            },
        })
    status = "complete" if dataset_outputs or not errors else "provider_unavailable"
    return {"status": status, "datasets": dataset_outputs, "errors": errors,
            "task_status": "blocked" if status == "provider_unavailable" else "completed",
            "evidence": evidence,
            "limitations": ["Downloaded data is not automatically independent evidence; independence remains unknown unless separately established."]}


def exec_dataset_validation(task, context):
    retrieval = _task_output(context, "dataset_retrieval")
    if retrieval.get("status") in ("not_requested", "provider_unavailable"):
        return {"status": "not_requested" if retrieval.get("status") == "not_requested" else "complete",
                "validations": [], "task_status": "completed" if retrieval.get("status") == "not_requested" else "blocked",
                "note": "No retrieved dataset to validate."}
    validations = []
    for d in retrieval.get("datasets") or []:
        checks = []
        sha = str(d.get("content_sha256") or "")
        checks.append({"name": "hash_format", "passed": len(sha) == 64 and all(c in "0123456789abcdef" for c in sha.lower())})
        columns = d.get("columns") or {}
        non_empty = bool(columns) and all((c.get("length") or 0) > 0 for c in columns.values())
        checks.append({"name": "non_empty_columns", "passed": non_empty})
        checks.append({"name": "provenance_present", "passed": bool(d.get("provider_id") and d.get("url") and d.get("retrieved_at"))})
        checks.append({"name": "provenance_traceable", "passed": bool(d.get("content_sha256") and d.get("provider_id"))})
        fixture = d.get("evidence_class") == "generated_fixture"
        if fixture:
            checks.append({"name": "fixture_classified", "passed": True,
                           "detail": "Generated fixture is visibly classified and not treated as real observation."})
        suitable = all(c["passed"] for c in checks)
        validations.append({
            "dataset_id": d.get("dataset_id"), "provider_id": d.get("provider_id"),
            "checks": checks, "valid": suitable,
            "suitability": "structurally_valid_screening_only",
            "suitable_for_independent_evidence": False,
            "independence": "unknown",
            "note": "Structural validation is not an independence or suitability guarantee.",
        })
    return {"status": "complete", "validations": validations,
            "limitations": ["Structural validation checks provenance and shape only; independence and scientific suitability remain unresolved."]}


def exec_hypothesis_generation(task, context):
    store = context["store"]
    options = _options(context)
    analysis = _analysis(context)
    candidates = analysis.get("candidate_models") or []
    parameters = options.get("parameters") or {}
    hypotheses = []
    for item in candidates[:4]:
        model_id = item.get("model_id") if isinstance(item, dict) else None
        if not model_id:
            continue
        required = item.get("required_parameters") or []
        missing = [p for p in required if p not in parameters]
        hypotheses.append({
            "hypothesis_id": "uhyp_" + _hash(model_id + task["question"])[:12],
            "statement": f"The question is described by reusable model {model_id} under its stated assumptions and applicability limits.",
            "relation": None, "relation_model": {"model_id": model_id},
            "model_id": model_id, "label": "candidate_inference",
            "verification_status": "unverified_inference",
            "required_parameters": list(required), "missing_parameters": missing,
            "assumptions": list(item.get("assumptions") or []) or ["Model assumptions come from the library component; check applicability."],
            "testable": not missing,
            "provenance": {"source": "unified_planner", "method": "heuristic_model_matching",
                           "question": task["question"]},
        })
    if not hypotheses:
        hypotheses.append({
            "hypothesis_id": "uhyp_" + _hash(task["question"])[:12],
            "statement": "No reusable model component matched this question; a concrete testable hypothesis requires additional structure.",
            "model_id": None, "label": "candidate_inference",
            "verification_status": "unverified_inference", "testable": False,
            "missing_parameters": [], "assumptions": [],
            "provenance": {"source": "unified_planner", "method": "heuristic_model_matching"},
        })
    store.remember(context["project_id"], "attempted_hypothesis",
                   hypotheses[0]["hypothesis_id"], {"statement": hypotheses[0]["statement"],
                                                    "model_id": hypotheses[0].get("model_id")},
                   {"task_id": task["task_id"], "method": "hypothesis_generation"})
    return {"status": "complete", "hypotheses": hypotheses,
            "note": "Hypotheses are candidate inferences, not established scientific facts.",
            "evidence": [{"evidence_class": "unverified_inference",
                          "label": h["statement"], "hypothesis_id": h["hypothesis_id"],
                          "outcome": "candidate", "verification_status": "unverified_inference"}
                         for h in hypotheses[:2]]}


def exec_model_construction(task, context):
    options = _options(context)
    store = context["store"]
    hyps = _task_output(context, "hypothesis_generation").get("hypotheses") or []
    hypothesis = next((h for h in hyps if h.get("model_id")), None)
    parameters = dict(options.get("parameters") or {})
    # Allow explicit parameters supplied on the task.
    parameters.update(task.get("parameters") or {})
    try:
        build = models.build_from_hypothesis(
            task["question"], hypothesis=hypothesis.get("statement") if hypothesis else None,
            field=task["input"].get("field"), parameters=parameters,
        )
    except Exception as exc:
        build = {"status": "construction_failed", "reason": str(exc), "executable": False}
    if build.get("status") == "constructed":
        model = build["model"]
        model_params = dict(build.get("parameters") or {})
        ic = dict(build.get("initial_conditions") or {})
        build_parameters = {**model_params, **ic}
        store.remember(context["project_id"], "model", build["model_id"],
                       {"model_id": build["model_id"], "parameters": build_parameters,
                        "assumptions": build.get("assumptions")},
                       {"task_id": task["task_id"], "source": "model_construction"})
        return {
            "status": "constructed", "model_id": build["model_id"], "domain": build.get("domain"),
            "model": model.to_dict(), "parameters": model_params,
            "initial_conditions": ic, "build_parameters": build_parameters,
            "assumptions": list(build.get("assumptions") or []),
            "executable": True,
            "note": "Model assumptions must be checked against the physical system; construction is not validation.",
        }
    if build.get("status") == "needs_information":
        store.remember(context["project_id"], "evidence_gap", "missing_model_parameters",
                       {"model_id": build.get("model_id"), "missing": build.get("missing_parameters")},
                       {"task_id": task["task_id"]})
        return {
            "status": "needs_information", "model_id": build.get("model_id"),
            "missing_parameters": list(build.get("missing_parameters") or []),
            "required_parameters": list(build.get("required_parameters") or []),
            "reason": build.get("reason"), "assumptions": [], "executable": False,
            "task_status": "blocked",
        }
    return {"status": build.get("status", "no_supported_model"),
            "model_id": build.get("model_id"), "reason": build.get("reason", "No executable model constructed."),
            "assumptions": [], "executable": False, "task_status": "blocked"}


def _rebuild_model(context):
    construction = _task_output(context, "model_construction")
    if construction.get("status") != "constructed":
        return None
    try:
        build = models.build_model(construction["model_id"], construction.get("build_parameters") or {})
    except Exception:
        return None
    if build.get("status") != "constructed":
        return construction  # preserve auxiliary fields on failure
    if build.get("status") != "constructed":
        return {"status": "construction_failed", "model_id": construction.get("model_id"),
                "reason": build.get("reason", "Could not reconstruct model from stored definition.")}
    build = dict(build)
    build["assumptions"] = construction.get("assumptions") or build.get("assumptions") or []
    build["build_parameters"] = dict(construction.get("build_parameters") or {})
    build["all_parameters"] = dict(build["build_parameters"])
    return build


def exec_symbolic_derivation(task, context):
    build = _rebuild_model(context)
    if not build or build.get("status") != "constructed":
        return {"status": "not_applicable", "checks": [],
                "reason": "No constructed model is available for symbolic checks.",
                "note": "Unsupported symbolic operations are not approximated."}
    model = build["model"]
    params = build.get("parameters") or {}
    checks = []
    try:
        compiled = models.compile_model(model, params)
        checks.append({
            "name": "compile_and_dimensional_validation",
            "status": "passed" if compiled.dimension_consistent is not False else "failed",
            "dimension_consistent": compiled.dimension_consistent,
            "unsupported": list(compiled.unsupported or []),
            "missing_parameters": list(compiled.missing_parameters or []),
        })
        if compiled.unsupported:
            checks.append({"name": "unsupported_operations", "status": "explicitly_unsupported",
                           "operations": list(compiled.unsupported)})
            return {"status": "unsupported", "checks": checks,
                    "task_status": "blocked", "evidence": [],
                    "reason": "Unsupported symbolic operation(s) reported explicitly; no approximation applied."}
    except Exception as exc:
        return {"status": "unsupported", "checks": [{"name": "compile", "status": "failed", "error": str(exc)}],
                "task_status": "blocked", "evidence": [],
                "reason": "Symbolic compilation failed explicitly; no approximation applied."}
    for eq in model.to_dict().get("equations", []):
        checks.append({"name": f"equation:{eq.get('name', 'equation')}", "status": "parsed",
                       "kind": eq.get("kind"), "expression": eq.get("expression")})
    return {"status": "complete", "checks": checks,
            "note": "Symbolic checks cover dimensional consistency and compilation; no new analytic solution was invented.",
            "evidence": [{"evidence_class": "computational_result", "label": "symbolic checks",
                          "outcome": "computational_only"}]}


def exec_numerical_computation(task, context):
    store = context["store"]
    options = _options(context)
    build = _rebuild_model(context)
    if not build or build.get("status") != "constructed":
        return {"status": "needs_information" if build and build.get("status") == "needs_information" else "no_supported_model",
                "model_id": (build or {}).get("model_id"), "solver": {}, "validation": {},
                "task_status": "blocked", "evidence": [],
                "reason": (build or {}).get("reason", "No executable model; numerical computation was not run.")}
    model = build["model"]
    model_id = build["model_id"]
    params = build.get("parameters") or {}
    analysis_options = dict(options.get("model_options") or options.get("options") or {})
    timeout = task.get("timeout_seconds") or 180
    deadline = time.monotonic() + float(timeout)
    if context.get("deadline"):
        deadline = min(deadline, float(context["deadline"]))
    try:
        result = models.run_model_analysis(model, parameters=params, options=analysis_options, deadline=deadline)
    except Exception as exc:
        return {"status": "solver_failed", "model_id": model_id, "solver": {}, "validation": {},
                "error": f"{type(exc).__name__}: {exc}", "evidence": []}
    result = dict(result)
    result["model_id"] = model_id
    result.setdefault("solver", {})
    result.setdefault("validation", {})
    result.setdefault("limitations", [])
    checks = (result.get("validation") or {}).get("checks") or []
    failed = [c for c in checks if c.get("status") == "failed"]
    if result.get("status") != "analysis_complete":
        result["task_status"] = "blocked" if result.get("status") in (
            "needs_information", "unsupported", "model_error", "solver_failed") else "completed"
        result["evidence"] = []
        return result
    if failed:
        result["task_status"] = "blocked"
        result["error"] = "Model validation checks failed: " + "; ".join(str(c.get("name")) for c in failed)
    evidence_record = {
        "evidence_class": "simulated_result",
        "label": f"Numerical result for {model_id}",
        "outcome": "computational_only",
        "computational_evidence": True,
        "independent_validation": False,
        "data_kind": "simulated",
        "hypothesis_id": (result.get("hypothesis_id") or None),
        "solver": result.get("solver"),
        "validation": result.get("validation"),
        "model_id": model_id,
        "provenance": {"source": "phy_models.run_model_analysis", "method": "numerical_solver",
                       "input_hash": _hash({"model_id": model_id, "parameters": params,
                                            "options": analysis_options})},
        "independence_assessment": {"status": "not_independent",
                                    "reason": "Model output is computational evidence, not an observation."},
    }
    result["evidence"] = [evidence_record]
    result["reproducibility"] = _reproducible_record(context, result, {
        "model_id": model_id, "model_definition": model.to_dict(),
        "parameters": params, "initial_conditions": build.get("initial_conditions") or {},
        "initial_and_boundary_conditions": {
            "initial": build.get("initial_conditions") or {},
            "boundary": model.to_dict().get("boundary_conditions") or {},
        },
        "solver": result.get("solver"), "validation": result.get("validation"),
        "units": _model_units(model),
        "dataset_hashes": [],
    })
    store.remember(context["project_id"], "parameter_range", model_id,
                   {"parameters": params, "options": analysis_options},
                   {"task_id": task["task_id"], "kind": "executed_configuration"})
    return result


def exec_simulation(task, context):
    store = context["store"]
    options = _options(context)
    build = _rebuild_model(context)
    if not build or build.get("status") != "constructed":
        return {"status": "needs_information", "model_id": (build or {}).get("model_id"),
                "sweep": {}, "task_status": "blocked", "evidence": [],
                "reason": "No executable model for simulation."}
    model = build["model"]
    model_id = build["model_id"]
    base_params = dict(build.get("parameters") or {})
    build_params = dict(build.get("build_parameters") or base_params)
    sweep_spec = options.get("simulation_sweep") or options.get("sweep") or task["input"].get("sweep")
    if not sweep_spec:
        return {"status": "no_sweep", "model_id": model_id, "sweep": {"evaluations": [], "bounded": True},
                "note": "No parameter sweep was requested; no simulation was run by default.",
                "evidence": []}
    if not isinstance(sweep_spec, dict) or not sweep_spec:
        raise ValueError("sweep must be a non-empty object mapping parameter names to value lists")
    keys = list(sweep_spec)
    grids = []
    for key in keys:
        values = sweep_spec[key]
        if not isinstance(values, (list, tuple)) or not values or len(values) > 20:
            raise ValueError(f"sweep grid for {key} must be a bounded list (1-20 values)")
        grids.append(list(values))
    ceiled_params = [p for p in build_params if p not in keys]
    max_evals = max(1, min(int(options.get("max_sweep_evaluations", 8)), 64))
    combinations = list(itertools.islice(itertools.product(*grids), max_evals + 1))
    bounded = len(combinations) <= max_evals
    combinations = combinations[:max_evals]
    checkpoint = context.get("checkpoint", lambda key="sweep": None)("sweep") if context.get("checkpoint") else None
    results = list((checkpoint or {}).get("evaluations", []))
    start_at = len(results)
    analysis_options = dict(options.get("model_options") or options.get("options") or {})
    analysis_options.pop("sweep", None)
    deadline = time.monotonic() + float(options.get("sweep_timeout_seconds", task.get("timeout_seconds") or 120))
    if context.get("deadline"):
        deadline = min(deadline, float(context["deadline"]))
    for index, combo in enumerate(combinations[start_at:], start=start_at):
        if context.get("is_cancelled") and context["is_cancelled"]():
            raise CancelledTask("Cancelled during bounded parameter sweep")
        if time.monotonic() >= deadline:
            if context.get("save_checkpoint"):
                context["save_checkpoint"]({"evaluations": results}, key="sweep")
            return {"status": "analysis_complete", "model_id": model_id,
                    "sweep": {"parameter_names": keys, "evaluations": results, "bounded": bounded,
                              "max_evaluations": max_evals, "stopped_reason": "time_limit"},
                    "task_status": "blocked", "error": "Simulation sweep stopped at time limit; checkpoint saved.",
                    "evidence": []}
        point = {k: v for k, v in zip(keys, combo)}
        all_point = {**build_params, **point}
        try:
            rebuilt = models.build_model(model_id, all_point)
            if rebuilt.get("status") != "constructed":
                results.append({"parameters": dict(zip(keys, combo)), "status": rebuilt.get("status"),
                                "error": rebuilt.get("reason")})
                continue
            run = models.run_model_analysis(rebuilt["model"], parameters=rebuilt.get("parameters") or {},
                                            options={**analysis_options, "t_end": analysis_options.get("t_end", 10.0)},
                                            deadline=deadline)
            summary = {"parameters": dict(zip(keys, combo)), "status": run.get("status"),
                       "model_id": model_id}
            if run.get("status") == "analysis_complete":
                summary["observables"] = run.get("observables") or run.get("outputs")
                summary["solver"] = {"method": (run.get("solver") or {}).get("method")}
                summary["validation_passed"] = not any(
                    c.get("status") == "failed" for c in (run.get("validation") or {}).get("checks") or [])
            else:
                summary["error"] = run.get("error")
            results.append(summary)
        except Exception as exc:
            results.append({"parameters": dict(zip(keys, combo)), "status": "solver_failed",
                            "error": f"{type(exc).__name__}: {exc}"})
        if context.get("save_checkpoint"):
            context["save_checkpoint"]({"evaluations": results}, key="sweep")
    evidence = [{
        "evidence_class": "simulated_result", "label": f"Bounded parameter sweep for {model_id}",
        "outcome": "computational_only", "computational_evidence": True, "independent_validation": False,
        "data_kind": "simulated", "model_id": model_id,
        "provenance": {"source": "phy_models bounded sweep", "method": "bounded_parameter_sweep",
                       "evaluations": len(results), "max_evaluations": max_evals},
        "independence_assessment": {"status": "not_independent", "reason": "Simulation output is computational evidence only."},
    }]
    output = {"status": "analysis_complete", "model_id": model_id,
              "sweep": {"parameter_names": keys, "evaluations": results, "bounded": bounded,
                        "max_evaluations": max_evals, "evaluated": len(results)},
              "validation": {"checks": [{"name": "bounded_sweep", "status": "passed" if bounded else "warning",
                                         "max_evaluations": max_evals, "evaluated": len(results)}]},
              "evidence": evidence,
              "limitations": ["Parameter sweep results are computational evidence, not experimental confirmation."]}
    output["reproducibility"] = _reproducible_record(context, output, {
        "model_id": model_id, "model_definition": model.to_dict(),
        "parameters": base_params, "sweep_spec": sweep_spec, "max_evaluations": max_evals,
        "solver": {"method": "bounded_parameter_sweep", "tolerances": {"max_evaluations": max_evals}},
        "validation": output["validation"], "units": {},
        "dataset_hashes": [],
    })
    return output


def exec_parameter_estimation(task, context):
    # Parameter estimation is only meaningful with observations mapped to model
    # outputs.  When that mapping is absent the task reports not_testable rather
    # than fabricating estimates.
    build = _rebuild_model(context)
    options = _options(context)
    datasets_out = _task_output(context, "dataset_retrieval").get("datasets") or []
    if not build or build.get("status") != "constructed":
        return {"status": "not_testable", "estimates": [], "reason": "No executable model for parameter estimation.",
                "evidence": []}
    if not datasets_out:
        return {"status": "not_testable", "estimates": [],
                "reason": "No suitable observed dataset is available for parameter estimation.",
                "evidence": []}
    spec = options.get("parameter_estimation")
    if not isinstance(spec, dict) or not spec.get("observations"):
        return {"status": "insufficient_data", "estimates": [],
                "reason": ("A retrieved dataset exists, but no validated mapping from observed columns to "
                           "model observables was supplied; missing data/mapping is left unresolved."),
                "evidence": []}
    # Simple bounded explicit-observation estimation hook: observations is a
    # dict of model parameter names to (value, standard_error) pairs.
    estimates = []
    for name, item in spec["observations"].items():
        try:
            value = float(item[0] if isinstance(item, (list, tuple)) else item)
            error = float(item[1]) if isinstance(item, (list, tuple)) and len(item) > 1 else None
        except Exception:
            continue
        estimates.append({"parameter": name, "value": value,
                          "uncertainty": error, "unit": spec.get("units", {}).get(name),
                          "source": "explicit_user_supplied_observation"})
    return {"status": "complete" if estimates else "insufficient_data",
            "estimates": estimates,
            "note": "Estimates are only as reliable as the supplied observations and mapping; not experimental confirmation.",
            "evidence": []}


def exec_sensitivity_analysis(task, context):
    build = _rebuild_model(context)
    options = _options(context)
    numerical = _task_output(context, "numerical_computation")
    if not build or build.get("status") != "constructed" or numerical.get("status") != "analysis_complete":
        return {"status": "not_applicable", "sensitivities": [],
                "reason": "No completed numerical model result for sensitivity analysis.", "evidence": []}
    model_id = build["model_id"]
    base_build_params = dict(build.get("build_parameters") or {})
    analysis_options = dict(options.get("model_options") or options.get("options") or {})
    analysis_options.pop("sweep", None)
    target = options.get("sensitivity_target")
    if not target:
        obs = numerical.get("observables") or {}
        final = obs.get("final_state") or obs.get("outputs") or obs
        if isinstance(final, dict) and final:
            target = next(iter(final))
    if not target:
        return {"status": "not_applicable", "sensitivities": [], "reason": "No scalar target observable."}
    numeric_params = {k: v for k, v in base_build_params.items() if isinstance(v, (int, float)) and v != 0}
    if not numeric_params:
        return {"status": "not_applicable", "sensitivities": [], "evidence": []}

    def evaluator(**kwargs):
        rebuilt = models.build_model(model_id, {**base_build_params, **kwargs})
        if rebuilt.get("status") != "constructed":
            raise ValueError("model rebuild failed for sensitivity evaluation")
        run = models.run_model_analysis(rebuilt["model"], parameters=rebuilt.get("parameters") or {},
                                        options=analysis_options)
        if run.get("status") != "analysis_complete":
            raise ValueError("sensitivity evaluation did not complete")
        obs = run.get("observables") or run.get("outputs") or {}
        final = obs.get("final_state") or obs
        if target in final:
            return final[target]
        states = obs.get("states") or {}
        if target in states and states[target]:
            return states[target][-1]
        raise ValueError(f"observable {target} not found")

    try:
        result = models.sensitivity_indices(evaluator, numeric_params)
    except Exception as exc:
        return {"status": "unsupported", "sensitivities": [], "error": str(exc),
                "task_status": "blocked", "evidence": []}
    sens = result.get("sensitivities") or {}
    return {
        "status": "complete", "target": target, "base_output": result.get("base_output"),
        "sensitivities": [{"parameter": k, **v} for k, v in sens.items()],
        "note": "Local one-at-a-time normalized sensitivities; not global uncertainty propagation.",
        "evidence": [{"evidence_class": "computational_result", "label": f"Sensitivity of {target} for {model_id}",
                      "outcome": "computational_only", "computational_evidence": True,
                      "independent_validation": False, "data_kind": "simulated",
                      "provenance": {"source": "phy_models.sensitivity_indices", "method": "one_at_a_time_sensitivity"}}],
    }


def exec_falsification(task, context):
    store = context["store"]
    hyps = _task_output(context, "hypothesis_generation").get("hypotheses") or []
    numerical = _task_output(context, "numerical_computation")
    datasets = _task_output(context, "dataset_retrieval").get("datasets") or []
    evidence = store.list_evidence(context["project_id"])
    independent = [e for e in evidence if evidence_is_independent_experimental(e["record"])[0]]
    evaluations = []
    for hyp in hyps:
        if hyp.get("model_id") is None:
            evaluations.append({"hypothesis_id": hyp.get("hypothesis_id"), "outcome": "not_testable",
                                "reason": "No fixed model prediction is available."})
            continue
        if numerical.get("status") != "analysis_complete":
            evaluations.append({"hypothesis_id": hyp.get("hypothesis_id"), "outcome": "not_testable",
                                "reason": "No completed numerical prediction to test."})
            continue
        if not datasets:
            evaluations.append({"hypothesis_id": hyp.get("hypothesis_id"), "outcome": "not_testable",
                                "reason": "Computational prediction exists, but no observed dataset or prediction mapping is available for a falsification test."})
        elif not independent:
            evaluations.append({"hypothesis_id": hyp.get("hypothesis_id"), "outcome": "insufficient_independence",
                                "reason": "Observed data exists, but independence from the model/provenance is not established and no observation-to-prediction mapping was supplied."})
        else:
            evaluations.append({"hypothesis_id": hyp.get("hypothesis_id"), "outcome": "inconclusive",
                                "reason": "Independent evidence exists, but no calibrated prediction-observation comparison rule was provided."})
    return {
        "status": "complete", "evaluations": evaluations,
        "tested_hypothesis": any(e["outcome"] in ("contradicted", "supported") for e in evaluations),
        "note": "No hypothesis is claimed rejected without a fixed prediction and an explicit comparison against qualified data.",
        "evidence": [{"evidence_class": "unverified_inference",
                      "label": "Falsification assessment", "outcome": "computational_only",
                      "verification_status": "unverified_inference"}],
    }


def exec_independent_evidence_assessment(task, context):
    store = context["store"]
    records = store.list_evidence(context["project_id"])
    assessments = []
    for item in records:
        record = dict(item["record"])
        cls = normalise_evidence_class(record)
        qualifies, reason = evidence_is_independent_experimental(record)
        if cls in ("computational_result", "simulated_result"):
            status = "not_independent"
        elif qualifies:
            status = "qualified_independent_experimental"
        elif cls == "generated_fixture":
            status = "generated_fixture"
        else:
            status = "unknown" if record.get("independent_validation") is not True else "not_independent"
        assessments.append({
            "evidence_id": item["evidence_id"], "evidence_class": cls,
            "independence_status": status, "qualifies_independent_experimental": qualifies,
            "reason": reason, "source_url": record.get("source_url") or record.get("url"),
        })
    return {
        "status": "complete" if records else "no_evidence",
        "assessments": assessments,
        "qualified_count": sum(1 for a in assessments if a["qualifies_independent_experimental"]),
        "note": "Unknown independence stays unknown. Downloaded, shared-source, derived or simulated data are not upgraded to independent experimental evidence.",
        "evidence": [],
    }


def exec_evidence_synthesis(task, context):
    store = context["store"]
    project_id = context["project_id"]
    evidence_items = store.list_evidence(project_id)
    records = [e["record"] for e in evidence_items]
    hyps = _task_output(context, "hypothesis_generation").get("hypotheses") or []
    numerical = _task_output(context, "numerical_computation")
    has_model_validation = bool((numerical.get("validation") or {}).get("checks")) and not any(
        c.get("status") == "failed" for c in (numerical.get("validation") or {}).get("checks") or [])
    has_computational = any(normalise_evidence_class(r) in ("computational_result", "simulated_result")
                            for r in records)
    tested = bool(_task_output(context, "falsification").get("tested_hypothesis"))
    gate = evidence_gate(evidence=records, has_model_validation=has_model_validation,
                         has_computational=has_computational, tested_hypothesis=tested)
    status = gate["scientific_status"]
    claim = f"Scientific status for: {task['question']}"
    depends = {
        "evidence_ids": [e["evidence_id"] for e in evidence_items],
        "evidence_hashes": {e["evidence_id"]: _hash(e["record"]) for e in evidence_items},
        "fingerprints": [
            [fp[0], fp[1], fp[2]] for fp in _current_fingerprints(store, project_id)
        ],
    }
    conclusion = store.store_conclusion(project_id, task["task_id"], claim, status, depends=depends)
    store.update_project(project_id, conclusion={
        "scientific_status": status, "reasons": gate["reasons"],
        "requirements": gate["requirements"], "conclusion_id": conclusion["conclusion_id"],
        "new_physics_claimed": False,
        "note": "Project status is execution state; this status is the evidence-gated scientific result.",
    })
    if status in ("computationally_validated_only", "insufficient_independent_evidence", "not_testable"):
        store.remember(project_id, "evidence_gap", "scientific_status",
                       {"status": status, "requirements": gate["requirements"]},
                       {"task_id": task["task_id"], "conclusion_id": conclusion["conclusion_id"]})
    return {
        "status": "complete", "scientific_status": status,
        "reasons": gate["reasons"], "requirements": gate["requirements"],
        "independent_support_count": gate["independent_support_count"],
        "independent_contradict_count": gate["independent_contradict_count"],
        "unknown_independence_count": gate["unknown_independence_count"],
        "computational_record_count": gate["computational_record_count"],
        "conclusion_id": conclusion["conclusion_id"],
        "new_physics_claimed": False,
        "evidence": [],
        "note": "Software task completion and numerical convergence are not scientific confirmation.",
    }


def _render_markdown(state, report):
    lines = [
        f"# Unified research project {state['project_id']}", "",
        f"- Question: {state['question']}",
        f"- Field: {state['field']}",
        f"- Execution status: {state['status']}",
        f"- Scientific status: {(report.get('conclusion') or {}).get('scientific_status', 'not_testable')}",
        f"- Source namespace: {state.get('source_namespace')}", "",
        "## Scientific-integrity notices", "",
        "- Execution or task completion is not a scientific conclusion.",
        "- Simulations and numerical solvers are computational evidence, not experimental confirmation.",
        "- Downloaded datasets are not automatically independent evidence.",
        "- Automatically extracted claims and candidate contradictions are unverified.",
        "- Absence of retrieved literature is not proof of novelty.", "",
        "## Evidence-gated conclusion", "",
    ]
    conclusion = report.get("conclusion") or {}
    lines.append(f"Status: **{conclusion.get('scientific_status', 'not_testable')}**")
    for reason in conclusion.get("reasons") or []:
        lines.append(f"- {reason}")
    for req in conclusion.get("requirements") or []:
        lines.append(f"- Requirement: {req}")
    lines += ["", "## Tasks", ""]
    for task in state.get("tasks", []):
        lines.append(f"- `{task['task_id']}` [{task['status']}] {task['task_type']} "
                     f"(priority {task['priority']}): {task.get('error') or (task.get('output') or {}).get('status', '')}")
    lines += ["", "## Evidence", ""]
    if state.get("evidence"):
        for item in state["evidence"]:
            lines.append(f"- {item['evidence_id']} [{item['evidence_class']}] stale={item['stale']}")
    else:
        lines.append("- No evidence records.")
    lines += ["", "## Conclusions", ""]
    for item in state.get("conclusions", []):
        lines.append(f"- {item['conclusion_id']} [{item['scientific_status']}] stale={item['stale']} "
                     f"{item.get('stale_reason') or ''}")
    lines += ["", "## Reproducibility", ""]
    for item in state.get("reproducibility", []):
        lines.append(f"- {item['record_id']} input={item['input_hash'][:12]} output={item['output_hash'][:12]}")
    lines += ["", "## Additional details", "", "```json",
              json.dumps(report.get("conclusion") or {}, indent=2, sort_keys=True), "```", ""]
    return "\n".join(lines)


def exec_report_generation(task, context):
    store = context["store"]
    options = _options(context)
    project_id = context["project_id"]
    state = store.project_state(project_id)
    report = {
        "schema": "phy-discover-unified-project/v1",
        "generated_at": _utc_now(),
        "project": {k: state[k] for k in ("project_id", "question", "field", "status",
                                           "created_at", "updated_at", "source_namespace")},
        "question_analysis": state.get("analysis"),
        "conclusion": state.get("conclusion"),
        "scientific_status": (state.get("conclusion") or {}).get("scientific_status", "not_testable"),
        "tasks": [{k: t.get(k) for k in (
            "task_id", "task_type", "category", "status", "priority", "attempts", "error",
            "depends_on", "output", "completion")} for t in state.get("tasks", [])],
        "evidence": state.get("evidence", []),
        "conclusions": state.get("conclusions", []),
        "reproducibility": state.get("reproducibility", []),
        "follow_up_questions": (store.get_project(project_id).get("metadata") or {}).get("follow_up_questions", []),
        "limitations": [
            "Plan and priorities are heuristic, not objective scientific importance scores.",
            "Model assumptions and numerical validation are recorded but do not prove physical correctness.",
            "Independent experimental validation remains required for empirical claims.",
            "The software cannot conduct physical experiments or obtain unavailable facilities/data.",
        ],
    }
    store.update_project(project_id, report=report)
    out_dir = Path(options.get("out_dir") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"unified_project_{project_id}.md"
    json_path = out_dir / f"unified_project_{project_id}.json"
    markdown = _render_markdown(state, report)
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False, default=str), encoding="utf-8")
    return {"status": "complete", "markdown": markdown, "json": report,
            "paths": {"markdown": str(md_path), "json": str(json_path)},
            "scientific_status": report["scientific_status"],
            "evidence": []}


def exec_follow_up_question_generation(task, context):
    store = context["store"]
    project_id = context["project_id"]
    state = store.project_state(project_id)
    project = store.get_project(project_id)
    questions = []
    gap_items = []
    for t in state.get("tasks", []):
        if t["status"] in ("blocked", "failed", "inconclusive", "interrupted"):
            gap_items.append((t, t.get("error") or (t.get("output") or {}).get("reason") or "task did not complete"))
    conclusion = state.get("conclusion") or {}
    for req in conclusion.get("requirements") or []:
        gap_items.append((None, req))
    seen = set()
    for t, reason in gap_items:
        q = f"For the question '{project['question']}', what evidence or data would resolve: {reason}?"
        norm = " ".join(q.lower().split())
        if norm in seen:
            continue
        seen.add(norm)
        questions.append({
            "question_id": "ufq_" + _hash(norm)[:10],
            "question": q, "rationale": reason[:500],
            "source_task_id": t["task_id"] if t else None,
            "evidence_gap": True,
            "status": "candidate_follow_up_not_novelty_claim",
        })
    if not questions:
        questions.append({
            "question_id": "ufq_" + _hash(project["question"])[:10],
            "question": f"What independent experimental or observational test would validate the computational result for '{project['question']}'?",
            "rationale": "Independent experimental validation is still required for empirical confirmation.",
            "source_task_id": None, "evidence_gap": True,
            "status": "candidate_follow_up_not_novelty_claim",
        })
    meta = dict(project.get("metadata") or {})
    meta["follow_up_questions"] = questions
    store.update_project(project_id, metadata=meta)
    for q in questions[:10]:
        store.remember(project_id, "follow_up_question", q["question_id"],
                       {"question": q["question"], "rationale": q["rationale"]},
                       {"task_id": task["task_id"]})
    return {"status": "complete", "questions": questions,
            "note": "Follow-up questions are candidates, not claims of novelty.", "evidence": []}


def exec_knowledge_graph_ingestion(task, context):
    store = context["store"]
    project_id = context["project_id"]
    project = store.get_project(project_id)
    graph = kg.KnowledgeGraph(store.repository)
    field = project["field"]
    try:
        kg.ingest_repository_knowledge(graph, store.repository, field=field)
    except Exception as exc:
        return {"status": "failed", "graph_stats": graph.stats(), "error": str(exc)}
    lit = _task_output(context, "literature_analysis")
    for analysis in lit.get("analyses") or []:
        try:
            kg.ingest_literature_analysis(graph, analysis)
        except Exception:
            pass
    for dataset in _task_output(context, "dataset_retrieval").get("datasets") or []:
        try:
            kg.ingest_dataset_decision(graph, {
                "dataset": dataset, "decision": "retrieved",
                "source": dataset.get("url"), "evidence_class": dataset.get("evidence_class"),
            }, project_id=project_id, field=field)
        except Exception:
            pass
    graph.add_node(
        "research_project", project_id, project["question"][:120], field=field,
        attributes={"status": project["status"], "question": project["question"],
                    "source_namespace": project["source_namespace"]},
        verification_status="inferred",
        provenance={"source": "unified_store", "method": "project_record", "record_id": project_id},
    )
    graph.add_node(
        "question", f"question:{_hash(project['question'])[:12]}", project["question"], field=field,
        attributes={"project_id": project_id}, verification_status="inferred",
        provenance={"source": "unified_store", "method": "project_question", "record_id": project_id},
    )
    graph.add_edge("research_project", project_id, "studies", "question",
                   f"question:{_hash(project['question'])[:12]}",
                   provenance={"source": "unified_store", "method": "project_plan"},
                   explanation="The project was created to investigate this question.",
                   verification_status="inferred")
    tasks = store.list_tasks(project_id)
    by_id = {t["task_id"]: t for t in tasks}
    for t in tasks:
        node_id = f"task:{t['task_id']}"
        graph.add_node(
            "task", node_id, t["title"][:120], field=field,
            attributes={"task_id": t["task_id"], "task_type": t["task_type"],
                        "status": t["status"], "category": t["category"]},
            verification_status="inferred",
            provenance={"source": "unified_store", "method": "task_record", "record_id": t["task_id"]},
        )
        graph.add_edge("research_project", project_id, "has_task", "task", node_id,
                       provenance={"source": "unified_store", "method": "task_link"},
                       explanation="Task belongs to the unified research project.",
                       verification_status="inferred")
        for dep in t.get("depends_on") or []:
            if dep in by_id:
                graph.add_edge("task", node_id, "depends_on", "task", f"task:{dep}",
                               provenance={"source": "unified_store", "method": "dependency_link"},
                               explanation="Declared task dependency in the unified plan.",
                               verification_status="inferred")
        out = t.get("output") or {}
        for model_entry in [out] if out.get("model_id") and out.get("model") else []:
            mnode = f"model:{model_entry['model_id']}"
            graph.add_node("model", mnode, model_entry["model_id"], field=field,
                           attributes={"model_id": model_entry["model_id"]},
                           verification_status="inferred",
                           provenance={"source": "phy_models", "method": "model_construction",
                                       "record_id": model_entry["model_id"]})
            graph.add_edge("task", node_id, "produced", "model", mnode,
                           provenance={"source": "unified_store", "method": "task_output"},
                           explanation="Model was constructed by this task; construction is not validation.",
                           verification_status="inferred") if "produced" in kg.EDGE_TYPES else None
            if "derived_from" in kg.EDGE_TYPES:
                graph.add_edge("model", mnode, "derived_from", "question",
                               f"question:{_hash(project['question'])[:12]}",
                               provenance={"source": "unified_store", "method": "model_construction"},
                               explanation="Model was matched to the project question by the planner.",
                               verification_status="inferred")
    for evidence in store.list_evidence(project_id):
        eid = f"evidence:{evidence['evidence_id']}"
        graph.add_node(
            "evidence", eid, (evidence["record"].get("label") or evidence["evidence_id"])[:120],
            field=field,
            attributes={"evidence_id": evidence["evidence_id"],
                        "evidence_class": evidence["evidence_class"],
                        "stale": evidence["stale"]},
            verification_status=("retrieved" if evidence["evidence_class"] in (
                "retrieved_metadata", "retrieved_claim", "published_observational")
                else "automatically_extracted" if evidence["evidence_class"] in (
                    "extracted_claim", "unverified_inference") else "inferred"),
            provenance={"source": "unified_evidence", "method": "evidence_link",
                        "record_id": evidence["evidence_id"]},
        )
        graph.add_edge("research_project", project_id, "has_evidence", "evidence", eid,
                       provenance={"source": "unified_store", "method": "evidence_link"},
                       explanation=f"Evidence record of class {evidence['evidence_class']} linked to project.",
                       verification_status="inferred")
    with store.connect() as db:
        store._event(db, project_id, task["task_id"], "knowledge_graph_updated", graph.stats())
    return {"status": "complete", "graph_stats": graph.stats(),
            "note": "Graph records preserve verification status; extracted/inferred edges are not verified facts.",
            "evidence": []}


EXECUTORS: dict[str, Any] = {
    "question_analysis": exec_question_analysis,
    "literature_discovery": exec_literature_discovery,
    "literature_analysis": exec_literature_analysis,
    "knowledge_graph_ingestion": exec_knowledge_graph_ingestion,
    "dataset_discovery": exec_dataset_discovery,
    "dataset_retrieval": exec_dataset_retrieval,
    "dataset_validation": exec_dataset_validation,
    "hypothesis_generation": exec_hypothesis_generation,
    "model_construction": exec_model_construction,
    "symbolic_derivation": exec_symbolic_derivation,
    "numerical_computation": exec_numerical_computation,
    "simulation": exec_simulation,
    "parameter_estimation": exec_parameter_estimation,
    "sensitivity_analysis": exec_sensitivity_analysis,
    "falsification": exec_falsification,
    "independent_evidence_assessment": exec_independent_evidence_assessment,
    "evidence_synthesis": exec_evidence_synthesis,
    "report_generation": exec_report_generation,
    "follow_up_question_generation": exec_follow_up_question_generation,
}


# ---------------------------------------------------------------------------
# Runner, resume and replan
# ---------------------------------------------------------------------------

def run_project(store: UnifiedStore, project_id: str, *, options: dict | None = None,
                max_tasks: int = 50, runtime_seconds: float = 300,
                worker: str = "local", lease_seconds: float = 300,
                resume: bool = False, progress: Callable | None = None,
                executors: dict | None = None, include_legacy_executors: bool = False,
                seed: int | None = None) -> dict:
    """Run eligible tasks within explicit task and time budgets."""
    project = store.get_project(project_id)
    if project is None:
        raise ValueError(f"Research project not found: {project_id}")
    project_id = project["project_id"]
    if not 1 <= int(max_tasks) <= 500:
        raise ValueError("max_tasks must be between 1 and 500")
    if not 1 <= float(runtime_seconds) <= 7200:
        raise ValueError("runtime_seconds must be between 1 and 7200")
    options = dict(options or {})
    if seed is not None:
        options.setdefault("seed", seed)
    recovery = store.resume_project(project_id) if resume else store.recover_project(project_id)
    executors = executors or EXECUTORS
    context = {
        "store": store, "project_id": project_id,
        "out_dir": options.get("out_dir", "."), "seed": options.get("seed", 42),
        **{k: v for k, v in options.items() if k != "out_dir"},
    }
    deadline = time.monotonic() + float(runtime_seconds)
    executed = []
    stopped_reason = "no_eligible_tasks"
    for _ in range(int(max_tasks)):
        if time.monotonic() >= deadline:
            stopped_reason = "runtime_budget"
            break
        store.reconcile_blocked_dependencies(project_id)
        schedule = store.schedule(project_id, executors=executors)
        ready = schedule["ready"]
        if not ready:
            stopped_reason = "no_eligible_tasks"
            break
        task_entry = ready[0]
        claimed = store.claim_task(task_entry["task_id"], owner=worker, lease_seconds=lease_seconds)
        if claimed is None:
            continue
        if progress:
            progress(f"task_start:{claimed['task_type']}", claimed["title"])
        executor = executors.get(claimed["task_type"])
        if executor is None:
            result = store._store_task_result(claimed, "blocked", {}, {
                "met": False, "failed_criteria": [f"No executor for {claimed['task_type']}"]},
                error=f"No executor registered for task type {claimed['task_type']}", failure_class="permanent")
            outcome = {"task_id": claimed["task_id"], "status": "blocked", "task": result}
        else:
            outcome = store.execute_claimed_task(claimed["task_id"], executor, context=context, deadline=deadline)
        executed.append(outcome)
        if progress:
            progress(f"task_end:{claimed['task_type']}", str(outcome.get("status")))
        if outcome and outcome.get("status") == "queued" and outcome.get("retry"):
            # retryable task went back to queue; respect remaining loop budget
            continue
    store.reconcile_blocked_dependencies(project_id)
    if stopped_reason == "no_eligible_tasks":
        schedule = store.schedule(project_id, executors=executors)
        if schedule["ready"]:
            stopped_reason = "max_tasks"
    project = store.get_project(project_id)
    state = store.project_state(project_id)
    summary = {
        "project_id": project_id, "project_status": project["status"],
        "scientific_status": (project.get("conclusion") or {}).get("scientific_status", "not_testable"),
        "stopped_reason": stopped_reason, "recovery": recovery,
        "executed": [{"task_id": r["task_id"], "status": r.get("status"),
                      "error": r.get("error"), "retry": r.get("retry")}
                     for r in executed if r],
        "remaining_tasks": {s: sum(1 for t in state["tasks"] if t["status"] == s)
                            for s in sorted({t["status"] for t in state["tasks"]})},
        "schedule": state["schedule"],
        "conclusion": project.get("conclusion") or {},
        "report_paths": ((project.get("report") or {}).get("paths") if False else
                         ((store._task_output_for_report(project_id) or {}).get("paths")
                          if hasattr(store, "_task_output_for_report") else None)),
        "tasks": state["tasks"],
        "note": "Execution status and scientific status are separate. Software completion does not establish scientific truth.",
    }
    return summary


def resume_investigation(store: UnifiedStore, project_id: str, *, new_evidence: list | None = None,
                         **kwargs) -> dict:
    project = store.get_project(project_id)
    if project is None:
        raise ValueError(f"Research project not found: {project_id}")
    project_id = project["project_id"]
    added = []
    for record in new_evidence or []:
        try:
            result = store.add_evidence(project_id, None, record)
            added.append(result)
        except Exception as exc:
            added.append({"inserted": False, "error": str(exc)})
    if any(isinstance(item, dict) and item.get("inserted") for item in added):
        reopened = requeue_for_new_evidence(store, project_id)
    else:
        reopened = []
    summary = run_project(store, project_id, resume=True, **kwargs)
    summary["new_evidence"] = added
    summary["reopened_task_ids"] = reopened
    return summary


def requeue_for_new_evidence(store, project_id):
    """Reopen synthesis/follow-up tasks only when genuinely new evidence arrived."""
    reopened = []
    with store.connect() as db:
        rows = db.execute(
            "SELECT task_id FROM unified_tasks WHERE project_id=? AND task_type IN ('evidence_synthesis','falsification','independent_evidence_assessment','report_generation','follow_up_question_generation') AND status IN ('completed','blocked','inconclusive')",
            (project_id,),
        ).fetchall()
        for row in rows:
            db.execute(
                "UPDATE unified_tasks SET status='queued',error=NULL,finished_at=NULL,updated_at=? WHERE task_id=?",
                (_utc_now(), row["task_id"]),
            )
            reopened.append(row["task_id"])
        if reopened:
            store._event(db, project_id, None, "tasks_reopened_for_new_evidence",
                         {"task_ids": reopened})
            store._refresh_project_status(db, project_id)
    return reopened


def replan_investigation(store: UnifiedStore, project_id: str, *, reason: str = "manual replan",
                         new_evidence: list | None = None, options: dict | None = None) -> dict:
    project = store.get_project(project_id)
    if project is None:
        raise ValueError(f"Research project not found: {project_id}")
    project_id = project["project_id"]
    added = []
    for record in new_evidence or []:
        added.append(store.add_evidence(project_id, None, record))
    reopened = (requeue_for_new_evidence(store, project_id)
                if any(isinstance(item, dict) and item.get("inserted") for item in added) else [])
    # Requeue interrupted tasks and any explicitly failed tasks whose spec is retryable
    # and whose attempts remain, without duplicating completed tasks.
    tasks = store.list_tasks(project_id)
    by_type = {t["task_type"]: t for t in tasks}
    requeued = []
    with store.connect() as db:
        for t in tasks:
            spec = get_spec(t["task_type"])
            if t["status"] == "failed" and spec.retryable and t["attempts"] < t["max_attempts"]:
                db.execute(
                    "UPDATE unified_tasks SET status='queued',error=NULL,failure_class=NULL,updated_at=? WHERE task_id=?",
                    (_utc_now(), t["task_id"]),
                )
                requeued.append(t["task_id"])
            elif t["status"] == "interrupted":
                db.execute(
                    "UPDATE unified_tasks SET status='queued',error=NULL,updated_at=? WHERE task_id=?",
                    (_utc_now(), t["task_id"]),
                )
                requeued.append(t["task_id"])
        store._event(db, project_id, None, "project_replanned", {
            "reason": reason, "reopened_task_ids": reopened, "requeued_task_ids": requeued,
            "new_evidence_count": len(added),
            "note": "Completed tasks were not duplicated; equivalent dedupe keys are preserved.",
        })
        store._refresh_project_status(db, project_id)
    memory = store.get_project(project_id).get("metadata") or {}
    metadata = dict(memory)
    metadata.setdefault("replan_history", []).append({
        "at": _utc_now(), "reason": reason, "reopened": reopened, "requeued": requeued,
    })
    store.update_project(project_id, metadata=metadata)
    return {"project_id": project_id, "reason": reason, "reopened_task_ids": reopened,
            "requeued_task_ids": requeued, "new_evidence": added,
            "schedule": store.schedule(project_id),
            "note": "Replanning does not repeat completed work or invent missing external evidence."}


# ---------------------------------------------------------------------------
# Small helper added dynamically to UnifiedStore to block impossible dependents
# ---------------------------------------------------------------------------

def _reconcile_blocked_dependencies(self, project_id):
    """Propagate blocked dependencies to a fixed point in one call."""
    all_blocked = []
    now = _utc_now()
    while True:
        tasks = self.list_tasks(project_id)
        by_id = {t["task_id"]: t for t in tasks}
        blocked_this_round = []
        with self.connect() as db:
            for task in tasks:
                if task["status"] != "queued":
                    continue
                if task["task_type"] in ("evidence_synthesis", "report_generation",
                                         "follow_up_question_generation"):
                    # Synthesis and reporting must still run when computation is
                    # blocked so they can report an inconclusive/not-testable result.
                    continue
                problems = []
                for dep in task["depends_on"]:
                    dep_status = by_id.get(dep, {}).get("status", "missing")
                    if dep_status in ("blocked", "failed", "cancelled", "interrupted", "inconclusive"):
                        problems.append({"dependency": dep, "status": dep_status})
                if problems:
                    reason = ("Cannot run because a required dependency did not complete: " +
                              ", ".join(f"{p['dependency']} ({p['status']})" for p in problems))
                    db.execute(
                        "UPDATE unified_tasks SET status='blocked',error=?,failure_class='dependency_blocked',updated_at=? WHERE task_id=? AND status='queued'",
                        (reason, now, task["task_id"]),
                    )
                    self._event(db, project_id, task["task_id"], "task_blocked_by_dependency", {
                        "problems": problems, "reason": reason,
                    })
                    blocked_this_round.append(task["task_id"])
            if blocked_this_round:
                self._refresh_project_status(db, project_id)
        all_blocked.extend(blocked_this_round)
        if not blocked_this_round:
            break
    return all_blocked


UnifiedStore.reconcile_blocked_dependencies = _reconcile_blocked_dependencies
