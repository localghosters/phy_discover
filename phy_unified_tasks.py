"""Typed task contracts, lifecycle rules and scientific evidence gates.

This module is the single registry of task types used by the unified research
execution architecture.  Every task type declares its category, input and
output contract, preconditions, completion gate, retry/resume behaviour,
resource defaults, provenance requirements and the evidence classes it may
produce.  Completion of software criteria is never treated as a scientific
conclusion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


class TaskValidationError(ValueError):
    """Raised when a task input or output violates its declared contract."""


EVIDENCE_CLASSES = (
    "retrieved_metadata",
    "retrieved_claim",
    "extracted_claim",
    "curated_knowledge",
    "computational_result",
    "simulated_result",
    "experimental_observation",
    "published_observational",
    "published_experimental",
    "generated_fixture",
    "unverified_inference",
)

INDEPENDENT_OBSERVATION_CLASSES = frozenset({
    "experimental_observation", "published_observational", "published_experimental",
    "observed", "observational", "experimental",
})

TASK_CATEGORIES = (
    "required", "optional", "exploratory", "validation", "experimental",
    "structural",
)

SCIENTIFIC_STATUSES = (
    "supported",
    "contradicted",
    "inconclusive",
    "insufficient_independent_evidence",
    "not_testable",
    "computationally_validated_only",
    "requires_experimental_validation",
)

TASK_STATUSES = (
    "queued", "running", "completed", "failed", "blocked", "inconclusive",
    "cancelled", "interrupted", "skipped",
)


def _is_dict(value):
    return isinstance(value, dict)


def _require_dict(output, keys):
    if not isinstance(output, dict):
        return ["output must be a JSON object"]
    return [f"missing output field: {key}" for key in keys if key not in output]


@dataclass(frozen=True)
class TaskTypeSpec:
    name: str
    description: str
    category: str
    input_required: tuple[str, ...] = ()
    input_optional: tuple[str, ...] = ()
    output_required: tuple[str, ...] = ()
    output_types: dict[str, type | tuple[type, ...]] = field(default_factory=dict)
    default_dependencies: tuple[str, ...] = ()
    resource_defaults: dict[str, Any] = field(default_factory=lambda: {
        "timeout_seconds": 120, "max_attempts": 2,
    })
    retryable: bool = True
    resumable: bool = False
    provenance_required: tuple[str, ...] = ("task_id", "project_id", "generated_at")
    allowed_evidence_classes: tuple[str, ...] = ()
    completion_gate: Callable[[dict], tuple[bool, list[str]]] | None = None
    executor_key: str | None = None

    def default_completion(self, output):
        errors = validate_task_output(self.name, output)
        return (not errors), errors


def _spec(name, description, category, *, inputs=(), optional=(), outputs=(),
          default_dependencies=(), allowed_evidence=(), resumable=False,
          retryable=True, timeout=120, executor_key=None, gate=None):
    return TaskTypeSpec(
        name=name, description=description, category=category,
        input_required=tuple(inputs), input_optional=tuple(optional),
        output_required=tuple(outputs),
        default_dependencies=tuple(default_dependencies),
        resource_defaults={"timeout_seconds": timeout, "max_attempts": 2},
        retryable=retryable, resumable=resumable,
        allowed_evidence_classes=tuple(allowed_evidence),
        completion_gate=gate, executor_key=executor_key or name,
    )


def _gate_status(*accepted):
    def gate(output):
        if not isinstance(output, dict):
            return False, ["output must be a JSON object"]
        status = output.get("status")
        if status not in accepted:
            return False, [f"status {status!r} is not one of {sorted(accepted)}"]
        return True, []
    return gate


def _always_ok_gate(output):
    errors = _require_dict(output, ())
    if errors:
        return False, errors
    if output.get("status") == "failed":
        return False, ["executor reported failed status"]
    return True, []


SPECS: dict[str, TaskTypeSpec] = {}


def register(spec: TaskTypeSpec) -> TaskTypeSpec:
    if not spec.name or spec.name in SPECS:
        raise ValueError(f"Duplicate or empty task type: {spec.name}")
    if spec.category not in TASK_CATEGORIES:
        raise ValueError(f"Unknown task category: {spec.category}")
    SPECS[spec.name] = spec
    return spec


# ---------------------------------------------------------------------------
# Canonical typed task registry
# ---------------------------------------------------------------------------

register(_spec(
    "question_analysis", "Analyse the research question into quantities, assumptions, ambiguities and testability",
    "required", inputs=("question",), optional=("field",), outputs=("question", "analysis", "testable"),
    allowed_evidence=("unverified_inference",), retryable=False,
    gate=_gate_status("complete", "analysed", "untestable", "inconclusive"),
))
register(_spec(
    "literature_discovery", "Retrieve classified literature metadata with explicit access and coverage limits",
    "required", inputs=("question",), optional=("field", "live", "max_results"),
    outputs=("status", "papers", "access"),
    default_dependencies=("question_analysis",),
    allowed_evidence=("retrieved_metadata", "retrieved_claim"), retryable=True,
    gate=_gate_status("complete", "not_requested", "unavailable"),
))
register(_spec(
    "literature_analysis", "Extract unreviewed claims, equations, methods and limitations from accessible text",
    "optional", inputs=("papers",), optional=("field", "live", "texts"),
    outputs=("status", "analyses"),
    default_dependencies=("literature_discovery",),
    allowed_evidence=("extracted_claim", "retrieved_claim"), retryable=True,
    gate=_gate_status("complete", "not_requested", "unavailable"),
))
register(_spec(
    "knowledge_graph_ingestion", "Persist sourced nodes and relationships into the knowledge graph with provenance",
    "structural", inputs=("project_id",), optional=("analyses", "datasets", "evidence"),
    outputs=("status", "graph_stats"),
    default_dependencies=("question_analysis",),
    allowed_evidence=("curated_knowledge", "retrieved_claim", "extracted_claim"),
    gate=_gate_status("complete"),
))
register(_spec(
    "dataset_discovery", "Search registered public dataset providers and assess suitability",
    "optional", inputs=("question",), optional=("field", "discover", "registry", "provider_ids"),
    outputs=("status", "candidates", "errors"),
    default_dependencies=("question_analysis",),
    allowed_evidence=("retrieved_metadata",), retryable=True, timeout=120,
    gate=_gate_status("complete", "not_requested", "provider_unavailable"),
))
register(_spec(
    "dataset_retrieval", "Download selected candidates within size limits and record hashes and provenance",
    "optional", inputs=("project_id",), optional=("candidates", "cache_dir", "max_downloads", "max_bytes"),
    outputs=("status", "datasets", "errors"),
    default_dependencies=("dataset_discovery",),
    allowed_evidence=("experimental_observation", "published_observational",
                      "generated_fixture", "retrieved_metadata"),
    resumable=True, retryable=True, timeout=120,
    gate=_gate_status("complete", "not_requested", "provider_unavailable", "no_accepted_candidates"),
))
register(_spec(
    "dataset_validation", "Validate dataset structure, units, hashes and suitability without claiming independence",
    "validation", inputs=("project_id",), optional=("datasets",),
    outputs=("status", "validations"),
    default_dependencies=("dataset_retrieval",),
    allowed_evidence=("retrieved_metadata",), gate=_gate_status("complete", "not_requested"),
))
register(_spec(
    "hypothesis_generation", "Generate candidate, labelled hypotheses from the question and available models",
    "required", inputs=("question",), optional=("field", "analysis", "context"),
    outputs=("status", "hypotheses"),
    default_dependencies=("question_analysis",),
    allowed_evidence=("unverified_inference",), gate=_gate_status("complete", "not_testable"),
))
register(_spec(
    "model_construction", "Construct a bounded physical model from a structured hypothesis",
    "required", inputs=("question",), optional=("hypothesis", "field", "parameters", "options"),
    outputs=("status", "model_id", "assumptions"),
    default_dependencies=("hypothesis_generation",),
    allowed_evidence=("unverified_inference",), resumable=False,
    gate=_gate_status("constructed", "needs_information", "no_supported_model", "construction_failed"),
))
register(_spec(
    "symbolic_derivation", "Run supported symbolic checks and explicitly report unsupported operations",
    "validation", inputs=("project_id",), optional=("model", "parameters"),
    outputs=("status", "checks"),
    default_dependencies=("model_construction",),
    allowed_evidence=("computational_result",),
    gate=_gate_status("complete", "unsupported", "not_applicable"),
))
register(_spec(
    "numerical_computation", "Execute a compiled model with recorded solver settings and validation",
    "required", inputs=("project_id",), optional=("model", "parameters", "options", "seed"),
    outputs=("status", "model_id", "solver", "validation"),
    default_dependencies=("model_construction", "symbolic_derivation"),
    allowed_evidence=("computational_result", "simulated_result"),
    resumable=True, retryable=False, timeout=180,
    gate=_gate_status("analysis_complete", "needs_information", "unsupported", "model_error", "solver_failed"),
))
register(_spec(
    "simulation", "Run bounded parameter sweeps or exploration within evaluation limits",
    "optional", inputs=("project_id",), optional=("model", "parameters", "sweep", "max_evaluations"),
    outputs=("status", "model_id", "sweep"),
    default_dependencies=("model_construction", "numerical_computation"),
    allowed_evidence=("simulated_result", "computational_result"),
    resumable=True, retryable=False, timeout=180,
    gate=_gate_status("analysis_complete", "needs_information", "unsupported", "no_sweep", "model_error"),
))
register(_spec(
    "parameter_estimation", "Estimate model parameters with uncertainty from suitable observed data only",
    "optional", inputs=("project_id",), optional=("model", "parameters", "dataset", "observables"),
    outputs=("status", "estimates"),
    default_dependencies=("model_construction",),
    allowed_evidence=("computational_result", "unverified_inference"),
    gate=_gate_status("complete", "not_testable", "insufficient_data"),
))
register(_spec(
    "sensitivity_analysis", "Compute normalised parameter sensitivities and robustness notes",
    "validation", inputs=("project_id",), optional=("model", "parameters", "result"),
    outputs=("status", "sensitivities"),
    default_dependencies=("numerical_computation",),
    allowed_evidence=("computational_result", "simulated_result"),
    gate=_gate_status("complete", "not_applicable", "unsupported"),
))
register(_spec(
    "falsification", "Evaluate whether available evidence can reject fixed model predictions",
    "validation", inputs=("project_id",), optional=("model", "hypotheses", "datasets", "predictions", "evidence"),
    outputs=("status", "evaluations"),
    default_dependencies=("numerical_computation", "dataset_validation"),
    allowed_evidence=("computational_result", "unverified_inference"),
    gate=_gate_status("complete", "not_testable", "insufficient_data"),
))
register(_spec(
    "independent_evidence_assessment", "Assess provenance and independence of experimental evidence without forcing a result",
    "experimental", inputs=("project_id",), optional=("evidence", "datasets"),
    outputs=("status", "assessments"),
    default_dependencies=("dataset_validation",),
    allowed_evidence=("retrieved_metadata", "experimental_observation"),
    gate=_gate_status("complete", "not_requested", "no_evidence"),
))
register(_spec(
    "evidence_synthesis", "Synthesise supported, contradicted or inconclusive status with machine-enforced gates",
    "required", inputs=("project_id",), optional=("hypotheses", "evidence"),
    outputs=("scientific_status", "reasons", "requirements"),
    default_dependencies=("falsification", "independent_evidence_assessment"),
    allowed_evidence=("unverified_inference",),
    gate=_gate_status("complete", "inconclusive", "not_testable"),
))
register(_spec(
    "report_generation", "Render a structured report and scientific-integrity notices",
    "required", inputs=("project_id",), outputs=("status", "markdown", "json"),
    default_dependencies=("evidence_synthesis",),
    allowed_evidence=(), retryable=False,
    gate=_gate_status("complete"),
))
register(_spec(
    "follow_up_question_generation", "Generate deduplicated follow-up questions from gaps and blocked evidence needs",
    "optional", inputs=("project_id",), optional=("report",),
    outputs=("status", "questions"),
    default_dependencies=("evidence_synthesis",),
    allowed_evidence=("unverified_inference",), gate=_gate_status("complete"),
))

# Legacy compatibility task types used by migrated records.  They preserve the
# original coarse workflow/project task types without pretending that their old
# free-form dictionaries obey a new fine-grained schema.
for _legacy in ("research", "computational", "simulation", "experimental", "validation"):
    register(_spec(
        f"legacy_{_legacy}", f"Migrated legacy task of type {_legacy!r}; preserves original result and completion record",
        "structural", inputs=(), optional=("legacy_result", "legacy_completion"),
        outputs=(), allowed_evidence=(), resumable=False, retryable=False,
        timeout=180, gate=_always_ok_gate,
    ))


def get_spec(task_type: str) -> TaskTypeSpec:
    if task_type not in SPECS:
        raise TaskValidationError(f"Unknown typed task: {task_type}")
    return SPECS[task_type]


def validate_task_input(task_type: str, payload: dict) -> list[str]:
    spec = get_spec(task_type)
    if not isinstance(payload, dict):
        return ["task input must be a JSON object"]
    missing = [key for key in spec.input_required if key not in payload or payload[key] in (None, "")]
    return [f"missing required input: {key}" for key in missing]


def validate_task_output(task_type: str, output: dict) -> list[str]:
    spec = get_spec(task_type)
    if not isinstance(output, dict):
        return ["task output must be a JSON object"]
    errors = [f"missing required output: {key}" for key in spec.output_required if key not in output]
    for key, expected in spec.output_types.items():
        if key in output and not isinstance(output[key], expected):
            errors.append(f"output {key} has invalid type {type(output[key]).__name__}")
    return errors


def evaluate_task_completion(task_type: str, output: dict) -> tuple[bool, list[str]]:
    spec = get_spec(task_type)
    errors = validate_task_output(task_type, output)
    if errors:
        return False, errors
    gate = spec.completion_gate or spec.default_completion
    return gate(output)


def task_catalogue() -> list[dict]:
    return [
        {
            "name": spec.name, "description": spec.description, "category": spec.category,
            "input_required": list(spec.input_required), "input_optional": list(spec.input_optional),
            "output_required": list(spec.output_required),
            "default_dependencies": list(spec.default_dependencies),
            "resource_defaults": dict(spec.resource_defaults),
            "retryable": spec.retryable, "resumable": spec.resumable,
            "provenance_required": list(spec.provenance_required),
            "allowed_evidence_classes": list(spec.allowed_evidence_classes),
            "executor_key": spec.executor_key,
        }
        for spec in SPECS.values()
    ]


# ---------------------------------------------------------------------------
# Evidence classification and scientific gates
# ---------------------------------------------------------------------------

def normalise_evidence_class(record: dict) -> str:
    """Map an evidence record to a canonical class without upgrading it."""
    if not isinstance(record, dict):
        return "unverified_inference"
    explicit = str(record.get("evidence_class") or "").strip().lower()
    if explicit in EVIDENCE_CLASSES:
        return explicit
    if explicit in ("observed", "observational", "experimental"):
        return "experimental_observation"
    if explicit in ("simulated", "simulation"):
        return "simulated_result"
    if explicit in ("computed", "computational"):
        return "computational_result"
    if explicit in ("curated", "curated_claim", "curated_knowledge"):
        return "curated_knowledge"
    if record.get("generated_fixture") or record.get("is_fixture"):
        return "generated_fixture"
    data_kind = str(record.get("data_kind") or "").strip().lower()
    if data_kind in ("simulated", "simulation"):
        return "simulated_result"
    if record.get("computational_evidence") and not record.get("independent_validation"):
        return "computational_result"
    if data_kind in ("observed", "observational", "experimental"):
        if record.get("independent_validation") is True and record.get("derived_from_model") is not True:
            return "experimental_observation"
        return "retrieved_metadata" if record.get("independent_validation") is False else "experimental_observation"
    if data_kind == "catalogue":
        return "retrieved_metadata"
    if record.get("claim") and record.get("source"):
        return "retrieved_claim"
    if record.get("extracted") or record.get("method") in ("rule_based_extraction", "automatic_extraction"):
        return "extracted_claim"
    return "unverified_inference"


def evidence_is_independent_experimental(record: dict) -> tuple[bool, str]:
    """Return whether a record qualifies as independent experimental evidence.

    Missing independence stays unknown; computational/simulated/derived data are
    never upgraded to experimental evidence.
    """
    cls = normalise_evidence_class(record)
    if cls == "generated_fixture":
        return False, "generated fixture is not real evidence"
    if cls in ("computational_result", "simulated_result"):
        return False, "computational/simulated output is not experimental evidence"
    if cls not in ("experimental_observation", "published_observational", "published_experimental"):
        return False, f"evidence class {cls!r} is not an independent observation class"
    if record.get("derived_from_model") is True:
        return False, "record is derived from a model"
    if record.get("independent_validation") is not True:
        return False, "independence is not established (unknown stays unknown)"
    provenance = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
    source = (record.get("source_url") or record.get("url") or provenance.get("url")
              or record.get("publication"))
    if not source:
        return False, "no traceable source/provenance"
    if not record.get("retrieved_at") and not provenance.get("retrieved_at"):
        return False, "no retrieval timestamp in provenance"
    return True, "explicit independent observed/published evidence with provenance"


def evidence_gate(*, evidence: list[dict], has_model_validation: bool = False,
                  has_computational: bool = False, tested_hypothesis: bool = False,
                  synthesis: dict | None = None) -> dict:
    """Apply scientific-integrity gates and return an allowed status.

    The function never turns computational completion into experimental
    confirmation and never treats solver success as proof of a physical model.
    """
    reasons: list[str] = []
    requirements: list[str] = []
    independent_support = []
    independent_contra = []
    unknown_independence = []
    computational_count = 0
    context_count = 0
    for record in evidence or []:
        if not isinstance(record, dict):
            continue
        cls = normalise_evidence_class(record)
        if cls in ("computational_result", "simulated_result"):
            computational_count += 1
            continue
        if cls in ("retrieved_metadata", "retrieved_claim", "extracted_claim",
                   "curated_knowledge", "unverified_inference"):
            # Retrieved/extracted/curated context and candidate inferences are
            # background or unverified claims, not empirical support.
            context_count += 1
            continue
        ok, why = evidence_is_independent_experimental(record)
        if ok:
            if record.get("outcome") == "contradicting":
                independent_contra.append(record)
            else:
                independent_support.append(record)
        elif cls in ("experimental_observation", "published_observational",
                     "published_experimental"):
            unknown_independence.append(record)
    synthesis_status = (synthesis or {}).get("status")
    if independent_contra and independent_support:
        status = "inconclusive"
        reasons.append("Independent evidence records both support and contradict the tested claim.")
    elif independent_contra:
        status = "contradicted"
        reasons.append("At least one qualified independent observation contradicts the tested claim.")
    elif len(independent_support) >= 2:
        # Require at least two distinct data sources when supplied.
        sources = {
            str(r.get("dataset_sha256") or (r.get("dataset") or {}).get("content_sha256")
                or (r.get("provenance") or {}).get("sha256") or r.get("source_url") or "")
            for r in independent_support
        }
        if len(sources) >= 2:
            status = "supported"
            reasons.append("At least two distinct independent observation sources support the tested claim; this does not establish a new physical law.")
        else:
            status = "insufficient_independent_evidence"
            reasons.append("Supporting records share a source; overlapping or shared-source evidence is not independent.")
    elif independent_support:
        status = "insufficient_independent_evidence"
        reasons.append("Only one independent observation source supports the claim; replication is missing.")
    elif synthesis_status in ("contradicted", "inconclusive", "not_testable"):
        status = synthesis_status
        reasons.append(f"Evidence synthesis returned {synthesis_status}.")
    elif computational_count or has_computational or has_model_validation:
        status = "computationally_validated_only"
        reasons.append("Only computational/simulated results are available. A successful solver run is not proof that the model is physically correct.")
        if not tested_hypothesis:
            requirements.append("An empirical test with independent observations is required.")
    elif unknown_independence:
        status = "insufficient_independent_evidence"
        reasons.append("Observational evidence is present but independent experimental status is not established; independence remains unknown.")
    elif evidence and context_count:
        status = "insufficient_independent_evidence" if tested_hypothesis else "not_testable"
        reasons.append("Only background/context records (retrieved, extracted, curated or candidate inferences) are available; none is independent experimental evidence.")
    elif evidence:
        status = "inconclusive"
        reasons.append("Evidence is present but cannot be classified into a supported or contradicted outcome.")
    else:
        status = "insufficient_independent_evidence" if tested_hypothesis else "not_testable"
        reasons.append("No independent experimental evidence is available." if tested_hypothesis
                       else "No testable fixed prediction and evidence are available.")
    if computational_count and any(r.get("independent_validation") is True for r in evidence or []):
        reasons.append("Computational record was marked independent_validation=true by input; this gate ignores that upgrade.")
    if status == "computationally_validated_only":
        requirements.append("Independent experimental or published observational validation is required before empirical confirmation.")
    if status in ("not_testable", "insufficient_independent_evidence", "computationally_validated_only"):
        requirements.append("Experimental validation or independent observational data with provenance is required for empirical claims.")
    return {
        "scientific_status": status,
        "status": status,
        "reasons": reasons or ["No reason recorded."],
        "requirements": list(dict.fromkeys(requirements)),
        "independent_support_count": len(independent_support),
        "independent_contradict_count": len(independent_contra),
        "unknown_independence_count": len(unknown_independence),
        "computational_record_count": computational_count,
        "new_physics_claimed": False,
        "note": "Software task completion and numerical convergence are not scientific confirmation.",
    }
