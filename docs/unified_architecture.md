# Unified research execution architecture

## Purpose

`phy_unified.py` is the canonical persistent project/task store. It replaces two
disconnected SQLite namespaces (`research_*` from `phy_project.py` and
`workflow_*` from `phy_workflow_project.py`) with one project identity, one task
identity, typed inputs/outputs, dependency scheduling, leases, checkpoints,
reproducibility records, evidence gates and audit history.

Existing public APIs in `phy_project.py`, `phy_workflow_project.py`,
`phy_workflow.py`, `phy_research.py` and `phy_cli_extra.py` remain available as
compatibility adapters. New investigations and the unified CLI use the
`unified_*` tables. Old tables are never dropped by migration.

## Modules

- `phy_unified_tasks.py` — typed task registry, input/output validation,
  completion gates, evidence classes and scientific evidence gates.
- `phy_unified.py` — canonical schema, idempotent legacy migration, project and
  task lifecycle, dependency scheduling, atomic claim/lease recovery,
  cancellation, checkpoints, reproducibility, stale-conclusion invalidation,
  project memory and health diagnostics.
- `phy_unified_runtime.py` — planner, scheduler runner and executors for the
  typed research task types.
- `phy_unified_cli.py` — `phy-discover project ...` CLI handlers.

## Canonical task types

Required/executable types: `question_analysis`, `literature_discovery`,
`literature_analysis`, `knowledge_graph_ingestion`, `dataset_discovery`,
`dataset_retrieval`, `dataset_validation`, `hypothesis_generation`,
`model_construction`, `symbolic_derivation`, `numerical_computation`,
`simulation`, `parameter_estimation`, `sensitivity_analysis`, `falsification`,
`independent_evidence_assessment`, `evidence_synthesis`, `report_generation`,
`follow_up_question_generation`.

Each task type declares category (`required`, `optional`, `exploratory`,
`validation`, `experimental`, `structural`), required/optional inputs, required
outputs, default dependencies, resource defaults, retryability, resumability,
allowed evidence classes and a completion gate.

`parameter_estimation` currently runs only when a validated observation-to-model
mapping is supplied. Otherwise it returns `not_testable`/`insufficient_data`
instead of inventing parameters. Migrated legacy tasks use explicit
`legacy_research`, `legacy_computational`, `legacy_simulation`,
`legacy_experimental` and `legacy_validation` contracts that preserve old data.

## Lifecycle and execution

Task states: `queued`, `running`, `completed`, `failed`, `blocked`,
`inconclusive`, `cancelled`, `interrupted`, `skipped`.

- Claims are atomic SQL updates; only queued tasks with satisfied dependencies
  can be claimed.
- Each claim writes an owner and lease expiry. Heartbeats renew the lease.
- Expired running tasks become `interrupted`. `resume` requeues them. Tasks with
  saved checkpoints are reported as resumable; others are marked as restart.
- Transient/provider/resource failures retry only when the task type is
  retryable and attempts remain. Permanent validation failures do not retry.
- Cancellation sets a flag on running tasks; executors check it at safe
  boundaries and stop with status `cancelled`. Queued/blocked tasks cancel
  immediately.
- Evidence insertion is idempotent by evidence identity. Retry or resume does
  not duplicate evidence records.
- Completed tasks are never claimed again.

## Legacy migration

`UnifiedStore.migrate_legacy()` migrates both `research_projects`/`research_tasks`
and `workflow_projects`/`workflow_tasks` into `unified_projects`/`unified_tasks`.

- Schema versions are recorded in `schema_migrations`.
- A file database is backed up to `*.backup-<UTC timestamp>` before migrating
  unmigrated legacy rows (unless `--no-backup`).
- Every legacy ID gets a stable mapping in `legacy_id_map`; canonical IDs keep
  the original ID unless there is a collision.
- Dependencies and task statuses are mapped; running legacy tasks become
  `interrupted`.
- Legacy evidence rows and workflow outcome evidence are copied with their
  original classes; nothing is upgraded to verified fact.
- Cross-namespace projects with the same normalised question and field are
  flagged as `possible_cross_namespace_duplicate`. Both are preserved with
  `duplicate_of`; they are not merged automatically.
- `migration_runs`/`migration_items` record each run. Interrupted runs are
  marked `interrupted` on the next call, and completed mappings are reused.
- `PRAGMA foreign_key_check`, orphan-task and orphan-dependency checks run
  before a run is marked completed.
- Re-running migration returns `already_migrated` without changing records.

## Scientific evidence gates

Evidence classes are distinct: retrieved metadata, retrieved claims, extracted
claims, curated knowledge, computational results, simulated results,
experimental/published observations, generated fixtures and unverified
inferences.

The machine-enforced gate returns one of: `supported`, `contradicted`,
`inconclusive`, `insufficient_independent_evidence`, `not_testable`,
`computationally_validated_only`, `requires_experimental_validation`.

Key rules enforced in code and tests:

- Simulation and numerical output are computational evidence only.
- Multiple solvers, adaptive convergence or validation checks do not prove a
  physical model correct.
- A task cannot emit an evidence class outside its allowed classes.
- Downloaded, shared-source, derived or simulated data are not independent
  experimental evidence. Unknown independence remains unknown.
- `supported` needs at least two distinct independent observation sources; a
  single source is `insufficient_independent_evidence`.
- `new_physics_claimed` is always false.
- Generated fixtures are classified as `generated_fixture` and never count as
  real observations.
- Missing parameters/data stay missing: model construction reports
  `needs_information`, dependent computation is blocked, and the project can
  finish with `conclusion = not_testable` or
  `computationally_validated_only`.

Project execution status (for example `completed`) is separate from the
evidence-gated scientific status.

## Reproducibility

Computational/simulation executions store a record with model definition,
parameters, initial/boundary conditions, solver, tolerances, seed, dataset
hashes, environment, timestamps, validation, warnings and input/output hashes.
`project reproducibility <id>` checks whether referenced input fingerprints
changed. `--compare <record-id> --rerun-json <file>` compares changed fields and
output hashes. Matching serialized hashes are not claimed as bitwise
reproducibility of intermediate numerics.

## Stale conclusions

Conclusions store dependent evidence IDs, evidence hashes and input
fingerprints. If evidence is invalidated or a dataset/model fingerprint
changes, `record_fingerprint`/`check_stale_conclusions` marks dependent
conclusions `stale` with a reason. Stale rows stay stored for audit but are not
current.

## CLI examples

```bash
# List all projects (auto-migrates legacy records)
python phy_discover.py project list --db research.sqlite3

# Run a damped oscillator investigation
python phy_discover.py project question \
  --question "What is the motion of a damped oscillator with m=1 k=4 b=0.2 x0=1 v0=0?" \
  --field "classical mechanics" \
  --params '{"m":1,"k":4,"b":0.2,"x0":1,"v0":0}' \
  --db research.sqlite3 --out-dir reports --json

# RC circuit with bounded parameter sweep
python phy_discover.py project question \
  --question "How does capacitor voltage evolve in an RC circuit with R=1000 C=1e-6 V0=5?" \
  --field electromagnetism --params '{"R":1000,"C":1e-6,"V0":5}' \
  --sweep '{"R":[500,1000,2000]}' --max-sweep-evaluations 3 \
  --db rc.sqlite3 --out-dir reports

# Real provider discovery/retrieval (fails clearly if the provider is unavailable)
python phy_discover.py project question \
  --question "How does stream discharge relate to gage height at USGS monitoring sites?" \
  --field "fluid mechanics" --discover-datasets --dataset-limit 2 \
  --db river.sqlite3 --out-dir reports

# Inspect, schedule, evidence, provenance, reproducibility, memory
python phy_discover.py project show <project_id> --db research.sqlite3
python phy_discover.py project graph <project_id> --db research.sqlite3
python phy_discover.py project tasks <project_id> --db research.sqlite3
python phy_discover.py project task <task_id> --db research.sqlite3
python phy_discover.py project evidence <project_id> --db research.sqlite3 --json
python phy_discover.py project provenance <project_id> --db research.sqlite3 --json
python phy_discover.py project reproducibility <project_id> --db research.sqlite3
python phy_discover.py project memory <project_id> --db research.sqlite3
python phy_discover.py project memory-search "damping" --db research.sqlite3

# Resume, cancel, replan
python phy_discover.py project run <project_id> --db research.sqlite3 --max-tasks 10
python phy_discover.py project resume <project_id> --db research.sqlite3 --new-evidence evidence.json
python phy_discover.py project cancel <task_id> --db research.sqlite3
python phy_discover.py project replan <project_id> --db research.sqlite3 --reason "new evidence" --run

# Migration and health
python phy_discover.py project migrate --db legacy.sqlite3 --json
python phy_discover.py project doctor --db research.sqlite3
```

`research project list` and `workflow projects` now display the same unified
project list. Existing `workflow question/resume/project` and
`research project ...` commands remain functional for backward compatibility.

## Known limitations

- Planner task decomposition, priorities and research-gap language are
  heuristics, not objective measures of scientific importance.
- The software cannot conduct physical experiments or obtain unavailable
  facilities, licences or data. Such tasks stay blocked or the scientific
  status stays inconclusive / requires experimental validation.
- `parameter_estimation` requires an explicit validated observation-to-model
  mapping; automatic nonlinear fitting is not implemented.
- Legacy APIs still write legacy tables. Run `project migrate` or unified
  `project list` (which auto-migrates) to bring old records into canonical
  tables; ongoing dual writes between old APIs and unified tables are not
  automatic.
- No distributed workers, broker or cloud service is used. Concurrency is
  cooperative through SQLite claims and leases in one local process.
- PDF/table/figure extraction and interactive graph visualisation remain
  outside this milestone.
