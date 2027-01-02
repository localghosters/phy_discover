# Development log

## Unified autonomous research execution architecture milestone

- Added `phy_unified_tasks.py`: registry of 19 canonical typed task contracts plus legacy compatibility contracts. Each task type declares category, required/optional inputs, required outputs, dependency defaults, resource defaults, retry/resume flags, allowed evidence classes, provenance requirements and a completion gate.
- Added `phy_unified.py`: canonical `unified_*` SQLite schema (projects, tasks, dependencies, events, evidence, reproducibility, checkpoints, memory, conclusions, fingerprints, legacy ID map and migration tracking). Implements migration from both legacy namespaces, atomic claiming/leases, cancellation, retry classification, checkpointing, stale-conclusion invalidation, reproducibility comparison, cross-project memory and `doctor` diagnostics.
- Added `phy_unified_runtime.py`: planner creating 19-task dependency graph with required/optional/validation/experimental categories; scheduler runner; executors for question analysis, literature/tasks, knowledge graph, dataset discovery/retrieval/validation, hypotheses, model construction, symbolic checks, numerical computation, bounded sweeps, sensitivity, falsification, independent evidence assessment, synthesis, reports and follow-ups. `parameter_estimation` returns `not_testable`/`insufficient_data` unless an explicit validated observation mapping is supplied.
- Added `phy_unified_cli.py` and top-level `project` CLI commands: `list`, `show`, `graph`, `tasks`, `task`, `task-types`, `question`, `run`, `resume`, `cancel`, `replan`, `evidence`, `provenance`, `reproducibility`, `memory`, `memory-search`, `migrate`, `doctor` (human and JSON output).
- Extended `phy_research.py` and `phy_discover.py` routing; `workflow projects` and `research project list` now show the same auto-migrated unified project list. Existing `workflow` and `research project` commands remain compatible.
- Added `docs/unified_architecture.md`, README documentation and `examples/unified_research_demo.py` with three demonstrations.
- Migration preserves all legacy tables and rows, backs up file databases, maps IDs stably, reports ambiguous cross-namespace duplicates without automatic merging, validates foreign keys/orphans, and resumes after interrupted runs. Migration is idempotent.
- Evidence gates enforce: simulation is computational evidence only; solver success is not model proof; task evidence classes are restricted; shared-source/simulated/derived/fixture data is not independent experimental evidence; unknown independence remains unknown; two distinct independent observation sources are required for `supported`; computational projects return `computationally_validated_only` or `not_testable` and state remaining experimental requirements.
- Added `tests/test_unified.py` with 20 tests covering typed contracts, scheduling/cycles, atomic claims/leases, cancellation, retries/failure classification, checkpoints, resume/replan, duplicate/new evidence handling, evidence restrictions/gates, reproducibility/changed inputs, stale conclusions, memory isolation, resource bounds, bounded RC sweep, legacy migration from both namespaces, idempotency, duplicate ambiguity, interrupted migration recovery, backup recovery, CLI compatibility and generated-fixture classification. Deterministic live dataset demonstration used real USGS NWIS data with provenance hashes and remained `insufficient_independent_evidence` because independence is unknown.
- Full suite after changes: 180 tests (178 run, 2 existing live dataset tests skipped) pass. `tests/test_unified.py` passes 20/20; `py_compile` and `git diff --check` pass; wheel includes all new modules.
- Known limitations: legacy APIs still write legacy tables until migrated; unified and legacy APIs do not dual-write automatically. Planner priorities and task decomposition are heuristics. Nonlinear automatic parameter fitting is not implemented. The software cannot conduct physical experiments; such work stays blocked or scientifically inconclusive. No distributed workers or message broker.

## Autonomous discovery and computational modelling engine milestone

### Implemented

- `phy_workflow_project.py`: typed, extensible task-type registry with completion criteria (research,
  computational, simulation, experimental), SQLite project/task/dependency/event store,
  dependency-ordered bounded execution, atomic task claims, interruption recovery, retry limits,
  budget requeueing, project metadata/blocked-task reopening, question analysis, and a
  16-section Markdown report. Experimental completion requires explicitly independent observed or
  published evidence; computational/simulated evidence and downloaded datasets never satisfy it.
- `phy_knowledge_graph.py`: persistent typed nodes/edges (separate graph tables alongside existing `phy_knowledge.py`, connected by ingestion of curated repository claims and workflow projects) with mandatory provenance and
  explanation, confidence, verification status and search/neighbour/export APIs. Ingestion
  helpers connect catalogue claims, papers, extracted claims, equations, variables, datasets,
  decisions and projects. Automatic extraction is marked `automatically_extracted`.
- `phy_literature_engine.py`: deep literature analysis building on the existing `phy_literature.py` arXiv metadata search, with accessible HTML/plain-text full-text retrieval
  (arXiv HTML/ar5iv; abstract redirects are rejected rather than counted as full text), HTML to
  text, section/sentence splitting, rule-based extraction of claims, equations, methods,
  limitations, assumptions, uncertainties, statistics and conclusions, plus cautious
  `unresolved_candidate_disagreement` comparison records.
- `phy_discovery.py`: seeded catalogue graph, contradiction detection preserving unresolved
  status, gap identification (conflicting findings, model limitations, missing measurements,
  unexplained observations, competing explanations, internal coverage gaps flagged as possible
  retrieval artefacts), structured question generation with token-Jaccard deduplication,
  heuristic prioritisation with explanations and speculation penalties, cross-domain
  mathematical-similarity families with caveats, previous-project learning, optional dataset
  probing and integrated domain exploration with Markdown reporting.
- `phy_models.py`: symbolic AST layer with simplification, differentiation, substitution,
  linear/power-law isolation, explicit unsupported-operation reporting, NumPy compilation,
  dimensional analysis, composable `PhysicalModel`/`Quantity`/`Equation`; ODE solvers (RK4,
  adaptive Dormand–Prince RK45), root finding, Newton systems, quadrature, golden-section
  minimisation, tridiagonal BVP, 1D heat (implicit/explicit) and wave solvers, finite-difference
  eigenproblems, bounded parameter sweeps, local sensitivity, linear stability and Monte Carlo;
  multi-domain library with validation checks (independent solver, conservation, analytical
  references, eigen refinement, PDE scheme comparison, BVP reference).
- `phy_workflow.py`: end-to-end workflow connecting research retrieval (local knowledge, optional
  live literature, optional dataset provider search/fetch/validation), existing
  `run_investigation` pipeline for downloaded datasets, reusable model construction/analysis,
  bounded simulation scenarios or parameter sweeps, explicit experimental evidence evaluation,
  follow-up question generation, persistence/resumption, knowledge graph ingestion and
  Markdown/JSON report writing (including linked investigation reports).
- CLI: `discover domain`, `graph search|show|neighbors|stats|contradictions|export`,
  `models list|run|from-question`, `workflow question|resume|projects|project` in
  `phy_research.py`/`phy_cli_extra.py`, routed through `phy_discover.py`.
- Tests added in `tests/test_models.py`, `tests/test_project.py`,
  `tests/test_literature_graph.py`, `tests/test_autonomous_discovery.py`, `tests/test_workflow.py`
  (plus `tests/test_workflow_project.py` for the workflow store) covering
  numerical accuracy, dimensional/unsupported checks, persistence, scheduling, interruption and
  resume, retries, task-type extensibility, evidence independence, literature extraction and
  comparison, graph provenance, contradiction/gap/question/ranking behaviour, and mocked
  end-to-end workflows.

### Verified

- `python -m unittest discover -s tests` passes the complete merged suite (existing platform tests
  plus new tests): 160 tests (158 run, 2 existing live dataset tests skipped). Live dataset tests
  pass separately with `PHY_LIVE_TESTS=1`.
- `python -m py_compile ...` passes for all new and modified modules; wheel build via
  `pip wheel . --no-deps --no-build-isolation` succeeds.
- Mocked deterministic workflow tests use synthetic fixtures only and are explicitly separated
  from live literature/dataset checks.

### Limitations

- Literature analysis is rule-based and unreviewed; extracted claims, contradictions and gaps can
  contain false positives/negatives. No full PDF parsing or figure/table interpretation.
- The model library covers a small set of components; no general PDE engine, arbitrary DAEs,
  stochastic differential equations, automated symmetry analysis or symbolic conservation-law
  discovery.
- Automatic competing-hypothesis generation beyond existing investigation candidates is limited;
  simulation sweeps and alternate solvers are bounded and are not independent confirmation.
- Research question discovery and prioritisation are heuristics based on local/retrieved records;
  absence of a retrieved paper is never treated as evidence of novelty.
- No background scheduler or interactive browser-based graph visualisation was added; the CLI
  and JSON/Markdown exports are the interface.
- Two project namespaces coexist in the same SQLite database: the existing
  `ResearchProjectRepository` (`research_projects`/`research_tasks` tables) for the previous
  question-driven project runner, and the new workflow store (`workflow_projects`/
  `workflow_tasks` tables) used by `discover --investigate` and `workflow ...`. Both share the
  database and knowledge graph, but are not yet unified into one project list.

## Optional Aether integration milestone

### Implemented

- Added `phy_aether.py`, a standard-library client for Aether's authenticated local HTTP API.
  The adapter validates a versioned request/response contract, checks Aether 0.2.x and its
  model registry, and delegates only the registered `theory` operation.
- Added explicit request metadata to phy_discover computational tasks, persistent Aether
  execution records, request/result hashing, experiment references, diagnostics, and
  provenance. A completed request is reused; a failed prior attempt is not silently retried.
- Added `integrations aether status|capabilities|recent` and
  `research project delegate-aether` CLI commands. Existing task execution remains unchanged
  unless a request is explicitly attached.
- Kept evidence computational, retained Aether's assumptions and limitations, and left
  held-out validation and project completion decisions to phy_discover.

### Capability boundary

- Aether's theory API is suitable for the current project task model and is reused without
  importing Aether internals or sharing databases.
- Aether also implements GWOSC strain analysis, validation, convergence checks, and follow-up
  operations. They are not routed here because their Aether-owned detector-strain inputs and
  request model are not represented in phy_discover project tasks.
- Aether itself was not changed; its current API provides version, model, queued-task, and
  structured experiment-result endpoints. The API requires the Aether engine to be running
  before delegation.

### Verification

- `python -m unittest discover -s tests -q`: 87 tests passed, 2 skipped.
- Aether `python -m pytest -q`: 61 passed, 5 skipped; Aether's source tree was unchanged.
- Real local end-to-end project-task execution: phy_discover delegated a Schwarzschild theory
  request to Aether 0.2.0 over its authenticated API; Aether persisted experiment
  `EXP-8a8cf7f221` with 6 checks and 1 parameter-study row. phy_discover validated and stored
  the response, output SHA-256, Aether version, and project/task linkage. The task/project
  correctly remained inconclusive because Aether's model checks are not held-out observational
  validation. The execution used temporary local databases and required no external data access.

## Question-driven research project milestone

### Implemented

- Added `phy_project.py`, a separate project and task persistence layer backed by SQLite.
- Added deterministic question analysis, field inference, quantity and unit hints, ambiguities,
  known/unknown information, and bounded subquestion decomposition.
- Added persistent `ResearchProject` and `ResearchTask` models with task dependencies,
  typed completion assertions, attempt/outcome records, retry-ready states, cycle detection,
  atomic task claiming, resume, and project-level reports.
- Added a bounded autonomous project loop that executes research, computational, simulation,
  and experimental tasks through existing repository, arXiv metadata, dataset registry,
  and `run_investigation` interfaces.
- Added `research question` and `research project` CLI operations for create/run, list,
  show, resume, Markdown/JSON reports, dataset discovery, and literature metadata.
- Preserved evidence classes and scientific boundaries: simulation and catalogue/derived data
  never satisfy independent experimental validation.

### Verified

- Focused project tests cover persistence/resume, dependency cycles, task outcomes,
  bounded execution, report schemas, and the question CLI.
- Existing and project test suites are expected to run in the project virtual environment.

### Limitations

- Question analysis is deterministic and heuristic, not an external AI or theorem extractor.
- Literature tasks use local knowledge and arXiv metadata only; full paper review remains manual.
- The experimental task creates a proposed plan and evaluates independence; it does not control
  hardware or claim that a physical experiment was performed.
- Simulations remain an explicit future fallback unless a validated parameterised model and
  recorded assumptions are available.

## Autonomous scientific dataset discovery milestone

### Implemented

- Added `phy_datasets.py`, a separate pluggable dataset discovery layer: `DatasetQuery`,
  `DatasetCandidate`, `DatasetPayload`, `DatasetAdapter`, relevance assessment with explicit
  reasons/warnings/rejections, structural validation, hash-verified raw-byte cache, and a
  `DatasetRegistry` that records provider errors and continues with other providers.
- Implemented two working public adapters with no API key:
  - `usgs-nwis`: searches active USGS NWIS sites by hydrology parameter keywords and state, then
    downloads recent instantaneous values (discharge, gage height, water temperature,
    precipitation). Rows are labelled `observed` and provisional; no per-observation
    uncertainties are supplied; `elapsed_hours` is marked as a derived time index.
  - `nasa-exoplanet-archive`: searches the TAP `pscomppars` table for catalogue period,
    semi-major axis, and stellar mass. Rows are labelled `catalogue`, flagged derived and
    non-independent; they cannot update discovery memory.
- Added `phy-discover datasets providers|search|investigate`. `search` explains candidate
  decisions; `investigate` retrieves the best accepted candidate, validates structure, records
  URL/time/licence/attribution/SHA-256, and runs the investigation workflow.
- Integrated the registry into `research autonomous`: new runs search providers when local CSV
  and URL evidence are unavailable (`--no-discover` disables; `--dataset-cache-dir` sets the
  cache). Selection records candidate decisions, rejections, provider errors, and structural
  validation in task outcomes and Markdown/JSON summaries. Follow-ups exclude the parent
  provider dataset key, URL, and content digest.
- Evidence classes preserved: USGS `observed`, NASA `catalogue`, local/URL CSV
  `user_provided_unclassified`, generated data `simulated`. Downloading a dataset does not set
  independent validation.

### Verified

- `python -m unittest discover -s tests` passes: 66 tests (64 run, 2 live tests skipped unless
  `PHY_LIVE_TESTS=1`). `tests/test_datasets.py` covers registration, RDB and JSON parsing,
  metadata, download hash, cache hits and tampered-cache refetch, unit mismatch rejection,
  relevance ranking/rejection, invalid/incomplete datasets, network failure handling, rate
  limiting, provenance preservation, autonomous discovery selection, follow-up exclusion, and
  the CLI.
- `PHY_LIVE_TESTS=1 python -m unittest tests.test_datasets.DatasetLiveTests` passes both live
  checks on 2027-01-01: USGS RI site search and IV fetch, and NASA TAP fetch (60-row test cap).
- Live CLI checks in a temporary folder on 2027-01-01:
  - `datasets search --question "river discharge and gage height" --field "fluid mechanics"
    --provider usgs-nwis --state RI --limit 2` returned two accepted USGS sites.
  - `datasets investigate --question "relationship between river discharge and gage height"
    --field "fluid mechanics" --provider usgs-nwis --state RI --limit 1` retrieved site
    `01106000` (280 rows, numeric columns `discharge`, `gage_height`, `elapsed_hours`; raw
    content SHA-256 `80b59027f69ab5458f5212fd8305a967e56087505bc3085a564448150e631fec`),
    validated it, wrote reports, and completed an `analysis_complete` investigation. Candidate
    fits were reported as `candidate_requires_literature_review`, not as new physics or
    independent validation.
  - NASA `pscomppars` live fetch returned 1500 rows (SHA-256 prefix `fdbe5ad1a0effc38`); a second
    fetch used the cache with the same hash.
- `python -m py_compile phy_discover.py phy_research.py phy_datasets.py` succeeds.
- Live results are time-dependent and are software retrieval checks, not scientific validation.

### Provider checks that did not become adapters

- NOAA NCEI CDO needs an API token (HTTP 400 without one); not tested with credentials.
- CERN Open Data records API is reachable but metadata responses are very large and files are
  mostly ROOT/JSON/AOD; no small unit-labelled tabular path was verified.
- NIST RMM API is reachable; tested query returned no records and no unit-labelled tabular
  endpoint was verified.
- ESA Gaia TAP returned HTML for the tested query in this environment; not verified.

### Remaining limitations

- USGS discovery is limited to hydrology parameters and a bounded state/site/time window; the
  default state `RI` is a documented placeholder when the question names no US state.
- Relevance scoring is a small transparent heuristic, not semantic search or statistical power.
- NASA generic discovery declares day/AU/solar-mass units and is rejected for SI-unit claims;
  the direct Kepler path remains separate.
- Downloaded observed time series may be strongly autocorrelated; a low held-out error on one
  short series is not independent confirmation.
- No literature claim extraction, no background scheduler, and no automatic URL guessing.

## Independent review follow-up and remote dataset adapter

### Review outcome

- Independent review verdict for commit `0b4546f`: **CONDITIONALLY READY**.
- Confirmed defects fixed in this increment:
  - A failure while selecting evidence aborted the whole autonomous invocation and left the task and
    run marked `running`; selection is now handled per task and recorded as a failed task.
  - Follow-up tasks excluded the parent file-set digest only, so adding a new CSV could make the
    follow-up reuse parent files as new evidence. Selection now excludes parent file paths and
    per-file digests, and the test suite verifies that only the new file is used.
  - Task dequeue was a read-then-write sequence. `claim_autonomous_task` now moves a queued task to
    running atomically and increments attempts only when the claim succeeds.
  - Transient network failures during NASA retrieval were returned as ordinary inconclusive
    reports and were never retried. Network/HTTP failures during URL retrieval and an unavailable
    NASA retrieval now mark the task retryable; resume retries once.
  - Deadline checks were absent while scanning local datasets. The scan now checks the deadline
    and returns the task to the queue when time runs out.
  - Individual investigation Markdown did not show the evidence class, caller-declared provenance,
    independence status, or a simulation warning. These are now printed in every report, and
    `source_label` makes the dataset source line explicit.
  - Report files are written through a temporary file and `os.replace` to avoid partial files.
  - Duplicate CSV headers are now detected from the raw header row before loading.
- Review findings left open as limitations: no broad institutional data-search adapter or full
  literature claim extraction; follow-up generation still uses the report's missing-evidence text
  when no testable question exists; model comparison and experiment ranking remain heuristic.

### Added capability

- `research autonomous --dataset-url URL` (repeatable, HTTPS only, 20 MB limit) retrieves
  user-supplied CSV files, matches headers and units to claim variables, records URL, retrieval
  time, and raw SHA-256, and saves the input snapshot. Content stays labelled
  `user_provided_unclassified`; no URL is guessed or searched.
- Tests added in `tests/test_autonomous.py`: selection failure handling, atomic task claim,
  follow-up parent-file exclusion, mocked remote CSV retrieval and provenance, retry-once remote
  failure behaviour, and evidence-class lines in investigation Markdown.

### Verified

- `python -m unittest discover -s tests` passes: 54 tests on Python 3.12.3 with NumPy 2.6.0.
- `python -m py_compile phy_discover.py phy_research.py` succeeds.
- Remote retrieval is tested with a mocked `urlopen` response only; no live external dataset was
  retrieved in this environment.

## Autonomous research queue milestone

### Implemented

- Completed and integrated the preserved autonomous research draft into
  `research autonomous` (CLI, SQLite persistence, task lifecycle, reports).
- Added durable task records with `task_kind` (`catalog_check` / `follow_up`), attempt counts,
  outcome JSON, and parent investigation links. Schema migration adds the new columns to
  existing databases without dropping data.
- Implemented bounded task lifecycle: queued, running, completed, inconclusive, failed; detailed
  error metadata; recovery of interrupted `running` tasks on resume; one bounded retry for
  transient network/timeout failures; deterministic failures stay failed; completed tasks are
  never rerun.
- Added duplicate-task prevention: new runs skip claims with an active/completed task or three
  failed/inconclusive attempts, and follow-up tasks are unique per claim and parent
  investigation.
- Follow-up queueing now derives one follow-up question per completed catalog check from the
  report's testable question or missing-evidence item (capped by `--max-follow-ups`). Follow-up
  tasks exclude the parent dataset by digest, do not reuse it as new evidence, and never use
  simulations.
- Local dataset discovery is unit-aware and now loads selected unit-header CSVs with plain
  variable names while preserving the original file paths and byte digest in provenance.
  Fixed the draft's `relation_for` static-call bug and list-of-in-memory-dataset handling in
  `run_investigation`.
- Simulation is disabled by default for new autonomous runs (`--simulate` enables it) and is
  always labelled `simulated` with non-independent provenance; simulated data cannot update
  discovery memory.
- Runtime limits are now meaningful: `run_investigation` and `engine.discover` accept a
  cooperative deadline checked between stages and inside the main search loops. Exhaustion
  raises `RuntimeBudgetExhausted`, returns the current task to the queue, and stops the
  invocation with a clear stopping condition.
- Autonomous runs write a Markdown summary, a machine-readable JSON summary, and individual
  investigation Markdown/JSON/SVG reports. Summaries show evidence provenance categories,
  candidate relationships, catalog model comparisons, validation/uncertainty status,
  experiment-plan status, follow-up queue, and limitations.
- Added focused tests in `tests/test_autonomous.py` covering local-data completion and reports,
  missing-evidence honesty, simulation labelling and memory safeguards, restart/resume,
  interrupted-task recovery, transient failure retry, runtime budget enforcement, engine
  deadline cancellation, duplicate prevention, and the CLI end-to-end path.
- Preserved the long-term project direction from the temporary handoff in `README.md` and
  removed `DEVELOPMENT_HANDOFF.md` after extracting its useful information. `phy_discover`
  remains fully independent of Aether.

### Verified

- `python -m unittest discover -s tests` passed: 48 tests on Python 3.12.3 with NumPy 2.6.0 at
  the time of that milestone (now 54 after the review follow-up).
- `python -m py_compile phy_discover.py phy_research.py` succeeds.
- CLI help for `research autonomous` lists the field/question/resume/data/simulation/cycle/
  runtime/output/verbose options.
- Autonomous tests use controlled synthetic fixtures and mocked arXiv failures; they are
  software checks, not experimental evidence. No live external dataset was retrieved in this
  environment.

### Remaining limitations (after this milestone)

- Autonomous local-data matching currently requires unit headers that exactly match the
  catalog claim's declared units. Plain-header CSVs need an explicit `research start --units`
  instead.
- Remote data retrieval for autonomous runs is still limited to the NASA exoplanet source for
  the Kepler claim; broader institutional data adapters remain roadmap work.
- The queue is a single-writer SQLite workflow without a background scheduler. A run must be
  invoked again to resume.
- Model comparison and follow-up ranking remain heuristic; no new physics is claimed.

## Previous research-platform milestone

### Implemented

- Added an offline SQLite catalog of selected physics equations with source links, field,
  variables, units, assumptions, conditions, and versioned claim records.
- Added a versioned JSON knowledge-pack import/export path for source-attributed equations,
  concepts, and sourced concept relationships. Imports validate HTTPS provenance fields, equation
  structure and foreign-key references, retain payload hashes/import metadata, and record claim and
  concept revisions. Imported claims default to unreviewed and do not enter formula-engine
  comparisons until explicitly marked reviewed; that designation remains a caller assertion.
- Added searchable concept records and sourced concept links to investigation background; added
  optional bounded HTTPS JSON retrieval plus offline local-file import/export commands. Content
  and citations are not automatically fact-checked.
- Added optional NASA Exoplanet Archive TAP retrieval and arXiv metadata retrieval. External
  results retain provenance; paper metadata is not treated as a reviewed scientific claim. NASA
  retrieval can explicitly reuse the latest locally saved successful dataset snapshot after a
  network failure, preserving its original retrieval time and source run rather than implying a
  live refresh.
- Connected the existing formula-discovery engine to a reproducible investigation workflow with
  saved datasets/snapshots, source digests, held-out validation, persistent history, and Markdown
  and JSON exports.
- Connected its persistent law/falsification memory to research runs by default, with a
  field-specific local JSON file beside the investigation database; continuation reuses the saved
  memory path, `--no-memory` disables persistence, and explicitly dependent data cannot write
  candidate laws into that memory.
- Added direct held-out checks of compatible catalog equations, cautious model-mismatch questions,
  training-split-only unadjusted residual-association leads for omitted variables, local
  known-equation matching, and specific follow-up questions that name screened variables without
  presenting association as causality or evidence of new physics.
- Added proposed follow-up settings that stay within observed central input ranges, rank competing
  point predictions by relative spread using a disclosed 5% screening threshold, and disclose when
  candidates are not separated. Proposals are unperformed and do not account for measurement
  uncertainty, instrument limits, cost, or safety.
- Added linked continuation from verified input snapshots or unchanged local source files.
- Preserved the existing CLI and added offline knowledge search plus research start, searchable
  history, show, export, and continue commands. Research starts can select response variables,
  persist that choice, and reuse it during continuation.
- Added caller-supplied citation and independence metadata for local datasets; reports preserve it,
  and data explicitly marked as derived produce consistency-only classifications. Experiment
  design is blocked for evidence explicitly marked non-independent to avoid circular proposals.
- Added local per-response 1-sigma input arrays with row validation and alignment to complete-case
  data, saved values/digests for reproducibility and continuation, plus a full-dataset standardized
  residual diagnostic. Explicitly diagnostic-only; it does not affect model fitting, hypothesis
  selection, or acceptance and is not an independent goodness-of-fit test.
- Serialized fitted equation structures in reports and added continuation-time checks of prior
  equations with coefficients held fixed on the new dataset's untouched final holdout. The report
  distinguishes same-dataset reuse, caller-declared independence/dependence, and unestablished
  independence; these checks never refit or promote the prior classification.
- Persist bounded snapshots for supported in-memory and local tabular inputs (up to 10,000 total
  rows), preserving multi-file experiment grouping. Continuations can use these snapshots after
  source files are removed; when the files remain, their original byte digest is still checked.
  Reports explicitly mark inputs whose snapshots were omitted.
- Generate up to three observed-versus-predicted SVG scatter plots from the untouched final holdout.
  The report JSON retains plotted coordinates, Markdown links the charts, and CLI start/continue
  and Markdown export write SVG files beside their reports.
- The pinned CMS dimuon example includes a reproducible descriptive SVG histogram with counts,
  binning, and an explicit caveat that the visualization is not a significance analysis.

### Verified

- The full test suite passes: 39 tests on Python 3.12.3 with NumPy 2.6.0.
- Controlled software fixtures exercise mechanics, electromagnetism, thermodynamics, model
  mismatch reporting, exploratory residual-association leads, noise-only inconclusive outcomes,
  research persistence, provenance-aware memory reuse/commit safeguards, and competing-model
  setting ranking. These are implementation tests, not experimental evidence.
- The NASA client and Kepler path are tested using mocked data only. Catalog-parameter agreement
  is explicitly not called independent validation because semi-major-axis entries may be derived
  from the tested relationship. A controlled offline-cache fixture verifies stale-cache attribution;
  it does not represent actual NASA data.
- The knowledge-pack CLI import/export and round-trip are tested with a source-attributed Ohm's law
  entry. The imported reviewed claim is used as a catalog baseline in a known-equation investigation;
  associated concepts and a cited graph edge appear in the report. An unreviewed imported claim is
  searchable but excluded from established-model comparisons. Local/remote imports enforce the
  versioned JSON shape, HTTPS-only URLs, redirect scheme, byte bounds, payload hashes, and source
  attribution.
- Local uncertainty diagnostics are exercised with missing rows, continuation reuse, malformed
  arrays, and a paired run verifying identical candidate classifications and validation metrics
  with versus without supplied uncertainties; a CLI integration test verifies JSON input and
  report persistence.
- Fixed-equation continuation checks are exercised on separate synthetic samples and a deliberately
  changed force scale, verifying both held-out pass/fail behavior, unchanged coefficients, and
  refusal to call a reused digest independent.
- Multi-file CSV snapshots are exercised by deleting all original experiment files before
  continuation and verifying the saved experiment count and held-out-experiment strategy.
- SVG output is checked as XML and its rendered point count is tested against the final-holdout
  plot data; a CLI integration test verifies the linked SVG artifact is written.
- A live NASA retrieval attempt could not resolve the external endpoint in this environment. No
  actual NASA data or paper metadata were retrieved, and no empirical discovery is claimed.

### Actual-data workflow demonstration (consistency only; not the acceptance demonstration)

- Used the pinned [University of Padua MAPD2021 data mirror](https://github.com/Mmiglio/MAPD2021/tree/df42c4f61b89e358e3033f355a96ca5c02f4838e/datasets/lecture2/dimuon)
  at commit `df42c4f61b89e358e3033f355a96ca5c02f4838e`. Its
  [Lecture 2 notebook](https://github.com/Mmiglio/MAPD2021/blob/df42c4f61b89e358e3033f355a96ca5c02f4838e/notebooks/Lecture2.ipynb)
  identifies the files as a
  subset of CMS 2010 collision data from the CERN Open Data portal and documents the two-muon,
  opposite-charge selection and four-momentum invariant-mass calculation.
- Across `data_0.json` through `data_9.json`, the documented selection yielded 9,887 dimuon
  records from 25,000 event rows. A 0.5 GeV histogram over 70–115 GeV peaked at 90.75 GeV with
  151 events in the peak bin and included 2,115 events in range; the first and last five file
  partitions peaked at 90.75 and 91.75 GeV, respectively. The 80–100 GeV window contained 1,873
  selected events.
- The raw ten-file content digest was
  `03be4e22283c4aafa961269ae8b21e9f2e7c035895fa78d11b9d6088afadf230`.
- Ran `examples/cern_dimuon_investigation.py` through the integrated investigation API, producing
  saved Markdown/JSON reports, an SVG mass histogram, and a reproducible snapshot of 9,887 selected
  events. The transformed dataset digest is
  `39283256ea5a50cc13ded0ff8a0396654efa66a7a8a4e0279cbfce28d5ade440`.
- The sourced invariant-mass equation was dimensionally consistent and had zero held-out
  prediction error, but the report correctly classified it as
  `known_relation_consistency_only`: invariant mass was calculated from the same four-momentum
  inputs, so this is not independent validation. A fitted alternative had 1.573% held-out relative
  error but was only `promising_hypothesis`, not accepted as a discovery. Experiment design is
  blocked and discovery memory is not updated for this non-independent dataset.
- The mirror does not identify a specific CERN record. File partitions are not independent
  experiments; no background fit, detector-systematic analysis, or significance claim was
  performed. The demonstration is not presented as new physics or as completion of the
  independent-data acceptance test.

### Remaining limitations

- The bundled equation catalog is small, manually curated, and not a literature-complete or
  automatically source-verified knowledge graph. arXiv integration retrieves metadata only.
- External knowledge packs are source-attributed but not automatically checked against the cited
  pages; setting a claim to reviewed is an explicit importer assertion. A live NIST endpoint lookup
  could not resolve DNS in this environment, so no additional live NIST content was imported.
- The discovery engine does not yet implement general uncertainty-weighted fitting, arbitrary
  differential-equation discovery, general SINDy, or broad Bayesian model selection.
- Model-comparison and experiment-setting scores are heuristics, not calibrated probabilities,
  power calculations, or evidence that a research gap exists.
- Experiment proposals are not instrument-aware, and no physical experiment has been run.
- Autonomous investigations could initially be started and continued only manually. The
  bounded, restartable queue described in the next milestone now addresses this; a background
  scheduler is still not implemented.
- General reports currently generate only observed-versus-predicted plots for up to three
  candidates; residual distributions, broader visualizations, and PDF output are unavailable.
  The pinned CMS example includes a separate descriptive histogram. Broad real-data benchmarks and the
  requested end-to-end demonstration with traceable, independent experimental evidence remain
  outstanding pending access to suitable data and network retrieval.
