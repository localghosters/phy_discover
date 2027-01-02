# phy_discover

Finds simple, accurate, non-redundant mathematical relationships hidden in measurements,
or runs an agent that designs its own experiments to find them. The discovery engine remains
modular; the numerical runtime dependency is NumPy, while knowledge and research storage use
Python's standard library.

`phy_discover` is an experimental data-analysis tool, not an established-physics knowledge
base or an autonomous scientific authority. A result labelled `NOVEL` has not matched
equations supplied by the caller; it has **not** been checked against the scientific literature.

## Project direction

`phy_discover` is an independent computational-physics research and discovery project. Its
long-term goal is a bounded, scientifically cautious, autonomous computational physics
laboratory that can start from a physics field or question, consult local sourced knowledge and
literature metadata, identify concrete research gaps, locate and retrieve suitable data, generate
and test competing hypotheses, run mathematical analyses and clearly separated simulations,
preserve its work across sessions, and choose justified follow-up investigations with minimal
user intervention. It is intended to cover general physics (mechanics, thermodynamics,
electromagnetism, optics, waves, fluids, quantum, relativity, astrophysics, nuclear, and
materials physics) with an architecture open to more fields. Scientific correctness takes
priority over impressive-sounding autonomy: missing data gives an inconclusive result, and no
result is a confirmed new law without independent evidence and expert review.
`phy_discover` remains a separate project from Aether. Its optional, local-API integration
delegates explicitly requested spacetime theory computations without importing Aether code,
sharing databases, or making Aether a required dependency.

## Autopilot: just run it

```bash
python phy_discover.py            # look in this folder, work everything out, write the files
python phy_discover.py --dir data/ --recursive
python phy_discover.py --watch    # keep running; re-analyse whenever a file appears or changes
python phy_discover.py --practice 12   # self-directed practice (also what it does if there is no data)
```

With no instructions it:

1. **finds the data**: `.csv .tsv .txt .json .npz` in the folder (its own `phy_*` files are ignored);
   unreadable or too-small files are skipped and say why
2. **works out the structure**: several files with the same columns are separate experiments; one file
   with a run/trial/batch/... label column (or a text column with >=2 groups of >=15 rows) is split into
   experiments; index columns, text columns and exact scaled copies of another column are dropped
3. **reads units from headers** such as `g [m/s^2]` or `T (K)` and switches dimensional analysis on
   (relations whose terms have different dimensions are rejected)
4. **picks the accuracy bar itself**: tries 2%, then 5%, then 10%, so noisy data is not silently ignored,
   and on pure noise it still reports nothing
5. **handles variables set once per experiment** (gravity per planet, temperature per run)
6. **discovers, merges equivalent forms, and recalls what it already knew** (memory)
7. **asks for what it needs next**: `phy_next_experiments_*.csv` lists the settings that would best
   separate the surviving hypotheses (set the inputs, measure the sensitive quantity)
8. **practises when there is nothing to analyse**: it invents random hidden laws for itself, tries to
   find them, and records which kinds it can and cannot find in `phy_practice.json`; that self-assessment
   is appended to every report

Files it creates in the folder: `phy_memory.json`, `phy_report.md`, `phy_report.json`,
`phy_next_experiments_*.csv`, `phy_practice.json` (practice only), `phy_benchmark.json` (benchmarks).
`--out-dir` puts them elsewhere; `--no-memory` skips the memory file.

## Install and test

Python 3.10+ and NumPy are required. From a checkout:

```bash
python -m pip install .
phy-discover --help
python -m unittest discover -s tests -v
```

## Use it on specific data (explicit control)

```bash
python phy_discover.py --csv run1.csv run2.csv run3.csv --out report.md   # one file = one experiment
python phy_discover.py --csv all.csv --experiment-col run_id               # or one file, a run column
python phy_discover.py --csv all.csv --outputs T E --dims dims.json        # optional: units / which columns are readings
```

```python
from phy_discover import discover
res = discover("all.csv", experiment="run_id")
print(res.summary())          # plain-English list of relationships
res.save("report.md")         # or report.json
```

Messy CSVs are fine: text columns are ignored, stray `n/a` cells and blank cells are dropped
(and reported), a column counts as numeric if >= 80% of its cells parse.
Give it **several experiments** if you can: a relation must hold with the same constants in every
one, which is the main protection against overfitting. A constant that differs between
experiments is reported as a possible hidden variable.
At least 15 complete numeric rows are required per experiment; complex implicit searches can need
substantially more data than simpler power-law searches.

## Let the agent run your instrument

```bash
python phy_discover.py --lab-template > my_lab.py     # describe knobs + a measure() function
python phy_discover.py --lab my_lab.py --out report.md
```

The agent picks every setting itself, invents new variables when a reading is unexplained,
tests its own hypotheses on measurements 3x outside the explored range, designs the most
informative next measurements, and stops when nothing changes. `explore(knobs, measure)` is the
Python equivalent.

## Memory: it learns between runs

Pass a JSON file and the engine reads it at the start and writes to it at the end.
Nothing it has already worked out is rediscovered.

```python
res = discover("runs.csv", experiment="run_id", memory="phy_memory.json")
res = explore(knobs, measure, memory="phy_memory.json")
```
```
python phy_discover.py --csv runs.csv --experiment-col run_id      # default file: phy_memory.json
python phy_discover.py --memory-show                               # laws, inventions, constants, notes
python phy_discover.py --memory-demo composite                     # same task twice: ~300x faster
```

What it stores and what it does with it:

| Memory | Used for |
|---|---|
| **laws** (with confirmed / failed counts) | re-validated on new data in milliseconds. If every reading is explained by a remembered law that still holds, the whole search is skipped; the agent also stops early once fresh out-of-range measurements confirm them |
| **falsified** hypotheses | never trusted blindly again: a candidate matching one gets a warning and half the interestingness. Cleared automatically if the law later holds on new data |
| **constants** seen in 2+ runs | reused when snapping, so the same constant is reported identically across datasets. Related constants are noted (`b = a^2`, ...) |
| **exponents** seen in 2+ runs | added to the search vocabulary |
| **inventions** (invented variables) | re-adopted after a one-line check instead of searched for again |
| **stage statistics** | an *expensive* stage (>= 1 s/run) that has produced nothing in 8+ runs is only sampled every 5th run. Cheap stages are never skipped (a stage that only fires on certain data looks useless until that data arrives) |
| **notes** and **history** | the engine's own log: what it learned, what failed, lessons, hints about hidden variables |

Safety: a remembered law is never trusted, only re-validated against the new data. If the world
changes it fails validation, is counted against, and is retired after 3 failures (and fixed laws are
re-learned). The file is written atomically; a corrupt file is moved aside and the run continues.
Use `--domain NAME` (or `domain=`) to keep projects that reuse variable names apart, and
`--memory-forget TEXT` / `--memory-reset` to edit or clear it. Memory is matched by variable
**name**, so keep names consistent between runs.

## Sourced knowledge and reproducible investigations

The research workflow adds a local SQLite catalog of established equations, variables and units,
assumptions, conditions, source records, and a linked concept graph. Claim and concept revisions
are recorded locally. Built-in claims are curated; externally imported claims default to
`unreviewed` and are searchable with attribution, but are not used as established-model baselines
until an import explicitly marks them `reviewed`. That field is an importer assertion, not an
automated source verification. The local knowledge base works offline:

```bash
phy-discover knowledge --field "classical mechanics"
phy-discover knowledge kepler
phy-discover knowledge current --field electromagnetism --concepts
phy-discover knowledge --import-json curated-pack.json
phy-discover knowledge --import-url https://example.org/physics-pack.json
phy-discover knowledge --export-json knowledge-backup.json
phy-discover research start \
  --question "Does orbital period follow the two-body Kepler scaling?" \
  --field astrophysics --source nasa-exoplanets --outputs P --out-dir research/
phy-discover research start \
  --question "Analyze a sourced local dataset" --field mechanics \
  --dataset data.csv --units units.json --provenance provenance.json
phy-discover research search newton --field "classical mechanics"
phy-discover research history
phy-discover research show RUN_ID
phy-discover research export RUN_ID --format json --out investigation.json
phy-discover research continue RUN_ID --source nasa-exoplanets
phy-discover research autonomous --field "classical mechanics" --data-dir data/ --out-dir research/
```

### Physics knowledge and constraint checks

The physics knowledge engine extends the existing SQLite knowledge repository with explicit
dimensional and unit checks. It does not treat numerical fit quality as physical validity:

```bash
phy-discover knowledge kepler --check-equations --constraints
phy-discover knowledge "Newton second law" --check-equations --json
phy-discover literature search "Kepler third law exoplanet"
phy-discover literature inspect 2401.00001 --provider arxiv --retrieve-arxiv-source
phy-discover literature search "Kepler third law" --providers crossref openalex --cache-dir phy_literature_cache
```

Constraint reports separate passed checks from checks that could not be performed. They cover
machine-readable relation dimensions, variable unit parsing, assumptions, applicability,
boundary conditions, and limiting cases. `literature inspect --retrieve-arxiv-source` retrieves
open arXiv source where available and extracts `.tex`, `.txt`, or `.md` text and equations. A PDF
that cannot be parsed by the dependency-free extractor is reported as inaccessible or
unextracted, never as a full-paper review. Abstract sentences become traceable abstract claims;
they are not promoted to established results or experimental evidence.

The end-to-end physics knowledge example is:

```bash
python examples/physics_knowledge_demo.py
```

It retrieves the Kepler third-law entry, performs explicit constraint checks, attempts real
literature and NASA provider retrieval, and reports unavailable stages without fabricating
observations or a scientific discovery.

### Scientific inference and autonomous experimentation

The project workflow now records generic parameter fitting, covariance and confidence
information, identifiability, leave-one-out stability, AIC/BIC model comparison,
deterministic cross-validation, normal-approximation posterior summaries, robustness and
discriminating-observation rankings. These are reusable data-driven screens; they do not
turn a numerical fit into proof of a physical law.

```bash
phy-discover research project create --question "How does crystal defect density affect thermal conductivity?"
phy-discover research project question --question "How does voltage depend on current and resistance?" \
  --dataset ohm.csv --units ohm_units.json --provenance provenance.json --no-discover
phy-discover research project inference PROJECT_ID --db phy_research.sqlite3 --json
```

Inference records are persisted in SQLite, attached to project tasks and included in
Markdown/JSON reports. Unknown independence, correlated uncertainty, unavailable covariance
and simulated or computational evidence remain explicitly unknown or non-independent.

The integrated demonstration exercises unfamiliar questions and a live provider probe:

```bash
python examples/autonomous_inference_demo.py
```

The two synthetic demonstrations cover voltage/current/resistance fitting and
defect-density/thermal-conductivity model comparison. The USGS provider stage attempts real
catalog access and reports network or candidate-availability limitations without substituting
synthetic data for observations.

### Autonomous research runs

`research autonomous` creates or resumes a persistent SQLite-backed queue of investigations
based on reviewed, machine-readable local knowledge claims. Each task selects evidence in this
order: unit-compatible local CSV files (headers such as `F [N],m [kg],a [m/s^2]`), HTTPS CSV URLs
given with `--dataset-url` (repeatable; headers must match the claim variables and units), the
supported NASA exoplanet source for the Kepler claim, and — only when `--simulate` is given — a
clearly labelled simulation generated from the catalog equation itself. Simulation is **off by
default**. A lack of usable data produces an honest inconclusive investigation. Downloaded CSV
content is treated as user-provided unclassified evidence with its URL, retrieval time, and raw
SHA-256 digest; the tool does not search for or guess dataset URLs by itself.

```bash
phy-discover research autonomous --field classical mechanics --data-dir data/ --recursive \
  --max-cycles 5 --runtime-seconds 300 --out-dir research/ --verbose
phy-discover research autonomous --resume RUN_ID --data-dir new-data/ --max-cycles 5
phy-discover research autonomous --field electromagnetism --simulate --max-cycles 2
```

Each invocation runs at most `--max-cycles` tasks within `--runtime-seconds`. The runtime limit
is cooperative: it is checked between stages and inside the discovery search loops, and an
interrupted task returns to the queue instead of saving a partial report. Task states are
`queued`, `running`, `completed`, `inconclusive`, and `failed`; errors and attempts are stored.
On resume, interrupted `running` tasks are recovered, transient network/timeout failures are
retried once, deterministic failures stay failed, and completed tasks are never rerun. A new
run skips claims that already have an active or completed task, or three failed/inconclusive
attempts, to prevent duplicate work.

When an investigation finishes, its report's testable question or missing-evidence item is
queued as a follow-up task (capped by `--max-follow-ups`). Follow-up tasks need new
unit-compatible evidence; they exclude the parent dataset files, digests, and URL and never use
simulations, so parent files are not reused when more files are added. Tasks are claimed
atomically in SQLite, and a failure while selecting evidence is recorded on that task instead
of aborting the whole invocation. Transient network/timeout failures are retried once on resume,
including a network failure while retrieving a dataset URL or the NASA catalog.
Every run writes a Markdown and JSON summary plus the individual investigation Markdown, JSON,
and SVG files. The summary and each investigation report distinguish observed, published,
catalogue, simulated, and unclassified evidence, and show source provenance and raw digests.
Reports state model comparisons, held-out errors, dimensions, uncertainty diagnostics,
experiment-plan status, and limitations. These autonomous runs are
software workflows: they do not establish new physics, and simulated results remain labelled
software checks.

New runs also search the registered dataset discovery providers when local CSV and URL evidence
are not available (`--no-discover` disables this; `--dataset-cache-dir` sets the download cache).
Downloaded datasets are cached with a hash-verified content file, and the summary lists candidate
decisions, rejection reasons, and provider errors. Follow-ups exclude the parent provider dataset
key, URL, and content digest, so the same dataset is not reused as new evidence.

### Question-driven research projects

The project workflow adds a persistent task graph to the existing investigation system:

```bash
phy-discover research question \
  --question "Investigate the relationship between river discharge and gage height" \
  --field "fluid mechanics" --discover --out-dir research/

phy-discover research question --resume PROJECT_ID \
  --max-cycles 5 --runtime-seconds 300 --out-dir research/

phy-discover research project list --db phy_research.sqlite3
phy-discover research project show PROJECT_ID --format json --out project.json
phy-discover research project resume PROJECT_ID --max-cycles 5
```

Projects are stored in SQLite and contain a structured question analysis, five typed task
families (`research`, `computational`, `validation`, `simulation`, and `experimental`), dependency edges,
completion assertions, attempts, outcomes, sources, evidence, and conclusion status. The
autonomous loop is bounded by cycles and runtime, recovers interrupted tasks, blocks dependent
tasks when evidence fails, and writes versioned Markdown and JSON reports.

After a computational task persists serialized hypotheses, the project loop schedules a bounded
falsification task. When dataset discovery is enabled, it searches for a structurally valid
candidate distinct from the development source, checks for exact row overlap when comparable
fingerprints exist, and evaluates saved equations without refitting. Provider provenance,
contradictory outcomes, unavailable variables, and dataset-search failures are recorded in the
project report. Non-overlap alone does not establish independence; evidence without explicit,
traceable independent-source provenance remains unknown and cannot count as confirmation. When
no suitable dataset is available, the task remains inconclusive and identifies the missing
evidence rather than treating the project as validated. Transient provider failures can be
retried when the project is resumed.

### Literature metadata discovery

The knowledge command can retrieve metadata or abstracts from arXiv, Crossref, and OpenAlex:

```bash
phy-discover knowledge "river discharge gage height" \
  --providers arxiv crossref openalex
```

These providers return citation metadata and, where supplied, abstracts. The reports clearly
mark all returned records as unreviewed and metadata-only: retrieving metadata is not a full
paper review or extraction of scientific claims. Provider failures are reported separately and
do not fabricate missing sources.

### Reproducible mock end-to-end example

The repository includes a deterministic USGS-shaped demonstration that exercises question
analysis, task persistence, literature metadata boundaries, competing-hypothesis analysis,
evidence synthesis, and Markdown/JSON reporting without network access:

```bash
python examples/river_project_demo.py
```

The fixture is mock data, not a USGS observation or independent experimental confirmation.

The research task searches local sourced knowledge and optional arXiv metadata. arXiv metadata
is recorded as unreviewed metadata only, not a reviewed scientific conclusion. The
computational task reuses the existing dataset registry and discovery engine. The simulation
task labels generated evidence explicitly and never converts it to experimental evidence. The
experimental task produces a proposed measurement plan and records independence gaps; it does
not claim to have performed an experiment.

Project reports distinguish candidate equations, catalogue/observed data, simulations,
proposed experiments, independent evidence, limitations, and the next useful investigation.
An inconclusive project or blocked task is a valid result.

#### Independent validation and evidence synthesis

Project evidence is retained in an append-only SQLite ledger and linked to the unchanged
hypothesis equation. Initial candidate-search data are recorded as development evidence, not as
independent support. An unsuccessful local knowledge or metadata search is recorded as an explicit
source-coverage gap; it is not evidence that relevant literature does not exist and does not block
analysis of a user-supplied dataset. To test saved equations on a new local dataset, first create a
provenance JSON file with a truthful source citation and evidence class:

```json
{
  "citation": "<dataset title and source organization>",
  "url": "<original HTTPS dataset URL>",
  "data_kind": "observed",
  "independent_validation": true,
  "independence_reason": "<documented basis for separate observations>",
  "dataset_id": "<source dataset identifier>"
}
```

Omit `independent_validation` when its basis is unknown; `false` explicitly marks dependent
evidence. The validator also compares dataset hashes, source identity, optional `observation_ids`,
and canonical row fingerprints. Matching identities or observations are not independent.
Unknown lineage or incomplete overlap evidence stays unknown and cannot support a conclusion.
The caller's independence assertion is provenance metadata, not an automated certification.

Run fixed-coefficient validation without fitting or selecting new models on the validation data:

```bash
phy-discover research project validate PROJECT_ID \
  --dataset independent.csv --units units.json --provenance provenance.json \
  --db phy_research.sqlite3 --out-dir research/
```

If the development run found only a curated catalog equation and no new candidate, that saved
fixed equation is still eligible for held-out evaluation. Its origin remains identified as a
known model; a passing check is not promoted to a new discovery.

Use `--uncertainties uncertainties.json` to record response-variable 1-sigma arrays aligned with
the CSV rows. The uncertainty calculation is a diagnostic only; it does not change fit acceptance
or establish statistical significance. The validation run and each hypothesis result are
recoverable from the project database and appear in both report formats.

Synthesis reports `supported`, `partially_supported`, `contradicted`, `inconclusive`,
`insufficient_independent_evidence`, or `not_testable`. A supported status requires two or more
distinct independent observed/experimental datasets; a single supporting dataset is partial
support. Contradictions are retained and can make the overall conclusion inconclusive. The
threshold is a prediction-error screen, not a significance test or calibrated confidence score.
Independence here means documented source/observation non-overlap; it does not prove statistical
independence. Computational, catalogue, simulated, and Aether results do not qualify as
independent observational/experimental support. Even a supported synthesis is not a discovery
claim or a new physical law.

The pinned CMS example below exercises question → known fixed prediction → untouched file
partition → persistent validation → synthesis using locally downloaded public CMS 2010 dimuon
records distributed with the University of Padua MAPD2021 course materials:

```bash
python examples/cern_dimuon_project_validation.py \
  data_0.json data_1.json --db cms-project.sqlite3 --out-dir cms-project-report/
```

Both files must be `data_*.json` records from the same pinned source revision (not `mc_*.json`).
The example deliberately concludes **insufficient independent evidence**: the tested invariant
mass squared is algebraically derived from the same four-momentum values, and the two files are
partitions of one dataset. It demonstrates the system refusing to overstate an exact consistency
check as independent experimental support.

### Optional Aether computational integration

The optional adapter reuses Aether's existing authenticated local API for its registered
static, spherically symmetric spacetime theory models. It delegates the `theory` operation
(Aether's model checks and parameter studies) only when a computational task is explicitly
configured. Aether also implements GWOSC strain analysis and candidate validation, but those
operations need detector-strain files already registered in Aether; phy_discover does not
copy datasets or route those operations.

The adapter contract is `phy-discover-aether/v1` (the request/response field
`protocol_version` is `"1"`). For example, the adapter normalizes a task to:

```json
{
  "protocol_version": "1",
  "request_id": "stable-sha256",
  "source": "phy_discover",
  "operation": "theory",
  "question": "Study Schwarzschild spacetime parameter predictions",
  "inputs": {"model": "schwarzschild", "values": [0.0]},
  "parameters": {"rerun": false},
  "constraints": {},
  "provenance": {"project_id": "project-id", "task_id": "task-id"}
}
```

phy_discover maps that envelope to Aether's existing local API (`GET /api/status`,
`GET /api/models`, `POST /api/tasks` with `kind: theory`, then `GET /api/experiments`).
The normalized response includes protocol and provider versions, the same request ID,
persisted experiment reference, structured results, diagnostics, assumptions/limitations,
and provenance. The request ID and source project/task IDs are persisted by phy_discover;
the existing Aether API does not accept or persist this v1 envelope. This adapter currently
supports Aether `0.2.x`; a provider API/schema change requires an explicit compatibility update.

phy_discover has no Aether package dependency. Install and initialize Aether separately, then
start its API and engine using a dedicated Aether home. For a manually managed home, keep
autonomous archive scanning and literature lookup disabled unless desired:

```bash
python -m pip install aether-research
aether --home aether-home init
# In aether-home/config.toml set autonomous = false and literature = false if appropriate.
aether --home aether-home serve
# In a second terminal:
aether --home aether-home start
```

Point phy_discover at that API and token file:

```bash
export PHY_DISCOVER_AETHER_HOME="$PWD/aether-home"
phy-discover integrations aether status
phy-discover integrations aether capabilities
phy-discover integrations aether recent --db phy_research.sqlite3
```

The API defaults to `http://127.0.0.1:8765`; override it with
`PHY_DISCOVER_AETHER_URL` (remote endpoints must use HTTPS). The token defaults to
`<PHY_DISCOVER_AETHER_HOME>/data/api.token`; `PHY_DISCOVER_AETHER_TOKEN_FILE` overrides it.
Set `PHY_DISCOVER_AETHER_ENABLED=false` to disable the adapter. Missing tokens, an offline
API/engine, an unsupported Aether version, malformed results, and timeouts are reported
explicitly. An Aether-dependent task fails with a recorded reason; other project tasks keep
using phy_discover's existing engines.

Attach a request only to a queued computational task, using a model shown by
`integrations aether capabilities`, then resume the project:

```bash
phy-discover research project create \
  --question "Study Schwarzschild spacetime parameter predictions" \
  --field relativity --db phy_research.sqlite3
phy-discover research project show PROJECT_ID --format json --db phy_research.sqlite3
phy-discover research project delegate-aether PROJECT_ID TASK_ID \
  --model schwarzschild --values 0
phy-discover research project resume PROJECT_ID --db phy_research.sqlite3
```

Each request is recorded in phy_discover with its project/task IDs, stable request ID,
operation, Aether version, execution status, Aether experiment reference, diagnostics,
completion time, and SHA-256 of structured outputs. Aether retains its own full experiment
and data. Aether model checks remain computational evidence; they do not count as held-out
observational validation or independent experimental confirmation. phy_discover evaluates
the task's own assertions and may leave the task inconclusive until the required validation
exists. Repeated completed requests reuse the saved result rather than creating duplicate
experiments. To explicitly repeat a provider experiment after a previous result, reattach the
request with `--rerun`; this creates a distinct request ID and passes Aether's own explicit
rerun option. Ordinary retries never request a provider rerun.

### Dataset discovery

The `datasets` commands implement a pluggable dataset discovery layer in `phy_datasets.py`.
Provider-specific code is kept in adapters; the central workflow uses only the registry.

```bash
phy-discover datasets providers
phy-discover datasets search \
  --question "relationship between river discharge and gage height" \
  --field "fluid mechanics" --provider usgs-nwis --state RI --limit 3
phy-discover datasets investigate \
  --question "relationship between river discharge and gage height" \
  --field "fluid mechanics" --provider usgs-nwis --state RI --limit 1 \
  --cache-dir dataset-cache/ --db phy_research.sqlite3 --out-dir research/
phy-discover datasets search \
  --question "exoplanet orbital period semi-major axis stellar mass" \
  --field astrophysics --provider nasa-exoplanet-archive --json
```

`search` returns candidates with an explicit decision, a visible heuristic score, matched topic
terms, variable/unit matches, quality notes, warnings, and missing requirements. `investigate`
retrieves the best accepted candidate, validates its structure (row count, numeric columns,
column lengths, declared units), records provenance and SHA-256, then runs the normal
investigation workflow and writes Markdown/JSON/SVG reports. No dataset is selected when every
candidate is rejected; no simulated data is substituted for missing real evidence.

Built-in providers (all use public HTTPS endpoints, need no API key, and are rate limited):

| Provider ID | Source | What is retrieved | Evidence class | Licence / attribution |
|---|---|---|---|---|
| `usgs-nwis` | USGS Water Services / NWIS | Active monitoring sites and recent instantaneous values (discharge, gage height, water temperature, precipitation) | `observed` (provisional) | USGS public domain; citation requested |
| `nasa-exoplanet-archive` | NASA Exoplanet Archive TAP (`pscomppars`) | Catalogue period, semi-major axis, stellar mass | `catalogue` (non-independent, some values derived) | NASA public data; cite NASA Exoplanet Archive |

USGS search needs a physical keyword such as `discharge`, `streamflow`, `gage height`,
`water level`, `water temperature`, `precipitation`, or `rainfall`. If the question names no US
state, the adapter uses Rhode Island (`RI`) as a documented bounded default so a live search does
not request every site. Only one site and the most recent `P3D` period are fetched. Instantaneous
values are provisional and carry no per-observation uncertainties; `elapsed_hours` is a derived
time index, not a measurement. Time series can be strongly autocorrelated, so a fit with a small
held-out error on one short series is not independent validation.

NASA candidates declare `day`, `AU`, and `solar mass` units. They are rejected by variable/unit
matching when a claim requires SI units, and catalogue rows are marked non-independent and cannot
update discovery memory or design experiments. The existing direct `nasa-exoplanets` Kepler path
is unchanged.

Relevance assessment is deliberately modest: topic-term overlap, field match, exact variable
name and unit compatibility, stated reliability, uncertainty availability, time coverage, spatial
coverage, and warnings for catalogue or derived content. Scores are heuristics, not calibrated
probabilities; an accepted candidate still fails if the downloaded dataset fails structural
validation. Why a candidate was selected or rejected is stored in the report JSON and shown in
the Markdown summary.

Evidence classes remain strict: downloaded USGS rows are `observed` (provisional), NASA rows are
`catalogue`, user-supplied URL/local CSVs stay `user_provided_unclassified`, and generated data
is `simulated`. A downloaded dataset is never labelled independently validated only because it
was downloaded. Raw response bytes are cached beside their URL, retrieval time, licence,
attribution, and SHA-256; cache hits are hash-verified and a tampered cache entry is refetched.

API status of other providers checked for this milestone:

- **NOAA NCEI CDO API**: documented, but requests without a token return HTTP 400; it requires a
  free API token. No adapter is included until token configuration and provider-specific rate
  limits can be tested.
- **CERN Open Data**: the records API is reachable, but a three-record metadata response was about
  7.9 MB and record files are mostly ROOT/JSON/AOD formats rather than small unit-labelled tables.
  Not integrated as a generic tabular adapter; the pinned dimuon example remains the supported
  CERN path.
- **NIST**: the RMM records API is reachable, but the tested query returned no records and the
  service is a general publication/data catalogue without a verified unit-labelled tabular
  endpoint. Not integrated.
- **ESA**: the public Gaia TAP endpoint returned an HTML page instead of CSV for the tested query
  in this environment; not verified or integrated.

To add a provider, subclass `DatasetAdapter` in `phy_datasets.py`, implement `search`,
`download`, and `parse`, then register an instance in `default_registry()`. Return a
`DatasetCandidate` with honest measurement type, variables and units, licence, attribution, and
metadata; return a `DatasetPayload` with parsed columns, units, raw bytes, SHA-256, and
limitations. Search failures should raise `DatasetSourceError` (the registry records them per
provider and continues with other providers). No new third-party dependency is required; the
layer uses the standard library and NumPy.

Knowledge imports use the versioned `phy-discover-knowledge/v1` JSON format and require source
records with HTTPS URLs, organization, source type, and attribution metadata. Claims contain a
field, equation, variable meanings/units, assumptions, applicability conditions, source ID, and
optionally a machine-readable relation compatible with the discovery engine. Concepts can be
linked by sourced relation records. The importer validates structure and referential integrity,
records payload hashes and import times, and maintains claim/concept revisions; it does not fetch
or certify citations inside a local file. `--import-url` is optional, HTTPS-only and size-limited.
Imported source content is not treated as independently reviewed simply because the URL is
reachable. Consult the exported local knowledge JSON as a portable offline backup.

An import document has this shape (omit `review_status` to keep a claim out of model matching until
it is reviewed):

```json
{
  "schema": "phy-discover-knowledge/v1",
  "sources": [{
    "id": "openstax-ohm-law",
    "title": "OpenStax University Physics Volume 2, Ohm's Law",
    "url": "https://openstax.org/books/university-physics-volume-2/pages/10-2-ohms-law",
    "organization": "OpenStax",
    "type": "textbook",
    "metadata": {"edition": "web"}
  }],
  "claims": [{
    "id": "ohms-law-custom-pack",
    "field": "electromagnetism",
    "title": "Ohm's law",
    "equation": "V = I R",
    "variables": {
      "V": {"meaning": "potential difference", "unit": "V"},
      "I": {"meaning": "electric current", "unit": "A"},
      "R": {"meaning": "resistance", "unit": "ohm"}
    },
    "assumptions": ["ohmic component"],
    "conditions": "Under the conditions where the component is ohmic.",
    "relation": {"lhs": {"V": 1}, "rhs": [{"coefficient": 1, "powers": {"I": 1, "R": 1}}]},
    "source_id": "openstax-ohm-law",
    "review_status": "reviewed"
  }],
  "concepts": [{
    "id": "electric-current",
    "field": "electromagnetism",
    "title": "Electric current",
    "description": "Rate of charge transport.",
    "metadata": {"symbol": "I", "unit": "A"},
    "source_id": "openstax-ohm-law"
  }],
  "concept_relations": []
}
```

`review_status: "reviewed"` is your assertion that the claim was checked against its cited source;
the importer does not verify that assertion or extract claims from an unstructured webpage or
paper.

Research reports generate up to three observed-versus-predicted SVG scatter plots from the final
holdout, with the equality line shown for reference. Candidate coefficients are not refit on the
plotted points. The report JSON retains the plotted coordinates, and the CLI writes SVG files beside
the Markdown report. Exporting Markdown to a file also writes its referenced SVGs beside it:

```bash
phy-discover research export RUN_ID --format md --out investigation.md
```

The optional NASA Exoplanet Archive integration retrieves catalogued period, semi-major-axis,
and stellar-mass columns through its public TAP endpoint. `--arxiv-query QUERY` optionally
retrieves arXiv metadata; it does not read or interpret paper claims. Network failures are
recorded; if a prior successful NASA run has a saved input snapshot, that cached dataset can be
used as an explicitly labelled fallback. Its original retrieval time and source run are preserved,
and reports state that no live refresh occurred. Without a usable cache, the result stays
inconclusive. For local data, pass `--dataset data.csv` and, when known,
`--units units.json` (a JSON map from column name to unit, e.g.
`{"F":"N","m":"kg","a":"m/s^2"}`). Catalog matching is enabled only for documented variable
names and matching declared units; otherwise the catalog is context, not a match oracle.
For local datasets, `--outputs V` limits discovery to a measured response variable; choices are
stored in the run configuration and reused when continuing the investigation. The NASA source
currently models period `P` only.
An optional `--provenance provenance.json` records a source citation, URL, and an
`independent_validation` boolean. If the tested output was calculated from the tested inputs, set
it to `false` and include an `independence_reason`; matching an equation is then reported as a
consistency check rather than independent validation. This metadata is retained by continuation,
and experiment design is blocked when the tested data are explicitly marked non-independent.
Local datasets may also provide a JSON map of response-variable names to 1-sigma uncertainty
arrays using `--uncertainties uncertainties.json`. Each array must have one positive finite value
per original input row (or `null` for a missing uncertainty); arrays are aligned to the same
complete-case rows used by the discovery engine. For example, `{"F":[0.1,0.1,0.2]}`. The report
shows full-dataset standardized residual summaries, and continuation reuses the saved array.
These are diagnostic-only: they do not weight fits or change hypothesis acceptance, do not account
for predictor uncertainty or covariance, and are not independent validation or calibrated
goodness-of-fit probabilities.
The exoplanet catalog is only a consistency check: semi-major-axis values may themselves be
derived from period and stellar mass using Kepler's law, so this source cannot independently
validate a Kepler relationship. Available asymmetric catalog uncertainties are retained and used
for an explicitly non-decisive first-order residual diagnostic; they are not yet used to weight
fitting or accept/reject hypotheses.

Each investigation records its configuration, dataset digest and provenance, sourced background,
candidate classifications, train/validation/final-holdout metrics, limitations, and proposed
follow-up settings in `phy_research.sqlite3` and exports Markdown and JSON. Supported tabular
inputs up to 10,000 total rows are snapshotted with their experiment grouping; larger or unsupported
inputs are marked as unsnapshotted. `research history` and `research export` work offline. Proposed
settings are explicitly not measurements. `research continue RUN_ID` resumes from a saved snapshot
when available, including after its original files have been removed. If no snapshot was saved,
local file inputs can be reused only while their recorded byte digest still matches. Otherwise,
supply a new dataset or source explicitly. Continued runs are linked to their parent in research
history.
When explicitly given new evidence, continuation also evaluates each serialized prior equation with
its original coefficients unchanged against the new run's final holdout. The report shows the
equation, held-out error, dimensional status, and whether the caller declared independent evidence.
A matching parent digest is marked non-independent, even if caller metadata says otherwise; a
different digest alone does not establish independence. The software never upgrades the prior
finding to a confirmed law based on this screen.
Unless `--memory` is supplied, the formula engine keeps a field-specific memory JSON file beside
the research database and reuses it on continuation; `--memory` overrides that path. Runs marked
non-independent do not write candidate laws into this memory, preventing derived-data fits from
polluting later investigations. Use `--no-memory` to disable persistence for a run and its
continuations. An in-memory SQLite database does not create an automatic memory file.
When no data can be obtained, the result is **inconclusive** and names the missing evidence;
it does not report a research gap or fabricate findings.

The follow-up designer proposes settings only within the observed 10th–90th percentile range,
then ranks them by relative spread between competing models' point predictions. It reports when
screened models do not separate by at least 5%; the score is not a statistical power calculation and
does not account for measurement uncertainty, instrument limits, cost, or safety. Review settings
before performing an experiment, and treat every proposal as unperformed until measured.

The bundled catalog is intentionally small, and a match against it is not a literature search.
External references are pointers for researchers to review, not automatically verified claims.
The gap screen tests sourced catalog models directly on the same held-out observations. A failed
known model produces a testable follow-up question, not a claim of new physics. A candidate is
called a possible model discrepancy only when it clears the holdout threshold and substantially
improves held-out error over a matching catalogued model; otherwise it explicitly requires more
evidence or literature review. These thresholds are heuristic, not calibrated probabilities or
proof of a scientific gap.
For failed catalog models, the report also screens training-split residuals for unadjusted rank
association with variables omitted from that equation. These are exploratory leads without
significance correction or causal interpretation and should be tested under controlled, independent
conditions.
The NASA integration uses catalog parameters rather than raw measurements, performs only a
first-order uncertainty diagnostic (not uncertainty-weighted fitting or acceptance), and uses a
documented negligible-companion-mass approximation.
The research pipeline cannot establish causality or a new law of physics. See
[`DEVELOPMENT_LOG.md`](DEVELOPMENT_LOG.md) for implemented scope and remaining limitations.

### Reproducible particle-physics example

The checkout includes a source-specific example for the pinned [MAPD2021 dimuon data mirror](https://github.com/Mmiglio/MAPD2021/tree/df42c4f61b89e358e3033f355a96ca5c02f4838e/datasets/lecture2/dimuon).
The linked [course notebook](https://github.com/Mmiglio/MAPD2021/blob/df42c4f61b89e358e3033f355a96ca5c02f4838e/notebooks/Lecture2.ipynb)
identifies it as a subset of CMS 2010 CERN Open Data and documents the event selection.
After downloading one or more `data_*.json` files from that pinned revision, run:

```bash
python -m examples.cern_dimuon_investigation data_0.json data_1.json
```

The example preserves raw-file hashes and selection/provenance metadata, then runs the research
workflow on four-momentum components and the calculated invariant mass squared. Because the mass
is derived from those same components, the result is deliberately classified as a consistency
check, not independent validation or a new discovery. The mirror does not identify a specific CERN
record; this example is not a substitute for a full detector/systematics analysis. It writes an SVG
invariant-mass histogram beside the Markdown and JSON reports; the plotted peak is descriptive and
is not a background-subtracted significance result.

## Autonomous discovery, knowledge graph and modelling engine

`phy_discover` now also provides an integrated question-discovery workflow and a reusable
computational physics modelling engine. All new state is stored in the same SQLite database
(`--db`, default `phy_research.sqlite3`); the knowledge graph is additive and does not replace
the existing equation catalogue.

### Explore a domain and start an investigation

```bash
# Offline exploration of the local curated catalogue and knowledge graph
python phy_discover.py discover domain --field thermodynamics --out-dir out

# Live arXiv metadata + accessible HTML full-text extraction, then graph/gaps/questions
python phy_discover.py discover domain --field thermodynamics --query "thermal conductivity temperature" \
  --live --max-papers 2 --out-dir out

# Start the complete workflow from the top-ranked generated question (optional: --question-id QID)
python phy_discover.py discover domain --field thermodynamics --investigate --out-dir out

# Investigate a supplied question through research -> computational -> simulation -> experimental
python phy_discover.py workflow question \
  --question "Does a mass on a spring obey simple harmonic motion with m=1 k=4 x0=1 v0=0?" \
  --field "classical mechanics" --out-dir out

# Supply qualifying independent observed/published evidence later and resume the project
python phy_discover.py workflow resume PROJECT_ID --new-evidence evidence.json --out-dir out
python phy_discover.py workflow projects
python phy_discover.py workflow project PROJECT_ID --format md
```

A generated exploration report includes retrieved literature records, automatically extracted
claims, candidate contradictions, research gaps, structured research questions, transparent
prioritisation factors and cross-domain mathematical similarities. Gaps and questions are
candidates derived from incomplete retrieval and are never labelled novel discoveries.

### Knowledge graph and models

```bash
python phy_discover.py graph stats
python phy_discover.py graph search thermal --field thermodynamics
python phy_discover.py graph show PAPER_OR_CLAIM_NODE_ID       # neighbours, provenance, explanations
python phy_discover.py graph contradictions --field thermodynamics
python phy_discover.py graph export out/graph.json

python phy_discover.py models list
python phy_discover.py models run mechanics.harmonic_oscillator --param m=1 --param k=4 --param x0=1 --param v0=0
python phy_discover.py models from-question "RC circuit charging with R=1000 C=1e-6 V0=5" --field electromagnetism
```

Supported reusable model components: classical mechanics (harmonic/damped/coupled oscillators,
projectile, pendulum, Kepler orbit), electromagnetism (RC/RLC circuits), thermodynamics (Newton
cooling, 1D heat diffusion), waves and optics (1D wave equation, single-slit diffraction),
relativity (Lorentz transform, relativistic energy), quantum mechanics (infinite square well,
harmonic oscillator) and a BVP validation model. The symbolic layer supports parsing,
simplification, differentiation, substitution, linear/power-law isolation, dimensional checks and
NumPy compilation. Unsupported functions return an explicit `unsupported` status. The library is
intentionally limited and does not claim complete coverage of any physics domain.

### Scientific boundaries

- Paper metadata, abstract-only analysis and accessible full-text extraction are kept distinct;
  inaccessible PDFs/HTML are never treated as read. Extracted claims are labelled
  `automatically_extracted` and require source review.
- Computational and simulation outputs are labelled `simulated`; running a second solver or a
  parameter sweep is robustness checking, not independent experimental confirmation.
- Downloaded public datasets are labelled `observed` or `catalogue` as appropriate, but are not
  automatically independent of the tested relationship. Sending computational or simulation
  evidence never completes the experimental task; it remains blocked until independent observed
  or published evidence with provenance is explicitly supplied.
- Cross-domain links are classified as `mathematical_similarity`, not physical equivalence.
- Priority scores are transparent relative heuristics for the current candidate set, not an
  objective measure of scientific importance.

## What it can find

| Family | Example |
|---|---|
| power laws, invariants, dimensionless groups | `E = 19.75*amp^2*m/T^2` |
| sums / ratios / logs (sparse implicit laws) | `Y*(z+2) = x*y`, `E = 1.7*x*y + 2*z` |
| exponential, Arrhenius, Gaussian | `R = 30000*c^2*exp(-2500/T)` |
| periodic and damped oscillation (sin/cos, any phase, optional `exp(-k*x)` envelope, plus other terms) | `Q = 10 + 2*z + 3.06*sin(1.3*x) + 2.58*cos(1.3*x)` and it reports amplitude 4.002, period 4.833, phase 0.7005 |
| chained laws | `heat = 2 + 0.3*rate*stirring^0.5` |
| laws of an invented variable | `Y = 2.2*u^1.5 + 4*u`, `u := x*y/z^2` |
| per-experiment hidden factors | different gravity on each planet |

Constants are learned from data (`2.7498 +- 0.0003 -> 2.75`) and tagged learned / grammar / fitted.
Equivalent forms (`A=BC`, `A/B=C`, `A-BC=0`) collapse into one entry; relations implied by
others are marked DERIVED. Each result gets accuracy, simplicity, generality, robustness and
novelty scores.

## Benchmarks

```bash
python phy_discover.py --challenge all          # 12 hidden-law challenges + latent variable (~16 s)
python phy_discover.py --mode data --challenge all
```

## Limits (read before trusting a result)

* **Autopilot heuristics can guess wrong.** Experiment-label detection needs a name hint (run, trial,
  batch, ...) for numeric columns, or a text column; unit parsing knows common SI symbols only; proposals
  are only made for explicit laws. Everything it decided is printed (`[auto]`) and written to the report, so
  check it.
* **Practice measures itself, not nature.** The random worlds are written by this program from the law
  families it already searches, so the self-assessment is an honest check on those families and says
  nothing about laws outside them.
* **Validation protocol:** with at least three experiments, one complete experiment is reserved as
  the final holdout; candidates are selected using only training and validation observations. With
  one or two experiments, held-out rows from each experiment are used instead, so generalization to
  a separate experiment has not been tested. The final-holdout error is reported but does not select
  or accept a candidate.
* Missing or non-finite observations are handled by complete-case row removal and reported in the
  result notes. Finite unusual observations are retained in evaluation and candidate reports include
  a robust-MAD residual-outlier count; robust fitting may still trim residual outliers internally.
  Supplied local response uncertainties are included in a diagnostic-only report, but they are not
  yet used to weight fits.
* A good fit, including one that passes the final holdout, is only a candidate relationship. The
  engine does not establish causality, check external literature, or confirm a new law of physics.
  Its built-in challenges and practice use simulated data generated by this project, not experimental
  evidence.

* Search vocabulary: powers, products, ratios, logs, exp of a power, (damped) sin/cos of a single
  input (additively combined with other terms). Not an amplitude that depends on another variable
  (`z*sin(w*x)`), saturation curves, or arbitrary functions.
* An approximate law that only just passes the accuracy bar is re-examined: if the engine can find a
  relation for the same variable that is at least 2x more accurate, it replaces the approximation
  (e.g. a power law fitted to a log curve). Relations with the predicted quantity on both sides must
  be 3x better than an explicit one, because noise on both sides makes them look better than they are.
* The oscillation scan needs several periods inside the measured range and looks for it against
  inputs (if you declare `outputs`, it does not scan reading-against-reading).
* Variable invention finds single-index structure only (an output that depends on one
  combination of knobs).
* Noise is assumed multiplicative and roughly Gaussian with occasional outliers.
* A hypothesis is only as good as the range it was tested on; it checks 3x beyond the data it
  has seen, not beyond that.

## Unified research execution architecture

The two legacy project namespaces (`research_*` and `workflow_*` tables) are now migrated into one canonical persistent store (`unified_*` tables) implemented in `phy_unified.py`, with typed task contracts in `phy_unified_tasks.py`, the planner/scheduler/executors in `phy_unified_runtime.py`, and CLI handlers in `phy_unified_cli.py`. See [docs/unified_architecture.md](docs/unified_architecture.md) for the schema, lifecycle, migration and evidence-gate details.

Capabilities:

- One canonical project and task identity, typed inputs/outputs, dependency graphs, explainable priorities, required/optional/validation/experimental categories.
- Atomic task claiming with leases, heartbeats, cancellation, retry/failure classification, checkpoints and interrupted-run recovery.
- Idempotent legacy migration with schema versions, file backup, stable legacy-ID mapping, duplicate detection without automatic merging, foreign-key validation and interrupted-migration recovery.
- Nineteen canonical typed task types covering question analysis, literature, knowledge graph, datasets, hypotheses, models, symbolic checks, numerical computation, simulation, sensitivity, falsification, independent evidence assessment, synthesis, reports and follow-ups.
- Evidence-class enforcement, machine-enforced scientific gates, stale-conclusion invalidation, reproducibility records, changed-input detection and cross-project research memory.
- Unified CLI under `phy-discover project ...` plus compatibility routing from existing `workflow projects` and `research project list` commands.

```bash
# Plan and run a damped-oscillator investigation (real model execution)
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

# Live dataset discovery/retrieval from a real provider
python phy_discover.py project question \
  --question "How does stream discharge relate to gage height at USGS monitoring sites?" \
  --field "fluid mechanics" --discover-datasets --dataset-limit 2 \
  --db river.sqlite3 --out-dir reports

python phy_discover.py project list --db research.sqlite3
python phy_discover.py project show <project_id> --db research.sqlite3
python phy_discover.py project graph <project_id> --db research.sqlite3
python phy_discover.py project resume <project_id> --db research.sqlite3
python phy_discover.py project evidence <project_id> --db research.sqlite3 --json
python phy_discover.py project reproducibility <project_id> --db research.sqlite3
python phy_discover.py project migrate --db legacy.sqlite3 --json
python phy_discover.py project doctor --db research.sqlite3
```

A deterministic three-domain script is in `examples/unified_research_demo.py`. It runs damped-oscillator validation, an RC sweep with reproducibility, and live USGS dataset discovery; if the live provider is unavailable, the script reports `provider_unavailable` and does not substitute synthetic data.

Scientific-integrity notices enforced in code and tests: simulation is computational evidence only; solver convergence is not proof of a physical model; downloaded, derived, shared-source or simulated data are not independent experimental confirmation; unknown independence stays unknown; candidate inferences and automatically extracted claims are not established facts; missing parameters/data stay missing. Software project completion and scientific status are reported separately.
