# phy_discover

Finds simple, accurate, non-redundant mathematical relationships hidden in measurements,
or runs an agent that designs its own experiments to find them. The discovery engine remains
modular; the numerical runtime dependency is NumPy, while knowledge and research storage use
Python's standard library.

`phy_discover` is an experimental data-analysis tool, not an established-physics knowledge
base or an autonomous scientific authority. A result labelled `NOVEL` has not matched
equations supplied by the caller; it has **not** been checked against the scientific literature.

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

The research workflow adds a local SQLite catalog of a small set of established equations,
their variables and units, assumptions, conditions, and source URLs. It works offline:

```bash
phy-discover knowledge --field "classical mechanics"
phy-discover knowledge kepler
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
