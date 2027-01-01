# Development log

## Current research-platform milestone

### Implemented

- Added an offline SQLite catalog of selected physics equations with source links, field,
  variables, units, assumptions, conditions, and versioned claim records.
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
- The pinned CMS dimuon example includes a reproducible descriptive SVG histogram with counts,
  binning, and an explicit caveat that the visualization is not a significance analysis.

### Verified

- The full test suite passes: 35 tests on Python 3.12.3 with NumPy 2.6.0.
- Controlled software fixtures exercise mechanics, electromagnetism, thermodynamics, model
  mismatch reporting, exploratory residual-association leads, noise-only inconclusive outcomes,
  research persistence, provenance-aware memory reuse/commit safeguards, and competing-model
  setting ranking. These are implementation tests, not experimental evidence.
- The NASA client and Kepler path are tested using mocked data only. Catalog-parameter agreement
  is explicitly not called independent validation because semi-major-axis entries may be derived
  from the tested relationship. A controlled offline-cache fixture verifies stale-cache attribution;
  it does not represent actual NASA data.
- Local uncertainty diagnostics are exercised with missing rows, continuation reuse, malformed
  arrays, and a paired run verifying identical candidate classifications and validation metrics
  with versus without supplied uncertainties; a CLI integration test verifies JSON input and
  report persistence.
- Fixed-equation continuation checks are exercised on separate synthetic samples and a deliberately
  changed force scale, verifying both held-out pass/fail behavior, unchanged coefficients, and
  refusal to call a reused digest independent.
- Multi-file CSV snapshots are exercised by deleting all original experiment files before
  continuation and verifying the saved experiment count and held-out-experiment strategy.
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
- The discovery engine does not yet implement general uncertainty-weighted fitting, arbitrary
  differential-equation discovery, general SINDy, or broad Bayesian model selection.
- Model-comparison and experiment-setting scores are heuristics, not calibrated probabilities,
  power calculations, or evidence that a research gap exists.
- Experiment proposals are not instrument-aware, and no physical experiment has been run.
- Autonomous investigations can be started and continued manually; there is no background
  scheduler or durable unattended research queue.
- General investigation reports do not yet generate plots; the pinned CMS example includes only a
  descriptive histogram, and PDF output is unavailable. Broad real-data benchmarks and the
  requested end-to-end demonstration with traceable, independent experimental evidence remain
  outstanding pending access to suitable data and network retrieval.
