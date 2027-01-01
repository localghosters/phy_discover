# Development log

## Current research-platform milestone

### Implemented

- Added an offline SQLite catalog of selected physics equations with source links, field,
  variables, units, assumptions, conditions, and versioned claim records.
- Added optional NASA Exoplanet Archive TAP retrieval and arXiv metadata retrieval. External
  results retain provenance; paper metadata is not treated as a reviewed scientific claim.
- Connected the existing formula-discovery engine to a reproducible investigation workflow with
  saved datasets/snapshots, source digests, held-out validation, persistent history, and Markdown
  and JSON exports.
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

### Verified

- The full test suite passes: 27 tests on Python 3.12.3 with NumPy 2.6.0.
- Controlled software fixtures exercise mechanics, electromagnetism, thermodynamics, model
  mismatch reporting, exploratory residual-association leads, noise-only inconclusive outcomes,
  research persistence, and competing-model setting ranking. These are implementation tests, not
  experimental evidence.
- The NASA client and Kepler path are tested using mocked data only. Catalog-parameter agreement
  is explicitly not called independent validation because semi-major-axis entries may be derived
  from the tested relationship.
- A live NASA retrieval attempt could not resolve the external endpoint in this environment. No
  actual NASA data or paper metadata were retrieved, and no empirical discovery is claimed.

### Actual-data traceability probe (not the platform acceptance demonstration)

- Used the pinned [University of Padua MAPD2021 data mirror](https://github.com/Mmiglio/MAPD2021/tree/df42c4f61b89e358e3033f355a96ca5c02f4838e/datasets/lecture2/dimuon)
  at commit `df42c4f61b89e358e3033f355a96ca5c02f4838e`. Its
  [Lecture 2 notebook](https://github.com/Mmiglio/MAPD2021/blob/df42c4f61b89e358e3033f355a96ca5c02f4838e/notebooks/Lecture2.ipynb)
  identifies the files as a
  subset of CMS 2010 collision data from the CERN Open Data portal and documents the two-muon,
  opposite-charge selection and four-momentum invariant-mass calculation.
- Across `data_0.json` through `data_9.json`, the documented selection yielded 9,887 dimuon
  records from 25,000 event rows. A 0.5 GeV histogram over 70–115 GeV peaked at 90.75 GeV with
  151 events in the peak bin; the first and last five file partitions peaked at 90.75 and
  91.75 GeV, respectively. The 80–100 GeV window contained 1,873 selected events.
- The raw ten-file content digest was
  `03be4e22283c4aafa961269ae8b21e9f2e7c035895fa78d11b9d6088afadf230`.
- This was a descriptive external-data probe, not a result produced by the integrated research
  CLI. The mirror does not identify a specific CERN record. The invariant mass is calculated
  from the same four-momentum inputs, file partitions are not independent experiments, and no
  background fit, detector-systematic analysis, or significance claim was performed. It is not
  presented as new physics or as completion of the independent-data acceptance test.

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
- Reports do not yet include generated plots or PDF output. Broad real-data benchmarks and the
  requested end-to-end demonstration with traceable, independent experimental evidence remain
  outstanding pending access to suitable data and network retrieval.
