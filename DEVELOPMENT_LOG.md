# Development log

## Integrated research workflow milestone

### Implemented

- Added a local SQLite knowledge catalog with structured equations, variables, units, assumptions,
  applicability conditions, and source metadata for a small group of introductory physics laws.
- Added offline knowledge search and optional NASA Exoplanet Archive TAP and arXiv metadata clients.
- Connected the existing discovery/holdout engine to a bounded research workflow that stores
  provenance, hashes, candidate classifications, validation metrics, event history, and reports.
- Added direct held-out checks of sourced equations and cautious research-gap output: no dataset
  means no gap assessment, known-law residuals prompt a testable question, and a candidate is not a
  literature novelty claim.
- Added conservative proposed follow-up settings, investigation history, hash-verified input reuse,
  linked cross-session continuation, and Markdown/JSON export.
- Preserved existing flags and added `knowledge` and `research` CLI commands.

### Verified behavior in this milestone

- Offline catalog and investigation paths are testable without network access.
- Optional network retrieval is source-attributed; failures are reported rather than converted to
  scientific results.
- NASA catalog asymmetric uncertainty columns are retained and used for a first-order residual
  diagnostic, but are not used in fitting or candidate acceptance.
- A Kepler match from that catalog is classified as a known-law consistency result, never as an
  independent rediscovery, because semi-major-axis catalog values may be computed from the same law.
- A simulated Newton-law fixture and a mocked-source Kepler fixture exercise unit matching,
  held-out validation, persistence, classifications, and clearly unperformed experiment proposals.
- The test suite contains 21 passing regressions on Python 3.12.3 with NumPy 2.6.0.
- Multi-field simulated regression fixtures also recover Ohm's law and the ideal-gas law with
  source-linked classifications and held-out error checks; these are software tests, not evidence.
- Simulated fixtures in tests verify implementation behavior only. They are not experimental
  evidence and are not presented as findings.

### Remaining work and limitations

- The environment has no DNS/network access, so no real NASA catalog rows or paper metadata could
  be retrieved for the final scientific end-to-end demonstration. The integration must be exercised
  in a network-enabled environment before any result is represented as an actual-data investigation.
- A direct NASA-backed investigation attempt ended **inconclusive** because the endpoint could not
  be resolved in this environment; its report correctly contains no dataset or hypotheses.
- The catalog is small and its references are not automatically fetched or validated; it is not a
  comprehensive, searchable literature database.
- The existing discovery engine remains the hypothesis engine. It does not yet discover arbitrary
  differential equations, implement general SINDy/symbolic regression, or search a broad space of
  scientific models.
- General per-observation uncertainty propagation/weighted fitting and instrument-aware experiment
  design remain incomplete. The NASA-specific first-order diagnostic does not affect acceptance.
- Investigations can be continued manually by a linked run; there is no background scheduler or
  autonomous multi-session task queue.
- PDF output and broad multi-field real-data benchmarks remain future work.
