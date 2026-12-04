# Changelog

## 0.7.0b1 (development)

- Default compact experiments to a shared full-pool ensemble of 4-mer HGB, DNABERT-S HGB, and logistic regression.
- Add a whole-contig GC difference feature and an independently configurable GC eligibility margin.
- Train on intact one-contig cores and on artificial fragments with explicitly masked depth features.
- Let ensemble runs disable artificial cuts independently of intact one-contig training examples.
- Rank proposals by weakest and mean donor rank within each addition size, then interleave sizes.
- Add `assess --mode full --top-per-bin N` for bounded full assessments with reuse from compatible larger-cap runs.
- Export component classifier scores and ranks in report JSON, with GC and depth
  evidence for Inspector plots.

- Add `bincomplete assess` for resumable greedy and full assessment with CheckM2,
  Barrnap, and tRNAscan-SE. Export the compatible selection with `bincomplete export`.
- Add `bincomplete report` and BinCompleteInspector for browser review of
  completed selections, external quality assessments and optional contig evidence.
- Add `bincomplete encode` for reusable DNABERT-S bundles and
  `bincomplete cache clean` to preview or remove unused rebuildable arrays.
- Verify native embedding bundle receipts during input preparation and
  preflight. Check source integrity before committing encoding checkpoints.
- Resume within the original cache quota and recover from partial cleanup.
- Remove encoder progress scratch on completion and recognize legacy progress
  files during cache eviction.
- Repair corrupted documentation arrows and release-header dashes, and reject
  common encoding artifacts during source readiness checks.
- Wrap the documentation overview into a reverse-C flow. Reflow all diagrams
  for narrow containers without internal scrolling and remove the image footer.
- Restore the README workflow illustration and link the hosted documentation.
- Remove obsolete import aliases, environment-variable fallbacks and command
  forwarding. Use the supported BinComplete CLI and Python namespace.
- Shorten the README introduction and move project details to a dedicated section.
- Retain the six legacy profiles and their numerical settings for explicit runs.

## 0.6.9b2

- Update the tested CPU runtime to PyTorch 2.13.0 and setuptools 84.2.1, with
  compatible security minimums in package metadata.
- Read the Torch version from the shared constraints in installation examples
  and CI. Use SPDX licence metadata with the updated build backend.
- Preserve all numerical implementations and six standard method settings.
  Keep older scientific artifacts with their original frozen environments.

## 0.6.9b1

- Remove unintended scrollbars beneath inline math and retain bounded accessible
  formula markup. Put long worked examples in display equations.
- Restrict cache eviction to recognized completed derived arrays; preserve
  incomplete entries and unrelated files placed in the cache directory.
- Pin GitHub workflow actions to verified commits and bound package-check job times.
- Document known dependency advisories and the need to validate a compatible
  runtime/build-tool update before giving an unrestricted release signoff.
- Preserve readable diagram labels on narrow screens with horizontally scrollable flowcharts.
- Contain long inline equations and their accessible math within the text column.

- Add a searchable documentation website with formulas, diagrams, local preview
  instructions and an explicitly enabled GitHub Pages deployment workflow.
- Candidate inventories include mean/minimum donor scores and deterministic addition-size-balanced assessment priorities by default.
- Every proposal is retained; the configurable first-tier boundary controls ordering only.
- Successful experiment runs automatically export the complete ordered candidate inventory and its receipt.
- Fitted models, membership scores, search budgets and proposal generation are unchanged.

## 0.6.8b3 — 2026-11-03

- Document original-control export, complete supplied-vector row contracts and
  Python settings resolution. Explain encoder pooling, model parameters and
  training versus recruitment terminology with worked examples.
- Replace the workflow raster with a source-based diagram. Add release and
  security guidance and exclude local maintenance files from publication.
- Remove unused feature columns and internal feature, classifier and positive-sampling
  registrations. Preserve the six standard recipes, numerical formulas, search
  order and saved-class deserialization shims.
- Define all feature notation, measured coverage moments, canonical 4-mer indexing,
  source balancing and attention loss/selection with formulas and examples.
- Clarify installation/configuration handoffs, input tables, report paths, external
  quality-change counting and reconciliation; add a glossary and API/CLI index.
- Older artifacts retain their original frozen package and immutable source
  identities. Use a new output directory for fits with this release.

## 0.6.8b2 — 2026-11-02

- Return actionable preflight errors for missing embeddings and incompatible
  training/evaluation encoder or composition contracts before fitting.
- Add offline local encoder-space inspection and complete supplied-vector
  provenance documentation; explain how to save a support readiness report.
- Ignore local environments and generated walkthrough/CI outputs.
- Remove unused component descriptors and no-op source-binding hooks, preserving
  numerical formulas, standard recipes and strict saved-artifact guards.

## 0.6.8b1 — 2026-11-02

- Add an algorithm catalogue, descriptive input aliases and an explicit proposal
  cap name while preserving the six stored profile IDs, settings and seeds.
- Rename the logistic classifier module, separate feature schemas from numerical
  implementations and remove unused code and empty namespaces.
- Correct configuration, resource and encoder-policy guidance; distinguish
  checkout signoff from source-distribution validation.
- Enforce all required and declared release checks and consistent version metadata.
- Include the checkout helper in source archives, add archive content verification
  and Windows/Linux source-install CI, and test profile-copy equality.
- Preserve numerical formulas and artifact compatibility guards. Older artifacts
  retain their original source snapshots and immutable manifests.

## 0.6.7b2 — 2026-11-02

- Remove campaign notes, old study recipes, outcome counts and local execution
  metadata from the source distribution; preserve originals externally.
- Keep dependency diagnostics separate from biological results. Release checks
  use generic software-regression evidence rather than a dataset-specific count.
- Remove research-only component aliases. Current recipes use descriptive names;
  older projects retain their original installation for exact replay.
- Preserve all numerical implementations and standard method settings.
- Include shared test fixtures in source archives so their test suite is usable.

## 0.6.7b1 — 2026-11-02

- Add a feature reference with all 16 engineered formulas, exact model/input
  mappings, column order, scaling, numerical conventions and three diagrams.
- Rename the active feature module to `features/membership.py` and give its
  registered components descriptive names. Strict fitted-model source guards
  remain active.
- Preserve numerical formulas and standard method settings. Older artifacts use
  their original frozen package for exact replay; no manifests are relabelled.

## 0.6.6b1 — 2026-11-02

- Preserve numeric and reserved-looking FASTA bin names, including `0.fa` and
  `NA.fa`; reject empty bin FASTAs. Membership TSV unassigned labels retain their
  documented meaning.
- Declare einops for the official local DNABERT-S checkpoint and check it during
  preflight. Add clean Windows and Ubuntu installed-wheel/encoder smoke checks.
- Add `bincomplete demo` and `bincomplete candidates` for a small six-method
  walkthrough and a sequence-identified candidate TSV.
- Add `bins.tsv` mappings to new exports. Proposed bins remain unassessed until
  externally approved; export identity version 2 preserves prior exports.
- Separate current guides from archived experimental notes; document trust
  boundaries, validation limits and a prospective benchmark protocol.
- Add MIT licensing and author/maintainer metadata for Luis A. Ortega, including
  the confirmed institutional contact and source repository.
- Preserve standard numerical settings, feature/scorer code and the 128-proposal
  search.

## 0.6.5 — 2026-11-02

- Improve generic and mmlong2 input discovery, compressed-bin diagnostics,
  composition-only preflight and CLI error messages.

Saved scientific sources and receipts remain external and immutable. See the
[migration guide](docs/migration.md).
