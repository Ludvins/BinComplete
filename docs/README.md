# BinComplete documentation

Start with [installation and a first run](from_scratch.md), then choose
[generic binner inputs](generic_workflow.md) or the [mmlong2 adapter](inputs.md).
Run `bincomplete demo --output demo` to test installation without weights/data.

| Guide | Purpose |
| --- | --- |
| [Shared configuration](global_configuration.md) | Paths, device, resources and experiment presets |
| [v0.7 ensemble and replay](v07_replay.md) | Combined ranks, GC settings, single-contig training and assessment limits |
| [Configuration reference](configuration.md) | Supported experiment schemas and overrides |
| [Understanding the quantities](quantities.md) | Reads, depth, sequence distances, model scores and settings explained with examples |
| [Glossary](glossary.md) | Core, source, recipient, construction and evidence terminology |
| [Python API and CLI index](api.md) | Public operations, argument types, return artifacts and command discovery |
| [Input contracts](inputs.md) | FASTA, membership, coverage, groups and encoder identities |
| [Model features and formulas](features.md) | Ensemble and legacy feature sets, formulas, and neural inputs |
| [Training protocol](training_protocol.md) | Original-membership labels, grouping and overlap |
| [Experiments](experiments.md) | Artifacts, resumption and failures |
| [External evaluation](evaluation.md) | TSV inventory, quality assessment, approvals and export |
| [BinCompleteInspector](inspector.md) | Inspect a saved report locally in the browser |
| [Export an inspector report](reporting.md) | Package saved proposals, evaluation and the final selection |
| [Validation and performance](validation.md) | Support matrix, evidence scope and benchmark protocol |
| [Architecture](architecture.md) | Resource/cache boundaries and provenance |
| [Migration](migration.md) | Immutable historical artifacts and version changes |
| [Documentation website](documentation.md) | Local preview, rendering checks and GitHub Pages publication |
| [Release preparation](releasing.md) | Public file selection, local checks and hosted release boundaries |
| [Trust and third-party assets](security.md) | Saved models and pinned encoder custom code |
| [Portable recipe](portable_recipe.md) | Materialized schema-1 alternative |

Dataset-specific studies and run evidence belong in external project directories.
This beta generates candidates; it does not establish HQ from scores.
