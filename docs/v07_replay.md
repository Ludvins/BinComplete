
# v0.7 ensemble and replay

New compact experiments default to `ensemble_v07`. Three classifiers score the
same eligible donor pool.

| Profile | Classifier and inputs |
| --- | --- |
| `kmers` | Histogram gradient boosting with 4-mer composition, coverage and GC features |
| `hgb_full_pool` | Histogram gradient boosting with the same features plus DNABERT-S similarities |
| `logistic_full_pool` | Logistic regression with the full feature set and weighted scaling |

See the [feature reference](features.md#which-inputs-reach-each-model) for the
feature counts and depth-availability indicator. Each classifier sorts donors
by descending score and gives ties their average rank. The consensus sorts by
mean rank, worst component rank, then contig ID. For position $r$ in a pool of
$n$ donors, the stored combined score is $(n-r+1)/n$.

### Settings

Pin `preset` to `standard_v1` for the legacy six-method experiment. Explicit
method lists also support independent runs. To configure the ensemble, add an
`ensemble` object to a compact schema 2 experiment.

```json
{
  "schema_version": 2,
  "preset": "ensemble_v07",
  "datasets": {"sample": {"input_format": "mmlong2", "input_root": "/data/sample"}},
  "ensemble": {"gc_feature": true, "gc_filter": true, "gc_max_delta_pp": 5.0}
}
```

The GC feature is the absolute whole-contig GC difference in percentage
points from the length-weighted median GC of the visible bin. Training recalculates
the baseline after masking. The inclusive ±5-point gate applies to recruitment.
Candidates with unavailable GC remain subject to the other eligibility rules.
`gc_feature` and `gc_filter` can be disabled independently.

With the original v0.7 training policy, set `"synthetic_cuts": false` inside
`ensemble` to skip artificial cuts for all three classifiers. The default is
`true`. With cuts disabled, training still
uses intact one-contig cores from multi-contig bins and their measured depth.
This setting requires usable multi-contig training sources. Supplied whole-contig
embeddings work without a fragment encoder in this mode.
Compare the two settings using `intact_single_sampled_recall_at_5` in each
model's validation statistics. It uses held-out intact one-contig cores with
measured depth. The overall sampled recall can include synthetic examples.

Synthetic cuts use the training assembly's local encoder. If the assembly uses
precomputed vectors, add `"fragment_encoder": {"path": "/models/dnabert_s",
"options": {}}` under `ensemble` and fill in the options that produced those
vectors. The encoder space must match. Under the original policy, with supplied
vectors and no encoder configured, the two embedding methods report skipped cuts and train on
intact single-contig cores. The 4-mer method can make cuts directly. All six depth
features and the depth availability indicator are zero for the whole synthetic
cut episode, including negatives. Intact examples use measured contig-level
depth and variance. See the [training protocol](training_protocol.md#v07-ensemble-episodes)
for how the cuts, source splits, and unused flanks are handled.

The experiment summary identifies the combined artifact under
`ensemble.proposals`. The three method directories contain component ranking
artifacts, and `candidates.tsv` lists the combined proposals under
`ensemble_v07`. The search uses singleton, ranked-prefix and swap proposals,
enforces the configured length budget, and deduplicates memberships. Within
each addition size, proposals with a better worst donor rank go first, followed
by mean donor rank and proposal ID. The queue takes one proposal per available
size in ascending order and repeats until it reaches the configured cap.
The [report command](reporting.md) exports component scores and ranks in the
JSON and includes original and added GC and depth points by default. The
[Inspector](inspector.md) displays component ranks and the proposal's position
in the combined queue. Its Overview summarizes the worst donor rank for each
classifier and shows median donor ranks for HQ transitions when the report
contains the ranking evidence.

### Training sources

The optional training source controls fitting across all three classifiers.
The original v0.7 split happens first. Validation, negative sampling rules,
recipient memberships, donor eligibility, ranking and proposal search retain
their configured settings.

| `--training-source` | Fitting examples |
| --- | --- |
| Omitted, with no configured source | Original v0.7 bin masks plus eligible single-contig bin cuts when enabled |
| `bins` | Intact multi-contig bin masks only, including masks with a one-contig core |
| `contigs` | Nonoverlapping core and positive fragments from one parent per example |
| `both` | Intact bin masks and the same parent-fragment examples as `contigs` |

For `contigs` and `both`, **explicitly choose** `--include-unassigned yes` or
`--include-unassigned no`. Both choices use qualifying assigned contigs from
the fitting partition. Choosing `yes` adds eligible unassigned parents from
the training dataset's donor pool, respecting `donor_ids`. These parents never
supply negatives. They remain available for recruitment. Reusing the same
sequences for training and recruitment makes the comparison transductive.
The parent selector excludes exact sequence copies of any assigned contig,
including validation contigs. For duplicate donors, the first ID in the
declared pool wins. These checks use sequence hashes and cannot detect
unknown relatives. If identical assigned sequences belong to different
groups, contig training stops so the group map can be checked.

`--min-parent-length` is an inclusive threshold in bp, defaulting to 20,000.
The existing fragment size and eligibility rules still apply. The threshold
does not filter negatives or recruitment candidates. Parent options are
invalid with `bins`. Explicit source selection takes precedence over
`synthetic_cuts` for fitting. The original `synthetic_cuts` setting still
governs held-out singleton cuts. If no parent produces a usable training
example, `contigs` and `both` fail. Both embedding classifiers require a
matching local encoder in those modes.

To save the settings at initialization, run

```shell
bincomplete init --input-root /data/sample --output runs/contigs --training-source contigs --min-parent-length 20000 --include-unassigned yes
bincomplete preflight --config runs/contigs/experiment.json
bincomplete experiment --config runs/contigs/experiment.json
```

Alternatively, add the following fields to the compact recipe's `ensemble`
object. Use a Boolean value for `include_unassigned`. Keep any existing encoder
or GC settings in that object.

```json
{
  "training_source": "contigs",
  "min_parent_length": 20000,
  "include_unassigned": true
}
```

`preflight` and `experiment` also accept the same flags as overrides. Repeat
the overrides on both commands. When selecting `contigs` or `both` on the
command line, give the donor choice again even if the file has one.
Declare ensemble source settings once under `ensemble`. For an independent
v0.7 classifier, `fit` and `run` require an existing `v07` object in the
method settings. Source flags cannot convert an independent v1 profile.

Preflight reports `training_population` separately for each classifier.
`eligible_parents` meet the length and cut rules. `usable_parents` also have
at least one cut with an eligible negative. The 4-mer sampler applies the
length filter to negatives, while the two embedding samplers use all
unrelated assigned rows. Preflight checks the predicted example rows against
`max_training_rows` before fragment encoding. Each fitted `model.json` records
the realized counts, the original negative pool groups and the total source
weight from each source type. The proposal artifacts report exact overlap
with recipient and donor sequences for either donor choice.

### Matched training comparison

Pass source flags to replay preparation to create two independent arms.
Use the frozen `experiment.json` from the original v0.7 ensemble output to
preserve the resolved settings. A compact recipe also works and resolves
against the current installation defaults. Each arm gets its own outputs
and cache. Preparation checks that inputs, recipients, resources, seeds,
classifier settings, eligibility, GC controls and search match the reference.
It rejects changes to the frozen contract or the generated configurations.

```bash
python tools/replay_v07.py prepare --output /data/source-comparison \
  --assess-config /data/assess.toml --dataset sample=/data/previous/experiment.json \
  --training-source contigs --min-parent-length 20000 --include-unassigned no
```

The `reference` arm uses the original v0.7 fitting policy. The `training`
arm uses the requested source. Run preflight on each arm's `config.json`.
Use the same assessment configuration and greedy round budget for both arms.
For an eight-round comparison pass `--max-rounds 8` to each replay job.
If the original run used supplied embeddings, check that its matching local
fragment encoder is available before running the comparison.

### Assess the proposal queue

Use the [assessment configuration](evaluation.md#run-checkm2-and-rna-checks-with-bincomplete)
from your project. For a bounded full assessment, set a per-bin cap:

```shell
bincomplete assess --experiment results --config assess.toml --output quality-top8 --mode full --top-per-bin 8
```

The cap counts distinct constructions per eligible bin. Full mode reconciles
the proposals that pass the external HQ policy within that scope. To compare
smaller caps, [reuse the completed larger assessment](evaluation.md#run-checkm2-and-rna-checks-with-bincomplete)
with the same experiment and evaluator settings. Use separate output
directories. Greedy assessment instead uses a round budget.

### Cluster replay

Without source flags, replay preparation creates the original four arms.
Install the development package from the checkout in your cluster
environment. Use one compact schema 2 JSON experiment per dataset and reuse the same
assessment configuration. Keep the campaign directory outside the checkout. The
paths below are placeholders for the cluster's original inputs.

```bash
python tools/replay_v07.py prepare --output /data/v07-replay \
  --assess-config /data/assess.toml \
  --dataset dataset1=/data/dataset1/experiment.json \
  --dataset dataset2=/data/dataset2/experiment.json \
  --dataset dataset3=/data/dataset3/experiment.json \
  --dataset dataset4=/data/dataset4/experiment.json \
  --dataset dataset5=/data/dataset5/experiment.json \
  --dataset dataset6=/data/dataset6/experiment.json
```

Run each dataset and arm in greedy mode through the scheduler with the same round budget and
resources. The four arms are `baseline` (legacy methods), `ensemble` (GC feature
and gate disabled), `gc-feature` (feature only), and `gc-filter` (both enabled).
Keep the original explicit method list in the baseline template if the previous
campaign used a subset.

```bash
python tools/replay_v07.py run --output /data/v07-replay \
  --dataset dataset1 --arm gc-filter --max-rounds 26

python tools/replay_v07.py summarize --output /data/v07-replay
```

The CSV reports HQ gains, gains by round two, CheckM2 invocation attempts,
distinct candidate constructions checked, and elapsed time. It includes gains
and checks for bins that started with one contig. CheckM2 invocation counts
include baseline and matched-control runs. Each arm starts with an isolated
derived cache. The summarizer checks that the evaluator contracts and round
budgets match. Use comparable scheduler allocations when interpreting wall time.
