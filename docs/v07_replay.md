
# v0.7 ensemble and replay

New compact experiments default to `ensemble_v07`. Three classifiers score the
same eligible donor pool. They are `kmers`, `hgb_full_pool` (DNABERT-S HGB), and
`logistic_full_pool`. The consensus orders donors by mean rank, worst component
rank, then contig ID. Its stored score encodes rank order on a 0–1 scale.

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

The GC feature is the candidate's whole-contig GC difference in percentage
points from the length-weighted median GC of the visible bin. Training recalculates
the baseline after masking. The inclusive ±5-point gate applies to recruitment.
Candidates with unavailable GC remain subject to the other eligibility rules.
`gc_feature` and `gc_filter` can be disabled independently.

Synthetic cuts use the training assembly's local encoder. If the assembly uses
precomputed vectors, add `"fragment_encoder": {"path": "/models/dnabert_s",
"options": {}}` under `ensemble` and fill in the options that produced those
vectors. The encoder space must match. With supplied vectors and no matching
encoder configured, the two embedding methods report skipped cuts and train on
intact single-contig cores. The 4-mer method can make cuts directly. All six depth
features and the depth availability indicator are zero for the whole synthetic
cut episode. Intact examples use measured contig-level depth and variance.

The experiment summary identifies the ensemble proposal artifact. `candidates.tsv`
lists its assessment queue. Within each proposal size, proposals with a better
worst donor rank go first, followed by mean donor rank. Assessment interleaves
sizes in ascending order. The Inspector shows component scores and ranks.
The [report command](reporting.md) includes the original and added GC and depth
points for each modified bin by default.

### Cluster replay

Install the development package from the v0.7 checkout in your cluster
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

Run each dataset and arm through the scheduler with the same round budget and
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
