"""Synthetic coverage and ranking regressions for the shared v0.7 pipeline."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_assessment import assessment_run as assessment_run
from test_assessment import table

from bincomplete import prepare_dataset, reconcile, run_experiment
from bincomplete.artifacts import read, save, sha
from bincomplete.assessment_inputs import Catalog
from bincomplete.cli import main
from bincomplete.core import build
from bincomplete.engine import filter_by_gc
from bincomplete.ensemble import ENSEMBLE_METHOD, rank_donors
from bincomplete.features.composer import FeatureComposer
from bincomplete.features.gc import gc_difference, gc_percent
from bincomplete.masking import Mask
from bincomplete.pipeline.examples import examples
from bincomplete.pipeline.fragments import cut_spans, split_sources
from bincomplete.preflight import preflight
from bincomplete.prioritization import ENSEMBLE_PRIORITY, proposal_priorities


def test_gc_boundary_uses_only_visible_core():
    values = np.array([40.0, 45.0, 45.00001, 35.0, 56.0, np.nan])
    core, donors = np.array([0]), np.arange(1, len(values))
    lengths = np.ones(len(values), dtype=int)
    context = SimpleNamespace(representation=lambda _: values, store=SimpleNamespace(lengths=lengths))
    assert filter_by_gc(core, donors, context, 5).tolist() == [1, 3, 5]
    assert gc_percent(b"GCnnAT") == 50
    assert gc_difference(np.array([0, 4]), np.array([1]), values, lengths)[0] == 3


def test_masked_episode_depth_features_are_zero_for_all_candidates():
    def forbidden(_):
        raise AssertionError("Unavailable depth must not be accessed")

    features = FeatureComposer(
        {
            "coverage": {"name": "coverage_agreement", "representation": "coverage_features"},
            "depth": {"name": "depth_available"},
        },
        forbidden,
    )
    observed = features.transform(np.array([0]), np.array([1, 2]), None, depth_available=False)
    assert observed.schema[-1] == "depth.depth_available"
    np.testing.assert_array_equal(observed.values, np.zeros((2, 7)))


def test_synthetic_cut_without_a_length_eligible_negative_is_skipped():
    names = ["parent", "other", "cut-core", "cut-positive"]
    store = SimpleNamespace(
        ids=np.array(names),
        lengths=np.array([12_000, 50_000, 10_000, 2_000]),
        indices=lambda ids: np.array([names.index(name) for name in ids]),
    )
    retriever = build("retriever", {"name": "exact_distance"})
    context = SimpleNamespace(
        store=store,
        recipe={"seed": 1, "v07": {}, "training": {"candidate_policy": "all_known"}},
        fragment_masks={"p": [Mask(np.array([2]), np.array([3]), depth_available=False)]},
        components={
            "masker": None,
            "retriever": retriever,
            "negative_sampler": build("negative_sampler", {"name": "hard_and_random"}),
            "positive_sampler": build("positive_sampler", {"name": "hidden_members"}),
        },
        retrieve=lambda core, candidates, **depth: SimpleNamespace(
            indices=retriever.eligible(core, candidates, store, **depth)
        ),
    )
    sources = [{"genome_id": "p", "members": ["parent"]}, {"genome_id": "n", "members": ["other"]}]
    groups = {"p": "a", "n": "b"}
    assert list(examples(context, sources, groups)) == []
    store.lengths[1] = 6_000
    (example,) = examples(context, sources, groups)
    assert not example.episode.depth_available and set(example.labels) == {0, 1}


def test_cut_and_group_boundaries():
    first = list(cut_spans(48_000, 2_000, 1.0, np.random.default_rng(45)))
    assert first == list(cut_spans(48_000, 2_000, 1.0, np.random.default_rng(45)))
    assert len(first) == 6 and {kind for kind, *_ in first} == {"terminal", "interior"}
    for kind, (start, end), (left, right) in first:
        assert (end <= left or right <= start) and end - start >= right - left >= 2_000
        if kind == "interior":
            assert 0 < left < right < 48_000
    sources = [{"genome_id": str(i)} for i in range(10)]
    groups = {str(i): str(i // 2) for i in range(10)}
    training, validation = split_sources(sources, groups, 41)
    assert {groups[s["genome_id"]] for s in training}.isdisjoint(groups[s["genome_id"]] for s in validation)


def test_consensus_midrank_worst_rank_and_size_order():
    names = np.array(["d", "c", "b", "a"])
    raw = np.array([[0.2, 0.4, 0.3], [0.2, 0.1, 0.7], [0.6, 0.5, 0.1], [0.6, 0.3, 0.8]])
    ranks, order = rank_donors(names, raw)
    assert ranks[:, 0].tolist() == [3.5, 3.5, 1.5, 1.5]
    assert names[order].tolist() == ["a", "b", "d", "c"]
    _, worst = rank_donors(np.array(["a", "b", "c"]), np.array([[3, 3, 1], [2, 2, 3], [1, 1, 2]]))
    assert worst.tolist() == [1, 0, 2]
    rows = [
        {"proposal_id": key, "added": added, "recipient": "r", "method": ENSEMBLE_METHOD}
        for key, added in (("best", ["d"]), ("high_mean", ["d", "a"]), ("strong_pair", ["c", "b"]))
    ]
    priorities = proposal_priorities(rows, names, [1.0, 0.75, 0.5, 0.25], strategy=ENSEMBLE_PRIORITY)
    assert list(priorities) == ["best", "strong_pair", "high_mean"]


def test_default_ensemble_fit_cuts_through_assessment_and_inspector(
    tmp_path, dataset, assessment_run, limits, monkeypatch
):
    original = dataset.manifest
    root = tmp_path / "inputs"
    root.mkdir()
    fasta = root / "assembly.fa"
    parent_sequence = np.random.default_rng(18).choice(list("ACGT"), 48_000)
    text = Path(original["assembly"]).read_text()
    initial = text.index(">", 1)
    fasta.write_text(">c0\n" + "".join(parent_sequence) + "\n" + text[initial:])
    memberships = root / "members.tsv"
    with memberships.open("w") as stream:
        stream.write("contig_id\tbin_id\n")
        stream.writelines(f"c{i}\tb{i // 2}\n" for i in range(8) if i != 1)
    embed = original["embedding"]
    prepared = prepare_dataset(
        root / "prepared",
        assembly=fasta,
        memberships=memberships,
        coverage=original["coverage_source"],
        embeddings=embed["path"],
        embedding_ids=Path(original["assembly"]).parent / "embedding_ids.txt",
        embedding_space=Path(original["assembly"]).parent / "space.json",
        limits=limits,
    )
    encoder_asset = tmp_path / "synthetic-encoder.bin"
    encoder_asset.write_bytes(b"original weights")
    assert "provider" not in prepared.manifest["embedding"]
    monkeypatch.setattr(
        "bincomplete.representations.dna.local_contract",
        lambda path, options: (embed["space"], {str(encoder_asset): sha(encoder_asset)}),
    )
    numerical = {"runtime": "original"}
    monkeypatch.setattr("bincomplete.pipeline.fragments.fragment_runtime", lambda _: numerical)

    def fake_fragments(context, encoder):
        rows = np.random.default_rng(29).normal(size=(len(context.store.ids), embed["space"]["dimension"]))
        return np.asarray(rows / np.linalg.norm(rows, axis=1, keepdims=True), np.float32)

    monkeypatch.setattr("bincomplete.representations.dna.frozen_array", fake_fragments)
    global_config = tmp_path / "globals.json"
    sources = [{"genome_id": group} for group in ("b0", "b1", "b2", "b3")]
    groups = {row["genome_id"]: row["genome_id"] for row in sources}
    seed = next(seed for seed in range(100) if sources[0] in split_sources(sources, groups, seed)[0])
    save(
        global_config,
        {
            "cache": str(tmp_path / "cache-v07"),
            "resources": {
                "threads": 1,
                "memory_gib": 0.5,
                "cache_gib": 0.01,
                "chunk_size": 3,
            },
            "retriever": {"max_length_fraction": 20.0},
            "methods": {
                method: {"seed": seed} for method in ("kmers", "hgb_full_pool", "logistic_full_pool")
            },
        },
    )
    config = tmp_path / "config.json"
    save(
        config,
        {
            "schema_version": 2,
            "global_config": str(global_config),
            "output": "experiment-v07",
            "datasets": {"sample": {"prepared": str(prepared.path)}},
            "ensemble": {"fragment_encoder": {"path": str(tmp_path), "options": {}}},
            "recipients": ["b0", "b1"],
            "on_error": "continue",
        },
    )

    def fail_first_score(update):
        if update.get("phase") == "proposing" and update.get("method_id") == "kmers":
            raise RuntimeError("Interruption before shared pool")

    failed = run_experiment(config, progress=fail_first_score).manifest
    assert failed["status"] == "FAILED"
    assert failed["methods"]["hgb_full_pool"]["status"] == "PENDING"
    assert failed["methods"]["logistic_full_pool"]["status"] == "PENDING"

    def fail_ensemble(update):
        if update.get("phase") == "proposing" and update.get("method_id") == ENSEMBLE_METHOD:
            raise RuntimeError("Interruption before ensemble assembly")

    with pytest.raises(RuntimeError, match="Interruption before ensemble assembly"):
        run_experiment(config, progress=fail_ensemble)

    result = run_experiment(config)
    summary = result.manifest
    assert summary["status"] == "SUCCEEDED", summary["methods"]
    assert set(summary["methods"]) == {"kmers", "hgb_full_pool", "logistic_full_pool"}

    def training_examples(model):
        return [
            json.loads(line)
            for line in next(model.glob("examples/*/examples.jsonl")).read_text().splitlines()
        ]

    for item in summary["methods"].values():
        model = Path(item["model"])
        meta = read(model / "model.json")
        assert meta["training_statistics"]["fragments"]["cut_examples"] == 6
        assert meta["training_statistics"]["cut_training_episodes"] == 6
        assert set(meta["training_groups"]).isdisjoint(meta["training_statistics"]["validation"]["groups"])
        assert list(model.glob("training-fragments.json"))
        cut_examples = [row for row in training_examples(model) if not row["depth_available"]]
        assert len(cut_examples) == 6 and all(set(row["labels"]) == {0, 1} for row in cut_examples)
        individual = Path(item["proposals"])
        assert (individual / "memberships.jsonl").stat().st_size == 0

    no_cuts = tmp_path / "no-cuts.json"
    settings = read(config)
    settings["output"] = "experiment-no-cuts"
    settings["ensemble"]["synthetic_cuts"] = False
    save(no_cuts, settings)

    def unexpected_encoder(*args):
        raise AssertionError("Training with synthetic cuts disabled must skip fragment encoding")

    with monkeypatch.context() as disabled:
        disabled.setattr("bincomplete.representations.dna.local_contract", unexpected_encoder)
        disabled.setattr("bincomplete.representations.dna.frozen_array", unexpected_encoder)
        report = preflight(no_cuts)
        assert report["ready"], report["errors"]
        assert "torch" not in report["dependencies"]
        uncut = run_experiment(no_cuts).manifest

    assert uncut["status"] == "SUCCEEDED", uncut["methods"]
    assert uncut["ensemble"]["settings"]["synthetic_cuts"] is False
    for method, item in uncut["methods"].items():
        model = Path(item["model"])
        assert not (model / "training-fragments.json").exists()
        stats = read(model / "model.json")["training_statistics"]
        assert stats["fragments"]["cut_examples"] == stats["cut_training_episodes"] == 0
        original_model = Path(summary["methods"][method]["model"])
        intact = [row for row in training_examples(original_model) if row["depth_available"]]
        assert training_examples(model) == intact
        assert any(len(row["core"]) == 1 and not row["absent"] for row in intact)
        original_stats = read(original_model / "model.json")["training_statistics"]["validation"]
        assert stats["validation"]["intact_single_sampled_positives"] > 0
        assert (
            stats["validation"]["intact_single_sampled_positives"]
            == original_stats["intact_single_sampled_positives"]
        )

    ensemble = Path(summary["ensemble"]["proposals"])
    catalog = Catalog.load(result.path, limits)
    assert [row.path for row in catalog.artifacts] == [ensemble]
    rows = table(result.path / "candidates.tsv")
    per_bin = [row for row in rows if row["recipient"] == "b0"]
    assert [int(row["priority_rank"]) for row in per_bin] == list(range(1, len(per_bin) + 1))
    assert [int(row["added_contig_count"]) for row in per_bin[:3]] == [1, 2, 3]
    assert len(catalog.rows) == len(rows)
    assert run_experiment(config).manifest == summary
    numerical["runtime"] = "changed"
    with pytest.raises(ValueError, match="fragment encoder runtime changed"):
        run_experiment(config)
    numerical["runtime"] = "original"
    encoder_asset.write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="fragment encoder input changed"):
        run_experiment(config)
    encoder_asset.write_bytes(b"original weights")
    assert (
        main(
            [
                "assess",
                "--experiment",
                str(result.path),
                "--config",
                str(assessment_run[1]),
                "--output",
                str(tmp_path / "quality-v07"),
                "--mode",
                "greedy",
                "--max-rounds",
                "2",
            ]
        )
        == 0
    )
    assessed = table(tmp_path / "quality-v07" / "assessment.tsv")
    first = next(row for row in assessed if row["bin_id"] == "b0" and "round-000001" in row["matched_batch"])
    assert first["construction_id"] == per_bin[0]["construction_id"]

    approved = next(
        row["proposal_id"]
        for row in table(tmp_path / "quality-v07" / "before-after.tsv")
        if row["hq_gain"] == "1"
    )
    (tmp_path / "approvals.txt").write_text(approved + "\n", encoding="utf-8")
    selection = reconcile(catalog.artifacts, [approved], tmp_path / "selected-v07", limits=limits)
    report_config = tmp_path / "report-v07.json"
    save(
        report_config,
        {
            "schema_version": 1,
            "candidates": str(result.path / "candidates.tsv"),
            "proposals": [str(ensemble)],
            "selection": str(selection.path),
            "approved_ids": "approvals.txt",
            "hq_policy": {"mode": "external", "description": "Synthetic QC"},
        },
    )
    inspector_json = tmp_path / "inspector-v07.json"
    assert main(["report", "--config", str(report_config), "--output", str(inspector_json)]) == 0
    report = read(inspector_json)
    selected_bin = next(row for row in report["bins"] if row["selected_proposal_id"] == approved)
    evidence = selected_bin["contig_evidence"]
    assert len(evidence["original"]) == len(prepared.manifest["bins"][selected_bin["id"]])
    assert all(0 <= row["gc_fraction"] <= 1 and row["mean_depth"] >= 40 for row in evidence["original"])
    selected_proposal = next(row for row in selected_bin["proposals"] if row["id"] == approved)
    assert {row["id"] for row in evidence["added"]} == {row["id"] for row in selected_proposal["donors"]}
    assert all(row["sequence_sha256"] and 0 <= row["gc_fraction"] <= 1 for row in evidence["added"])
    assert all(row["mean_depth"] >= 40 and row["depth_variance"] == 9 for row in selected_proposal["donors"])
    proposals = [proposal for item in report["bins"] for proposal in item["proposals"]]
    assert len(proposals) == len(rows)
    donor = next(donor for proposal in proposals for donor in proposal["donors"])
    assert set(donor["classifier_ranks"]) == set(donor["classifier_scores"]) == set(summary["methods"])
    comparison = next(iter(report["comparison"]["methods"].values()))
    assert comparison["score_kind"] == "rank_derived"

    for row in per_bin:
        assert len(json.loads(row["members_json"])) == 1 + int(row["added_contig_count"])


def test_replay_config_uses_an_isolated_cache_per_arm(tmp_path):
    source = tmp_path / "template.json"
    save(
        source,
        {
            "schema_version": 2,
            "cache": "scratch",
            "datasets": {"sample": {"prepared": "prepared"}},
            "ensemble": {
                "synthetic_cuts": False,
                "training_source": "contigs",
                "min_parent_length": 32100,
                "include_unassigned": False,
            },
        },
    )
    evaluator = tmp_path / "assess.toml"
    evaluator.touch()
    campaign = tmp_path / "replay"
    script = Path(__file__).resolve().parents[1] / "tools" / "replay_v07.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "prepare",
            "--output",
            str(campaign),
            "--assess-config",
            str(evaluator),
            "--dataset",
            f"sample={source}",
        ],
        check=True,
    )
    recipes = [read(p) for p in (campaign / "sample").glob("*/config.json")]
    caches = [Path(recipe["cache"]) for recipe in recipes]
    assert len(set(caches)) == 4 and all(path.is_relative_to(tmp_path / "scratch") for path in caches)
    assert [recipe["ensemble"]["synthetic_cuts"] for recipe in recipes if "ensemble" in recipe] == [False] * 3
    for config in recipes:
        if "ensemble" in config:
            assert config["ensemble"]["training_source"] == "contigs"
            assert config["ensemble"]["min_parent_length"] == 32100
            assert config["ensemble"]["include_unassigned"] is False
