"""Synthetic controls for changing only the v0.7 fitting population."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from bincomplete import ModelArtifact, fit, prepare_dataset, propose
from bincomplete.artifacts import fingerprint, read, save, sha
from bincomplete.cli import main
from bincomplete.experiments.config import load_plan
from bincomplete.methods import V07_METHODS, recipe
from bincomplete.pipeline.examples import iter_records
from bincomplete.preflight import preflight


def policy(mode, include=False, minimum=2400):
    if mode == "bins":
        return {"training_source": mode}
    return {"training_source": mode, "include_unassigned": include, "min_parent_length": minimum}


def rows(model):
    return list(iter_records(next(model.glob("examples/*/examples.jsonl"))))


def fixture_inputs(root, lengths, *, copies=None, assigned=8):
    root.mkdir()
    rng = np.random.default_rng(42)
    sequences = ["".join(rng.choice(list("ACGT"), size)) for size in lengths]
    for duplicate, original in (copies or {}).items():
        sequences[duplicate] = sequences[original]
    (root / "assembly.fa").write_text("".join(f">c{i}\n{x}\n" for i, x in enumerate(sequences)))
    (root / "members.tsv").write_text(
        "contig_id\tbin_id\n" + "".join(f"c{i}\tb{i // 2}\n" for i in range(assigned))
    )
    (root / "cov.tsv").write_text(
        "contig_id\tmean\tvariance\n" + "".join(f"c{i}\t40\t9\n" for i in range(len(lengths)))
    )
    return {
        key: str(root / file)
        for key, file in (
            ("assembly", "assembly.fa"),
            ("memberships", "members.tsv"),
            ("coverage", "cov.tsv"),
        )
    }


def plan_kmers(config, inputs, settings):
    save(
        config,
        {
            "schema_version": 2,
            "datasets": {"sample": inputs},
            "methods": [{"method": "kmers", "settings": settings}],
        },
    )
    return preflight(config)


def test_duplicate_donors_never_leak_across_partitions(tmp_path, limits, settings):
    copies = {8 + i: i for i in range(8)} | {17: 16}
    inputs = fixture_inputs(tmp_path / "data", [2400] * 18, copies=copies)
    donor_ids = tmp_path / "donor_ids.txt"
    donor_ids.write_text("".join(f"c{i}\n" for i in reversed(range(8, 18))))
    inputs["donor_ids"] = str(donor_ids)
    data = prepare_dataset(tmp_path / "prepared", limits=limits, **inputs)
    settings["retriever"]["params"].update(min_length=100, max_length_fraction=4)
    settings["v07"] = policy("contigs", True)
    model = fit(
        data, tmp_path / "model", method="kmers", settings=settings, limits=limits, cache=tmp_path / "cache"
    )
    stats = model.manifest["training_statistics"]
    population = stats["population"]
    assert population["donors_matching_assigned"] == 8
    assert population["duplicate_donors"] == 1
    assert stats["source_weights"] == {"bins": 0, "assigned_contigs": 4, "unassigned_contigs": 1}
    assert len(model.manifest["training_sequence_hashes"]) == 5
    assert len(model.manifest["training_groups"]) == 3
    fragments = read(model.path / "training-fragments.json")["fragments"]
    assert {row["parent"] for row in fragments if int(row["parent"][1:]) >= 8} == {"c17"}
    for spec in (inputs, {"prepared": str(data.path)}):
        report = plan_kmers(tmp_path / "plan.json", spec, settings)
        assert report["ready"], report["errors"]
        assert report["training_population"]["kmers"] == population
    assert data.manifest["candidate_contigs"] == 10


def test_conflicting_assigned_sequences_fail_before_encoding(tmp_path, settings):
    inputs = fixture_inputs(tmp_path / "data", [2400] * 8, copies={2: 0})
    report = plan_kmers(tmp_path / "plan.json", inputs, settings | {"v07": policy("contigs")})
    assert not report["ready"] and "unrelated groups" in str(report["errors"])


def test_preflight_rejects_empty_negatives_and_row_overflow(tmp_path, limits, monkeypatch):
    settings = {"v07": policy("contigs", minimum=20_000)}
    config = tmp_path / "plan.json"
    inputs = fixture_inputs(tmp_path / "uniform", [20000] * 8)
    report = plan_kmers(config, inputs, settings)
    assert not report["ready"] and "eligible negatives" in str(report["errors"])
    pop = report["training_population"]["kmers"]
    assert pop["eligible_parents"] == 4 and pop["usable_parents"] == 0
    mixed = fixture_inputs(tmp_path / "mixed", [20000, 40000] * 4)
    report = plan_kmers(config, mixed, settings)
    assert report["ready"], report["errors"]
    pop = report["training_population"]["kmers"]
    assert pop["eligible_parents"] == 4 and pop["usable_parents"] == 2
    assert 0 < pop["retained_cut_episodes"] < pop["generated_cut_episodes"]
    data = prepare_dataset(tmp_path / "prepared", limits=limits, **mixed)
    options = dict(method="kmers", limits=limits, cache=tmp_path / "cache")
    model = fit(data, tmp_path / "model", settings=settings, **options)
    stats = model.manifest["training_statistics"]
    assert stats["population"] == pop and stats["rows"] == pop["training_rows"]
    assert stats["sources"] == len(model.manifest["training_sources"]) == 2
    assert set(model.manifest["training_sources"]) == {row["source"] for row in rows(model.path)}
    assert read(model.path / "summary.json")["source_weights"]["assigned_contigs"] == 2
    small = settings | {"training": {"max_training_rows": pop["training_rows"] - 1}}
    report = plan_kmers(config, {"prepared": str(data.path)}, small)
    assert not report["ready"] and "max_training_rows" in str(report["errors"])
    monkeypatch.setattr("bincomplete.pipeline.fragments.prepare_fragments", lambda *a: pytest.fail("encoded"))
    with pytest.raises(ValueError, match="max_training_rows"):
        fit(data, tmp_path / "overflow", settings=small, **options)


def test_only_sampled_originals_enter_sequence_overlap(tmp_path, limits, settings):
    inputs = fixture_inputs(tmp_path / "training", [2400, 600, 50, 50] * 2)
    Path(inputs["memberships"]).write_text(
        "contig_id\tbin_id\n" + "".join(f"c{i}\tb{i // 4}\n" for i in range(8))
    )
    data = prepare_dataset(tmp_path / "prepared", limits=limits, **inputs)
    settings["retriever"]["params"].update(min_length=100, max_length_fraction=1)
    settings["v07"] = policy("contigs", False)
    options = dict(limits=limits, cache=tmp_path / "cache")
    model = fit(data, tmp_path / "model", method="kmers", settings=settings, **options)
    assert len(model.manifest["training_sequence_hashes"]) == 4
    held_row = 2
    chosen = next(row["parent"] for row in read(model.path / "training-fragments.json")["fragments"])
    test = tmp_path / "eval.tsv"
    test.write_text(f"contig_id\tbin_id\nc{held_row}\teval\n")
    donors = tmp_path / "donors.txt"
    donors.write_text(chosen + "\n")
    other = prepare_dataset(
        tmp_path / "eval", limits=limits, donor_ids=donors, **(inputs | {"memberships": str(test)})
    )
    result = propose(model, other, tmp_path / "out", **options)
    overlap = result.manifest["overlap"]
    assert overlap["recipient_overlap"] == {}
    assert overlap["overlapping_donors"] == 1 and overlap["mode"] == "transductive"


def test_preflight_flags_one_unassigned_source(tmp_path):
    inputs = fixture_inputs(tmp_path / "inputs", [3000] * 8 + [30000])
    report = plan_kmers(tmp_path / "plan.json", inputs, {"v07": policy("contigs", True, 20000)})
    pop = report["training_population"]["kmers"]
    assert pop["contributing_groups"] == pop["usable_parents"] == pop["usable_unassigned_parents"] == 1
    assert "only one group" in str(report["warnings"])
    assert "all training positives come from unassigned donors" in str(report["warnings"])


def test_flags_do_not_upgrade_profiles_or_ignore_local_options(tmp_path, dataset, capsys):
    config = tmp_path / "plan.json"
    original = {
        "schema_version": 2,
        "datasets": {"sample": {"prepared": str(dataset.path)}},
        "methods": list(V07_METHODS),
    }
    save(config, original)
    assert "ensemble" not in load_plan(config).document
    with pytest.raises(ValueError, match="existing v0.7"):
        load_plan(config, source_overrides=policy("contigs"))
    args = ["fit", "--dataset", str(dataset.path), "--method", "kmers", "--output", str(tmp_path / "out")]
    assert main(args + ["--training-source", "bins"]) == 2
    assert "existing v0.7" in capsys.readouterr().err and not (tmp_path / "out").exists()
    save(config, original | {"preset": "ensemble_v07", "ensemble": policy("both", True)})
    with pytest.raises(ValueError, match="include.unassigned"):
        load_plan(config, source_overrides={"training_source": "contigs"})
    methods = [{"method": "kmers", "settings": {"v07": policy("contigs")}}, *V07_METHODS[1:]]
    save(config, original | {"preset": "ensemble_v07", "methods": methods})
    with pytest.raises(ValueError, match="only on the ensemble"):
        load_plan(config)


def test_matched_replay_keeps_full_reference_recipe(tmp_path, dataset):
    replay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "replay_v07.py"))
    template = tmp_path / "template.json"
    save(
        tmp_path / "local.json",
        {
            "seed": 69000,
            "retriever": {"params": {"min_length": 100}},
            "search": {"params": {"max_checks": 33}},
        },
    )
    source = {
        "schema_version": 2,
        "preset": "ensemble_v07",
        "datasets": {"sample": {"prepared": str(dataset.path)}},
        "ensemble": {
            "synthetic_cuts": False,
            "gc_max_delta_pp": 2.5,
            "gc_feature": False,
            "fragment_encoder": {"path": ".", "options": {}},
        },
        "methods": [{"method": m, "settings": "local.json", "id": "id_" + m} for m in V07_METHODS],
        "recipients": ["b0", "b3"],
    }
    save(template, source)
    original = load_plan(template).document
    frozen = tmp_path / "experiment.json"
    contract = {"configuration": original}
    save(frozen, contract | {"identity": fingerprint(contract)})
    assess = tmp_path / "assess.toml"
    assess.touch()
    root = tmp_path / "matched"
    replay["prepare"](root, [f"compact={template}", f"frozen={frozen}"], assess, policy("contigs"))
    legacy = tmp_path / "legacy"
    replay["prepare"](legacy, [f"sample={template}"], assess)
    gc = load_plan(legacy / "sample/gc-filter/config.json").document
    assert gc["ensemble"]["gc_max_delta_pp"] == 2.5
    for row in gc["methods"]:
        assert row["recipe"]["seed"] == 69000
        assert row["recipe"]["retriever"]["params"]["min_length"] == 100
        assert row["recipe"]["search"]["params"]["max_checks"] == 33
    save(tmp_path / "local.json", {"seed": 7})
    for case in ("compact", "frozen"):
        reference = load_plan(root / case / "reference/config.json").document
        training = load_plan(root / case / "training/config.json").document
        assert reference["cache"] != training["cache"]
        assert reference["ensemble"] == original["ensemble"]
        assert training["ensemble"] == original["ensemble"] | policy("contigs")
        for expected, baseline, modified in zip(
            original["methods"], reference["methods"], training["methods"], strict=True
        ):
            assert baseline == expected
            assert baseline["recipe"]["seed"] == 69000
            assert modified["recipe"] == baseline["recipe"] | {
                "v07": baseline["recipe"]["v07"] | policy("contigs")
            }
    changed = root / "frozen/training/config.json"
    save(changed, read(changed) | {"recipients": ["b1"]})
    with pytest.raises(ValueError, match="configuration changed"):
        replay["run"](root, "frozen", "training", 8)
    save(frozen, contract | {"identity": "changed"})
    with pytest.raises(ValueError, match="identity changed"):
        replay["prepare"](tmp_path / "invalid", [f"frozen={frozen}"], assess, policy("contigs"))


@pytest.mark.parametrize("mode", ["contigs", "both"])
def test_parent_choice_is_mandatory(mode, tmp_path, limits, capsys):
    output = tmp_path / "new"
    args = ["init", "--output", str(output), "--training-source", mode]
    assert main(args) == 2
    assert "--include-unassigned" in capsys.readouterr().err
    assert not output.exists()
    assert main(args + ["--include-unassigned", "no"]) == 0
    assert read(output / "experiment.json")["ensemble"] == policy(mode, False, 20_000)
    for include in (None, 0, "no"):
        with pytest.raises(ValueError, match="include.unassigned"):
            recipe("kmers", limits, {"v07": policy(mode, include)})
    for length in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="min_parent_length"):
            recipe("kmers", limits, {"v07": policy(mode, minimum=length)})
    with pytest.raises(ValueError, match="Parent options"):
        recipe("kmers", limits, {"v07": {"training_source": "bins", "include_unassigned": False}})


def test_modes_only_change_training_examples(dataset, settings, limits, tmp_path):
    settings["retriever"]["params"].update(min_length=100, max_length_fraction=4)
    models = {}
    for mode in ("original", "bins", "contigs", "both"):
        v07 = {} if mode == "original" else policy(mode)
        models[mode] = fit(
            dataset,
            tmp_path / mode,
            method="kmers",
            settings=settings | {"v07": v07},
            limits=limits,
            cache=tmp_path / "cache",
        )
    baseline = models["original"].manifest
    intact = rows(models["bins"].path)
    cuts = rows(models["contigs"].path)
    assert intact == rows(models["original"].path)
    assert intact and all(r["depth_available"] for r in intact)
    assert cuts and all(not r["depth_available"] for r in cuts)
    assert rows(models["both"].path) == intact + cuts
    assert models["both"].manifest["training_statistics"]["source_weights"] == {
        "bins": 2,
        "assigned_contigs": 4,
        "unassigned_contigs": 0,
    }
    assert len({r["source"] for r in cuts}) == 4
    for model in models.values():
        assert model.manifest["compatibility"] == baseline["compatibility"]
        assert model.manifest["training_groups"] == baseline["training_groups"]
        validation = model.manifest["training_statistics"]["validation"]
        original = baseline["training_statistics"]["validation"]
        for key in ("groups", "sampled_positives", "intact_single_sampled_positives"):
            assert validation[key] == original[key]
    with pytest.raises(ValueError, match="different completed artifact"):
        fit(
            dataset,
            models["contigs"].path,
            method="kmers",
            limits=limits,
            settings=settings | {"v07": policy("contigs", True)},
            cache=tmp_path / "cache",
        )
    for mode in ("both", "contigs"):
        with pytest.raises(ValueError, match="No eligible training parents"):
            fit(
                dataset,
                tmp_path / (mode + "-empty"),
                method="kmers",
                limits=limits,
                settings=settings | {"v07": policy(mode, minimum=2401)},
                cache=tmp_path / "cache",
            )


def test_original_singleton_random_streams_and_holdout_are_unchanged(tmp_path, settings, limits):
    inputs = fixture_inputs(tmp_path / "data", [2400] * 8)
    Path(inputs["memberships"]).write_text("contig_id\tbin_id\n" + "".join(f"c{i}\tb{i}\n" for i in range(8)))
    data = prepare_dataset(tmp_path / "prepared", limits=limits, **inputs)
    settings["retriever"]["params"].update(min_length=100, max_length_fraction=4, top_k=1)
    models = [
        fit(
            data,
            tmp_path / name,
            method="kmers",
            settings=settings | {"v07": options},
            limits=limits,
            cache=tmp_path / "cache",
        )
        for name, options in (("original", {}), ("contigs", policy("contigs")))
    ]
    first, second = models
    assert rows(first.path) == rows(second.path)
    assert read(first.path / "training-fragments.json") == read(second.path / "training-fragments.json")
    assert (
        first.manifest["training_statistics"]["validation"]
        == second.manifest["training_statistics"]["validation"]
    )
    assert first.manifest["training_statistics"]["validation"]["sampled_positives"] > 0


def test_only_selected_unassigned_donors_can_supply_positives(tmp_path, dataset, limits, settings):
    root = dataset.path.parent
    donors = tmp_path / "donors.txt"
    donors.write_text("c9\nc11\n")
    groups = tmp_path / "groups.tsv"
    groups.write_text("b0\tg0\nb1\tg0\nb2\tg2\nb3\tg3\n")
    subset = prepare_dataset(
        tmp_path / "restricted",
        assembly=root / "assembly.fa",
        coverage=root / "coverage.tsv",
        memberships=root / "members.tsv",
        groups=groups,
        donor_ids=donors,
        limits=limits,
    )
    settings["retriever"]["params"].update(min_length=100, max_length_fraction=4)
    config = tmp_path / "fit.json"
    save(config, settings | {"v07": {}})
    model = tmp_path / "model"
    assert (
        main(
            [
                "fit",
                "--dataset",
                str(subset.path),
                "--method",
                "kmers",
                "--output",
                str(model),
                "--settings",
                str(config),
                "--cache",
                str(tmp_path / "cache"),
                "--threads",
                "1",
                "--training-source",
                "both",
                "--min-parent-length",
                "2400",
                "--include-unassigned",
                "yes",
            ]
        )
        == 0
    )
    meta = read(model / "model.json")
    assert meta["training_statistics"]["unassigned_training_parents"] == 2
    ids = np.load(subset.array_path("ids.npy")).tolist()
    records = read(model / "training-fragments.json")["fragments"]
    fragments = dict(enumerate(records, len(ids)))
    assert {rec["parent"] for rec in records} == {f"c{i}" for i in [*range(8), 9, 11]}
    for row in rows(model):
        negatives = [ids[x] for x, label in zip(row["candidates"], row["labels"], strict=True) if not label]
        assert all(int(x[1:]) < 8 for x in negatives)
        if row["group"] == "g0":
            assert not set(negatives).intersection({"c0", "c1", "c2", "c3"})
        if not row["depth_available"]:
            core = fragments[row["core"][0]]
            target = fragments[row["candidates"][row["labels"].index(1)]]
            assert core["parent"] == target["parent"]
            assert core["end"] <= target["start"] or target["end"] <= core["start"]
    outcome = propose(ModelArtifact(model), subset, tmp_path / "out", limits=limits, cache=tmp_path / "cache")
    assert outcome.manifest["overlap"]["overlapping_donors"] == 2
    for item in outcome.manifest["coverage"].values():
        assert set(np.load(outcome.path / item["ranking"] / "rows.npy")) == {9, 11}


def test_preflight_observes_split_and_requires_encoder(tmp_path, dataset, capsys):
    config = tmp_path / "config.json"
    root = dataset.path.parent
    raw = {
        "assembly": str(root / "assembly.fa"),
        "memberships": str(root / "members.tsv"),
        "coverage": str(root / "coverage.tsv"),
        "embeddings": str(root / "embedding.npy"),
        "embedding_ids": str(root / "embedding_ids.txt"),
        "embedding_space": str(root / "space.json"),
    }
    for inputs in (raw, {"prepared": str(dataset.path)}):
        save(
            config,
            {
                "schema_version": 2,
                "preset": "ensemble_v07",
                "datasets": {"sample": inputs},
                "methods": [
                    {"method": method, "settings": {"retriever": {"params": {"min_length": 100}}}}
                    for method in V07_METHODS
                ],
            },
        )
        assert (
            main(
                [
                    "preflight",
                    "--config",
                    str(config),
                    "--training-source",
                    "contigs",
                    "--include-unassigned",
                    "yes",
                    "--min-parent-length",
                    "2400",
                ]
            )
            == 2
        )
        report = json.loads(capsys.readouterr().out)
        assert "fragment encoder" in str(report["errors"])
        assert report["training_population"]["kmers"]["usable_parents"] == 0
        for method in V07_METHODS[1:]:
            assert report["training_population"][method]["usable_parents"] == 10
        for pop in report["training_population"].values():
            assert pop["eligible_parents"] == 10 and pop["unassigned_parents"] == 6
            assert pop["validation_bins"] == 2 and pop["intact_bins"] == 0
        assert preflight(config, source_overrides=policy("bins"))["ready"]
        assert "No eligible training parents" in str(
            preflight(config, source_overrides=policy("both", minimum=2401))["errors"]
        )
        assert not (tmp_path / "results").exists()


def test_ensemble_training_and_proposals(tmp_path, dataset, monkeypatch):
    space = dataset.manifest["embedding"]["space"]
    mock = tmp_path / "mock.bin"
    mock.write_bytes(b"synthetic")
    monkeypatch.setattr(
        "bincomplete.representations.dna.local_contract",
        lambda path, options: (space, {str(mock): sha(mock)}),
    )
    monkeypatch.setattr("bincomplete.pipeline.fragments.fragment_runtime", lambda _: {"test": True})

    def vectors(context, encoder):
        z = np.random.default_rng(42).normal(size=(len(context.store.ids), space["dimension"]))
        return np.asarray(z / np.linalg.norm(z, axis=1, keepdims=True), np.float32)

    monkeypatch.setattr("bincomplete.representations.dna.frozen_array", vectors)
    config = tmp_path / "ensemble.json"
    save(
        config,
        {
            "schema_version": 2,
            "preset": "ensemble_v07",
            "output": "result",
            "cache": "cache",
            "resources": {"threads": 1},
            "datasets": {"sample": {"prepared": str(dataset.path)}},
            "ensemble": {"synthetic_cuts": False, "fragment_encoder": {"path": ".", "options": {}}},
            "methods": [
                {
                    "method": method,
                    "settings": {"retriever": {"params": {"min_length": 100, "max_length_fraction": 4}}},
                }
                for method in V07_METHODS
            ],
        },
    )
    assert (
        main(
            [
                "experiment",
                "--config",
                str(config),
                "--training-source",
                "contigs",
                "--min-parent-length",
                "2400",
                "--include-unassigned",
                "no",
            ]
        )
        == 0
    )
    result = read(tmp_path / "result" / "summary.json")
    assert result["status"] == "SUCCEEDED"
    assert result["ensemble"]["settings"]["include_unassigned"] is False
    assert Path(result["ensemble"]["proposals"]).is_dir()
    original = load_plan(config).document
    for row in original["methods"]:
        model = Path(result["methods"][row["id"]]["model"])
        meta = read(model / "model.json")
        for key in ("features", "classifier", "search", "retriever", "negative_sampler", "seed"):
            assert meta["recipe"][key] == row["recipe"][key]
        training = meta["training_statistics"]
        assert training["episodes"] == training["cut_training_episodes"] > 0
        assert training["validation"]["intact_single_sampled_positives"] > 0
        assert training["unassigned_training_parents"] == 0
        for r in rows(model):
            assert r["group"] not in training["validation"]["groups"]
            assert not r["depth_available"] and set(r["labels"]) == {0, 1}
            for idx, label in zip(r["candidates"], r["labels"], strict=True):
                if not label:
                    assert f"b{idx // 2}" in set(meta["training_groups"]) - {r["group"]}
