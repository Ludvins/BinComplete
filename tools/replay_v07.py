"""Prepare, run and summarize matched BinComplete v0.7 replay arms on the cluster."""

import argparse
import csv
import re
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

from bincomplete.artifacts import fingerprint, read, save, sha
from bincomplete.assessment_inputs import Catalog
from bincomplete.experiments.config import PATH_INPUTS, load_plan
from bincomplete.methods import (
    SOURCE_KEYS,
    TRAINING_SOURCES,
    V07_METHODS,
    normalize_method,
    source_settings,
)
from bincomplete.resources import FileLock, ResourceLimits

ARMS = {
    "baseline": None,
    "ensemble": {"gc_feature": False, "gc_filter": False},
    "gc-feature": {"gc_feature": True, "gc_filter": False},
    "gc-filter": {"gc_feature": True, "gc_filter": True},
}
MATCHED = ("reference", "training")


def absolute(path, directory):
    return str((directory / Path(path).expanduser()).resolve())


def comparison_key(document):
    """Compare every resolved numerical and input setting except the source policy."""
    common = {
        key: deepcopy(document[key])
        for key in ("resources", "datasets", "training", "evaluation", "recipients", "on_error", "ensemble")
    }
    common["methods"] = [
        {key: deepcopy(row[key]) for key in ("id", "method", "recipe")} for row in document["methods"]
    ]
    for key in SOURCE_KEYS:
        common["ensemble"].pop(key, None)
        for row in common["methods"]:
            row["recipe"]["v07"].pop(key, None)
    return fingerprint(common)


def reference_plan(path, original):
    if "configuration" in original:
        contract = dict(original)
        if contract.pop("identity", None) != fingerprint(contract):
            raise ValueError("Frozen experiment identity changed")
        document = contract["configuration"]
    else:
        document = load_plan(path).document
    if "ensemble" not in document or source_settings(document["ensemble"]):
        raise ValueError("Use the original v0.7 ensemble as the matched reference")
    return document


def matched_config(reference, policy, cache):
    # Schema 1 resolves without consulting any current workstation defaults.
    config = {
        key: deepcopy(reference[key])
        for key in (
            "schema_version",
            "resources",
            "datasets",
            "training",
            "evaluation",
            "recipients",
            "on_error",
        )
    }
    config.update(
        output="experiment",
        cache=str(cache),
        ensemble=reference["ensemble"] | policy,
        methods=[{key: row[key] for key in ("id", "method", "settings")} for row in reference["methods"]],
    )
    return config


def prepare(output, datasets, assess_config, policy=None):
    assess_config = Path(assess_config).resolve(strict=True)
    templates = {}
    for argument in datasets:
        name, equals, source = argument.partition("=")
        if not equals or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name in templates:
            raise ValueError("Each dataset needs a unique NAME=experiment.json")
        path = Path(source).resolve(strict=True)
        original = read(path)
        if policy:
            templates[name] = (reference_plan(path, original), source_settings(policy))
            continue
        if original.get("schema_version") != 2:
            raise ValueError(f"Use a compact schema 2 JSON experiment for {name}")
        for key in ("cache", "global_config", "recipients"):
            if isinstance(original.get(key), str):
                original[key] = absolute(original[key], path.parent)
        for spec in original["datasets"].values():
            for key in (PATH_INPUTS | {"prepared"}) & spec.keys():
                spec[key] = absolute(spec[key], path.parent)
        for entry in original.get("methods", []):
            if isinstance(entry, dict) and isinstance(entry.get("settings"), str):
                entry["settings"] = absolute(entry["settings"], path.parent)
        ensemble = original.pop("ensemble", {})
        settings = {"synthetic_cuts": ensemble.get("synthetic_cuts", True), **source_settings(ensemble)}
        if "gc_max_delta_pp" in ensemble:
            settings["gc_max_delta_pp"] = ensemble["gc_max_delta_pp"]
        encoder = ensemble.get("fragment_encoder")
        if encoder:
            encoder["path"] = absolute(encoder["path"], path.parent)
            settings["fragment_encoder"] = encoder
        templates[name] = (original, settings)
    output.mkdir(parents=True, exist_ok=False)
    checks = {}
    for name, (base, settings) in templates.items():
        if policy:
            checks[name] = {}
            for arm in MATCHED:
                folder = output / name / arm
                folder.mkdir(parents=True)
                cache = output / "cache" / name / arm
                desired = settings if arm == "training" else {}
                path = folder / "config.json"
                save(path, matched_config(base, desired, cache))
                resolved = load_plan(path).document
                if (
                    comparison_key(resolved) != comparison_key(base)
                    or source_settings(resolved["ensemble"]) != desired
                ):
                    raise ValueError(f"{name}/{arm} differs from the original v0.7 settings")
                checks[name][arm] = sha(path)
            continue
        for arm, switches in ARMS.items():
            folder = output / name / arm
            folder.mkdir(parents=True)
            config = deepcopy(base)
            config["output"] = "experiment"
            cache = output / "cache"
            if "cache" in config:
                cache = Path(config["cache"]) / "replay-v07" / fingerprint(str(output))[:16]
            config["cache"] = str(cache / name / arm)
            config["preset"] = "ensemble_v07" if switches is not None else "standard_v1"
            if switches is not None:
                if "methods" in config:
                    configured = {}
                    for entry in config["methods"]:
                        method = normalize_method(entry if isinstance(entry, str) else entry["method"])
                        if method in V07_METHODS:
                            if method in configured:
                                raise ValueError("Replay needs one configuration per ensemble classifier")
                            configured[method] = entry
                    config["methods"] = [configured.get(method, method) for method in V07_METHODS]
                config["ensemble"] = switches | settings
            save(folder / "config.json", config)
    save(
        output / "campaign.json",
        {
            "datasets": list(templates),
            "arms": list(MATCHED if policy else ARMS),
            **({"config_sha256": checks} if policy else {}),
            "assess_config": str(assess_config),
            "assess_sha256": sha(assess_config),
        },
    )


def run(output, dataset, arm, max_rounds):
    campaign = read(output / "campaign.json")
    if dataset not in campaign["datasets"] or arm not in campaign["arms"]:
        raise ValueError("Dataset or arm is absent from the campaign")
    assess_config = Path(campaign["assess_config"])
    if sha(assess_config) != campaign["assess_sha256"]:
        raise ValueError("Assessment configuration changed after campaign preparation")
    folder = output / dataset / arm
    if "config_sha256" in campaign and sha(folder / "config.json") != campaign["config_sha256"][dataset][arm]:
        raise ValueError("Matched replay configuration changed after preparation")
    with FileLock(folder / "replay.lock", blocking=False):
        _run_arm(folder, assess_config, max_rounds)


def _run_arm(folder, assess_config, max_rounds):
    timing = folder / "runtime.json"
    metrics = read(timing) if timing.exists() else {}
    if "max_rounds" in metrics and metrics["max_rounds"] != max_rounds:
        raise ValueError("Use the same max-rounds setting when resuming a replay")
    metrics["max_rounds"] = max_rounds
    commands = {
        "experiment_seconds": ["experiment", "--config", str(folder / "config.json")],
        "assessment_seconds": [
            "assess",
            "--experiment",
            str(folder / "experiment"),
            "--config",
            str(assess_config),
            "--output",
            str(folder / "assessment"),
            "--mode",
            "greedy",
            "--max-rounds",
            str(max_rounds),
        ],
    }
    for name, command in commands.items():
        if metrics.get(name + "_complete"):
            continue
        start = time.monotonic()
        try:
            subprocess.run([sys.executable, "-m", "bincomplete", *command], check=True)
            metrics[name + "_complete"] = True
        finally:
            metrics[name] = metrics.get(name, 0.0) + time.monotonic() - start
            save(timing, metrics)


def checkm2_calls(assessment):
    return sum(
        1
        for directory in assessment.rglob("checkm2-*")
        if directory.is_dir() and (directory / "stdout.log").is_file()
    )


def summarize(output):
    campaign = read(output / "campaign.json")
    records = []
    budgets = set()
    assessors = set()
    for dataset in campaign["datasets"]:
        populations = set()
        for arm in campaign["arms"]:
            folder = output / dataset / arm
            metrics = read(folder / "runtime.json")
            if not metrics.get("assessment_seconds_complete"):
                raise ValueError(f"Incomplete replay arm: {dataset}/{arm}")
            budgets.add(metrics["max_rounds"])
            assessment = folder / "assessment"
            summary = read(assessment / "summary.json")
            if summary["state"] not in {"COMPLETE", "STOPPED"}:
                raise ValueError(f"Assessment is incomplete: {dataset}/{arm}")
            contract = read(assessment / "contract.json")
            assessors.add(
                fingerprint(
                    {
                        "evaluator": contract["evidence"]["evaluator"],
                        "implementation": contract["evidence"]["implementation"],
                        "batch_size": contract["batch_size"],
                        "mode": contract["mode"],
                    }
                )
            )
            catalog = Catalog.load(folder / "experiment", ResourceLimits())
            populations.add(catalog.dataset.manifest["identity"])
            single = {name for name, members in catalog.originals.items() if len(members) == 1}
            with (assessment / "before-after.tsv").open(encoding="utf-8", newline="") as file:
                gains = [row for row in csv.DictReader(file, delimiter="\t") if row["hq_gain"] == "1"]
            with (assessment / "assessment.tsv").open(encoding="utf-8", newline="") as file:
                checks = [row for row in csv.DictReader(file, delimiter="\t") if row["matched_batch"]]
            single_gains = [row for row in gains if row["bin_id"] in single]

            def early(rows):
                return sum(
                    bool(match and int(match[1]) <= 2)
                    for row in rows
                    if (match := re.search(r"round-(\d+)", row["matched_batch"]))
                )

            records.append(
                {
                    "dataset": dataset,
                    "arm": arm,
                    "hq_gains": len(gains),
                    "hq_gains_by_round_2": early(gains),
                    "rounds": summary["rounds_completed"],
                    "checkm2_invocation_attempts": checkm2_calls(assessment),
                    "candidate_constructions_checked": len(checks),
                    "single_contig_bins": len(single),
                    "single_contig_hq_gains": len(single_gains),
                    "single_contig_hq_gains_by_round_2": early(single_gains),
                    "single_contig_constructions_checked": sum(row["bin_id"] in single for row in checks),
                    "experiment_seconds": round(metrics["experiment_seconds"], 2),
                    "assessment_seconds": round(metrics["assessment_seconds"], 2),
                    "total_seconds": round(metrics["experiment_seconds"] + metrics["assessment_seconds"], 2),
                }
            )
        if len(populations) != 1:
            raise ValueError(f"Replay arms used different prepared populations: {dataset}")
    if len(budgets) != 1:
        raise ValueError("Replay arms used different round budgets")
    if len(assessors) != 1:
        raise ValueError("Replay arms used different evaluator contracts")
    target = output / "results.csv"
    with target.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("prepare")
    setup.add_argument("--output", required=True, type=Path)
    setup.add_argument("--dataset", required=True, action="append")
    setup.add_argument("--assess-config", required=True)
    setup.add_argument("--training-source", choices=TRAINING_SOURCES)
    setup.add_argument("--min-parent-length", type=int)
    setup.add_argument("--include-unassigned", choices=("yes", "no"))
    job = sub.add_parser("run")
    job.add_argument("--output", required=True, type=Path)
    job.add_argument("--dataset", required=True)
    job.add_argument("--arm", required=True, choices=(*ARMS, *MATCHED))
    job.add_argument("--max-rounds", required=True, type=int)
    report = sub.add_parser("summarize")
    report.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    if options.command == "prepare":
        policy = {k: v for k, v in vars(options).items() if k in SOURCE_KEYS and v is not None}
        if "include_unassigned" in policy:
            policy["include_unassigned"] = options.include_unassigned == "yes"
        try:
            prepare(options.output.resolve(), options.dataset, options.assess_config, source_settings(policy))
        except ValueError as error:
            parser.error(str(error))
    elif options.command == "run":
        if options.max_rounds < 1:
            parser.error("--max-rounds must be positive")
        run(options.output.resolve(), options.dataset, options.arm, options.max_rounds)
    else:
        summarize(options.output.resolve())


if __name__ == "__main__":
    main()
