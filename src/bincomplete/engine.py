"""Train portable membership models and stream deterministic proposal artifacts."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .artifacts import complete, fingerprint, read, save, sha, verify_outputs
from .context import Context
from .data import Dataset
from .methods import recipe
from .pipeline.examples import example_artifact
from .resources import FileLock, ResourceLimits
from .retrieval.queries import EmbeddingQueries


@dataclass(frozen=True)
class ModelArtifact:
    """Reference to a fitted model or zero-fit analytic configuration.

    Parameters
    ----------
    path : Path
        Completed model artifact directory.
    """

    path: Path

    @property
    def manifest(self) -> dict[str, Any]:
        """Return the portable model contract and dataset-specific provenance."""
        verify_outputs(self.path, read(self.path / "complete.json"))
        return read(self.path / "model.json")


@dataclass(frozen=True)
class ProposalArtifact:
    """Reference to full scores and membership proposals, without verdicts.

    Parameters
    ----------
    path : Path
        Completed proposal artifact directory.
    """

    path: Path

    @property
    def manifest(self) -> dict[str, Any]:
        """Return the verified proposal artifact manifest."""
        verify_outputs(self.path, read(self.path / "complete.json"))
        return read(self.path / "proposals.json")


def _new_or_same(root: Path, identity: str) -> bool:
    marker = root / "complete.json"
    if marker.exists():
        receipt = read(marker)
        verify_outputs(root, receipt)
        if receipt["identity"] != identity:
            raise ValueError("Output contains a different completed artifact")
        return False
    if root.exists() and any(root.iterdir()):
        raise ValueError("Incomplete output exists; preserve it and choose a new output directory")
    root.mkdir(parents=True, exist_ok=True)
    return True


def fit(
    dataset: Dataset,
    output: str | Path,
    *,
    method: str,
    settings: dict[str, Any] | None = None,
    limits: ResourceLimits | None = None,
    cache: str | Path | None = None,
) -> ModelArtifact:
    """Fit one method using supplied original memberships, without quality labels.

    Parameters
    ----------
    dataset : Dataset
        Original multi-contig training bins and their representations.
    output : path-like
        Model output directory. Existing artifacts are reused only by exact identity.
    method : str
        Explicit method profile; ``cosine`` records zero optimizer calls.
    settings : dict, optional
        Explicit overrides for method parameters.
    limits : ResourceLimits, optional
        Training allocation, thread and cache limits.
    cache : path-like, optional
        Rebuildable representation cache directory.

    Returns
    -------
    ModelArtifact
        Model, complete method contract and immutable source provenance.
    """
    limits = limits or ResourceLimits()
    spec = recipe(method, limits, settings)
    method = spec["method"]
    root = Path(output).resolve()
    with FileLock(root.with_name(root.name + ".fit.lock")):
        context = Context(dataset, spec, root, cache, limits)
        try:
            compatibility = context.compatibility()
            sources, groups = context.store.sources(include_single="v07" in spec)
            validation = []
            encoder = None
            negative_sources = None
            mode = spec.get("v07", {}).get("training_source")
            if "v07" in spec:
                from .pipeline.fragments import fragment_encoder, split_sources

                sources, validation = split_sources(sources, groups, spec["seed"])
                synthetic_cuts = spec["v07"].get("synthetic_cuts", True)
                if mode:
                    from .pipeline.training import plan_training

                    negative_sources = sources
                    sources, groups, population, issues = plan_training(
                        sources, validation, groups, context.store, spec
                    )
                    if issues:
                        raise ValueError(". ".join(issues))
                # The explicit switch affects fitting only. Keep the v0.7 holdout as declared.
                all_sources = sources + validation
                fragment_sources = sources if mode and not synthetic_cuts else all_sources
                if (mode or synthetic_cuts) and any(len(r["members"]) == 1 for r in fragment_sources):
                    encoder = fragment_encoder(context)
                if mode in ("contigs", "both") and method != "kmers" and encoder is None:
                    raise ValueError("Contig training requires a compatible local fragment encoder")
                if not mode and (not synthetic_cuts or (method != "kmers" and encoder is None)):
                    if not any(len(source["members"]) >= 2 for source in all_sources):
                        if not synthetic_cuts:
                            raise ValueError(
                                "Training with synthetic cuts disabled needs a multi-contig source"
                            )
                        raise ValueError("Configure a compatible fragment encoder for single-contig training")
                    if not any(len(source["members"]) >= 2 for source in sources):
                        sources, validation = all_sources, []
            runtime = {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "joblib")}
            if encoder is not None:
                from .pipeline.fragments import fragment_runtime

                runtime["fragment_encoder"] = fragment_runtime(encoder["execution"]["device"])
            if method == "single":
                from .numerical import torch_execution

                runtime["torch"] = version("torch")
                runtime["torch_execution"] = torch_execution(spec["scorer"]["params"]["device"])
            identity = fingerprint(
                {
                    "dataset": context.store.manifest["identity"],
                    "recipe": spec,
                    "compatibility": compatibility,
                    **({"fragment_encoder": encoder} if "v07" in spec else {}),
                    "runtime": runtime,
                    "implementation": context.code,
                }
            )
            if not _new_or_same(root, identity):
                return ModelArtifact(root)
            pool_sources = sources if negative_sources is None else negative_sources
            if method != "cosine" and len({groups[r["genome_id"]] for r in pool_sources}) < 2:
                raise ValueError("Training requires sources from at least two unrelated groups")
            fragments = None
            if "v07" in spec:
                from .pipeline.fragments import prepare_fragments

                fragments = prepare_fragments(context, fragment_sources, encoder)
            scorer = context.components["scorer"]
            stats = {"rows": 0, "episodes": 0}
            if method != "cosine":
                example_path, stats = example_artifact(
                    context, sources, groups, negative_sources=negative_sources
                )
                if mode:
                    if (
                        population["training_rows"] != stats["rows"]
                        or population["training_positives"] != stats["positives"]
                        or population["training_episodes"] != stats["episodes"]
                        or population["retained_cut_episodes"] != stats["cut_training_episodes"]
                    ):
                        raise ValueError("Training examples differ from the planned v0.7 population")
                    sources = [r for r in sources if stats["source_mass"].get(r["genome_id"])]
                    donors = sum(bool(r.get("unassigned")) for r in sources)
                    intact = sum(len(r["members"]) > 1 for r in sources)
                    stats.update(
                        population=population,
                        unassigned_training_parents=donors,
                        intact_training_episodes=stats["episodes"] - stats["cut_training_episodes"],
                        source_weights={
                            "bins": intact,
                            "assigned_contigs": len(sources) - donors - intact,
                            "unassigned_contigs": donors,
                        },
                    )
                scorer.fit(context, example_path, stats, root, sources, groups)
                if mode:
                    summary = root / "summary.json"
                    save(
                        summary,
                        read(summary) | {"population": population, "source_weights": stats["source_weights"]},
                    )
                if fragments is not None:
                    from .pipeline.examples import examples

                    positives = recovered = 0
                    intact_single_positives = intact_single_recovered = 0
                    for sample in examples(context, validation, groups):
                        if not sample.labels.any() or sample.labels.all():
                            continue
                        features = context.features.transform(
                            sample.episode.core,
                            sample.candidates,
                            context.store,
                            depth_available=sample.episode.depth_available,
                        ).values
                        values = scorer.classifier.predict_scores(features)
                        order = np.lexsort((context.store.ids[sample.candidates], -values))
                        sample_positives = int(sample.labels.sum())
                        sample_recovered = int(sample.labels[order[:5]].sum())
                        positives += sample_positives
                        recovered += sample_recovered
                        if sample.episode.depth_available and len(sample.episode.core) == 1:
                            intact_single_positives += sample_positives
                            intact_single_recovered += sample_recovered
                    stats = stats | {
                        "fragments": fragments,
                        "validation": {
                            "groups": sorted({groups[source["genome_id"]] for source in validation}),
                            "sampled_positives": positives,
                            "sampled_recall_at_5": recovered / positives if positives else None,
                            "intact_single_sampled_positives": intact_single_positives,
                            "intact_single_sampled_recall_at_5": (
                                intact_single_recovered / intact_single_positives
                                if intact_single_positives
                                else None
                            ),
                        },
                    }
                    (root / "training-fragments.fasta").unlink(missing_ok=True)
                # These matrices are rebuildable fit scratch, not the trained model.
                for name in ("features.npy", "labels.npy", "weights.npy"):
                    (root / name).unlink(missing_ok=True)
            joblib.dump(scorer, root / "scorer.partial.joblib", compress=0)
            (root / "scorer.partial.joblib").replace(root / "scorer.joblib")
            if mode:
                # Count parent sequences even when both example rows are artificial.
                # Include original candidates actually sampled as negatives.
                trained_rows = np.union1d(
                    np.asarray(stats.pop("original_candidates"), dtype=int),
                    context.store.indices([name for r in sources for name in r["members"]]),
                )
                stats["negative_pool_groups"] = sorted({groups[r["genome_id"]] for r in pool_sources})
                exposed = set(trained_rows)
                stats["exposed_assigned_groups"] = sorted(
                    {
                        groups[r["genome_id"]]
                        for r in pool_sources
                        if any(context.store.lookup[name] in exposed for name in r["members"])
                    }
                )
            else:
                trained_rows = (
                    np.unique(np.concatenate([context.store.indices(r["members"]) for r in pool_sources]))
                    if pool_sources
                    else np.array([], int)
                )
            source_hashes = (
                sorted(
                    {
                        bytes(value).decode("ascii")
                        for value in context.store.maps["sequence_hashes"][trained_rows]
                    }
                )
                if method != "cosine"
                else []
            )
            manifest = {
                "schema_version": 2,
                "method": method,
                "recipe": spec,
                "compatibility": compatibility,
                **({"fragment_encoder": encoder} if encoder is not None else {}),
                "runtime": runtime,
                "implementation": context.code,
                "training_dataset": str(dataset.path.resolve()),
                "training_identity": context.store.manifest["identity"],
                "training_sources": [r["genome_id"] for r in sources] if method != "cosine" else [],
                "training_groups": sorted({groups[r["genome_id"]] for r in sources})
                if method != "cosine"
                else [],
                "training_sequence_hashes": source_hashes,
                "training_groups_declared": context.store.manifest.get("groups_declared", False),
                "learned": method != "cosine",
                "optimizer_calls": 0 if method == "cosine" else None,
                "labels": {
                    "contigs": "nonoverlapping fragments of one parent contig",
                    "both": "original within-bin membership and same-parent fragments",
                }.get(mode, "original within-bin membership"),
                "training_statistics": stats,
                "scorer_sha256": sha(root / "scorer.joblib"),
            }
            save(root / "model.json", manifest)
            context.status("complete", method=method)
            complete(root, {"kind": "model", "identity": identity})
            return ModelArtifact(root)
        finally:
            context.close()


def _overlap(model: dict[str, Any], context: Context, recipients: list[str]) -> dict[str, Any]:
    train_hashes = set(model["training_sequence_hashes"])
    shared = {}
    for name in recipients:
        rows = context.store.indices(context.store.manifest["bins"][name])
        count = sum(
            bytes(value).decode("ascii") in train_hashes
            for value in context.store.maps["sequence_hashes"][rows]
        )
        if count:
            shared[name] = count
    exposed_groups = model.get("training_statistics", {}).get(
        "exposed_assigned_groups", model["training_groups"]
    )
    shared_groups = (
        sorted(set(exposed_groups) & {context.store.manifest["groups"][name] for name in recipients})
        if model.get("training_groups_declared") and context.store.manifest.get("groups_declared")
        else []
    )
    hashes = context.store.maps["sequence_hashes"]
    donor_overlap = sum(
        bytes(hashes[row]).decode("ascii") in train_hashes for row in context.store.maps["pool"]
    )
    return {
        "mode": "transductive"
        if shared or shared_groups or donor_overlap
        else "no_exact_sequence_overlap_detected",
        "overlapping_donors": donor_overlap,
        "recipient_overlap": shared,
        "overlapping_recipients": len(shared),
        "shared_declared_groups": shared_groups,
        "note": "Overlap is allowed and reported; absence of exact matches does not prove biological independence.",
    }


def eligibility_settings(spec: dict[str, Any]) -> dict[str, Any]:
    """Parameters that determine the common full-pool eligibility."""
    params = spec["retriever"]["params"]
    return {key: params[key] for key in ("min_length", "max_length_fraction", "coverage_fold")}


def filter_by_gc(core: np.ndarray, candidates: np.ndarray, context: Context, limit: float) -> np.ndarray:
    from .features.gc import gc_difference

    delta = gc_difference(core, candidates, context.representation("gc"), context.store.lengths)
    # Keep unknown GC eligible and allow numerical roundoff exactly at the boundary.
    return candidates[(delta <= limit + 1e-12) | np.isnan(delta)]


def propose(
    model: ModelArtifact,
    dataset: Dataset,
    output: str | Path,
    *,
    recipients: list[str] | None = None,
    limits: ResourceLimits | None = None,
    cache: str | Path | None = None,
    _ranking_only: bool = False,
    _shared_ranking: ProposalArtifact | None = None,
    _gc_max_delta_pp: float | None = None,
) -> ProposalArtifact:
    """Rank donors and save membership proposals without invoking evaluation tools.

    Parameters
    ----------
    model : ModelArtifact
        Completed model; no fitting occurs during proposal generation.
    dataset : Dataset
        Recipient bins and candidate pool, possibly from another assembly.
    output : path-like
        New proposal artifact directory.
    recipients : list of str, optional
        Explicit recipient bin IDs; default is every supplied bin.
    limits : ResourceLimits, optional
        Current allocation and thread limits.
    cache : path-like, optional
        Rebuildable representation cache directory.

    Returns
    -------
    ProposalArtifact
        Full saved score vectors, ordered donors and finite addition proposals.
    """
    limits = limits or ResourceLimits()
    metadata = model.manifest
    spec = deepcopy(metadata["recipe"])
    spec["resources"].update(
        memory_gib=limits.memory_gib,
        threads=limits.threads,
        cache_gib=limits.cache_gib,
        chunk_size=limits.chunk_size,
    )
    spec["retriever"]["params"]["chunk_size"] = limits.chunk_size
    root = Path(output).resolve()
    with FileLock(root.with_name(root.name + ".propose.lock")):
        context = Context(dataset, spec, root, cache, limits)
        try:
            if context.compatibility() != metadata["compatibility"]:
                raise ValueError("Model feature formulas or encoder-space contract differ from this dataset")
            selected = sorted(context.store.manifest["bins"] if recipients is None else recipients)
            if len(selected) != len(set(selected)) or not set(selected) <= set(
                context.store.manifest["bins"]
            ):
                raise ValueError("Recipients must be unique supplied bin IDs")
            shared = _shared_ranking.manifest if _shared_ranking is not None else None
            if (_ranking_only or shared is not None or _gc_max_delta_pp is not None) and "v07" not in spec:
                raise ValueError("Shared ranking requires a v0.7 classifier")
            if shared is not None and (
                not shared.get("ranking_only")
                or shared["dataset_identity"] != context.store.manifest["identity"]
                or set(shared["coverage"]) != set(selected)
                or shared["gc_max_delta_pp"] != _gc_max_delta_pp
                or shared["eligibility"] != eligibility_settings(spec)
            ):
                raise ValueError("Shared donor pool is incompatible with the classifier")
            identity = fingerprint(
                {
                    "model": sha(model.path / "model.json"),
                    "dataset": context.store.manifest["identity"],
                    "recipients": selected,
                    **(
                        {
                            "ranking_only": _ranking_only,
                            "gc_max_delta_pp": _gc_max_delta_pp,
                            "shared": sha(_shared_ranking.path / "complete.json")
                            if _shared_ranking
                            else None,
                        }
                        if "v07" in spec
                        else {}
                    ),
                    "implementation": context.code,
                }
            )
            if not _new_or_same(root, identity):
                return ProposalArtifact(root)
            scorer = joblib.load(model.path / "scorer.joblib")
            pool = context.store.maps["pool"]
            overlap = _overlap(metadata, context, selected)
            counts = {}
            proposals = 0
            with (root / "memberships.partial.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for number, name in enumerate(selected):
                    core = context.store.indices(context.store.manifest["bins"][name])
                    limits.require(
                        len(core) * 136 * 64 + limits.chunk_size * 136 * 128, "Feature and scoring buffers"
                    )
                    queries = None
                    if shared is not None and _shared_ranking is not None:
                        candidates = np.load(
                            _shared_ranking.path / shared["coverage"][name]["ranking"] / "rows.npy",
                            allow_pickle=False,
                        )
                    elif spec["method"] == "single":
                        import torch

                        old_threads = torch.get_num_threads()
                        torch.set_num_threads(min(2, limits.threads))
                        try:
                            limits.require(
                                len(core) ** 2 * scorer.heads * 16 + len(core) * scorer.width * 64,
                                "Single-query attention",
                            )
                            queries = scorer.predict_queries(core, context)
                        finally:
                            torch.set_num_threads(old_threads)
                        retriever = EmbeddingQueries(
                            **{
                                k: v
                                for k, v in spec["retriever"]["params"].items()
                                if k not in {"metric", "summary", "weights"}
                            }
                        )
                        candidates = retriever.retrieve_queries(
                            queries,
                            core,
                            pool,
                            context.representation("embedding"),
                            context.store,
                            context.representation_id("embedding"),
                        ).indices
                    elif spec["pool_policy"] == "full":
                        candidates = context.components["retriever"].eligible(core, pool, context.store)
                        if spec["method"] == "cosine":
                            queries = scorer.predict_queries(core, context)
                    else:
                        candidates = context.retrieve(core, pool).indices
                    before_gc = (
                        shared["coverage"][name]["eligible_before_gc"]
                        if shared is not None
                        else len(candidates)
                    )
                    if shared is None and _gc_max_delta_pp is not None:
                        candidates = filter_by_gc(core, candidates, context, _gc_max_delta_pp)
                    folder = root / "rankings" / fingerprint(name)
                    folder.mkdir(parents=True, exist_ok=True)
                    np.save(folder / "rows.npy", candidates)
                    scores = np.lib.format.open_memmap(
                        folder / "scores.npy", mode="w+", dtype="float64", shape=(len(candidates),)
                    )
                    best, best_scores = np.array([], np.int64), np.array([], float)
                    try:
                        with threadpool_limits(limits=limits.threads):
                            for start in range(0, len(candidates), limits.chunk_size):
                                block = candidates[start : start + limits.chunk_size]
                                if queries is not None:
                                    q = np.asarray(queries.values)
                                    x = np.asarray(context.representation("embedding")[block], np.float32)
                                    if spec["method"] == "cosine":
                                        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
                                        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                                        values = (x @ q.T).max(1)
                                    else:
                                        old_threads = torch.get_num_threads()
                                        torch.set_num_threads(min(2, limits.threads))
                                        try:
                                            with torch.inference_mode():
                                                tensor = torch.as_tensor(x, device=scorer.device)
                                                query = torch.as_tensor(q, device=scorer.device)
                                                values = (tensor @ query.T).amax(1).cpu().numpy()
                                        finally:
                                            torch.set_num_threads(old_threads)
                                else:
                                    values = np.asarray(scorer.score(core, block, context))
                                if values.shape != (len(block),) or not np.isfinite(values).all():
                                    raise ValueError("Scorer violated its finite-vector contract")
                                scores[start : start + len(block)] = values
                                if _ranking_only:
                                    continue
                                joined, costs = np.r_[best, block], np.r_[best_scores, values]
                                retained = max(20, context.components["search"].fallback_singletons)
                                limits.require(
                                    retained * 128 + context.reserved_bytes, "Retained ranking buffers"
                                )
                                order = np.lexsort((context.store.ids[joined], -costs))[:retained]
                                best, best_scores = joined[order], costs[order]
                        scores.flush()
                    finally:
                        scores._mmap.close()
                    emitted = 0
                    for proposal in (
                        ()
                        if _ranking_only
                        else context.components["search"].propose(core, best, context.store)
                    ):
                        members = sorted(str(context.store.ids[i]) for i in proposal.pop("indices"))
                        proposal["added"] = sorted(str(context.store.ids[i]) for i in proposal["added"])
                        proposal.update(
                            recipient=name,
                            members=members,
                            method=spec["method"],
                            dataset_identity=context.store.manifest["identity"],
                        )
                        proposal["proposal_id"] = fingerprint(
                            {"artifact": identity, "recipient": name, "members": members}
                        )
                        stream.write(json.dumps(proposal, sort_keys=True) + "\n")
                        proposals += 1
                        emitted += 1
                    counts[name] = {
                        "scored": len(candidates),
                        **({"eligible_before_gc": before_gc} if "v07" in spec else {}),
                        "proposals": emitted,
                        "ranking": folder.relative_to(root).as_posix(),
                    }
                    context.status(
                        "proposing", completed_recipients=number + 1, total_recipients=len(selected)
                    )
            (root / "memberships.partial.jsonl").replace(root / "memberships.jsonl")
            save(
                root / "proposals.json",
                {
                    "schema_version": 2,
                    "dataset": str(dataset.path.resolve()),
                    "dataset_identity": context.store.manifest["identity"],
                    "model": str(model.path.resolve()),
                    "model_sha256": sha(model.path / "model.json"),
                    "method": spec["method"],
                    "search": spec["search"],
                    "coverage": counts,
                    "proposal_count": proposals,
                    "overlap": overlap,
                    "implementation": context.code,
                    "verdicts": "external tools only",
                    **(
                        {
                            "ranking_only": _ranking_only,
                            "gc_max_delta_pp": _gc_max_delta_pp,
                            "eligibility": eligibility_settings(spec),
                        }
                        if "v07" in spec
                        else {}
                    ),
                },
            )
            context.status("complete", proposal_count=proposals)
            complete(root, {"kind": "proposals", "identity": identity})
            return ProposalArtifact(root)
        finally:
            context.close()


def run(
    training: Dataset,
    recipients: Dataset,
    output: str | Path,
    *,
    method: str,
    settings: dict[str, Any] | None = None,
    limits: ResourceLimits | None = None,
    cache: str | Path | None = None,
) -> ProposalArtifact:
    """Fit and propose one explicit method, releasing training buffers before inference.

    Parameters
    ----------
    training, recipients : Dataset
        Training and recipient datasets; overlap is permitted and disclosed.
    output : path-like
        Parent for the model and proposal artifacts.
    method : str
        Explicit method name.
    settings : dict, optional
        Explicit training and proposal profile settings.
    limits : ResourceLimits, optional
        Recruitment resource limits.
    cache : path-like, optional
        Derived representation cache directory.

    Returns
    -------
    ProposalArtifact
        Membership proposals ready for separate external evaluation.
    """
    root = Path(output)
    fitted = fit(training, root / "model", method=method, settings=settings, limits=limits, cache=cache)
    return propose(fitted, recipients, root / "proposals", limits=limits, cache=cache)
