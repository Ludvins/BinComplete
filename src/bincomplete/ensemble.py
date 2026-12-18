"""Equal-weight donor rank aggregation and one shared assessment queue."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from .artifacts import complete, fingerprint, save, sha
from .core import build
from .data import Dataset
from .engine import ProposalArtifact, _new_or_same
from .methods import V07_METHODS
from .prioritization import ENSEMBLE_PRIORITY, proposal_priorities
from .resources import FileLock, ResourceLimits

ENSEMBLE_METHOD = "ensemble_v07"


def rank_donors(names: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return one-based component midranks and the order of the combined donor list."""
    if scores.shape != (len(names), len(V07_METHODS)) or not np.isfinite(scores).all():
        raise ValueError("Expected three aligned finite classifier scores per donor")
    if not len(names):
        return np.empty_like(scores), np.empty(0, dtype=int)
    ranks = rankdata(-scores, method="average", axis=0)
    order = np.lexsort((names, ranks.max(axis=1), ranks.sum(axis=1)))
    return ranks, order


def _mapped(path: Path, stack: ExitStack) -> Any:
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    stack.callback(rows._mmap.close)
    return rows


def propose_ensemble(
    components: list[ProposalArtifact],
    dataset: Dataset,
    output: Path,
    *,
    limits: ResourceLimits,
) -> ProposalArtifact:
    """Publish one proposal artifact from three verified full-pool score artifacts."""
    artifacts = [item.manifest for item in components]
    population = dataset.verify()
    if tuple(m["method"] for m in artifacts) != V07_METHODS:
        raise ValueError("Need one score artifact per v0.7 classifier in recipe order")
    first = artifacts[0]
    for manifest in artifacts:
        if (
            not manifest.get("ranking_only")
            or manifest["dataset_identity"] != population["identity"]
            or manifest["gc_max_delta_pp"] != first["gc_max_delta_pp"]
            or manifest["eligibility"] != first["eligibility"]
            or manifest["coverage"].keys() != first["coverage"].keys()
            or manifest["search"] != first["search"]
        ):
            raise ValueError("Classifier score artifacts have different ensemble inputs")
    component_overlap = {manifest["method"]: manifest["overlap"] for manifest in artifacts}
    overlapping = {name for info in component_overlap.values() for name in info["recipient_overlap"]}
    shared_groups = sorted(
        {group for info in component_overlap.values() for group in info["shared_declared_groups"]}
    )
    overlap = {
        "mode": "transductive"
        if any(info["mode"] == "transductive" for info in component_overlap.values())
        else "no_exact_sequence_overlap_detected",
        "overlapping_recipients": len(overlapping),
        "shared_declared_groups": shared_groups,
        "components": component_overlap,
        "note": "Counts cover overlap with any component; per-recipient sequence counts are component-specific.",
    }
    search = build("search", first["search"])
    if not hasattr(search, "options"):
        raise ValueError("Ensemble requires expanded_ranked_alternatives")
    sources = [
        {
            "method": manifest["method"],
            "proposals": str(component.path.resolve()),
            "receipt_sha256": sha(component.path / "complete.json"),
            "model": manifest["model"],
            "model_sha256": manifest["model_sha256"],
        }
        for component, manifest in zip(components, artifacts, strict=True)
    ]
    identity = fingerprint(
        {
            "dataset": population["identity"],
            "sources": sources,
            "strategy": ENSEMBLE_PRIORITY,
            "implementation": first["implementation"],
        }
    )
    with FileLock(output.with_name(output.name + ".propose.lock")), ExitStack() as stack:
        if not _new_or_same(output, identity):
            return ProposalArtifact(output)
        ids = _mapped(dataset.array_path("ids.npy"), stack)
        lengths = _mapped(dataset.array_path("lengths.npy"), stack)
        protected = {name for members in population["bins"].values() for name in members}
        limits.require(len(ids) * (768 + ids.dtype.itemsize), "Ensemble population lookup")
        lookup = {str(name): index for index, name in enumerate(ids)}

        class Population:
            def __init__(self, ids, lengths):
                self.ids, self.lengths = ids, lengths

            def protected(self):
                return protected

        store = Population(ids, lengths)
        coverage = {}
        total = 0
        partial = output / "memberships.partial.jsonl"
        with partial.open("x", encoding="utf-8", newline="\n") as stream:
            for recipient in sorted(first["coverage"]):
                with ExitStack() as mapped:
                    folders = [
                        item.path / manifest["coverage"][recipient]["ranking"]
                        for item, manifest in zip(components, artifacts, strict=True)
                    ]
                    candidates = _mapped(folders[0] / "rows.npy", mapped)
                    n = len(candidates)
                    limits.require(
                        len(ids) * 768 + n * (ids.dtype.itemsize + 448), "Full ensemble donor rankings"
                    )
                    aligned = np.empty((n, len(folders)), dtype=np.float64)
                    for col, folder in enumerate(folders):
                        if col and not np.array_equal(candidates, _mapped(folder / "rows.npy", mapped)):
                            raise ValueError(f"Classifier donor pool differs for {recipient}")
                        aligned[:, col] = _mapped(folder / "scores.npy", mapped)
                    ranks, order = rank_donors(ids[candidates], aligned)
                    ranked = candidates[order]
                    # A higher score means an earlier position in the combined ordering.
                    scores = np.arange(n, 0, -1, dtype=np.float64) / max(n, 1)
                    target = output / "rankings" / fingerprint(recipient)
                    target.mkdir(parents=True)
                    np.save(target / "rows.npy", ranked)
                    np.save(target / "scores.npy", scores)
                    np.save(target / "component_scores.npy", aligned[order])
                    np.save(target / "component_ranks.npy", ranks[order])
                    core = np.array([lookup[name] for name in population["bins"][recipient]])
                    retained = ranked[: max(search.singleton_depth, 20 + search.boundary_width)]
                    choices = []
                    for option in search.options(core, retained, store):
                        members = sorted(str(ids[row]) for row in option.pop("indices"))
                        added = sorted(str(ids[row]) for row in option.pop("added"))
                        key = fingerprint({"artifact": identity, "recipient": recipient, "members": members})
                        choices.append(
                            option
                            | {
                                "added": added,
                                "members": members,
                                "proposal_id": key,
                                "recipient": recipient,
                                "method": ENSEMBLE_METHOD,
                                "dataset_identity": population["identity"],
                            }
                        )
                    order_by_proposal = proposal_priorities(
                        choices, ids[retained], scores[: len(retained)], strategy=ENSEMBLE_PRIORITY
                    )
                    choices.sort(key=lambda row: order_by_proposal[row["proposal_id"]]["priority_rank"])
                    selected = choices[: search.max_proposals]
                    for step, proposal in enumerate(selected, 1):
                        proposal["step"] = step
                        stream.write(json.dumps(proposal, sort_keys=True) + "\n")
                    total += len(selected)
                    coverage[recipient] = {
                        "scored": n,
                        "eligible_before_gc": first["coverage"][recipient]["eligible_before_gc"],
                        "proposals": len(selected),
                        "ranking": target.relative_to(output).as_posix(),
                    }
        partial.replace(output / "memberships.jsonl")
        save(
            output / "proposals.json",
            {
                "schema_version": 2,
                "method": ENSEMBLE_METHOD,
                "dataset": str(dataset.path.resolve()),
                "dataset_identity": population["identity"],
                "model": first["model"],
                "model_sha256": first["model_sha256"],
                "model_components": sources,
                "score_kind": "rank_derived",
                "priority_strategy": ENSEMBLE_PRIORITY,
                "search": first["search"],
                "gc_max_delta_pp": first["gc_max_delta_pp"],
                "coverage": coverage,
                "proposal_count": total,
                "overlap": overlap,
                "implementation": first["implementation"],
                "verdicts": "external tools only",
            },
        )
        complete(output, {"kind": "proposals", "identity": identity})
        return ProposalArtifact(output)
