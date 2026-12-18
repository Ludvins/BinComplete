"""Read-only v0.7 source planning shared by preflight and fit."""

from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np

from ..core import build
from ..methods import source_settings
from .examples import NegativePool, intact_masks
from .fragments import parent_spans, training_sources


class PlanningStore:
    """Only the prepared metadata needed to reproduce eligibility without vectors."""

    def __init__(self, ids, lengths, coverage, sequence_hashes, pool):
        self.ids = ids
        self.lookup = {name: row for row, name in enumerate(ids)}
        self.lengths = lengths
        self.maps = {"sequence_hashes": sequence_hashes, "pool": pool, "coverage": coverage[:, 0]}

    def indices(self, names):
        return np.array([self.lookup[name] for name in names], dtype=np.int64)

    def array(self, name):
        return self.maps[name]


def plan_training(bins, held, groups, store, recipe):
    """Count rows before encoding. The v0.7 all-known policy keeps every positive.

    Negative identities depend on distances, but their count depends only on
    the sampler caps and eligible population. Cuts have no depth filter.
    """
    selected, groups, exclusions = training_sources(bins, held, groups, store, recipe)
    pool = NegativePool(bins, groups, store)
    masker = build("masker", recipe["masker"])
    retriever = build("retriever", recipe["retriever"])
    sampler = build("negative_sampler", recipe["negative_sampler"])
    filtered = getattr(sampler, "needs_eligibility", True)
    cap = sampler.random + (min(retriever.top_k, sampler.hard) if filtered else sampler.hard)
    by_group = defaultdict(list)
    for gid, indices in pool.bins.items():
        by_group[groups[gid]].extend(store.lengths[indices].tolist())
    lengths = sorted(size for sizes in by_group.values() for size in sizes)
    for sizes in by_group.values():
        sizes.sort()

    def available(sizes, core_length):
        if not filtered:
            return len(sizes)
        lower = bisect_left(sizes, retriever.min_length)
        return max(0, bisect_right(sizes, retriever.max_length_fraction * core_length) - lower)

    seed = recipe["seed"]
    rows = positives = episodes = generated = retained = 0
    intact = eligible = donors = usable = usable_donors = 0
    contributing_groups = set()
    for source in selected:
        gid = source["genome_id"]
        if len(source["members"]) > 1:
            intact += 1
            negatives = pool.unrelated(source)
            if not len(negatives):
                continue
            contributing_groups.add(groups[gid])
            for mask in intact_masks(masker, gid, pool.bins[gid], store.lengths, seed, True):
                count = len(retriever.eligible(mask.core, negatives, store)) if filtered else len(negatives)
                positive = 0 if mask.absent else len(mask.hidden)
                rows += positive + min(cap, count)
                positives += positive
                episodes += 1
            continue
        eligible += 1
        donor = bool(source.get("unassigned"))
        donors += donor
        own = by_group.get(groups[gid], ())
        length = store.lengths[store.lookup[source["members"][0]]]
        before = retained
        for _, (start, end), _ in parent_spans(length, retriever, seed, gid):
            generated += 1
            count = available(lengths, end - start) - available(own, end - start)
            if count:
                retained += 1
                rows += 1 + min(cap, count)
        if retained > before:
            usable += 1
            usable_donors += donor
            contributing_groups.add(groups[gid])
    stats = {
        **source_settings(recipe["v07"]),
        **exclusions,
        "intact_bins": intact,
        "eligible_parents": eligible,
        "unassigned_parents": donors,
        "usable_parents": usable,
        "usable_unassigned_parents": usable_donors,
        "contributing_groups": len(contributing_groups),
        "generated_cut_episodes": generated,
        "retained_cut_episodes": retained,
        "training_episodes": episodes + retained,
        "training_rows": rows,
        "training_positives": positives + retained,
        "validation_bins": len(held),
        "validation_singletons": sum(len(r["members"]) == 1 for r in held),
    }
    errors = []
    if eligible and not retained:
        errors.append("No contig training examples with eligible negatives in the fitting partition")
    if not 0 < positives + retained < rows:
        errors.append("Sampling/retrieval produced no mixed-label training set")
    limit = recipe["training"]["max_training_rows"]
    if rows > limit:
        errors.append(f"Training row budget exceeded ({rows} rows > max_training_rows={limit})")
    return selected, groups, stats, errors
