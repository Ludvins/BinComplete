"""Split-local artificial contigs with explicit parent coordinates."""

from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..artifacts import fingerprint, save, sha
from ..features.gc import gc_percent
from ..masking import Mask, source_rng
from ..representations.kmers import frequencies


class JoinedRows:
    """Gather original and synthetic representation rows without copying the assembly matrix."""

    def __init__(self, original, fragments, original_count):
        self.original = original
        self.fragments = fragments
        self.original_count = original_count
        self.dtype = np.result_type(original.dtype, fragments.dtype)

    def __getitem__(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        real = rows < self.original_count
        result = np.empty((len(rows), *self.fragments.shape[1:]), self.dtype)
        result[real] = self.original[rows[real]]
        result[~real] = self.fragments[rows[~real] - self.original_count]
        return result


def split_sources(sources, groups, seed):
    """Choose a group-disjoint holdout when both partitions can have negatives."""
    names = sorted({groups[source["genome_id"]] for source in sources})
    if len(names) < 4:
        return sources, []
    rng = source_rng(seed, "ensemble_group_validation")
    count = min(len(names) - 2, max(2, int(np.ceil(len(names) * 0.2))))
    held = set(rng.choice(names, count, replace=False))
    return (
        [source for source in sources if groups[source["genome_id"]] not in held],
        [source for source in sources if groups[source["genome_id"]] in held],
    )


def cut_sizes(length, min_length, max_fraction):
    """Return feasible positive and minimum core sizes without generating masks."""
    min_length = max(1, int(np.ceil(min_length)))
    for fraction in (0.05, 0.10, 0.20):
        size = int(round(length * fraction))
        required_core = max(min_length, int(np.ceil(size / max_fraction)))
        if size >= min_length and length - size >= required_core:
            yield size, required_core


def training_sources(bins, held, groups, store, recipe):
    """Expand only the fitting partition. Keep original bins for negative selection."""
    settings = recipe["v07"]
    mode = settings["training_source"]
    intact = [record for record in bins if len(record["members"]) >= 2]
    if mode in ("bins", "both") and not intact:
        raise ValueError(f"Training source {mode} needs a multi-contig bin in the training partition")
    exclusions = {"donors_matching_assigned": 0, "duplicate_donors": 0}
    if mode == "bins":
        return intact, groups, exclusions

    params = recipe["retriever"]["params"]
    minimum = settings["min_parent_length"]
    parents = []
    expanded = dict(groups)
    original_groups = set(groups.values())

    # A renamed copy must not appear on both sides of the split or as its
    # own negative. Never change a declared membership or redraw the split.
    hashes = store.maps["sequence_hashes"]
    assigned = {}
    for record in bins + held:
        group = groups[record["genome_id"]]
        for parent in record["members"]:
            digest = hashes[store.lookup[parent]]
            if assigned.setdefault(digest, group) != group:
                raise ValueError("Identical assigned sequences span unrelated groups. Check the group map.")

    def add_parent(parent, record=None):
        length = int(store.lengths[store.lookup[parent]])
        if length < minimum or not any(
            cut_sizes(length, params["min_length"], params["max_length_fraction"])
        ):
            return
        # A singleton bin already has a stable v0.7 source ID and random stream.
        if record is not None and len(record["members"]) == 1:
            parents.append(record)
            return
        origin = record["genome_id"] if record is not None else None
        gid = "parent_" + fingerprint([origin, parent])
        if gid in expanded or gid in original_groups:
            raise ValueError(f"Contig source ID conflicts with a declared source or group: {gid}")
        expanded[gid] = groups[origin] if origin is not None else gid
        parents.append({"genome_id": gid, "members": [parent], "unassigned": origin is None})

    for record in bins:
        for parent in record["members"]:
            add_parent(parent, record)
    if settings["include_unassigned"]:
        seen = set()
        for row in store.maps["pool"]:
            digest = hashes[row]
            if digest in assigned:
                exclusions["donors_matching_assigned"] += 1
            elif digest in seen:
                exclusions["duplicate_donors"] += 1
            else:
                seen.add(digest)
                add_parent(str(store.ids[row]))
    if not parents:
        raise ValueError(
            f"No eligible training parents at min_parent_length={minimum} bp under the configured cut rules"
        )
    return (intact + parents if mode == "both" else parents), expanded, exclusions


def parent_spans(length, retriever, seed, gid):
    return cut_spans(
        int(length),
        retriever.min_length,
        retriever.max_length_fraction,
        source_rng(seed, f"single-cuts:{gid}"),
    )


def cut_spans(length, min_length, max_fraction, rng):
    """Yield a contiguous visible core and a nonoverlapping positive fragment."""
    seen = set()
    for size, required_core in cut_sizes(length, min_length, max_fraction):
        end_mask = (
            ((size, length), (0, size)) if rng.integers(2) else ((0, length - size), (length - size, length))
        )
        if end_mask not in seen:
            seen.add(end_mask)
            yield "terminal", *end_mask
        # At least one eligible flank remains. The two valid ranges may overlap.
        last = length - size - 1
        upper_left = min(last, length - size - required_core)
        lower_right = max(1, required_core, upper_left + 1)
        left_count = max(0, upper_left)
        right_count = max(0, last - lower_right + 1)
        if not left_count + right_count:
            continue
        draw = int(rng.integers(left_count + right_count))
        start = 1 + draw if draw < left_count else lower_right + draw - left_count
        end = start + size
        core = (0, start) if start >= length - end else (end, length)
        edge_mask = (core, (start, end))
        if edge_mask not in seen:
            seen.add(edge_mask)
            yield "interior", *edge_mask


def fragment_runtime(device: str) -> dict:
    """Record the package and backend identity used by frozen fragment encoding."""
    from ..numerical import torch_execution

    return {
        "torch": version("torch"),
        "transformers": version("transformers"),
        "numerical_runtime": torch_execution(device),
    }


def fragment_encoder(context):
    """Resolve a matching encoder for new fragment sequences, when needed."""
    if context.recipe["method"] == "kmers":
        return None
    from ..representations.dna import local_contract

    stored = context.store.manifest["embedding"]
    if stored.get("provider") == "frozen_local":
        return stored
    configured = context.recipe["v07"].get("fragment_encoder")
    if configured is None:
        return None
    path, options = configured["path"], configured["options"]
    space, files = local_contract(path, options)
    if space != stored["space"]:
        raise ValueError("Fragment encoder space differs from the supplied whole-contig embeddings")
    return {
        "provider": "frozen_local",
        "space": space,
        "model_path": str(Path(path).resolve()),
        "model_files": files,
        "execution": {
            "device": options.get("device", "cpu"),
            "batch_size": options.get("batch_size", 8),
            "precision": options.get("precision", "float32"),
            "storage_dtype": options.get("storage_dtype", "float32"),
        },
    }


def prepare_fragments(context, sources, encoder):
    """Bind feature rows for previously partitioned sources during a fit only."""
    store = context.store
    retriever = context.components["retriever"]
    seed = context.recipe["seed"]
    by_source = [
        (source["genome_id"], source["members"][0]) for source in sources if len(source["members"]) == 1
    ]
    stats = {"single_contig_sources": len(by_source), "cut_examples": 0}
    settings = context.recipe["v07"]
    if "training_source" not in settings and not settings.get("synthetic_cuts", True):
        return stats
    if context.recipe["method"] != "kmers" and encoder is None:
        stats["skipped_without_fragment_encoder"] = len(by_source)
        return stats

    rows = []
    pending = {}
    for gid, parent in by_source:
        row = store.lookup[parent]
        spans = list(parent_spans(store.lengths[row], retriever, seed, gid))
        if spans:
            rows.append(row)
            pending[parent] = (gid, spans)

    if not rows:
        return stats

    records, lookup = [], {}
    gc, kmers = [], []
    size_before = len(store.ids)
    fasta = context.output / "training-fragments.fasta"
    metadata_bytes = 0
    dimension = encoder["space"]["dimension"] if encoder else 0
    preprocess = context.recipe["preprocessing"].get("composition", {})

    with fasta.open("xb") as stream:
        for row, sequence in zip(rows, store.sequences(rows), strict=True):
            parent = str(store.ids[row])
            gid, spans = pending[parent]
            for kind, core, positive in spans:
                fragments = []
                for start, stop in (core, positive):
                    key = (parent, start, stop)
                    if key not in lookup:
                        name = "v07_fragment_" + fingerprint(key)
                        if name in store.lookup:
                            raise ValueError(f"Synthetic fragment ID conflicts with assembly contig: {name}")
                        fragment = sequence[start:stop]
                        metadata_bytes += 1024 + 2 * dimension
                        context.limits.require(
                            context.reserved_bytes + metadata_bytes + 2 * len(sequence),
                            "Training fragment metadata and sequence",
                        )
                        lookup[key] = size_before + len(records)
                        records.append(
                            {
                                "id": name,
                                "parent": parent,
                                "source": gid,
                                "start": start,
                                "end": stop,
                            }
                        )
                        gc.append(gc_percent(fragment))
                        kmers.append(frequencies(fragment, 4, True, **preprocess))
                        stream.write(b">" + name.encode("ascii") + b"\n" + fragment + b"\n")
                    fragments.append(lookup[key])
                context.fragment_masks.setdefault(gid, []).append(
                    Mask(np.array(fragments[:1]), np.array(fragments[1:]), depth_available=False)
                )
                stats["cut_examples"] += 1
    stats["fragment_rows"] = len(records)
    stats["terminal_examples"] = sum(span[0] == "terminal" for _, spans in pending.values() for span in spans)
    stats["interior_examples"] = stats["cut_examples"] - stats["terminal_examples"]
    identity = {"fasta_sha256": sha(fasta), "fragments": records}
    save(context.output / "training-fragments.json", identity)
    context.fragment_identity = fingerprint(identity)
    context.fragment_values = {"gc": np.array(gc), "kmers": np.array(kmers, dtype=np.float32)}
    if encoder is not None:
        original_embedding = context.representation("embedding")
        from ..encoding import _Assembly
        from ..representations.dna import frozen_array

        assembly = _Assembly(fasta, identity["fasta_sha256"], context.limits)
        fragment_context = SimpleNamespace(
            store=assembly,
            cache=context.cache,
            limits=context.limits,
            reserved_bytes=context.reserved_bytes + metadata_bytes + assembly.reserved_bytes,
            status=lambda **fields: save(
                context.output / "progress.json", fields | {"phase": "fragment_encoding"}
            ),
        )
        context.fragment_values["embedding"] = frozen_array(fragment_context, encoder)
        context._representations["embedding"] = JoinedRows(
            original_embedding, context.fragment_values["embedding"], size_before
        )
    store.ids = np.concatenate((store.ids, np.array([record["id"] for record in records])))
    store.lengths = np.concatenate((store.lengths, np.array([r["end"] - r["start"] for r in records])))
    context.reserved_bytes += metadata_bytes + store.ids.nbytes + store.lengths.nbytes
    return stats
