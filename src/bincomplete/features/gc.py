"""Whole-contig GC comparisons for membership features and eligibility."""

import numpy as np

from ..core import register


def gc_fraction(sequence: bytes) -> float:
    sequence = sequence.upper()
    gc = sequence.count(b"G") + sequence.count(b"C")
    called = gc + sequence.count(b"A") + sequence.count(b"T")
    return gc / called if called else np.nan


def gc_percent(sequence: bytes) -> float:
    return 100 * gc_fraction(sequence)


def gc_difference(core, candidates, values, lengths):
    reference = values[core]
    valid = np.isfinite(reference)
    if not valid.any():
        return np.full(len(candidates), np.nan)
    weights = lengths[core][valid]
    reference = reference[valid]
    order = np.argsort(reference, kind="stable")
    ordered = reference[order]
    cumulative = np.cumsum(weights[order])
    midpoint = cumulative[-1] / 2
    index = int(np.searchsorted(cumulative, midpoint))
    median = ordered[index]
    if cumulative[index] == midpoint:
        median = (median + ordered[index + 1]) / 2
    return np.abs(values[candidates] - median)


@register("feature", "gc_difference")
class GcDifference:
    def column_names(self):
        return ("absolute_difference_pp",)

    def transform(self, core, candidates, values, lengths, chunk_size):
        delta = gc_difference(core, candidates, values, lengths)
        # No called bases means this feature supplies no evidence.
        return np.nan_to_num(delta, nan=0.0)[:, None]


@register("feature", "depth_available")
class DepthAvailable:
    def column_names(self):
        return ("depth_available",)

    def transform(self, core, candidates, values, lengths, chunk_size):
        return np.ones((len(candidates), 1), dtype=np.float32)
