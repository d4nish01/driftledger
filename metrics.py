"""Fixed-edge histograms and bounded Jensen-Shannon distance."""

from bisect import bisect_right
from collections.abc import Sequence
from math import log2, sqrt


def histogram(edges: Sequence[float], values: Sequence[float]) -> list[int]:
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect_right(edges, value)] += 1
    return counts


def js_distance(left: Sequence[int], right: Sequence[int]) -> float:
    n, m = sum(left), sum(right)
    if len(left) != len(right) or not n or not m:
        raise ValueError("histograms must have equal widths and nonzero totals")
    terms = []
    for a, b in zip(left, right, strict=True):
        p, q = a / n, b / m
        midpoint = (p + q) / 2
        if p:
            terms.append(p * log2(p / midpoint) / 2)
        if q:
            terms.append(q * log2(q / midpoint) / 2)
    return sqrt(max(0.0, sum(terms)))
