"""Intersect noisy single-spot launch covers without combining sample alternatives."""

from collections import defaultdict
from fractions import Fraction as Q

from fermat import bounds


def tiles(spot, epsilon, count):
    """Centers and coordinate halfwidths of a closed square partition."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or epsilon < 0:
        raise ValueError("positive integer partition count and nonnegative allowance required")
    if len(spot) != 2:
        raise ValueError("expected a planar spot")
    radius = Q(epsilon) / count
    if radius == 0:
        yield tuple(map(Q, spot)), radius
        return
    offsets = [(2*i+1-count)*radius for i in range(count)]
    for dx in offsets:
        for dy in offsets:
            yield (Q(spot[0])+dx, Q(spot[1])+dy), radius


def rectangles(stack, source, spot, epsilon, count, proofs):
    """One certified transverse rectangle for each tile of a single reading."""
    result = []
    for (y, eta), proof in zip(tiles(spot, epsilon, count), proofs, strict=True):
        cert = bounds(stack, source, y, eta, proof)
        x, y, _ = cert["center"]
        r = cert["radius"]
        result.append((x-r, x+r, y-r, y+r))
    return result


def shared_point(groups):
    """Point in the intersection of unions of closed rectangles, or None.

    A group is one observation's cover. Retaining a point is inconclusive.
    Events from overlapping rectangles of a single group count only once.
    """
    if not groups:
        raise ValueError("at least one observation group is required")
    entries = [(k, *rect) for k, group in enumerate(groups) for rect in group]
    if any(left > right or bottom > top for _, left, right, bottom, top in entries):
        raise ValueError("reversed rectangle endpoints")
    for x in sorted({row[1] for row in entries}):
        events = defaultdict(list)
        for k, left, right, bottom, top in entries:
            if left <= x <= right:
                events[bottom].append((k, 1))
                events[top].append((k, -1))
        counts = defaultdict(int)
        active = 0
        for y in sorted(events):
            for k, delta in events[y]:
                if delta > 0:
                    active += counts[k] == 0
                    counts[k] += 1
            if active == len(groups):
                return x, y
            for k, delta in events[y]:
                if delta < 0:
                    counts[k] -= 1
                    active -= counts[k] == 0
    return None
