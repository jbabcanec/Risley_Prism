"""Concentrate the fit on information in short groups of exposure times."""

from fractions import Fraction as Q


def grouped_proposal_input(times, pairs, epsilon):
    """Use coordinate midranges to propose a scanner; final replay uses raw rows.

    For simultaneous rows the maximum loss on an axis is exactly the
    distance to its midrange plus half its span. For close but distinct
    times this is a proposal only. Preserve every time, including its phase.
    """
    if len(times) != 200:
        return None
    order = sorted(range(len(times)), key=times.__getitem__)
    # A numerical proposal can average exposures tightly clustered relative
    # to the total time span. This width has no role in either proof.
    width = (times[order[-1]]-times[order[0]]) / (len(times)*10000)
    groups = []
    for i in order:
        if not groups or times[i]-times[groups[-1][0]] > width:
            groups.append([])
        groups[-1].append(i)
    if len(groups) < 9 or len(groups) == len(times):
        return None
    mids = [None]*len(times)
    max_radius = Q(0)
    for group in groups:
        mid = []
        for axis in range(2):
            values = [pairs[i][axis] for i in group]
            lo,hi = min(values),max(values)
            mid.append((lo+hi)/2)
            max_radius = max(max_radius,(hi-lo)/2)
        for i in group:
            mids[i] = tuple(mid)
    if not max_radius or max_radius > epsilon:
        return None
    return mids, epsilon-max_radius
