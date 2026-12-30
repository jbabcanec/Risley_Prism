"""Infer saturated measurement-band signs by a bounded-width shortest path."""

import numpy as np


def stencil(times):
    """Unit divided-difference row annihilating degrees 0 through n-2."""
    d = times[:,None]-times
    np.fill_diagonal(d,1.)
    row = 1/np.prod(d,axis=1)
    return row / np.linalg.norm(row)


def best_signs(times, data, amplitude, width):
    """Globally minimize the sum of squared local innovations at fixed amplitude."""
    n = len(times)
    states = 1 << (width-1)
    digits = np.arange(2*states)[:,None] >> np.arange(width-1,-1,-1)
    labels = 2*(digits & 1)-1
    scores = np.zeros(states)
    paths = []
    for i in range(n-width+1):
        t = times[i:i+width]
        w = stencil((t-t[0])/(t[-1]-t[0]))
        y = data[i:i+width]
        # Subtract the first reading before applying the zero-sum row.
        residual = w@(y-y[0])/amplitude - labels@w
        costs = scores.repeat(2)+residual**2
        low, high = costs[:states],costs[states:]
        winner = high<low
        scores = np.minimum(low,high)
        paths.append(winner)
    state = int(np.argmin(scores))
    signs = np.empty(n)
    for i in reversed(range(len(paths))):
        signs[i+width-1] = 2*(state&1)-1
        state = (state>>1) + (states//2)*int(paths[i][state])
    signs[:width-1] = labels[state,1:]
    return signs


def decode(times, data, epsilon):
    """Return a smooth target for proposal generation, or None."""
    times, data = np.asarray(times,float), np.asarray(data,float)
    if epsilon<=0 or len(times)<32 or np.any(np.diff(times)<=0):
        return None
    normalized = 2*(times-times[0])/(times[-1]-times[0])-1
    basis = np.linalg.qr(np.polynomial.chebyshev.chebvander(normalized,22),mode="reduced")[0]
    off = data-basis@(basis.T@data)
    for width in (7,5,9):
        signs = np.column_stack([best_signs(times,data[:,j],epsilon,width) for j in range(2)])
        s = signs-basis@(basis.T@signs)
        power = np.sum(s*s)
        if power < 1e-8:
            continue
        radius = float(np.sum(s*off)/power)
        center = data-radius*signs
        discrepancy = float(np.max(abs(off-radius*s)))
        if .85*epsilon<=radius<=1.05*epsilon and discrepancy < .08*epsilon:
            return center, {"width":width, "radius":radius, "smooth_discrepancy":discrepancy}
    return None
