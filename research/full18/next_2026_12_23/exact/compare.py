"""Exact rational pair comparison and a count decision for IntegerContact.csv."""
from fractions import Fraction as Q
from math import isqrt

from .turns import threshold, turns_at_delta


def rational(x):
    if type(x) not in (int, str, Q):
        raise TypeError('Use an integer, Fraction or exact decimal/rational string')
    return Q(x)


def pair_sign(a, b, tolerance):
    """Sign of distance(a,b) - W - 2*tolerance. Equality is impossible.

    +1 excludes two active wedges. -1 alone is inconclusive for fitting.
    """
    e = rational(tolerance)
    if e < 0:
        raise ValueError('negative tolerance')
    x, y = map(rational, a)
    u, v = map(rational, b)
    d2 = (x-u)**2+(y-v)**2
    bits = 64
    while True:
        lo, hi = threshold(bits)
        scale = 1 << bits
        root = isqrt(2*scale*scale)
        width_lo = 138*Q(root, scale)-2*hi
        width_hi = 138*Q(root+1, scale)-2*lo
        assert 189 < width_lo < width_hi < 190
        if d2 > (width_hi+2*e)**2:
            return 1
        if d2 < (width_lo+2*e)**2:
            return -1
        bits *= 2


def integer_count(tolerance):
    """Minimum and a compact witness for the fixed 15,458-point integer target.

    Output pairs are (initial phase, total advance), in turns from the
    positive diagonal. Optical settings are those described in Degree.md.
    """
    e = rational(tolerance)
    if not Q('2.973') <= e <= 50:
        raise ValueError('proved count interval is [2.973, 50] mm')
    bits = 64
    while True:
        lo, hi = threshold(bits)
        assert hi-Q('.002') < Q('2.973')
        if e < lo:
            n = 500000
            return 3, ((0, n), (Q(-1, 4), n+Q(1, 2)), (0, n))
        if e > hi:
            _, n, m = turns_at_delta(min(Q(1, 10**6), e-hi))
            return 2, ((Q(1, 4)-Q(n, 2), n), (Q(-n, 2), m))
        bits *= 2


if __name__ == '__main__':
    import sys
    for value in sys.argv[1:] or ('2.974342143', '2.974342144', '3'):
        count, schedule = integer_count(value)
        print(f'{value} mm, minimum {count}, (initial, advance) in turns')
        for start, advance in schedule:
            print(f'  ({start}, {advance})')
