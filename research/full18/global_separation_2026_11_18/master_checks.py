"""Structural checks for the finite rational separation master."""

from fractions import Fraction as Q
from math import prod

from master import NATIVE, fit_potentials, geometry_affine_basis


def point(**values):
    return dict.fromkeys(NATIVE, 0) | values


def verify_samples(proof, rows):
    """Decode the serialized result independently of the master's feature table."""
    total = {}
    for row in proof:
        polynomial = {tuple(map(tuple, powers)): Q(c) for c, powers in row["terms"]}
        for mon, c in polynomial.items():
            total[mon] = total.get(mon, 0) + c
        for p in rows[row["row"]]:
            value = sum(c*prod(Q(p[name])**n for name, n in mon) for mon, c in polynomial.items())
            assert value >= 0
    assert {m: c for m, c in total.items() if c} == {(): -1}


def run():
    x, b = (("v1", 1),), (("bx", 1),)
    xy = (("v1", 1), ("bx", 1))
    signs = {6: [point(v1=-1, bx=-1), point(v1=1, bx=1)],
             10: [point(v1=-1, bx=1), point(v1=1, bx=-1)]}
    assert fit_potentials(signs, ((), x, b)) is None
    proof = fit_potentials(signs, geometry_affine_basis([(), x]))
    verify_samples(proof, signs)
    assert any(sorted(map(tuple, powers)) == sorted(xy)
               for row in proof for _, powers in row["terms"])

    disjoint = {0: [point(v1=-1), point(v1=1)], 1: [point()]}
    assert fit_potentials(disjoint, [(), x]) is None
    verify_samples(fit_potentials(disjoint, [(), x, (("v1", 2),)]), disjoint)
    same = point(v1=Q(7, 9), bx="-1/3")
    assert fit_potentials({1: [same], 3: [same]}, [(), x, b, xy]) is None

    a, bpt, c = point(), point(v1=1), point(bx=1)
    triangle = {0: [a, bpt], 2: [bpt, c], 9: [c, a]}
    for i in triangle:
        assert fit_potentials({j: pts for j, pts in triangle.items() if j != i}, [(), x, b]) is None
    verify_samples(fit_potentials(triangle, [(), x, b]), triangle)

    close = {4: [point(v1=Q(1, 3))], 8: [point(v1=Q(1, 3)+Q(1, 10**50))]}
    verify_samples(fit_potentials(close, [(), x]), close)
    empty = {2: [], 7: [point()]}
    verify_samples(fit_potentials(empty, [()]), empty)
    for invalid in ((("bx", 2),), (("d", 1), ("g", 1)), (("v1", 1), ("v1", 2))):
        try:
            fit_potentials(empty, [(), invalid])
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid monomial accepted: {invalid!r}")
    print("Exact normalization, sparse products, degree refinement, joint inconsistency, "
          "rational boundary, empty row and invalid geometry passed.")


if __name__ == "__main__":
    run()
