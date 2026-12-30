"""Independent exact regression tests for the closed two-motor decision."""
from fractions import Fraction as Q
from itertools import product
import unittest

if __package__:
    from . import bands, closed
else:
    import bands
    import closed


def balanced_edge_masks(n, edges):
    """All individually possible marks on a zero-sum walk, no step cutoff.

    Use the grammar S -> empty | 0 | SS | (+1)S(-1) | (-1)S(+1).
    Completeness follows by splitting at the first return to zero.
    Bit 0 witnesses existence. Bit k+1 witnesses a walk using edge k.
    Union keeps marks independent. An SS production only needs one
    witness on the other side, so a bitwise OR suffices for each rule.
    """
    r = [[int(i == j) for j in range(n)] for i in range(n)]
    signed = []
    for k, (u, v, w) in enumerate(edges):
        bit = 2 << k
        if w == 0:
            r[u][v] |= 1 | bit
        else:
            signed.append((u, v, w, bit))
    pairs = [(i, a, b, j, left | right)
             for i, a, u, left in signed for b, j, v, right in signed if u+v == 0]
    while True:
        old = [row[:] for row in r]
        for i, a, b, j, labels in pairs:
            if r[a][b]:
                r[i][j] |= labels | r[a][b]
        for i, k, j in product(range(n), repeat=3):
            if r[i][k] and r[k][j]:
                r[i][j] |= r[i][k] | r[k][j]
        if old == r:
            return [r[i][i] for i in range(n)]


class SignedGraphTests(unittest.TestCase):
    def compare_every_mark(self, n, edges):
        expected = balanced_edge_masks(n, edges)
        edge_set = set(edges)
        for anchor, mask in enumerate(expected):
            for k, mark in enumerate(edges):
                walk = closed.excursion(edge_set, anchor, {mark})
                if bool(mask & (2 << k)) != bool(walk):
                    self.fail((edges, anchor, mark, walk, mask))
                if walk:
                    self.assertIn(mark, walk)
                    self.assertEqual((walk[0][0], walk[-1][1]), (anchor, anchor))
                    self.assertTrue(set(walk) <= edge_set)
                    self.assertTrue(all(e[1] == f[0] for e, f in zip(walk, walk[1:])))
                    self.assertEqual(sum(e[2] for e in walk), 0)
                    self.assertLessEqual(len(walk), 8*n*n)

    def test_all_two_vertex_signed_multigraphs(self):
        possible = list(product(range(2), range(2), (-1, 0, 1)))
        for mask in range(1 << len(possible)):
            self.compare_every_mark(2, [e for i, e in enumerate(possible) if mask & (1 << i)])

    def test_all_three_vertex_loopless_simple_signed_graphs(self):
        pairs = [(a, b) for a in range(3) for b in range(3) if a != b]
        for weights in product((None, -1, 0, 1), repeat=len(pairs)):
            self.compare_every_mark(3, [(a, b, w) for (a, b), w in zip(pairs, weights)
                                        if w is not None])

    def test_cancellation_requires_repeated_marked_edge(self):
        # Two primitive excursions with drift +2 and -3 at a common anchor.
        mark = (0, 1, 1)
        edges = [mark, (1, 0, 1), (0, 2, -1), (2, 3, -1), (3, 0, -1)]
        self.compare_every_mark(4, edges)
        walk = closed.excursion(set(edges), 0, {mark})
        self.assertGreaterEqual(walk.count(mark), 3)


def horizontal(a, b, lo, hi):
    return [(a, lo, hi), (b, lo, hi)]


def pointline(a, y, b, z):
    return [(a, y, y), (b, z, z)]


def at(path, t):
    """Evaluate a piecewise affine trace at t by rational interpolation."""
    for (a, u), (b, v) in zip(path, path[1:]):
        if a <= t <= b:
            return u + (v-u)*Q(t-a, b-a)
    raise AssertionError((t, path))


def inside_one_tube(path, start, tubes, tile):
    """Check every common refinement vertex on one slab in a single lift."""
    for tube in tubes:
        times = {s for s, _, _ in tube}
        times.update(t-start for t, _ in path if tube[0][0] <= t-start <= tube[-1][0])
        low = [(s, l) for s, l, _ in tube]
        high = [(s, h) for s, _, h in tube]
        if all(at(low, s) <= at(path, start+s)-tile <= at(high, s) for s in times):
            return True
    return False


class BandTests(unittest.TestCase):
    def verify(self, slabs, gates, path):
        self.assertIsNotNone(path)
        self.assertEqual(path[0][0], 0)
        self.assertEqual(path[0][1], path[-1][1])
        duration = int(path[-1][0])
        self.assertGreater(duration, 0)
        self.assertEqual(path[-1][0], duration)
        for (a, u), (b, v) in zip(path, path[1:]):
            self.assertLess(a, b)
            self.assertLessEqual(5*abs(v-u), b-a)
        covered = set()
        for start in range(duration):
            tile = at(path, start)//1
            for tubes in slabs:
                self.assertTrue(inside_one_tube(path, start, tubes, tile))
            for j, (when, allowed) in enumerate(gates):
                offset = at(path, start+when)-tile
                if any(lo <= offset <= hi for lo, hi in allowed):
                    covered.add(j)
        self.assertEqual(covered, set(range(len(gates))))

    def test_interior_pair_and_tilted_caps(self):
        # Endpoint caps alone would accept the impossible jump .08 in .2.
        tube = [(0, -1, 1), (Q(2, 5), 0, 0), (Q(3, 5), Q(2, 25), Q(2, 25)), (1, -1, 1)]
        self.assertIsNone(bands.band(tube))
        tube[2] = (Q(3, 5), Q(1, 25), Q(1, 25))
        self.assertEqual(bands.band(tube), ((Q(-2, 25), Q(2, 25)),
                                            (Q(-1, 25), Q(3, 25)), Q(1, 5)))

    def test_exact_middle_contact_and_arbitrarily_small_gap(self):
        h, r = Q(1, 2), Q(1, 10)
        slabs = [[pointline(0, 0, h, r), pointline(0, 2*r, h, r)],
                 [pointline(h, r, 1, 2*r), pointline(h, r, 1, 0)]]
        gates = [(1, [(2*r, 2*r)])]
        path = closed.plan(slabs, gates, anchor=0)
        self.verify(slabs, gates, path)
        self.assertIn((Q(1), 2*r), path)
        slabs[1][0] = pointline(h, r+Q(1, 10**75), 1, 2*r)
        self.assertIsNone(closed.plan(slabs, gates, anchor=0))

    def test_offset_seam_and_first_and_last_instant_gates(self):
        # A narrow band around each integer. A 19/20 start must cross
        # the tile boundary to reach offset 1/10, then come back.
        r = Q(1, 10)
        slabs = [[horizontal(0, 1, max(-1, k-r), min(2, k+r)) for k in range(-1, 3)]]
        copies = [(k+r, k+r) for k in range(-1, 2)]
        gates = [(0, copies), (1, copies)]
        path = closed.plan(slabs, gates, anchor=Q(19, 20))
        self.verify(slabs, gates, path)
        self.assertIn(1+r, [y for _, y in path])

    def test_shared_anchor_is_necessary(self):
        islands = [Q(1, 10), Q(7, 10)]
        slabs = [[horizontal(0, 1, r, r) for r in islands]]
        gates = [(1, [(r, r)]) for r in islands]
        for gate in gates:
            self.verify(slabs, [gate], closed.plan(slabs, [gate]))
        self.assertIsNone(closed.plan(slabs, gates))

    def test_closed_path_with_interior_vertices_and_singleton_gate(self):
        h, r = Q(1, 2), Q(1, 10)
        slabs = [[[(0, 0, r), (Q(1, 4), r/2, r), (h, 0, r)]],
                 [[(h, 0, r), (Q(3, 4), 0, r/2), (1, 0, r)]]]
        gates = [(h, [(r, r)])]
        path = closed.plan(slabs, gates, anchor=0)
        self.verify(slabs, gates, path)
        self.assertEqual(at(path, h), r)
        self.assertEqual(at(path, Q(3, 4)), r/2)

    def test_missing_gate_split_rejected(self):
        with self.assertRaises(ValueError):
            bands.sweep([[horizontal(0, 1, 0, 1)]], (Q(1, 4), [(0, 0)]))


if __name__ == '__main__':
    unittest.main()
