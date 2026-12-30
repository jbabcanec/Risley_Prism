"""Independent exact comparison and closed-ball boundary regressions."""
from .sparse import Q,components,HERE,json
from random import Random
import unittest


def brute(points,e,axis=False):
    p=set(points)
    n=0
    while p:
        n+=1
        todo=[p.pop()]
        while todo:
            a,b=todo.pop()
            hit={v for v in p if ((max(abs(v[0]-a),abs(v[1]-b))<=2*e) if axis else
                                      ((v[0]-a)**2+(v[1]-b)**2<=(2*e)**2))}
            todo.extend(hit)
            p.difference_update(hit)
    return n


class ComponentsTests(unittest.TestCase):
    def test_equal(self):
        pts=[(-1,-1),(2,3),(5,7),(2,3)]
        self.assertEqual(components(pts,Q(5,2)),1)
        self.assertEqual(components(pts,Q(5,2)-Q(1,10**12)),3)
        self.assertEqual(components(pts,2,True),1)
        self.assertEqual(components(pts,2-Q(1,10**12),True),3)

    def test_random(self):
        rng=Random(490)
        for i in range(90):
            pts=[(Q(rng.randrange(-11,12),5),Q(rng.randrange(-11,12),7)) for _ in range(24)]
            e=Q(rng.randrange(1,12),25)
            for axis in (False,True):
                self.assertEqual(components(pts,e,axis),brute(pts,e,axis))

    def test_counts(self):
        rows=json.loads((HERE/"sparse_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows),120)
        self.assertEqual(sum(r["spots"] for r in rows),26614)
        for r in rows:
            self.assertTrue(145<=r["axis_components"]<=r["euclidean_components"]<=r["spots"])


if __name__=="__main__":
    unittest.main()
