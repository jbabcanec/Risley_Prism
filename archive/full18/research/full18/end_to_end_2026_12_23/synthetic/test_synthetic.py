"""Independent acceptance, scope separation and exact contact regressions."""
from copy import deepcopy
from fractions import Fraction as Q
import gzip
import json
from pathlib import Path
import unittest

from . import annulus, programmed, solver


HERE = Path(__file__).resolve().parent


def cloud(key):
    return solver.load(HERE/'scans'/(key+'.csv'))


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = json.loads(gzip.decompress((HERE/'receipts.json.gz').read_bytes()))

    def test_singleton_zero_and_tangent(self):
        self.assertEqual(solver.recover([(0, 0)]*30, 0)['upper_count'], 1)
        p = [(0, 0), (2, 0)]
        for e in [1, 1+Q(1, 10**80)]:
            d = solver.recover(p, e)
            self.assertEqual((d['status'], d['upper_count']), ('MINIMUM', 1))
            self.assertTrue(solver.replay(p, e, d))
        self.assertEqual(solver.recover(p, 1-Q(1, 10**80))['status'], 'NO')

    def test_unchanged_by_order_and_duplicates(self):
        p = cloud('one.full')
        d = solver.recover(p[::-1]+p[1:8], '.48')
        self.assertEqual(d, solver.recover(p, '.48'))
        self.assertTrue(solver.replay(p, '.48', d))
        self.assertFalse(solver.replay(p+[(100, 100)], '.48', d))
        self.assertFalse(solver.replay(p, '.47', d))

    def test_tampering_rejected(self):
        p = cloud('two.counter')
        d = self.archive['two.counter']['decision']
        self.assertTrue(solver.replay(p, '.95', d))
        for key, value in [('status', 'UNKNOWN'), ('lower_count', 1), ('upper_count', 3)]:
            self.assertFalse(solver.replay(p, '.95', dict(d, **{key: value})))
        x = deepcopy(d)
        x['witness']['settings'][0] = '4'
        self.assertFalse(solver.replay(p, '.95', x))
        x = deepcopy(d)
        x['witness']['proof']['upper_mm'] = '0'
        self.assertFalse(solver.replay(p, '.95', x))

    def test_stationary_schema_rejects_extra_claims_and_wrong_types(self):
        p = [(0, 0)]
        original = solver.recover(p, 0)
        self.assertTrue(solver.replay(p, 0, original))
        for key, value in [('upper_mm', '-1'), ('status', 'NO'), ('count', True),
                           ('count', 1.0), ('duration_s', 1), ('extra', None)]:
            with self.subTest(key=key, value=value):
                forged = deepcopy(original)
                forged['witness'][key] = value
                self.assertFalse(solver.replay(p, 0, forged))
        forged = deepcopy(original)
        forged['witness']['disk']['extra'] = False
        self.assertFalse(solver.replay(p, 0, forged))
        self.assertFalse(solver.replay(p, 0, dict(original, extra=0)))
        self.assertFalse(solver.replay(p, 0, dict(original, upper_count=True)))

    def test_continuous_schema_rejects_extra_claims_and_wrong_types(self):
        p = cloud('one.full')
        original = self.archive['one.full']['decision']
        self.assertTrue(solver.replay(p, '.48', original))
        for key, value in [('extra', 'NO'), ('duration_s', 1), ('count', True),
                           ('settings', tuple(original['witness']['settings']))]:
            with self.subTest(key=key):
                forged = deepcopy(original)
                forged['witness'][key] = value
                self.assertFalse(solver.replay(p, '.48', forged))
        forged = deepcopy(original)
        forged['witness']['settings'][2] = 0
        self.assertFalse(solver.replay(p, '.48', forged))
        forged = deepcopy(original)
        forged['witness']['proof']['extra'] = 'NO'
        self.assertFalse(solver.replay(p, '.48', forged))

    def test_programmed_schema_rejects_python_equality_coercion(self):
        p = cloud('adversarial.tangent_chain')
        d = solver.recover(p, '.5', 'bounds', model='extended')
        self.assertTrue(solver.replay(p, '.5', d, model='extended'))
        for key, value in [('count', 3.0), ('finite_commands', 0), ('extra', 1)]:
            with self.subTest(key=key):
                forged = deepcopy(d)
                forged['witness'][key] = value
                self.assertFalse(solver.replay(p, '.5', forged, model='extended'))
        forged = deepcopy(d)
        forged['witness']['closed_walk_indices'][0] = False
        self.assertFalse(solver.replay(p, '.5', forged, model='extended'))

    def test_augmented_lower_bounds(self):
        self.assertEqual(annulus.check(), Q(1, 2))
        self.assertEqual(solver.curvature_bound(), 105)
        for key, e, kind in [('random.18', '1.1', 'annulus'),
                             ('random.09', '1.1', 'annulus'),
                             ('connected.square', '.61', 'curvature'),
                             ('adversarial.tangent_chain', '.5', 'collinear_tangencies')]:
            d = solver.recover(cloud(key), e, 'bounds')
            self.assertEqual((d['status'], d['lower_count'], d['upper_count']),
                             ('UNKNOWN', 2, None))
            self.assertEqual(d['exclusion']['kind'], kind)

    def test_impossible_in_both_models(self):
        for key, e in [('outside.connected_span', '.6'), ('adversarial.isolated', '.48')]:
            p = cloud(key)
            for model in ('constant', 'extended'):
                d = solver.recover(p, e, model=model)
                self.assertEqual(d['status'], 'NO')
                self.assertIsNone(d['witness'])
                self.assertTrue(solver.replay(p, e, d, model=model))

    def test_exact_chain_requires_explicit_model_selection(self):
        p = cloud('adversarial.tangent_chain')
        a = solver.recover(p, '.5')
        b = solver.recover(p, '.5', model='extended')
        self.assertEqual((a['status'], a['lower_count'], a['upper_count']),
                         ('UNKNOWN', 2, None))
        self.assertEqual((b['status'], b['lower_count'], b['upper_count']),
                         ('FEASIBLE', 2, 3))
        self.assertEqual(b['witness']['kind'], programmed.KIND)
        self.assertFalse(b['witness']['finite_commands'])
        self.assertEqual(solver.extend(p, '.5', a), b)
        self.assertFalse(solver.replay(p, '.5', b))
        self.assertTrue(solver.replay(p, '.5', b, model='extended'))
        broken = deepcopy(b)
        broken['witness']['closed_walk_indices'].pop()
        self.assertFalse(solver.replay(p, '.5', broken, model='extended'))
        self.assertEqual(solver.recover(p, Q(1, 2)-Q(1, 10**60),
                                        model='extended')['status'], 'NO')

    def test_no_programmed_extrapolation(self):
        # Points fit the reach of many devices, but no 8 mm disk.
        p = [(k, 0) for k in range(18)]
        d = solver.recover(p, '.5', 'bounds', model='extended')
        self.assertEqual(d['status'], 'UNKNOWN')

    def test_proposals_succeed_or_remain_explicit(self):
        for key, e, wanted in [('three.counter', '1.42', 3),
                                ('adversarial.star', '.59', 3),
                                ('random.18', '1.1', 2)]:
            p = cloud(key)
            d = solver.recover(p, e)
            self.assertEqual(d['upper_count'], wanted)
            self.assertTrue(solver.replay(p, e, d))
            self.assertLessEqual(Q(d['witness']['upper_mm']), Q(e))

    def test_bad_inputs(self):
        self.assertRaises(ValueError, solver.recover, [], 1)
        self.assertRaises(ValueError, solver.recover, [(1, 2, 3)], 1)
        self.assertRaises(ValueError, solver.recover, [(0, 0)], -1)
        self.assertRaises(ValueError, solver.recover, [(0, 0)], 1, 'unbounded')
        self.assertRaises(ValueError, solver.recover, [(0, 0)], 1, 'bounds', 'other')


if __name__ == '__main__':
    unittest.main()
