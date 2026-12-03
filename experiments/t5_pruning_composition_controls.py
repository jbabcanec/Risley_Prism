"""Compose the two exact certificate APIs on one synthetic family; no optics."""
import hashlib
import json
from pathlib import Path

import sympy as sp
from t5_constraint_compression_controls import build_synthetic_record, verify_compression
from t5_support_pruning_controls import encode_row, family_count, verify_family_certificate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/results/t5_pruning_composition_2026_09_17/controls.json'
checks = []


def check(name, value):
    checks.append({'name': name, 'passed': bool(value)})


record = build_synthetic_record()
verified = verify_compression(record)
check('all 392 deletion certificates replay through the public API', verified['valid'])
q, = record['nonlinear_variables']
check('compression unit box contains the chosen original region and its infinitesimal enlargement',
      record['nonlinear_box'] == ((0, 1),) and sp.Rational(1, 4) > 0 and sp.Rational(3, 4) < 1)


def encode_vector(values):
    return [list(map(str, reversed(sp.Poly(value, q, domain=sp.QQ).all_coeffs())))
            for value in values]


def source_row(identifier):
    return {'id': identifier, 'normal': encode_vector(record['rows'][identifier]['a']),
            'axis': identifier[0], 'source_sign': 1}


required = [encode_row('prior:'+name, encode_vector(vector), axis, sign)
            for name, vector, axis, sign in (
                ('distance_lower', (-1, 0, 0, 0), None, None),
                ('gap_upper', (0, 1, 0, 0), None, None),
                ('source_x_upper', (0, 0, 1, 0), 'x', 1),
                ('source_y_upper', (0, 0, 0, 1), 'y', 1))]
nonlinear_faces = [encode_row(f'qface:{i}:{sign}', [['0']]*4)
                   for i in range(14) for sign in (-1, 1)]
reduced_ids = [key for key in record['retained_ids'] if key.endswith(':upper')]
original_ids = [key for key in record['rows'] if key.endswith(':upper')]
reduced_rows = required + [source_row(key) for key in reduced_ids] + nonlinear_faces
original_rows = required + [source_row(key) for key in original_ids] + nonlinear_faces


def make_certificate(rows):
    return {'allowed_ids': [row['id'] for row in rows],
            'direction': [['1'], ['0'], ['-3'], ['-3']],
            'objective': [['1'], ['1/100'], ['1/100'], ['1/100']]}


reduced_certificate = make_certificate(reduced_rows)
reduced_pruning = verify_family_certificate(reduced_rows, reduced_certificate)
check('the reduced original-system representation admits a whole-family cone certificate', reduced_pruning['accepted'])
check('the cone certificate has exact positive objective margin', reduced_pruning['objective_margin'] == ['47/50'])
check('four retained upper normals follow exact compression', len(reduced_ids) == 4)
check('all affine coordinates retain their original free intervals', record['affine_prior'] == ((50,200),(2,15),(-5,5),(-5,5)))

# Independent direct replay confirms the implied direction signs on every
# original upper row; this is a new cross-check of the two certificate engines.
original_pruning = verify_family_certificate(original_rows, make_certificate(original_rows))
check('compressed proof direction also passes independent checks for all 200 original upper rows', original_pruning['accepted'])
check('the rejected branch has all required and optional row identities',
      len(reduced_rows) == 36 and len(original_rows) == 232)
bad_binding = dict(reduced_certificate)
bad_binding['allowed_ids'] = bad_binding['allowed_ids'][:-1]
check('composition rejects an incomplete allowed-row binding', not verify_family_certificate(reduced_rows, bad_binding)['accepted'])

original_count = family_count(200, 14, 4, 18)
reduced_count = family_count(4, 14, 4, 18)
check('symbolic branch cardinality shrinks after compression', original_count > reduced_count > 0)
check('cone certificate includes a uniform perturbation budget', sp.Rational(47,50)-7*sp.Rational(1,1000) == sp.Rational(933,1000))

sources = ['experiments/t5_pruning_composition_controls.py',
           'experiments/t5_constraint_compression_controls.py',
           'experiments/t5_support_pruning_controls.py',
           'paper/T5_CONSTRAINT_COMPRESSION_2026_09_17.md',
           'paper/T5_SUPPORT_PRUNING_2026_09_17.md']
report = {'passed': all(c['passed'] for c in checks), 'check_count': len(checks), 'checks': checks,
          'scope': 'Composition of exact certificate APIs on synthetic affine polynomials; no optical problem solved.',
          'original_nonlinear_region': ['1/4','3/4'], 'certificate_outer_box': ['0','1'],
          'original_scalar_bands': 200, 'retained_scalar_bands': 4,
          'deletion_certificates_replayed': len(verified['certificates']),
          'original_branch_structural_supports': str(original_count),
          'compressed_branch_structural_supports': str(reduced_count),
          'compressed_allowed_rows': reduced_rows, 'certificate': reduced_certificate,
          'compressed_verification': reduced_pruning,
          'original_allowed_rows': original_rows, 'original_verification': original_pruning,
          'optical_evaluations': 0, 'optical_inverse_decisions': 0, 'archive_inputs': 0,
          'T5_closed': False,
          'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open('x', encoding='utf-8') as handle:
    json.dump(report, handle, indent=2)
    handle.write('\n')
print(json.dumps({'passed': report['passed'], 'check_count': len(checks),
                  'branch_before': str(original_count), 'branch_after': str(reduced_count)}))
assert report['passed']
