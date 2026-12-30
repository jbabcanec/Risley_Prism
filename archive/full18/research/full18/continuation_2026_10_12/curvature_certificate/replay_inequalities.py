"""Independent exact rational replay of saved certificate inequalities.

This verifies the last scalar/matrix deductions, not the optical derivative
compiler. All JSON binary64 numbers and NPZ matrix entries are read as exact
dyadics; the observation allowance and native scale are exact rationals.
"""
import argparse
import hashlib
from fractions import Fraction as Q
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def dyadic(value):
    return Q.from_float(float(value))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--certificate',type=Path,default=ROOT/'passed_certificate.json')
    args=parser.parse_args()
    d=json.loads(args.certificate.read_text())
    assert d['passes'] is True, 'refuse to replay a failed bound as a passing certificate'
    assert d['eta_exact']=='1/100000000' and d['scale_exact']=='1/1000'
    assert d['contraction_weights_change_domain'] is False
    for name,expected in d['input_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, name
    C=np.load(ROOT/d['projection_file'])[d['projection_key']]
    K=[[dyadic(x) for x in row] for row in d['derivative_majorant']]
    v=[dyadic(x) for x in d['weights']]
    q=dyadic(d['q_upper'])
    noise=[dyadic(x) for x in d['noise']]
    image=[dyadic(x) for x in d['selfmap_rows']]
    assert all(x>0 for x in v) and q<1
    for a in range(18):
        assert all(x>=0 for x in K[a])
        assert sum(K[a][j]*v[j] for j in range(18))<=q*v[a]
        assert sum(abs(dyadic(c)) for c in C[a])*Q(1,100000000)<=noise[a]
        assert image[a]<=1
        parts=['noise','Z','quadratic_image','cubic_image','tail_image']
        if 'quartic_image' in d:parts.append('quartic_image')
        assert sum(dyadic(d[name][a]) for name in parts)<=image[a]
    error=d['normalized_fixed_point_error']
    if error is not None:
        error=[dyadic(x) for x in error]
        native=[dyadic(x) for x in d['native_fixed_point_error']]
        assert all(x>=0 for x in error)
        for a in range(18):
            assert error[a]>=noise[a]+sum(K[a][j]*error[j] for j in range(18))
            assert native[a]>=error[a]*Q(1,1000)
    print('PASS: original unit-cube self-map, exact dyadic weighted contraction, fixed hard noise.')
    if error is not None:
        print('PASS: componentwise error supersolution and outward native-unit conversion.')
    else:
        print('No separate componentwise error supersolution was saved.')
    print('Optical derivative enclosures remain separate validated-numerics evidence.')


if __name__=='__main__':main()
