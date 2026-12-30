"""Numerical parity control against the canonical three-prism forward program.

This is an implementation control, not a formal equivalence theorem or a
source of the uniform noise guarantee. All actual enclosures use exact Q.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
import json
import argparse
import sys
from pathlib import Path
import numpy as np
from lean_optical_producer import ROOT,Graph,Ball,Q
sys.path.insert(0,str(ROOT))
from risley_lattice.model import vec2pat


def main():
    directory=ROOT/'experiments/results/lean_2026_09_29'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',type=Path,default=directory/'p3_native_instance.json')
    parser.add_argument('--output',type=Path,default=directory/'p3_native_forward_parity.json')
    args=parser.parse_args()
    data=json.loads(args.instance.read_text())
    c=list(map(Q,data['hardware']['center']));r=list(map(Q,data['hardware']['radii']))
    truths=([c]+[[v+sign*width for v,width in zip(c,r)]for sign in (-1,1)]+
        [[v+Q(2 if i%2 else -2,5)*width for i,(v,width)in enumerate(zip(c,r))]])
    checks=[]
    for case,theta in enumerate(truths):
        reference=vec2pat(np.array(theta,float),n_points=200,time_limit=10)
        discrepancies=[]
        for item in data['records']:
            g=Graph([Ball(v,Q(0))for v in theta]);root=g.axis(3,item['sample'],item['axis'])
            value=g.nodes[root].ball
            discrepancies.append(abs(float(value.mid)-reference[item['sample'],item['axis']]))
        checks.append(dict(case=case,maximum_absolute_difference=float(max(discrepancies))))
    result=dict(status='NUMERICAL_PARITY_CONTROL_ONLY',checks=checks,
                maximum_absolute_difference=max(x['maximum_absolute_difference']for x in checks),
                guard='all exact-rational point evaluations establish strict physical guards',
                limitation='finite controls do not formally prove program equivalence')
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if not np.isfinite(result['maximum_absolute_difference']) or result['maximum_absolute_difference']>1e-7:
        raise SystemExit('Numerical forward-program parity control failed.')


if __name__=='__main__':main()
