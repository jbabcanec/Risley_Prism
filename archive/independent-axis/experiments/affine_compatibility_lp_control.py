"""Exact primal/dual controls for convex compatibility; no optical records."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.affine_compatibility_lp import (certify_affine_minimax,
                                                  propose_affine_minimax)
from risley_lattice.constructive_error_budget import serializable


def main():
    # Singular two-column problem with a known nonzero optimal residual.
    exact=certify_affine_minimax([[1,1],[1,1]],[0,2],[(-3,3),(-3,3)],
        [F(1,2),F(1,2)],[-F(1,2),F(1,2)],objective_gap_allowance=0)
    assert exact['objective_lower']==exact['affine_residual_upper']==1
    assert exact['requested_gap_certified']
    # Arbitrarily wrong dual magnitude is safely normalized; a clipped bad
    # proposal does not acquire a false optimality certificate.
    bad=certify_affine_minimax([[1,1],[1,1]],[0,2],[(-3,3),(-3,3)],
        [100,100],[-2,2],objective_gap_allowance=0)
    assert bad['original_proposal_clipped'] and not bad['requested_gap_certified']
    assert bad['objective_lower']==1
    singular=propose_affine_minimax([[1,1],[1,1]],[0,2],[(-3,3),(-3,3)])
    assert singular['requested_gap_certified']
    # A declared400-row affine algebraic fixture mirrors native record size,
    # but its rational design has no optical or trigonometric origin.
    n=18
    A=[[F(((i+1)*(j+3)+j*j)%29-14,37*(j+1)) for j in range(n)]
       for i in range(400)]
    target_step=[F((j%5)-2,7) for j in range(n)]
    noise=F(1,100000)
    b=[sum((a*x for a,x in zip(row,target_step)),F(0))
       +noise*F((i%7)-3,3) for i,row in enumerate(A)]
    full=propose_affine_minimax(A,b,[(-1,1)]*n)
    assert full['requested_gap_certified']
    assert full['affine_residual_upper']<=noise+F(1,10**8)
    paths=[Path(__file__),ROOT/'risley_lattice/affine_compatibility_lp.py',
           ROOT/'risley_lattice/poly_dual.py']
    report=dict(scope='Nonoptical rational affine-program controls only',
        singular_exact_control=exact,untrusted_bad_proposal_control=bad,
        singular_numerical_proposal_certificate=singular,
        full_dimension_affine_control=full,
        optical_record_evaluations=0,physical_compatibility_claimed=False,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/constructive_turbo_2026_09_22/affine_lp.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(path),singular_rank_accepted=True,
        affine_rows=400,parameters=n,certified_objective_gap=float(full['objective_gap_upper']),
        affine_residual=float(full['affine_residual_upper']),optical_record_evaluations=0),indent=2))


if __name__=='__main__':main()
