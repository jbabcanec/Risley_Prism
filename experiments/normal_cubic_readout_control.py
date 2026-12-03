"""Exact scalar-quintic cubic readout identities; no optical records."""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from risley_lattice.normal_cubic_init import normal_cubic_readout, CUBIC_POWERS
from risley_lattice.quadratic_init import QuadraticSeedError
from cubic_coefficient_rank_control import normal_odd_cubic


def main():
    A = [sp.Rational(1,10),sp.Rational(1,8),-sp.Rational(1,12)]
    glasses = [sp.Rational(7,5),sp.Rational(3,2),sp.Rational(8,5)]
    distance, gap = sp.Integer(100), sp.Integer(6)
    coefficients,powers=normal_odd_cubic(A,glasses,distance,gap)
    q=dict(zip(powers,coefficients)); l1,l2,l3=coefficients[:3]
    S=q[(0,0,3)]/l3**3
    U=q[(0,1,2)]/(l2*l3**2);V=q[(0,2,1)]/(l2**2*l3)
    u,v=U/S,V/S
    n=sp.symbols('n');c=n-1;K=n*n-n+1;D=u*K+2*c
    polynomial=sp.factor(v*n*(3*n+1)**2*K-3*(n+1)*D**2+2*c*(3*n+1)*D)
    n3=glasses[2];c3=n3-1;k3=n3*n3-n3+1
    assert polynomial.subs(n,n3)==0
    derivative=sp.factor(sp.diff(polynomial,n).subs(n,n3));assert derivative!=0
    native_roots=sp.Poly(polynomial,n).count_roots(sp.Rational(13,10),sp.Rational(18,10))
    assert native_roots==1
    r=c3*(3*n3+1)/(u*k3+2*c3)
    d=sp.sqrt(k3/(2*c3**2*S));L2=r*d;g=L2-d-3/n3
    W=q[(1,0,2)]/(l1*l3**2)
    L1=d*(3*n3+1)/(2+2*c3*d*d*W)
    n2=3/(L1-d-2*g-3/n3)
    B=sp.Matrix([l1/L1,l2/L2,l3/d])
    M1=d+2*g+3/n2**3+3/n3**3
    k1=2*q[(3,0,0)]/(l1*B[0]**2)-M1/L1
    n1=(2*k1+1+sp.sqrt(4*k1+1))/(2*k1)
    recovered=sp.Matrix([B[0]/(n1-1),B[1]/(n2-1),B[2]/(n3-1),n1,n2,n3,d,g])
    expected=sp.Matrix(A+glasses+[distance,gap])
    assert all(sp.simplify(x)==0 for x in recovered-expected)
    # Check the symbolic identities that underlie the scalar reduction, not
    # just its one rational root.  B_i=(n_i-1)A_i are independent variables.
    b=sp.symbols('B1 B2 B3');ng=sp.symbols('n1 n2 n3');dd,gg=sp.symbols('d g')
    general,p=normal_odd_cubic([b[i]/(ng[i]-1) for i in range(3)],ng,dd,gg)
    qq=dict(zip(p,general));nn=ng[2]
    LL=[dd+2*gg+3/ng[1]+3/ng[2],dd+gg+3/ng[2],dd]
    identities=[qq[(0,0,3)]-b[2]**3*dd*(nn*nn-nn+1)/(2*(nn-1)**2),
                qq[(0,1,2)]-b[1]*b[2]**2*(dd*(3*nn+1)-2*LL[1])/(2*(nn-1)),
                qq[(0,2,1)]-b[1]**2*b[2]*(3*dd*(nn+1)-2*LL[1])/(2*nn),
                qq[(1,0,2)]-b[0]*b[2]**2*(dd*(3*nn+1)-2*LL[0])/(2*(nn-1)),
                qq[(3,0,0)]-b[0]**3/2*(ng[0]*LL[0]/(ng[0]-1)**2+dd+2*gg+3/ng[1]**3+3/ng[2]**3)]
    assert all(sp.factor(x)==0 for x in identities)
    proposals,info=normal_cubic_readout(np.array(coefficients[:3],float),
                                       {p:float(q[p]) for p in CUBIC_POWERS})
    assert len(proposals)==1
    error=float(np.max(np.abs(proposals[0]['shape8']-np.array(expected,float).reshape(-1))))
    assert error<1e-8,error
    # Signed rotors/wedges are respected; the formulas never divide by source.
    signed,ps=normal_odd_cubic([-A[0],A[1],-A[2]],glasses,distance,gap)
    signed_q=dict(zip(ps,signed))
    signs,_=normal_cubic_readout(np.array(signed[:3],float),{p:float(signed_q[p]) for p in CUBIC_POWERS})
    assert len(signs)==1 and np.all(np.sign(signs[0]['wedge_sines'])==[-1,1,1])
    refused=False
    try:
        normal_cubic_readout([0,1,1],np.ones(10))
    except QuadraticSeedError:
        refused=True
    assert refused
    report=dict(scope='Symbolic/rational coefficients only; no optical observation or recovery',
                symbolic_identity_checks=len(identities),exact_shape8_roundtrip=True,
                last_index_polynomial=str(polynomial),simple_root_derivative=str(derivative),
                exact_native_interval_root_count=int(native_roots),native_index_interval=['13/10','9/5'],
                floating_shape8_max_error=error,signed_wedges_check=True,zero_linear_refused=True,
                source_offset_required=False,incidence_assumption='normal for the algebraic preseed')
    target=Path(__file__).resolve().parent/'results'/'quadratic_physical_2026_09_22'/'cubic_readout.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
