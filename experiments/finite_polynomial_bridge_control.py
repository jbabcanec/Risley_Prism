"""Exact aliases and interval polynomial sampling; never optical records."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fractions import Fraction as F
import numpy as np
from risley_lattice.finite_polynomial_bridge import (
    exact_dft_quotient,interval_polynomial_design,coefficient_sampling_certificate,
    coefficient_error_enclosure,rotor_design_perturbation,chebyshev_coefficients,
    selected_monomial_map,powers)
from risley_lattice.constructive_rotor_tolerances import _sqrt_upper


def encode(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)


def main():
    exact=[]
    for bins,degree in (((4,12,27),3),((31,12,1),4),((31,12,1),6),((31,12,1),8)):
        for axis in (0,1):
            result=exact_dft_quotient(bins,degree,axis)
            if degree==3:
                assert result['exact_rank']==19 and result['nullity']==1
                v=[F(0)]*20
                v[result['powers'].index((3,0,0))]=1
                v[result['powers'].index((0,1,0))]=-1 if axis==0 else 1
                import sympy as S
                assert result['sample_matrix']*S.Matrix(v)==S.zeros(result['sample_matrix'].rows,1)
            elif degree in (4,6):assert result['nullity']==0
            elif axis==0:assert result['exact_rank']==101 and not any(result['selected_cubic_rows_identifiable'])
            else:assert result['exact_rank']==161
            exact.append({k:v for k,v in result.items() if k not in ('sample_matrix','null_basis')})
    noise_floor={degree:abs(chebyshev_coefficients(degree)[degree][3])*F(1,100000)
                 for degree in (5,7)}
    assert noise_floor[5]==F(1,5000) and noise_floor[7]==F(7,12500)

    fixtures=[]
    for name,n,phase in (
        ('dft',tuple(map(F,('3.1','1.2','.1'))),(F(0),)*3),
        ('non_dft',tuple(map(F,('3.07','1.17','.14'))),(F(1,50),F(-3,100),F(1,25))),
    ):
        full=interval_polynomial_design(n,phase,8)
        for degree in (4,6,8):
            indices=[i for i,p in enumerate(full['powers']) if sum(p)<=degree]
            design={**full,'degree':degree,'powers':powers(degree),
                    'midpoints':full['midpoints'][:,:,indices],'radii':full['radii'][:,:,indices]}
            for axis in (0,1):
                cert=coefficient_sampling_certificate(design,axis)
                if degree<=6:assert cert['verified_sampling_singular_lower'] is not None
                # These are illustrative supplied envelopes; they are not
                # measured or inferred by this polynomial-only control.
                tail={4:F(0),6:F(1962,10**9),8:F(5817,10**11)}[degree]
                stationary=coefficient_error_enclosure(cert,record_error=F(1,100000),
                              taylor_tail=tail,coefficient_l2_bound=F(1))
                rotor=rotor_design_perturbation(degree,F(198446,10**10),F(563753,10**9))
                uncertain=coefficient_error_enclosure(cert,record_error=F(1,100000),
                              taylor_tail=tail,coefficient_l2_bound=F(1),
                              rotor_design_difference=rotor['normalized_design_difference_upper'])
                # A bounded nonoptical polynomial fixture exercises the
                # linear witness with adversarial bounded native noise.
                beta=np.zeros(len(design['powers']));beta[0]=.5
                beta[design['powers'].index((1,0,0))]=.2
                beta[design['powers'].index((0,0,3))]=.001
                target=np.asarray(selected_monomial_map(degree),float)*np.sqrt(
                    [2**sum(x>0 for x in p) for p in design['powers']])[None,:]
                R=cert['operator_binary'];eta=1e-5
                y=design['midpoints'][axis]@beta+eta*np.sign(R[12])
                err=abs(R@y-target@beta)
                testbound=coefficient_error_enclosure(cert,record_error=F(1,100000)+F(1,10**12),
                                    taylor_tail=0,coefficient_l2_bound=1)
                assert all(F(float(e))<=b for e,b in zip(err,testbound['cubic_monomial_error_radii']))
                fixtures.append(dict(name=name,frequencies=n,origin_turns=phase,
                    degree=degree,axis=axis,certificate=cert,
                    supplied_tail_scope='Illustrative external envelope; no optical claim attached to fixture',
                    exact_rotor_bound=stationary,certified_rotor_design_perturbation=rotor,
                    uncertain_rotor_bound=uncertain,nonoptical_polynomial_noise_control_passed=True))
    output=dict(exact_sampling_quotients=exact,free_polynomial_noise_lower_bounds=noise_floor,
                fixtures=fixtures,optical_record_evaluations=0,
                free_coefficient_bridge_uniform_over_broad_rotor_class=False,
                physical_correlations_required_for_useful_hardware_recovery=True)
    sources=('risley_lattice/finite_polynomial_bridge.py','experiments/finite_polynomial_bridge_control.py')
    output['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources}
    path=ROOT/'experiments/results/finite_polynomial_bridge_2026_09_22/control.json'
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(output,indent=2,default=encode)+'\n')
    print('PASS: exact degree3/4/6/8 quotient ranks, free-polynomial noise floors, and12 interval sampling/readout fixtures')
    for f in fixtures:
        gamma=f['certificate']['verified_sampling_singular_lower']
        print(f['name'],f['degree'],f['axis'],'gamma',None if gamma is None else float(gamma),
              'max_record_gain',max(map(float,f['certificate']['monomial_row_l1_record_gains'])),
              'max_exact_rotor_error',max(map(float,f['exact_rotor_bound']['cubic_monomial_error_radii'])))


if __name__=='__main__':main()
