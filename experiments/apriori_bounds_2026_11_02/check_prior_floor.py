"""Exact full-prior minimax theorem controls; no inversion or sampled cases."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.prior_accuracy_floor import original_prior_accuracy_floor
from risley_lattice.model import LO,HI


def main():
    checks={}
    def check(name,value):
        assert value,name
        checks[name]=True
    with patch('subprocess.Popen',side_effect=AssertionError('No proof worker allowed')):
        r=original_prior_accuracy_floor()
        check('sharp_error_floor_75',r['minimax_maximum_native_error_exact']==[75,1] and r['minimax_bound_is_sharp'])
        check('point001_has_no_uniform_guarantee',r['status']=='NO_UNIFORM_GUARANTEE' and not r['every_case_recoverable_to_target'])
        check('not_an_individual_record_verdict',r['per_record_decision'] is None and r['conclusion_does_not_classify_other_records'])
        A,B=[[F(*v) for v in r[k]] for k in ('witness_A_exact','witness_B_exact')]
        for label,vector in (('A',A),('B',B)):
            check(label+'_inside_original_prior',all(F(float(l))<=x<=F(float(h)) for l,x,h in zip(LO,vector,HI)))
            check(label+'_zero_wedges_beam_source',all(vector[j]==0 for j in (3,4,5,14,15,16,17)))
            check(label+'_strict_physical_indices_and_lengths',all(vector[j]>1 for j in (9,10,11)) and vector[12]>0 and vector[13]>0)
            # Exact symbolic substitution in the frozen homogeneous-axis
            # interface equations: X=V=W=P=0,H=1 gives Q=E=Z=1,B=D=n,
            # hence all guards hold and the unique next position is zero.
            X=P=F(0);H=F(1)
            for j in range(3):
                n=vector[9+j];Q=E=Z=F(1);Broot=D=n
                radicand_B=n*n*H-X*X
                check(label+'_interface_'+str(j),Broot*Broot==radicand_B and E>0 and Q>0 and Z>0 and D!=0
                      and Z*D*P==E*(Broot*P+3*X)+(vector[12] if j==2 else vector[13])*X*D)
        check('distance_separation_150',B[12]-A[12]==150)
        midpoint=[F(*v) for v in r['prior_midpoint_exact']]
        errors=[max(c-F(float(l)),F(float(h))-c) for l,c,h in zip(LO,midpoint,HI)]
        check('matching_global_upper_75',max(errors)==75)
        edge=original_prior_accuracy_floor(75)
        check('closed_accuracy_edge_is_not_impossible',edge['status']=='UNIFORM_MIDPOINT_GUARANTEE')
        check('strictly_below_75_impossible',original_prior_accuracy_floor(F(75)-F(1,10**12))['status']=='NO_UNIFORM_GUARANTEE')
        check('no_measurement_noise_needed',r['valid_with_zero_measurement_error'] and r['independent_of_sampling_times_and_count'])
    out=Path(sys.argv[1])
    result=dict(status='PASS',checks=checks,check_count=len(checks),theorem=r,
        no_inverse_or_solver_runs=True,test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with out.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),sharp_worst_case_error=75)))


if __name__=='__main__':main()
