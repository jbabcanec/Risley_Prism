"""Exact free-polynomial and scalar-sign controls; no optical points."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import time
from exact_optical_identity_check import polynomial_class

ROOT=Path(__file__).resolve().parents[1]


def main():
    started=time.perf_counter(); Poly=polynomial_class()
    Q,V,A,D,K,H,G,q,L,E,B,X,M=(Poly.variable(i) for i in range(13))
    r=Q*Q+V*V; u=G*Q-q*V; v=G*V+q*Q
    P=r*K-D*v*L; Y=q*D*L-Q*K; Ztarget=G*D*L-V*K
    N=A*A*(Y*Y+Ztarget*Ztarget)-H*P*P
    checks=[]
    def identity(name, expression):
        assert not expression.terms,name; checks.append(name)
    identity('target_normal_tangent_rotation',P*P+D*D*u*u*L*L-r*(Y*Y+Ztarget*Ztarget))
    identity('conjugate_norm_positive_r_factor',
             A*A*D*D*u*u*L*L-(r*H-A*A)*P*P-r*N)
    identity('norm_modulo_selected_exit_root',
             A*A*D*D*u*u*L*L-E*E*P*P-r*N+(E*E-r*H+A*A)*P*P)
    actual_K=B*M+3*X*L; actual_D=Q*B-V*X; actual_A=Q*X+V*B
    actual_P=r*actual_K-actual_D*v*L
    xn=Q*actual_A-V*E; zn=V*actual_A+Q*E
    cleared=r*B*E*M+(3*r*X*E+G*xn*actual_D)*L-q*zn*actual_D*L
    identity('exact_last_transfer_threshold',cleared-(E*actual_P+actual_A*actual_D*u*L))
    Tg=3*Q*L+V*M; ell=Q*(q*L-M)+V*(3+G)*L
    identity('interface_normal_tangent_coefficient',actual_P-(actual_A*Tg-actual_D*ell))
    identity('backward_affine_threshold',
             cleared-(r*B*E*M-L*(actual_D*(v*E-u*actual_A)-3*r*X*E)))
    def sign(value): return (value>0)-(value<0)
    scalar_count=0; zero_outputs=0
    for a in map(F,(-2,-1,0,1,2)):
        for b in map(F,(-2,-1,0,1,2)):
            for t in (F(1,2),F(1),F(2)):
                sa,sb,sn=sign(a),sign(b),sign(a*a-b*b*t*t)
                answer=sb if sa==0 else sa if sb==0 or sa==sb else sa*sn
                assert answer==sign(a+b*t)
                scalar_count+=1; zero_outputs+=answer==0
    folder=ROOT/'experiments/results/decision_2026_09_16'; folder.mkdir(parents=True,exist_ok=True)
    paths=['risley_lattice/exact_threshold_axis.py','experiments/structured_threshold_check.py']
    result=dict(passed=True,seconds=time.perf_counter()-started,free_polynomial_identities=checks,
        scalar_sign_controls=scalar_count,exact_zero_outputs=zero_outputs,
        source_hashes={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
        scope='Free-polynomial identities and generic rational sign controls, not an optical trace',
        optical_forward_evaluations=0,inverse_optimizer_calls=0,archive_records_read=0)
    (folder/'structured_threshold_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__': main()
