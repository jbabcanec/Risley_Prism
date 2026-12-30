"""Exact normalized/reduced/homogeneous scaling controls; no inverse search."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from joint_axis_bounds import ROOT,plain,sqrt_bounds
from risley_lattice.exterior_relaxation import tangent_bounds

HERE=Path(__file__).resolve().parent
n=F(3,2);s=F(7,25);c=F(24,25)
x=-F(21,50);B=F(36,25);u=-s;t=c
assert s*s+c*c==u*u+t*t==1
assert B*B+x*x==n*n
assert c*x+s*B==c*u+s*t==0
D=c*B-s*x;chi=c*t-s*u;w=D-chi;kappa=n*n-1
assert D==n and chi==1 and w==n-1
assert w*w+2*chi*w==kappa
C=B-t
assert C==c*w==F(12,25)<n-1
# This is within the actual native first-prism beam/wedge prior.
beam_tangent_lower=tangent_bounds(F(25,180),80)[0]
beam_sine_lower=beam_tangent_lower/sqrt_bounds(1+beam_tangent_lower**2)[1]
assert abs(x)<beam_sine_lower
assert s/c<tangent_bounds(F(18,180),80)[0]

R=1/c;Q=F(1);V=s/c
Dr=Q*B-V*x;Er=Q*t-V*u;wr=Dr-Er
assert Dr==R*D and Er==R*chi and wr==R*w
assert wr*wr+2*Er*wr==R*R*kappa
assert C==Q*wr/(R*R)
scale=F(3,2);H=scale*scale
Dh=scale*Dr;Eh=scale*Er;wh=Dh-Eh
assert wh*wh+2*Eh*wh==R*R*H*kappa
assert wh*wh+2*Eh*wh!=R*R*kappa

result=dict(exact_scaling_controls_passed=True,
    native_normalized=dict(D='c*B-s*x',chi='c*t-s*u',w='D-chi',
        invariant='w^2+2*chi*w=n^2-1',lower='w>=n-1',glass_deflection='C=B-t=c*w'),
    reduced_scaled=dict(R2='1+a^2',Q='R*c',V='R*s',D='Q*B-V*x',E='Q*t-V*u',w='D-E',
        invariant='w^2+2*E*w=R^2*(n^2-1)',lower='w>=R*(n-1)',glass_deflection='C=(Q/R^2)*w'),
    original_homogeneous=dict(X='sqrt(H)*x',B='sqrt(H)*B_unit',D='sqrt(H)*D_reduced',
        E='sqrt(H)*E_reduced',w='D-E',invariant='w^2+2*E*w=R^2*H*(n^2-1)',
        lower='w>=sqrt(H)*R*(n-1)'),
    H_factor_omission_rejected=True,
    false_C_ge_n_minus_one_counterexample=dict(n=n,s=s,c=c,incoming_horizontal=x,
        glass_vertical=B,outgoing_horizontal=u,outgoing_vertical=t,C=C,n_minus_one=n-1,
        native_first_prism_prior_verified=True,strict_transmission=True,
        used_for_initialization=False),
    record_or_candidate_read=False,global_recovery_proved=False,
    source_hashes={str(Path(__file__).resolve().relative_to(ROOT)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
output=HERE/'scaling_contract.json'
if output.exists():raise FileExistsError('Preserve completed evidence')
output.write_text(json.dumps(plain(result),indent=2)+'\n')
print(json.dumps(dict(exact_scaling_controls=True,unsafe_C_bound_rejected=True,missing_H_factor_rejected=True)))
