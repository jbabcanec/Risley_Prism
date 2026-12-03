"""Exact replay, algebra and branch-retention controls for the joint cuts."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import random
import time
from joint_axis_bounds import ROOT,derive,plain,replay,sqrt_bounds

HERE=Path(__file__).resolve().parent
start=time.monotonic()
certificate=plain(derive())
assert replay(certificate)
tampered=deepcopy(certificate)
tampered['first_outgoing_joint_squared_upper']='4/5'
assert not replay(tampered)
tampered=deepcopy(certificate)
tampered['second_normalized_exit_root_squared_sum_lower']='1/100'
assert not replay(tampered)
tampered=deepcopy(certificate)
tampered['orientation_cell_bounds'][100]='0'
assert not replay(tampered)

# Exact Cauchy-intersection identity and monotonic derivative numerator.
rng=random.Random(20261101)
for _ in range(100):
    A=F(rng.randrange(1,900),1000)
    B=F(rng.randrange(1,90),1000)
    n=F(rng.randrange(130,180),100)
    Z=A*B/2
    C=2*n*n-A-n*n*B
    assert (n*n*B-Z)*(A-Z)==Z*(C+Z)
    assert (C+2*Z)**2-4*Z*(C+Z)==C*C and C>0
    lo,hi=sqrt_bounds(A*B)
    assert lo*lo<=A*B<=hi*hi

# Root-eliminated shared-glass identity. No optical admissibility is claimed
# for these algebra controls; they verify the exact cancellation independently.
for i in range(1,21):
    n=F(3,2);incoming=F(0);glass=n
    p,q=F(i,100),F(i+7,100)
    values=[]
    for v in (p,q):
        u=2*v/(1+v*v);t=(1-v*v)/(1+v*v);C=glass-t
        values.append(C*C+2*C*t+incoming*incoming-u*u)
    assert values[0]==values[1]==n*n-1

gamma=F(certificate['second_normalized_exit_root_squared_sum_lower'])
near_critical_upper=2*F(1,20)**2
assert near_critical_upper<gamma
# One zero exit root remains allowed by the new pair inequality.
assert F(1,10)**2>gamma*(1+F(1,3)**2)
names=(
    'experiments/global_joint_exclusion_2026_11_01/algebra/joint_axis_bounds.py',
    'experiments/global_joint_exclusion_2026_11_01/algebra/check_joint.py',
    'risley_lattice/exterior_relaxation.py','risley_lattice/exact_native_accuracy.py',
    'risley_lattice/exact_prior.py','paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md')
source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
report=dict(certificate=certificate,source_hashes=source_hashes,
    exact_replay_passed=True,tamper_controls_passed=3,
    cauchy_and_square_root_controls=100,root_eliminated_shared_glass_controls=20,
    simultaneous_second_roots_at_most_one_twentieth_excluded=True,
    strict_exclusion_gap=str(gamma-near_critical_upper),
    individual_zero_root_not_excluded=True,
    candidate_read=False,truth_read=False,observation_record_read=False,
    global_recovery_proved=False,seconds=time.monotonic()-start)
path=HERE/'joint_bound_certificate.json'
if path.exists():raise FileExistsError('Preserve completed proof evidence')
path.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('certificate','source_hashes')}))
