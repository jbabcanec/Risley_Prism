"""Sharper rays on order boxes between compatible actual X observations.

The normal-root floors E2>=1/6,E3>=2/5 are inherited along an ordered
comparison box: q is increasing in its incoming ray and face, so it stays
between the two actual endpoint q values. This is NOT a flattening path.

For fixed incoming x, normal tangential q and index n, the outgoing angle is
psi=asin(q)-asin(q/n)+asin(x/n). Its x and q derivatives are positive;
psi_n=(q/sqrt(n*n-q*q)-x/sqrt(n*n-x*x))/n has sign(q-x).
Thus the positive angle endpoint uses maximal x,q and the indicated native
index endpoint. Reflection gives the negative bound. Exact interval
evaluation of sine/cosine uses algebraic formulas, without inverse trig.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import sys,os,json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(HERE.parent/'spectral'))
import critical_second_margin as second
import terminal_exit_margin as terminal
import native_direction_caps as direction
from native_direction_caps import plain,digest
from risley_lattice.validated_arithmetic import DyadicContext


def endpoint(X,epsilon,n,bits):
    I=DyadicContext(bits).interval;qq=1-epsilon*epsilon;q=I(qq).sqrt()
    B=I(n*n-X*X).sqrt();D=I(n*n-qq).sqrt();delta=I(n*n-1)/(D+epsilon)
    u=(q*B*delta+X*(qq+D*epsilon))/(n*n)
    v=(B*(qq+D*epsilon)-q*X*delta)/(n*n)
    if not 0<u.lower<=u.upper<1 or not 0<v.lower<=v.upper<1:
        raise ValueError('Endpoint angle not proved in first quadrant')
    return dict(incoming_abs_cap=X,normal_root_lower=epsilon,normal_tangential_squared=qq,
        normal_tangential_interval=(q.lower,q.upper),index_endpoint=n,
        outgoing_horizontal_interval=(u.lower,u.upper),outgoing_vertical_interval=(v.lower,v.upper))


def derive(record,*,bits=128):
    if type(bits) is not int or not 64<=bits<=256:raise ValueError('64..256 bits required')
    p2=second.certify_record(record,axis=0,epsilon=F(1,6),bits=bits)
    p3=terminal.derive(record,bits=bits);rays=direction.derive(bits=bits)
    if p2['status']!='all_axis_ports_proved' or p2['sample_count']!=200:raise ValueError('All actual X margins required')
    ports=[p for p in p3['ports'] if p['axis']==0]
    if len(ports)!=200 or any(p['normal_exit_root_lower']!=F(2,5) for p in ports):raise ValueError('All terminal X margins required')
    prior=p3['original_prior']
    first=endpoint(F(4,5),F(1,6),prior[10][1],bits)
    if first['normal_tangential_interval'][0]<=F(4,5):raise ValueError('Wrong second-stage index monotonicity')
    if first['outgoing_horizontal_interval'][1]>=F(24,25) or first['outgoing_vertical_interval'][0]<=F(7,25):
        raise ValueError('Second comparison ray cap failed')
    last=endpoint(F(24,25),F(2,5),prior[11][0],bits)
    if last['normal_tangential_interval'][1]>=F(24,25):raise ValueError('Wrong terminal index monotonicity')
    if last['outgoing_horizontal_interval'][1]>=F(15,16) or last['outgoing_vertical_interval'][0]<=F(7,20):
        raise ValueError('Terminal comparison ray cap failed')
    hashes=dict(p2['source_hashes']);hashes.update(p3['source_hashes']);hashes.update(rays['source_hashes'])
    hashes[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='actual_X_order_comparison_direction_caps.v1',bits=bits,source_hashes=hashes,
        record_binding=digest(record),original_prior=prior,second_margin_binding=second.fc.digest(p2),
        terminal_margin_binding=digest(p3),native_direction_binding=digest(rays),
        second_endpoint=first,terminal_endpoint=last,
        outgoing_abs_caps=(F(4,5),F(24,25),F(15,16)),
        outgoing_vertical_lowers=(F(3,5),F(7,25),F(7,20)),
        normal_root_closed_lowers=(F(0),F(1,6),F(2,5)),qualified_X_samples=tuple(range(200)),
        only_comparable_actual_X_endpoints_and_their_order_boxes=True,
        all18_native_parameters_unknown=True,unrestricted_native_monotonicity_proved=False,
        temporal_order_disjunction_proved=False,flattening_homotopy_claimed=False,
        candidate_read=False,truth_read=False,global_recovery_proved=False)


def verify(record,certificate):
    try:return digest(derive(record,bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def main():
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    proof=derive(record);assert verify(record,proof)
    stronger=derive(record,bits=192)
    assert stronger['outgoing_abs_caps']==proof['outgoing_abs_caps']
    rejected=[]
    for kind in ('source','record','second_cap','normal_floor','index_endpoint'):
        bad=deepcopy(proof)
        if kind=='source':bad['source_hashes']['fake']='0'*64
        elif kind=='record':bad['record_binding']='0'*64
        elif kind=='second_cap':bad['outgoing_abs_caps']=(F(4,5),F(9,10),F(15,16))
        elif kind=='normal_floor':bad['normal_root_closed_lowers']=(F(0),F(1,5),F(2,5))
        else:bad['terminal_endpoint']['index_endpoint']=F(9,5)
        assert not verify(record,bad);rejected.append(kind)
    changed=deepcopy(record);changed['eta']*=2;assert not verify(changed,proof)
    path=HERE/'comparison_direction_certificate.json';path.write_text(json.dumps(plain(proof),indent=2)+'\n')
    assert verify(record,json.loads(path.read_text()))
    controls=dict(status='pass',certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        precisions_replayed=[128,192],tampering_rejected=rejected,changed_eta_rejected=True,
        second_horizontal_upper=float(proof['second_endpoint']['outgoing_horizontal_interval'][1]),
        second_vertical_lower=float(proof['second_endpoint']['outgoing_vertical_interval'][0]),
        terminal_horizontal_upper=float(proof['terminal_endpoint']['outgoing_horizontal_interval'][1]),
        terminal_vertical_lower=float(proof['terminal_endpoint']['outgoing_vertical_interval'][0]),
        only_comparable_actual_X_order_boxes=True,temporal_order_disjunction_proved=False)
    (HERE/'comparison_direction_controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps(controls))


if __name__=='__main__':main()
