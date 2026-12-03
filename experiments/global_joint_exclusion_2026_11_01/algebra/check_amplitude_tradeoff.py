"""Exact full-native-prior amplitude cut, replay and independent volume check."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from math import comb
import hashlib,json,time
import sympy as S
from amplitude_tradeoff import (HERE,ROOT,derive,verify,AmplitudeTradeoffContractor,
    exact_excluded_volume,TARGET,WEDGE,BEAM_NEG,BEAM_POS,plain,digest)

def main():
    start=time.monotonic();path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    raw=path.read_bytes();record=json.loads(raw)
    expected='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
    assert hashlib.sha256(raw).hexdigest()==expected
    cert=derive(record);assert verify(record,cert)
    engine=AmplitudeTradeoffContractor(record,cert)
    whole=engine.contract(engine.prior)
    assert whole['after'][15][0]==-F(129,7) and whole['status']=='contracted'
    outer=list(engine.prior);outer[15]=(F(-25),-F(129,7))
    assert engine.contract(outer)['status']=='excluded'
    mixed=list(engine.prior);mixed[15]=(F(-1),F(1))
    for i in (3,4,5):mixed[i]=(F(-1),F(1))
    assert engine.contract(mixed)['status']=='excluded'
    retained=list(engine.prior);retained[15]=(F(20),F(25))
    assert engine.contract(retained)['status']=='retained'
    parts=[]
    for n in (4,8):
        p=engine.partition_wedges(parts=n)
        assert engine.verify_partition(p,expected_cell=engine.prior)
        assert engine.verify_partition(plain(p),expected_cell=engine.prior)
        parts.append(p)
    # Independent exact integration of Irwin-Hall density over four pieces.
    x=S.symbols('x');threshold=F(120,7);breaks=(F(0),threshold,F(18),F(36),F(54))
    total=S.Rational(0)
    for a,b in zip(breaks,breaks[1:]):
        density=sum((-1)**k*comb(3,k)*(x-18*k)**2 for k in range(4) if 18*k<=a)/(2*18**3)
        r=S.Rational(1,7)-x/120
        beta=r/S.Rational(BEAM_POS if b<=threshold else BEAM_NEG)
        total+=S.integrate((25+beta)/50*density,(x,S.Rational(a),S.Rational(b)))
    volume=exact_excluded_volume()
    assert F(total)==volume['excluded_fraction']
    tamper=[]
    for mode in ('record','eta','bound','source'):
        r=deepcopy(record);c=deepcopy(cert)
        if mode=='record':r['positions'][0][1]+=1
        elif mode=='eta':r['eta']*=2
        elif mode=='bound':c['horizontal_increment_per_wedge_degree']=F(1)
        else:c['source_hashes'][next(iter(c['source_hashes']))]='bad'
        assert not verify(r,c);tamper.append(mode)
    for mode in ('drop_cell','edge','volume','contraction','wrong_root'):
        p=deepcopy(parts[0]);expected_cell=engine.prior
        if mode=='drop_cell':p['cells'].pop()
        elif mode=='edge':p['edges']=tuple(tuple(v+1 for v in e) for e in p['edges'])
        elif mode=='volume':p['remaining_volume']+=1
        elif mode=='contraction':p['cells'][0]['contraction']['reason']='bad'
        else:
            expected_cell=list(engine.prior);expected_cell[0]=(F(0),F(1))
        assert not engine.verify_partition(p,expected_cell=expected_cell);tamper.append('grid_'+mode)
    summary=dict(record_sha256=expected,certificate_binding=digest(cert),
        exact_record_output_lower=F(record['positions'][0][1])-F(record['eta']),
        output_upper_if_horizontal_cap_holds=cert['output_upper_if_all_prefix_horizontal_at_most_one_seventh'],
        exact_contradiction_gap=cert['actual_output_contradiction_gap'],
        strict_global_native_beam_y_lower=cert['strict_global_beam_y_lower'],
        whole_prior_contraction=whole,
        executed_grid_checks=[dict(parts=p['parts'],cells=len(p['cells']),excluded_fraction=p['excluded_fraction'],
            excluded_percent=float(100*p['excluded_fraction']),replay_passed=True) for p in parts],
        exact_joint_region_excluded_fraction=volume['excluded_fraction'],
        exact_joint_region_excluded_percent=float(100*volume['excluded_fraction']),
        independent_density_integral_matched=True,controls_passed=9+len(tamper),tamper_controls=tamper,
        all18_original_parameters_unknown=True,candidate_read=False,truth_read=False,optical_calls=0,
        source_frame_preserved=True,global_recovery_proved=False,elapsed_seconds=time.monotonic()-start,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs=[('amplitude_certificate.json',dict(record_sha256=expected,certificate=cert)),
        ('amplitude_controls.json',summary),('amplitude_region_volume.json',volume)]
    outputs.extend((f'amplitude_partition_{p["parts"]}.json',p) for p in parts)
    for name,value in outputs:
        dest=HERE/name
        if dest.exists():raise FileExistsError(dest)
        dest.write_text(json.dumps(plain(value),indent=2)+'\n')
    print(json.dumps(plain({k:v for k,v in summary.items() if k!='whole_prior_contraction'})))

if __name__=='__main__':main()
