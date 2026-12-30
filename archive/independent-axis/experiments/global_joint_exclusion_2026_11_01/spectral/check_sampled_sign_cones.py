"""Exact sign-grid/oracle/coverage checks, observations only."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import sampled_sign_cones as sc
import fourier_cell as fc


def encode(x):
    if isinstance(x,F):return dict(numerator=x.numerator,denominator=x.denominator)
    raise TypeError(type(x).__name__)


def decode(x):
    if isinstance(x,dict):
        if set(x)=={'numerator','denominator'}:return F(x['numerator'],x['denominator'])
        return {k:decode(v) for k,v in x.items()}
    if isinstance(x,list):return tuple(decode(v) for v in x)
    return x


def main():
    started=time.perf_counter();source=sc.sources()
    fixtures=((F(0),F(0),3),(F(1,2),F(1,2),3),
        (F(0),F(1,2),1),(F(1,2),F(1),2),
        (F(-2),F(-3,2),1),(F(-3,2),F(-1),2),
        (F(-1,4),F(1,4),0),(F(1,4),F(3,4),0),
        (F(0),F(1),0),(F(1000),F(2001,2),1),
        (F(-2001,2),F(-1000),2),
        (-F(1,10**20),F(1,10**20),0),(F(1,4),F(1,4),1),(F(-1,4),F(-1,4),2))
    for lo,hi,want in fixtures:assert sc.sine_signs(lo,hi)==want
    zeros=sc.factor_masks((F(0),F(0)),(F(0),F(0)),200)
    assert zeros[0,1]==(1<<200)-1 and zeros[0,-1]==0
    assert zeros[1,1]==zeros[1,-1]==(1<<200)-1
    phase_uncertain=sc.factor_masks((F(0),F(0)),(F(-18),F(18)),200)
    assert phase_uncertain[0,1]==(1<<200)-1 and phase_uncertain[1,1]==phase_uncertain[1,-1]==0

    record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=sc.SignConeOracle(record)
    assert engine.contract(engine.prior)['status']=='retained'
    small=engine.grid(F(1,2),store_masks=True);assert engine.verify_grid(small)
    n=small['speed_bins_per_coordinate'];agreement=0;excluded_checks=0
    for test in range(96):
        branch=small['branches'][(5*test+1)%32]
        i,j,k=(7*test+3)%n,(11*test+2)%n,(13*test+1)%n
        box=list(engine.prior)
        for a,b in enumerate((i,j,k)):box[a]=small['speed_bins'][b]
        for a,sign in enumerate(branch['wedge_signs']):box[3+a]=(F(0),F(18)) if sign>0 else (F(-18),F(0))
        for a,sign in enumerate(branch['beam_signs']):box[14+a]=(F(0),F(25)) if sign>0 else (F(-25),F(0))
        predicted=bool(int(branch['excluded_third_bins_by_first_second_pair'][i*n+j],16)&(1<<k))
        actual=engine.contract(box)
        assert (actual['status']=='excluded')==predicted;agreement+=1
        if predicted:
            assert engine.verify_exclusion(actual,expected_cell=box);excluded_checks+=1
            wrong=list(box);lo,hi=wrong[0];wrong[0]=(lo,(lo+hi)/2)
            assert not engine.verify_exclusion(actual,expected_cell=wrong)
    assert excluded_checks>0
    tamper=[]
    for name,change in (
        ('speed_bin',lambda p:p['speed_bins'].__setitem__(0,(F(-7,2),F(-3)))),
        ('count',lambda p:p.update(excluded_grid_sign_cells=p['excluded_grid_sign_cells']+1)),
        ('source',lambda p:p['source_certificate']['source_hashes'].update(fake='0')),
        ('mask_hash',lambda p:p['branches'][0].update(third_bin_mask_sha256='0'*64)),
        ('phase_domain',lambda p:p.update(phase_intervals=((F(-9),F(9)),)*3))):
        damaged=deepcopy(small)
        if name=='speed_bin':
            damaged['speed_bins']=list(damaged['speed_bins'])
            # Use a changed endpoint, not the existing[-3.5,-3] first bin.
            damaged['speed_bins'][0]=(F(-7,2),F(-13,4))
        else:change(damaged)
        assert not engine.verify_grid(damaged);tamper.append(name)
    # Mutating a returned certificate cannot poison the oracle's source state.
    assert engine.verify_grid(small)
    changed=deepcopy(record);changed['eta']=1000
    assert not any(sc.SignConeOracle(changed).trigger.values())
    assert sc.SignConeOracle(changed).contract(engine.prior)['status']=='retained'
    try:sc.SignConeOracle(changed,engine.certificate)
    except ValueError:pass
    else:raise AssertionError('Mismatched record accepted')
    flat=deepcopy(record);flat['positions']=[[0,0]]*200;flat['eta']=0
    assert not any(sc.SignConeOracle(flat).trigger.values())
    assert sc.SignConeOracle(flat).contract(engine.prior)['status']=='retained'
    invalid=0
    for args in ((F(0),None),(F(-1),None),(F(3,10),None),(F(1,10),((F(-19),F(18)),)*3)):
        try:engine.grid(args[0],args[1])
        except ValueError:invalid+=1
        else:raise AssertionError('Invalid grid accepted')

    runs=[]
    for step,label in ((F(1,10),'0p1'),(F(1,20),'0p05'),(F(1,40),'0p025')):
        t=time.perf_counter();proof=engine.grid(step);construction=time.perf_counter()-t
        t=time.perf_counter();assert engine.verify_grid(proof);replay=time.perf_counter()-t
        wrapper=dict(proof=proof,execution=dict(construction_seconds=construction,replay_seconds=replay,
            python=sys.version,source_hashes=source,record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest()))
        output=HERE/f'speed_sign_grid_{label}.json'
        output.write_text(json.dumps(wrapper,indent=2,default=encode)+'\n',encoding='utf-8')
        # Replay already recomputed every third-bin mask and its hash. JSON
        # serialization preserves every rational and exact integer as tagged data.
        assert fc.digest(decode(json.loads(output.read_text()))['proof'])==fc.digest(proof)
        runs.append(dict(step=step,proof_file=output.name,excluded=proof['excluded_grid_sign_cells'],
            total=proof['total_grid_sign_cells'],fraction=proof['excluded_fraction_of_declared_speed_phase_sign_domain'],
            construction_seconds=construction,replay_seconds=replay))
    # The separately budgeted700-bin construction, if present, is kept as a
    # separate reproducible proof and does not silently inherit a replay claim.
    fine=HERE/'speed_sign_grid_0p01.json'
    if fine.exists():
        loaded=decode(json.loads(fine.read_text()))
        if 'proof' not in loaded:
            construction=loaded.pop('execution_runtime_seconds')
            loaded=dict(proof=loaded,execution=dict(construction_seconds=construction,
                replayed=False,python=sys.version,record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest()))
        t=time.perf_counter();assert engine.verify_grid(loaded['proof'])
        loaded['execution']['replayed']=True;loaded['execution']['replay_seconds']=time.perf_counter()-t
        fine.write_text(json.dumps(loaded,indent=2,default=encode)+'\n',encoding='utf-8')
        p=loaded['proof'];runs.append(dict(step=F(1,100),proof_file=fine.name,
            excluded=p['excluded_grid_sign_cells'],total=p['total_grid_sign_cells'],
            fraction=p['excluded_fraction_of_declared_speed_phase_sign_domain'],**loaded['execution']))
    assert source==sc.sources()
    result=dict(status='pass',source_hashes_at_execution=source,
        check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        exact_half_period_controls=len(fixtures),zero_and_phase_boundary_controls=4,
        grid_oracle_agreement_checks=agreement,expected_cell_binding_checks=excluded_checks,
        tampering_rejected=tamper,invalid_inputs_rejected=invalid,
        changed_eta_rejected=True,analytic_flat_control_retained=True,
        grid_runs=runs,runtime_seconds=time.perf_counter()-started,
        all_complementary_regions_retained=True,all18_unknown_original_prior=True,
        candidate_or_generator_read=False,optical_calls=0,global_recovery_proved=False)
    output=HERE/'sampled_sign_controls.json';output.write_text(json.dumps(result,indent=2,default=encode)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='pass',output=str(output),runtime_seconds=result['runtime_seconds'],
        grid_oracle_checks=agreement,grids=[dict(step=str(x['step']),fraction=float(x['fraction'])) for x in runs],
        global_recovery_proved=False),indent=2),flush=True)


if __name__=='__main__':main()
