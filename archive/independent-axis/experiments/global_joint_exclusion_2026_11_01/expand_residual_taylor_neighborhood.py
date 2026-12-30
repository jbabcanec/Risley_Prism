"""Bounded anisotropic growth of a previously certified wrong-order box.

Only strict successful whole-box Taylor bounds are accepted. Every failed
physical/functional test leaves the previous box intact. The fixed functional,
center, original prior and all200 observations remain unchanged.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
import residual_taylor_exclusion as check

PILOT=HERE/'residual_taylor_exclusion_pilot.json'
PILOT_SHA='168d9304097693e799081b36848319678dbc197739d8e02ccb8624c1de6fe879'
KERNEL_SHA='e1b20e7fa4a23517f4e1be315ac0d07d714f297fa7484ff9abe3e13b7905d261'
OUT=HERE/'residual_taylor_expanded201.json'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def volume(box):
    result=F(1)
    for a,b in box:result*=b-a
    return result


def run():
    if OUT.exists():raise FileExistsError(OUT)
    started=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    if sha(PILOT)!=PILOT_SHA or sha(check.__file__)!=KERNEL_SHA:raise ValueError('Changed completed Taylor lemma')
    pilot=json.loads(PILOT.read_text());record=json.loads(record_path.read_text());certificate=pilot['certificate']
    if sha(record_path)!=pilot['record_sha256'] or not all(pilot['controls'].values()):raise ValueError('Pilot is not the completed actual-record proof')
    data=check.core(record,certificate['center'],certificate['weights'])
    initial=tuple(tuple(F(v) for v in p) for p in certificate['exact_native_box']);current=initial
    if check.digest(check.bound(data,current))!=check.digest(certificate):raise ValueError('Initial whole-box bound changed')
    attempts=[];accepted=0
    for sweep in range(2):
        for j in range(18):
            if time.perf_counter()-started>40:break
            center=data['exact_center'][j];a,b=current[j];radius=2*max(center-a,b-center)
            lo,hi=data['prior'][j];proposal=list(current);proposal[j]=(max(lo,center-radius),min(hi,center+radius));proposal=tuple(proposal)
            if proposal==current:continue
            if any(c>a or d<b for (a,b),(c,d) in zip(current,proposal)):raise AssertionError('Growth is not a superset')
            trial=dict(sweep=sweep,coordinate=j,proposed_interval=check.plain(proposal[j]))
            try:
                result=check.bound(data,proposal)
                trial.update(whole_box_excluded=result['whole_native_box_excluded'],functional_lower=result['functional_box_lower'],
                    strict_gap=result['strict_exclusion_gap'])
                if result['whole_native_box_excluded']:
                    current=proposal;certificate=result;accepted+=1
            except check.MarginError as error:trial.update(whole_box_excluded=False,physical_guard_unresolved=str(error))
            attempts.append(trial)
        if time.perf_counter()-started>40:break
    if not check.verify_exclusion(record,certificate):raise AssertionError('Fresh final whole-box arithmetic replay failed')
    if sha(PILOT)!=PILOT_SHA or sha(check.__file__)!=KERNEL_SHA:raise ValueError('Inputs changed during expansion')
    report=dict(status='CERTIFIED_EXPANDED_LOCAL_NATIVE_BOX_EXCLUSION',record_sha256=sha(record_path),
        pilot_receipt_sha256=PILOT_SHA,kernel_sha256=KERNEL_SHA,driver_sha256=sha(__file__),
        chosen_permutation=pilot['chosen_permutation'],fixed_functional_and_center_unchanged=True,
        initial_exact_native_box=check.plain(initial),accepted_growth_steps=accepted,attempts=attempts,certificate=certificate,
        exact_native_volume_expansion=str(volume(current)/volume(initial)),every_accepted_box_contains_predecessor=True,
        final_full_arithmetic_replay=True,failed_growths_do_not_exclude_the_proposed_box=True,
        all18_box_coordinates_unknown=True,original_prior_complement_unresolved=True,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    OUT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],accepted=accepted,attempts=len(attempts),
        volume_multiplier=report['exact_native_volume_expansion'],final_radii=certificate['symmetric_ad_radii'],
        functional_lower=float(F(certificate['functional_box_lower'])),seconds=report['seconds'])),flush=True)


if __name__=='__main__':run()
