"""Record/source replay, tamper controls and interval candidate retention."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import sympy as S
from rotor_amplitude_cuts import HERE,ROOT,derive,verify,select_ports,candidate_cut_intervals,plain,digest

def main():
    started=time.monotonic();discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    raw=(discovery/'record.json').read_bytes();record=json.loads(raw)
    expected='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
    assert hashlib.sha256(raw).hexdigest()==expected
    cert=derive(record);assert verify(record,cert) and verify(record,plain(cert))
    # The exact normal-gap identity gives delta²<=n²−1 via nonnegative2Edelta.
    D,E=S.symbols('D E');assert S.expand((D-E)**2+2*E*(D-E)-(D**2-E**2))==0
    selected=select_ports(record,cert,(0,1,2,50,100,199))
    assert all(p['sample'] in (0,1,2,50,100,199) for p in selected)
    tamper=[]
    for mode in ('observation','clock','eta','threshold','source'):
        r=deepcopy(record);c=deepcopy(cert)
        if mode=='observation':r['positions'][65][0]+=1
        elif mode=='clock':r['clock']='binary64_clock'
        elif mode=='eta':r['eta']*=2
        elif mode=='threshold':c['ports'][0]['threshold']+=F(1)
        else:c['source_hashes'][next(iter(c['source_hashes']))]='bad'
        assert not verify(r,c);tamper.append(mode)
    candidate_path=discovery/'candidate.json'
    candidate=json.loads(candidate_path.read_text())['result']['parameters']
    intervals=candidate_cut_intervals(candidate,cert)
    assert len(intervals)==len(cert['ports']) and all(p['strict_retention_proved'] for p in intervals)
    summary=dict(record_sha256=expected,certificate_binding=digest(cert),
        necessary_native_ports=len(cert['ports']),reference_one_seventh_ports=len(cert['one_seventh_ports']),
        ports_by_axis_sign={str((a,s)):sum(p['axis']==a and p['sign']==s for p in cert['ports']) for a in (0,1) for s in (-1,1)},
        zero_time_ports=[p for p in cert['ports'] if p['sample']==0],
        minimum_record_contradiction_gap=min(p['exact_contradiction_gap'] for p in cert['ports']),
        minimum_candidate_cut_slack=min(p['Z_interval'][0]-p['threshold'] for p in intervals),
        candidate_cut_interval_retention_all_passed=True,candidate_used_only_for_retention_control=True,
        candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        candidate_existence_recertified_here=False,truth_read=False,optical_forward_calls=0,
        exact_record_and_source_replay=True,serialized_replay=True,tamper_controls=tamper,
        earlier_native_linear_modules_unchanged=True,global_recovery_proved=False,
        elapsed_seconds=time.monotonic()-started,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name,value in (('rotor_amplitude_certificate.json',dict(record_sha256=expected,certificate=cert)),
                       ('rotor_amplitude_controls.json',summary),('rotor_amplitude_point_control.json',dict(intervals=intervals))):
        path=HERE/name
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(plain(value),indent=2)+'\n')
    print(json.dumps(plain({k:v for k,v in summary.items() if k!='zero_time_ports'})))

if __name__=='__main__':main()
