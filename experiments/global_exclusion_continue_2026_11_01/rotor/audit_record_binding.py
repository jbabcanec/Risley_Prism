"""Replay immutable speed-region proofs against the exact frozen observation file.

Checks all source dependencies, actual indexed observations, lag, allowance,
and every exact scalar proof field. Does not edit the original proof reports.
"""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from speed_nonperiodicity import pair_cut,difference_envelope,PI_UPPER
from correlated_speed_difference import envelope
from run_nonperiodicity import encode,resonance_family

RECORD=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
EXPECTED_RECORD='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
DEPENDENCIES=(
    'experiments/global_exclusion_continue_2026_11_01/rotor/speed_nonperiodicity.py',
    'experiments/global_exclusion_continue_2026_11_01/rotor/correlated_speed_difference.py',
    'experiments/global_exclusion_continue_2026_11_01/rotor/run_nonperiodicity.py',
    'risley_lattice/optical_margin_sharpening_2026_09_27.py',
    'risley_lattice/output_transmission_refinement_2026_09_27.py',
    'risley_lattice/output_transmission_margins_2026_09_27.py',
    'paper/RAY_TRANSFER_ELIMINATION.md',
    'paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md',
    'paper/OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md',
    'paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md')


def inputs(raw,report):
    record=json.loads(raw)
    if (hashlib.sha256(raw).hexdigest()!=report['record_sha256']
            or record['model']!='independent_axis' or record['clock']!='ideal_k_over_20'):
        raise ValueError('Record/model/clock binding failed')
    y=tuple(tuple(F(v) for v in row) for row in record['positions'])
    if (record['n_samples']!=len(y) or not y or any(len(row)!=2 for row in y)
            or F(record['eta'])<0 or F(report['hard_error_allowance'])!=F(record['eta'])):
        raise ValueError('Record dimensions or exact allowance differ')
    return y,F(record['eta'])


def verify_saved_hashes(report,required):
    hashes=report['source_hashes']
    if not set(required)<=set(hashes):raise ValueError('Missing required source binding')
    for name,digest in hashes.items():
        if name not in DEPENDENCIES:raise ValueError('Unrecognized source dependency')
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Source changed: '+name)


def endpoints(y,k,l,axis):
    if type(k) is not int or type(l) is not int or type(axis) is not int:
        raise ValueError('Integral observation indices required')
    if not 0<=k<l<len(y) or axis not in (0,1):raise ValueError('Invalid observation indices')
    return y[k][axis],y[l][axis]


def verify_all_lags(raw,report):
    try:
        y,eta=inputs(raw,report)
        verify_saved_hashes(report,(DEPENDENCIES[0],DEPENDENCIES[2],*DEPENDENCIES[3:8]))
        if report['original_sample_count']!=len(y):return False
        rows=report['speed_cut_family']
        if len(rows)!=report['proved_lag_cuts'] or len(rows)!=len(y)-1:return False
        lags=[]
        for row in rows:
            k,l,axis=row['left_sample'],row['right_sample'],row['axis']
            a,b=endpoints(y,k,l,axis)
            proof=row['proof'];lag=l-k
            if proof['lag']!=lag or tuple(F(v) for v in proof['observations'])!=(a,b) or F(proof['eta'])!=eta:
                return False
            replay=pair_cut(a,b,eta,lag,F(proof['output_abs_cap']))
            if encode(replay)!=proof or replay['status']!='excluded_speed_regions':return False
            if encode(resonance_family(replay))!=row['resonance_family']:return False
            lags.append(lag)
        if sorted(lags)!=list(range(1,len(y))):return False
        strongest=max(rows,key=lambda row:F(row['proof']['native_speed_halfwidth']))
        largest=max(rows,key=lambda row:F(row['resonance_family']['speed_prior_volume_fraction']))
        if report['strongest_zero_speed_exclusion']!=strongest or report['largest_single_lag_excluded_fraction']!=largest:
            return False
        for radius,saved in report['exact_envelope_replays'].items():
            if encode(difference_envelope(F(radius)))!=saved:return False
        if set(report['exact_envelope_replays'])!={row['proof']['output_abs_cap'] for row in rows}:return False
        return True
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def verify_correlated(raw,report):
    try:
        y,eta=inputs(raw,report)
        verify_saved_hashes(report,DEPENDENCIES[:2])
        k,l=report['sample_pair'];axis=report['axis']
        a,b=endpoints(y,k,l,axis)
        radius=F(report['output_abs_cap'])
        if max(abs(a),abs(b))+eta>radius:return False
        e=envelope(radius)
        if e['status']!='ready' or encode(e)!=report['envelope']:return False
        required=abs(a-b)-2*eta
        if required<=0:return False
        coefficients=e['sine_coefficients']
        widths=tuple(20*required/(6*c*PI_UPPER*(l-k)) for c in coefficients)
        upper=sum((c*PI_UPPER*(l-k)*w/20 for c,w in zip(coefficients,widths)),F(0))
        expected=dict(required_model_difference=required,
            zero_speed_box=tuple((-w,w) for w in widths),
            uniform_zero_speed_halfwidth=20*required/(2*sum(coefficients,F(0))*PI_UPPER*(l-k)),
            certified_max_model_difference_in_box=upper,strict_contradiction_gap=required-upper)
        return upper==required/2 and required-upper>0 and all(encode(v)==report[k] for k,v in expected.items())
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def main():
    start=time.monotonic()
    raw=RECORD.read_bytes();assert hashlib.sha256(raw).hexdigest()==EXPECTED_RECORD
    paths=[HERE/'nonperiodicity.json',HERE/'correlated_pair.json']
    reports=[json.loads(path.read_bytes()) for path in paths]
    assert verify_all_lags(raw,reports[0]) and verify_correlated(raw,reports[1])
    assert reports[1]['sample_pair']==[65,66]
    controls=[]
    for verify,report,label in ((verify_all_lags,reports[0],'all_lags'),(verify_correlated,reports[1],'correlated')):
        altered=deepcopy(report);altered['record_sha256']='0'*64
        assert not verify(raw,altered);controls.append(label+':wrong_record_hash_rejected')
        altered=deepcopy(report);altered['hard_error_allowance']=str(F(report['hard_error_allowance'])*2)
        assert not verify(raw,altered);controls.append(label+':changed_eta_rejected')
        altered=deepcopy(report);altered['source_hashes'][DEPENDENCIES[0]]='0'*64
        assert not verify(raw,altered);controls.append(label+':changed_source_hash_rejected')
    altered=deepcopy(reports[0]);altered['speed_cut_family'][0]['right_sample']+=1
    assert not verify_all_lags(raw,altered);controls.append('all_lags:changed_sample_index_rejected')
    altered=deepcopy(reports[0]);altered['speed_cut_family'][0]['proof']['native_speed_halfwidth']=str(F(altered['speed_cut_family'][0]['proof']['native_speed_halfwidth'])*2)
    assert not verify_all_lags(raw,altered);controls.append('all_lags:enlarged_excluded_region_rejected')
    altered=deepcopy(reports[1]);altered['sample_pair'][0]-=1
    assert not verify_correlated(raw,altered);controls.append('correlated:changed_sample_index_rejected')
    altered=deepcopy(reports[1]);altered['zero_speed_box'][0][1]=str(F(altered['zero_speed_box'][0][1])*2)
    assert not verify_correlated(raw,altered);controls.append('correlated:enlarged_excluded_region_rejected')
    altered_record=json.loads(raw);altered_record['positions'][65][0]+=1
    assert not verify_correlated(json.dumps(altered_record).encode(),reports[1])
    controls.append('changed_observation_record_rejected')
    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in DEPENDENCIES}
    source_hashes[str(Path(__file__).resolve().relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result=dict(status='record_bound_exact_replay_passed',record_sha256=EXPECTED_RECORD,
        model='independent_axis',clock='ideal_k_over_20',exact_eta=reports[1]['hard_error_allowance'],
        original_sample_count=200,all_lag_cuts_replayed=199,correlated_cut_replayed=True,
        correlated_observation_indices=[65,66],correlated_axis=reports[1]['axis'],
        immutable_proof_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        transitive_source_hashes=source_hashes,tamper_controls=controls,
        exact_scalar_obligations_recomputed=True,proof_reports_modified=False,
        optical_states_evaluated=0,candidate_or_truth_parameters_read=False,
        intermediate_physical_path_assumed=False,all_other15_original_prior_parameters_free=True,
        mathematical_audit='Endpoint root sums, positive forward denominators and prior-wide transfer caps checked against source derivations; correlated gain identity checked algebraically.',
        global_recovery_proved=False,seconds=time.monotonic()-start)
    output=HERE/'record_replay.json'
    if output.exists():raise FileExistsError('Preserve completed replay evidence')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],cuts=199,correlated_pair=[65,66],tamper_controls=len(controls),seconds=result['seconds'])))


if __name__=='__main__':main()
