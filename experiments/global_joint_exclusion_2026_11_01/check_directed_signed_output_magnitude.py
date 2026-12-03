"""Cold signed composition replay plus strict scope/cache tamper controls."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
from unittest.mock import patch
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE/'algebra'))
import directed_signed_output_magnitude as gate
from native_direction_caps import plain,digest


def run():
    start=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    lower_path=HERE/'algebra/third_partial_lower10_v1.json';record=json.loads(record_path.read_text());lower=json.loads(lower_path.read_text())
    out=HERE/'algebra/directed_signed_magnitude_proved'
    if out.exists() and any(out.iterdir()):raise FileExistsError('Signed proof output already exists')
    out.mkdir(parents=True,exist_ok=True)
    cold=time.perf_counter();certificate=gate.derive(record,lower);elapsed=time.perf_counter()-cold
    assert gate.verify(record,lower,certificate)
    print(json.dumps(dict(status='COLD_SIGNED_COMPOSITION_REPLAY_PASS',seconds=elapsed)),flush=True)
    rejected=[]
    def reject(name,value,child=lower):
        if gate.verify(record,child,value):raise AssertionError('Accepted '+name)
        rejected.append(name)
    for name,key,value in (
        ('promoted_global','global_recovery_proved',True),('changed_lower_vector','partial_lowers',['0','0','11']),
        ('changed_upper_vector','partial_caps',['512','512','512']),('changed_level_path','level_path',{}),
        ('changed_lower_binding','third_lower_certificate_binding','0'*64),('changed_upper_receipt','upper_optical_receipt_sha256','0'*64),
        ('removed_generic_bridge','generic_strip_comparable_state_bridge_explicit',False)):
        bad=deepcopy(certificate);bad[key]=value;reject(name,bad)
    for name,key,value in (
        ('incomplete_lower','complete',False),('wrong_lower_face','face_index',1),('changed_lower_target','uniform_partial_lower','11'),
        ('changed_lower_strip','output_strip_abs_upper','43'),('promoted_lower','global_recovery_proved',True)):
        bad=deepcopy(lower);bad[key]=value;reject(name,certificate,bad)
    bad=deepcopy(lower);row=next(r for r in bad['rows'] if r['kind']=='bounded');row['partial_lower']=str(F(row['partial_lower'])+1)
    reject('changed_lower_leaf_arithmetic',certificate,bad)
    ordinary_sha=gate.sha
    with patch.object(gate,'sha',lambda path:'0'*64 if Path(path).resolve()==gate.UPPER_PATH.resolve() else ordinary_sha(path)):
        reject('changed_upper_artifact_on_warm_cache',certificate)
    lower_source=Path(gate.lower_gate.kernel.__file__).resolve();ordinary_upper_sha=gate.upper_gate.sha
    with patch.object(gate.upper_gate,'sha',lambda path:'0'*64 if Path(path).resolve()==lower_source else ordinary_upper_sha(path)):
        reject('changed_lower_source_on_warm_cache',certificate)
    returned=gate.derive(record,lower);returned['partial_lowers'][2]='999';returned['level_path']['surface']='mutated'
    assert digest(gate.derive(record,lower))==digest(certificate)
    checks=0
    for M,m in zip(gate.CAPS,gate.LOWERS):
        f=lambda h:M*max(F(0),h)+m*min(F(0),h)
        values=list(map(F,(-2,-1)))+[F(-1,3),F(0),F(1,2),F(2)]
        for a,b in zip(values[:-1],values[1:]):assert f(a)<=f(b);checks+=1
        for h in values:
            for amplitude in (F(0),F(1,10),F(1,3)):assert f(amplitude*h)==amplitude*f(h);checks+=1
    path=out/'optical_certificate.json';path.write_text(json.dumps(plain(certificate),indent=2)+'\n',encoding='utf-8')
    assert gate.verify(record,lower,json.loads(path.read_text()))
    summary=dict(status='COMPLETE_SIGNED_DIRECTED_OPTICAL_BOUND',record_sha256=gate.sha(record_path),
        optical_certificate_sha256=gate.sha(path),gate_source_sha256=gate.sha(Path(gate.__file__)),runner_source_sha256=gate.sha(Path(__file__)),
        upper_optical_receipt_sha256=gate.UPPER_SHA,upper_summary_sha256=gate.SUMMARY_SHA,
        third_lower_certificate_path=str(lower_path.relative_to(ROOT)),third_lower_certificate_sha256=gate.sha(lower_path),
        third_lower_certificate_binding=digest(lower),partial_caps=plain(gate.CAPS),partial_lowers=plain(gate.LOWERS),
        cold_composition_verification_seconds=elapsed,new_lower_verified_by_complete_exact_adapter=True,
        existing_upper_and_positive_lemmas_reused_with_current_transitive_bindings=True,
        level_path_proof_reintegrated_with_signed_partial_bounds=True,controls_rejected=rejected,
        returned_mutation_isolated=True,exact_piecewise_coefficient_controls=checks,
        original_broad_priors_retained=True,unknown_native_parameters=18,native_cells_excluded_here=0,
        global_recovery_proved=False,total_seconds=time.perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)
    return summary


if __name__=='__main__':run()
