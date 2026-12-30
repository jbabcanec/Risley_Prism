"""Compose a completed terminal cap and exercise strict current-input gates."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE/'algebra')]
import directed_output_magnitude_v5 as upper
import directed_signed_output_magnitude_v3 as signed
from native_direction_caps import plain,digest


def main():
    start=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text())
    outputs=(HERE/'algebra/directed_magnitude_v5_proved',HERE/'algebra/directed_signed_magnitude_v3_proved')
    if any(p.exists() and any(p.iterdir()) for p in outputs):raise FileExistsError('New composition output already exists')
    receipt=upper.previous.first;certificates=[];all_controls=[];timings=[];fresh_terminal_calls=[]
    native_verify=upper.terminal.verify
    def terminal_verify(*args,**kwargs):
        fresh_terminal_calls.append(1);return native_verify(*args,**kwargs)
    with patch.object(receipt.first_gate,'derive',side_effect=AssertionError('Unchanged first leaf replay repeated')), \
         patch.object(receipt.first_gate,'verify',side_effect=AssertionError('Unchanged first leaf replay repeated')), \
         patch.object(upper.terminal,'verify',terminal_verify):
        for module in (upper,signed):
            tick=time.perf_counter();certificate=module.derive(record);timings.append(time.perf_counter()-tick)
            assert module.verify(record,certificate)
            controls=[]
            def reject(label,value=certificate):
                if module.verify(record,value):raise AssertionError('Accepted '+label)
                controls.append(label)
            changed=[('partial_caps',['512','512','255']),('global_recovery_proved',True),
                ('terminal_complete_certificate_sha256','0'*64),('partial_certificate_bindings',[])]
            if module is signed:changed += [('partial_lowers',['0','0','11']),('level_path',{})]
            for field,value in changed:
                bad=deepcopy(certificate);bad[field]=value;reject('changed_'+field,bad)
            original_sha=upper.sha
            for name,target in (('terminal_receipt',upper.TERMINAL_PATH),('terminal_controls',upper.TERMINAL_CONTROLS),
                                ('ancestor_receipt',upper.ANCESTOR_PATH)):
                with patch.object(upper,'sha',lambda p,t=target:'0'*64 if Path(p).resolve()==t.resolve() else original_sha(p)):
                    reject('warm_cache_changed_'+name)
            dependency=Path(upper.terminal.kernel.__file__).resolve()
            with patch.object(upper,'sha',lambda p:'0'*64 if Path(p).resolve()==dependency else original_sha(p)):
                # Reconstructed native source maps are checked by the shared
                # proof hash helper, so forge that helper's SHA view as well.
                shared=upper.previous.previous.upper_gate
                shared_sha=shared.sha
                with patch.object(shared,'sha',lambda p:'0'*64 if Path(p).resolve()==dependency else shared_sha(p)):
                    reject('warm_cache_changed_terminal_kernel')
            returned=module.derive(record);returned['partial_caps'][0]='999';returned['artifact_hashes'].clear()
            assert digest(module.derive(record))==digest(certificate)
            assert module.verify(record,json.loads(json.dumps(plain(certificate))))
            bad_record=deepcopy(record);bad_record['eta']=str(float(record['eta'])*2)
            assert not module.verify(bad_record,certificate);controls.append('different_record')
            certificates.append(certificate);all_controls.append(controls)
        assert len(fresh_terminal_calls)==1,'Terminal proof should replay once, with unchanged cache bindings afterward'
        for output,certificate in zip(outputs,certificates):
            output.mkdir(parents=True,exist_ok=True)
            (output/'optical_certificate.json').write_text(json.dumps(plain(certificate),indent=2)+'\n',encoding='utf-8')
    old_summary=json.loads(upper.ANCESTOR_SUMMARY.read_text())
    children=[ROOT/p for p in old_summary['ordered_partial_certificate_paths'][:2]]+[upper.TERMINAL_PATH]
    for i,(module,output,certificate,controls,elapsed) in enumerate(zip((upper,signed),outputs,certificates,all_controls,timings)):
        summary=dict(status='COMPLETE_SIGNED_TERMINAL_CAP_COMPOSITION' if i else 'COMPLETE_TERMINAL_CAP_COMPOSITION',
            record_sha256=upper.sha(record_path),optical_certificate_sha256=upper.sha(output/'optical_certificate.json'),
            gate_source_sha256=upper.sha(Path(module.__file__)),runner_source_sha256=upper.sha(Path(__file__)),
            ordered_partial_certificate_paths=[str(p.relative_to(ROOT)) for p in children],
            partial_certificate_sha256={str(p.relative_to(ROOT)):upper.sha(p) for p in children},
            terminal_complete_certificate_sha256=upper.TERMINAL_SHA,terminal_complete_controls_sha256=upper.TERMINAL_CONTROLS_SHA,
            new_terminal_fresh_complete_exact_replay_calls=len(fresh_terminal_calls),
            unchanged_first_leaf_arithmetic_repeated=False,partial_caps=plain(upper.caps()),
            controls_rejected=controls,serialized_verify_passed=True,returned_mutation_isolated=True,
            cold_composition_seconds=elapsed,original_broad_priors_retained=True,unknown_native_parameters=18,
            native_cells_excluded_here=0,global_recovery_proved=False,total_seconds=time.perf_counter()-start)
        if i:summary.update(partial_lowers=plain(signed.LOWERS),
            stronger_upper_certificate_path=str((outputs[0]/'optical_certificate.json').relative_to(ROOT)),
            stronger_upper_certificate_sha256=upper.sha(outputs[0]/'optical_certificate.json'),
            third_lower_certificate_path=str(signed.previous.LOWER_PATH.relative_to(ROOT)),
            third_lower_certificate_sha256=signed.previous.LOWER_SHA,signed_ancestor_receipt_sha256=signed.ANCESTOR_SHA)
        (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
