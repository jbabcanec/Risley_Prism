"""Compose the completed first512 lemma without repeating its leaf replay.

The pending mode only checks refusal before the independently observed receipt
is pinned. The final mode saves two NEW optical proofs and exercises warm-cache
dependency checks, scope tampering and mutation isolation. Frozen ancestors
are never modified. Calling the expensive first leaf adapter is forbidden.
"""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import argparse,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE/'algebra')]
import completed_first512_receipt as receipt
import directed_output_magnitude_v4 as upper
import directed_signed_output_magnitude_v2 as signed
from native_direction_caps import digest,plain


def run(pending=False):
    start=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text())
    if pending:
        if receipt.FIRST_RECEIPT_SHA is not None or receipt.FIRST_CONTROLS_SHA is not None:
            raise ValueError('Pending test only applies before literal completion pins')
        for module in (upper,signed):
            try:module.derive(record)
            except ValueError as error:
                if str(error)!='First512 complete exact replay receipt has not been pinned':raise
            else:raise AssertionError('Pending first proof enabled an optical theorem')
            assert not module.verify(record,{})
        result=dict(status='PASS_PENDING_FIRST512_REFUSED',new_optical_proof_emitted=False,
            independent_first_leaf_replay_invoked=False,global_recovery_proved=False)
        print(json.dumps(result),flush=True);return result
    outputs=(HERE/'algebra/directed_magnitude_v4_proved',HERE/'algebra/directed_signed_magnitude_v2_proved')
    if any(path.exists() and any(path.iterdir()) for path in outputs):raise FileExistsError('New optical output already exists')
    controls=[];certificates=[];timings=[]
    # Any accidental call of the first mathematical leaf replay is a failure;
    # the literal completed receipt plus current bindings is the intended lemma.
    with patch.object(receipt.first_gate,'derive',side_effect=AssertionError('First leaf replay was repeated')), \
         patch.object(receipt.first_gate,'verify',side_effect=AssertionError('First leaf replay was repeated')):
        for module in (upper,signed):
            tick=time.perf_counter();certificate=module.derive(record);timings.append(time.perf_counter()-tick)
            assert module.verify(record,certificate)
            rejected=[]
            def reject(name,value=certificate):
                if module.verify(record,value):raise AssertionError('Accepted '+name)
                rejected.append(name)
            changes=[('global_recovery_proved',True),('partial_caps',['511','512','512']),
                ('partial_certificate_bindings',[]),('first_complete_arithmetic_receipt_sha256','0'*64),
                ('original_prior',[]),('output_strip_abs_upper','43')]
            if module is signed:changes += [('partial_lowers',['0','0','11']),('level_path',{}),
                ('stronger_upper_certificate_binding','0'*64),('third_lower_certificate_sha256','0'*64)]
            for name,value in changes:
                bad=deepcopy(certificate);bad[name]=value;reject('changed_'+name,bad)
            normal_sha=receipt.sha
            for name,target in (('first_receipt',receipt.RECEIPT),('first_controls',receipt.CONTROLS)):
                with patch.object(receipt,'sha',lambda path,t=target:'0'*64 if Path(path).resolve()==t.resolve() else normal_sha(path)):
                    reject('warm_cache_changed_'+name)
            dependency=Path(receipt.first_gate.kernel.__file__).resolve();native_sha=receipt.first_gate.sha
            with patch.object(receipt.first_gate,'sha',lambda path:'0'*64 if Path(path).resolve()==dependency else native_sha(path)):
                reject('warm_cache_changed_first_kernel')
            if module is signed:
                normal_signed_sha=signed.sha
                with patch.object(signed,'sha',lambda path:'0'*64 if Path(path).resolve()==signed.LOWER_PATH.resolve() else normal_signed_sha(path)):
                    reject('warm_cache_changed_lower_artifact')
            returned=module.derive(record);returned['partial_caps'][0]='999';returned['source_hashes'].clear()
            assert digest(module.derive(record))==digest(certificate)
            badrecord=deepcopy(record);badrecord['eta']=str(float(record['eta'])*2)
            assert not module.verify(badrecord,certificate);rejected.append('different_record')
            certificates.append(certificate);controls.append(rejected)
        for path in outputs:path.mkdir(parents=True,exist_ok=True)
        paths=[path/'optical_certificate.json' for path in outputs]
        for module,path,certificate in zip((upper,signed),paths,certificates):
            path.write_text(json.dumps(plain(certificate),indent=2)+'\n',encoding='utf-8')
            assert module.verify(record,json.loads(path.read_text()))
    _,old_children,_=upper.previous.verified_upper_receipt(record)
    old_summary=json.loads(upper.previous.UPPER_SUMMARY.read_text())
    children=[receipt.RECEIPT]+[ROOT/p for p in old_summary['ordered_partial_certificate_paths'][1:]]
    for index,(module,path,certificate,rejected,elapsed) in enumerate(zip((upper,signed),paths,certificates,controls,timings)):
        summary=dict(status='COMPLETE_SIGNED_FIRST512_OPTICAL_COMPOSITION' if index else 'COMPLETE_FIRST512_OPTICAL_COMPOSITION',
            record_sha256=receipt.sha(record_path),optical_certificate_sha256=receipt.sha(path),
            gate_source_sha256=receipt.sha(Path(module.__file__)),runner_source_sha256=receipt.sha(Path(__file__)),
            ordered_partial_certificate_paths=[str(p.relative_to(ROOT)) for p in children],
            partial_certificate_sha256={str(p.relative_to(ROOT)):receipt.sha(p) for p in children},
            first_complete_arithmetic_receipt_sha256=receipt.FIRST_RECEIPT_SHA,first_complete_controls_sha256=receipt.FIRST_CONTROLS_SHA,
            first_full_arithmetic_previously_completed_and_current_bindings_checked=True,
            first_leaf_arithmetic_repeated_in_this_composition=False,independent_first_leaf_replay_invoked=False,
            partial_caps=plain(module.CAPS),controls_rejected=rejected,returned_mutation_isolated=True,
            cold_composition_seconds=elapsed,original_broad_priors_retained=True,unknown_native_parameters=18,
            native_cells_excluded_here=0,global_recovery_proved=False,total_seconds=time.perf_counter()-start)
        if index:summary.update(partial_lowers=plain(signed.LOWERS),
            stronger_upper_certificate_path=str(paths[0].relative_to(ROOT)),stronger_upper_certificate_sha256=receipt.sha(paths[0]),
            third_lower_certificate_path=str(signed.LOWER_PATH.relative_to(ROOT)),third_lower_certificate_sha256=signed.LOWER_SHA,
            signed_ancestor_receipt_sha256=signed.OLD_SIGNED_SHA,unchanged_lower_leaf_arithmetic_repeated=False)
        (path.parent/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(summary),flush=True)
    return certificates


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pending',action='store_true');run(parser.parse_args().pending)
