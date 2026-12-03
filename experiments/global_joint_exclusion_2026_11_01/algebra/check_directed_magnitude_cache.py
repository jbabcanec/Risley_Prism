"""Isolated cache mechanics controls; never manufacture a scientific proof.

The established cache value is deliberately replaced by a labelled sentinel
inside this process. Binding changes are simulated by read_bytes mocks only.
These controls prove lookup invalidation/deep-copy behavior; the real cold
scientific replay and its mathematical evidence remain separate.
"""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import hashlib,json,time
import directed_output_magnitude as gate
import first_face_upper_certificate as first


class ColdVerificationReached(RuntimeError):pass


def main():
    started=time.perf_counter();root=gate.ROOT;folder=Path(__file__).resolve().parent
    record_path=root/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text())
    paths=(folder.parent/'ibex/first_face_upper4096/certificate.json',
           folder/'second_pointwise_partial_upper_checkpoint_03.json',
           folder/'third_pointwise_partial_upper_certificate.json')
    certificates=[json.loads(path.read_text()) for path in paths]
    key=gate.current_key(record,certificates)
    sentinel=dict(cache_control_only=True,nested=[dict(marker='pristine')])
    old_cache=gate._VERIFIED
    gate._VERIFIED={key:deepcopy(sentinel)}
    observed=[]
    def cold(*args,**kwargs):raise ColdVerificationReached('Cache miss reached required cold proof verification')
    try:
        with patch.object(first,'verify',side_effect=cold):
            value=gate.derive(record,certificates)
            assert value==sentinel
            value['nested'][0]['marker']='changed by caller'
            assert gate.derive(record,certificates)==sentinel
            positive,_=gate.order.prepare(record)
            first_artifacts=list(certificates[0]['artifact_hashes'])
            order_artifacts=list(positive['artifact_hashes'])
            targets=[
                ('upper_kernel_source',root/next(name for name in certificates[0]['source_hashes'] if name.endswith('first_face_output_upper_v2.py'))),
                ('upper_verifier_source',Path(first.__file__)),
                ('upper_tree',root/next(name for name in first_artifacts if name.endswith('.jsonl'))),
                ('upper_input',root/next(name for name in first_artifacts if name.endswith('input.tsv'))),
                ('upper_archived_binary',root/next(name for name in first_artifacts if 'binaries' in name and not Path(name).suffix)),
                ('positive_tree',root/next(name for name in order_artifacts if name.endswith('.jsonl'))),
                ('positive_checkpoint',root/next(name for name in order_artifacts if 'checkpoint' in name)),
                ('frozen_record_file',record_path),
                ('aggregate_source',Path(gate.__file__)),
            ]
            original_read=Path.read_bytes
            for name,target in targets:
                target=target.resolve();hits=[]
                def changed_read(path):
                    data=original_read(path)
                    if path.resolve()==target:
                        hits.append(str(path));return data+b'\nCACHE_CONTROL_CHANGED_BYTES\n'
                    return data
                with patch.object(Path,'read_bytes',changed_read):
                    try:gate.derive(record,certificates)
                    except (ValueError,ColdVerificationReached) as error:
                        observed.append(dict(control=name,result='rejected_or_cold_verification',exception=type(error).__name__,read_hits=len(hits)))
                    else:raise AssertionError('Stale warm cache hit: '+name)
                assert hits,name
            for name in ('embedded_upper_leaf','record_payload','certificate_payload'):
                rec=deepcopy(record);caps=deepcopy(certificates)
                if name=='embedded_upper_leaf':
                    row=next(row for row in caps[1]['rows'] if row['kind']=='bounded');row['partial_upper']='0'
                elif name=='record_payload':rec['cache_control_marker']='changed'
                else:caps[2]['cache_control_marker']='changed'
                try:gate.derive(rec,caps)
                except (ValueError,ColdVerificationReached) as error:
                    observed.append(dict(control=name,result='rejected_or_cold_verification',exception=type(error).__name__))
                else:raise AssertionError('Changed whole-object binding reused cache: '+name)
            assert gate.derive(record,certificates)==sentinel
    finally:gate._VERIFIED=old_cache
    source=Path(gate.__file__)
    report=dict(schema='isolated_directed_magnitude_cache_controls.v1',status='PASS',
        gate_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        controls_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        partial_certificate_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
        warm_hit_control=True,returned_nested_mutation_isolated=True,changed_binding_controls=observed,
        frozen_evidence_files_modified=False,scope='Cache mechanics only; sentinel setup is not a scientific proof or a real cold replay',
        mathematical_proofs_replayed_in_this_control=False,seconds=time.perf_counter()-started,global_recovery_proved=False)
    path=folder/'directed_magnitude_cache_controls.json';path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',changed_bindings=len(observed),source_sha256=report['gate_source_sha256'],seconds=report['seconds'])),flush=True)


if __name__=='__main__':main()
