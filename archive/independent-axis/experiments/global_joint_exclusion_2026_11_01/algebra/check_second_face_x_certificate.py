"""All-leaf replay and negative controls for the second-face proof gate."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import argparse,json,time,hashlib
import second_face_x_certificate as gate
import second_face_x_weighted_cover as weighted
import second_face_x_monotonicity as original
from native_direction_caps import ROOT,plain,digest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--certificate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.certificate.exists() or a.output.exists():raise FileExistsError('Refusing to overwrite proof artifacts')
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    start=time.perf_counter();certificate=gate.certify(record,a.checkpoint);replay_seconds=time.perf_counter()-start
    report=json.loads((ROOT/a.checkpoint).read_text());rejected=[]
    for key,value in [('record_binding','0'*64),('checkpoint_sha256','0'*64),('complete',False),
            ('global_recovery_proved',True),('unrestricted_native_monotonicity_proved',True),
            ('second_face_positive_on_actual_X_order_boxes',False),('every_terminal_leaf_arithmetic_replayed',False),
            ('first_face_partial_proved',True),('temporal_order_disjunction_proved',True),('pending_count',1)]:
        bad=deepcopy(certificate);bad[key]=value
        assert not gate.verify(record,bad),key;rejected.append(key)
    bad=deepcopy(certificate);bad['source_hashes']['invented']='0'*64
    assert not gate.verify(record,bad);rejected.append('source_hashes')
    changed=deepcopy(record);changed['eta']*=2
    assert not gate.verify(changed,certificate);rejected.append('eta')
    # The raw checkpoint must never be allowed to assert the theorem itself.
    report['second_face_positive_on_actual_X_order_boxes']=True
    assert not weighted.verify(record,report);report['second_face_positive_on_actual_X_order_boxes']=False
    rejected.append('raw_checkpoint_claim_promotion')
    # Replay changed leaf arithmetic, with no stored hash as the rejection cause.
    leaf=next(row for row in report['rows'] if row['kind']=='positive_derivative');saved=leaf['lower']
    leaf['lower']=str(F(saved)+1)
    assert not weighted.verify(record,report);leaf['lower']=saved;rejected.append('positive_leaf_arithmetic')
    # Exact tree audit must reject a removed terminal row even when no arithmetic is run.
    index=next(i for i,row in enumerate(report['rows']) if row['kind']!='split');removed=report['rows'].pop(index)
    try:original.audit(report,arithmetic=False)
    except ValueError:rejected.append('dropped_leaf')
    else:raise AssertionError('Dropped leaf accepted')
    report['rows'].insert(index,removed)
    partial=json.loads((ROOT/'experiments/global_joint_exclusion_2026_11_01/algebra/second_face_x_checkpoint_02.json').read_text())
    try:gate._header(record,ROOT/'experiments/global_joint_exclusion_2026_11_01/algebra/second_face_x_checkpoint_02.json',partial)
    except ValueError:rejected.append('partial_cover_gate')
    else:raise AssertionError('Partial checkpoint promoted')
    a.certificate.write_text(json.dumps(plain(certificate),indent=2)+'\n',encoding='utf-8')
    assert digest(json.loads(a.certificate.read_text()))==digest(certificate)
    controls=dict(status='PASS',record_binding=digest(record),checkpoint_sha256=certificate['checkpoint_sha256'],
        certificate_sha256=hashlib.sha256(a.certificate.read_bytes()).hexdigest(),
        complete=True,every_terminal_leaf_arithmetic_replayed=True,
        replayed_terminal_leaves=certificate['positive_leaves']+certificate['nonphysical_leaves'],
        arithmetic_bits=report['bits'],replay_seconds=replay_seconds,
        rejected_tampering=rejected,serialized_certificate_roundtrip=True,
        second_face_positive_on_actual_X_order_boxes=True,temporal_order_disjunction_proved=False,global_recovery_proved=False)
    a.output.write_text(json.dumps(plain(controls),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(plain(controls)),flush=True)
