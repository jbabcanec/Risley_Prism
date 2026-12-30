"""Exact set reconciliation of completed lower10 and native tree proofs."""
from pathlib import Path
from copy import deepcopy
import sys,json,hashlib
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex')]
import risley_lattice.validated_arithmetic
import current_second_lower10_context as current
from signed512_native_union import partition
from check_sampled_sign_cones import decode
from linear_dual import digest
import numpy as np
OUT=HERE/'signed_lower10_native_union'
COMPLETED=(
 ('joint_current_native_v3/runs/group1_whole_label.certificate.json','accf2c0a31237ea3ee15b05a385cb02a1d753cc8ead6fd8b0b0e74d3031ff350',
  'group1_whole_label.controls.json','a72c28024acbfdc08dc5cec5d008f410576bafc34ff1abeea6e690abd28c7d38','verify_joint_objective_whole_label.py'),
 ('current_native_branch_deep2/certificate.json','51e7ea24b71ee0bd3643b3e1a0bf7056d61b4e63a077e81ab6c23c25c490be7a',
  'certificate_controls.json','88266054eaffb892176c87ccbcad5ed055bea0b48829408c98b32f9e88b1a43a','verify_current_native_branches.py'),
 ('current_native_branch_deep4/certificate.json','10b887b111807f8fe3a1c6603deeaa8eb87ede3dca8ec8314d6937864400a664',
  'certificate_controls.json','953146403c0cfe015077a6cb47247aab0f072d106d337c3fb4f45a592e45d8c5','verify_current_native_branches.py'),
 ('retained_native_branch4_v2/certificate.json','e8390fa4a1b957949cfeca3c2430f4dcd14ee6a35e8e31c66a01e288d06fd994',
  'certificate_controls.json','53680c5f83ec73fe34c870f06aa6257e51954b14aff545049c8e40464b375f38','verify_retained_native_branches.py'))


def derive():
    ctx=current.context();s=ctx['receipt'];bindings=dict(ctx['bindings']);all_labels=list(ctx['native']['excluded_labels']);receipts=[]
    for name,pin,control_name,control_pin,checker_name in COMPLETED:
        path=BASE/'ibex'/name;control_path=path.with_name(control_name);checker=HERE/checker_name
        if current.completed.sha(path)!=pin or current.completed.sha(control_path)!=control_pin:raise ValueError('Changed completed native proof')
        proof=decode(json.loads(path.read_text()));control=json.loads(control_path.read_text())
        if proof['global_recovery_proved'] is not False or control['status']!='PASS' or control['global_recovery_proved'] is not False or control['certificate_sha256']!=pin or control['source_sha256']!=current.completed.sha(checker):raise ValueError('Missing completed native controls')
        if 'excluded_labels' in proof:
            if proof['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or proof['original_unknown_parameters']!=18 or proof['original_full_native_label_scope_preserved'] is not True or proof['complete_trees_freshly_replayed'] is not True or proof['all_other_labels_retained'] is not True or proof['graph_binding']['record_sha256']!=s['record_sha256']:raise ValueError('Wrong native tree scope')
            if len(proof['excluded_labels'])!=proof['excluded_label_count']:raise ValueError('Wrong native tree accounting')
            labels=proof['excluded_labels']
        else:
            if proof['status']!='CERTIFIED_WHOLE_NATIVE_LABEL_EXCLUSION' or proof['original_native_unknowns']!=18 or proof['full_original_label_scope_preserved'] is not True or proof['all_contractor_events_freshly_executed'] is not True or proof['pending_cells'] or proof['original_graph_header_binding']['record_sha256']!=s['record_sha256']:raise ValueError('Wrong objective/native whole-label scope')
            labels=[dict(id=57,native_key=proof['native_key'],phase=proof['phase'])]
        all_labels.extend(labels)
        for name,h in proof['input_and_source_hashes'].items():
            if name in bindings and bindings[name]!=h:raise ValueError('Conflicting completed native dependency')
            bindings[name]=h
        for p in (path,control_path,checker):bindings[str(p.relative_to(ROOT))]=current.completed.sha(p)
        receipts.append(dict(certificate_sha256=pin,controls_sha256=control_pin,listed_labels=len(labels)))
    unique={};duplicates=0
    for label in all_labels:
        code=(label['native_key'],label['phase'])
        if code in unique:duplicates+=1
        else:unique[code]=dict(id=label['id'],native_key=code[0],phase=code[1])
    parent=np.fromfile(BASE/'ibex/global_magnitude/phase_eighth_full.remaining.bin',dtype=current.signed.LABEL_DTYPE)
    parent_codes=parent['key']*np.uint64(512)+parent['phase']
    if np.any(parent_codes[1:]<=parent_codes[:-1]):raise ValueError('Unordered common complete parent')
    remaining,new,overlap,joined=partition(ctx['states'],[unique[k] for k in sorted(unique)],parent_codes)
    total=s['total_original_labelled_phase_grid_cells'];excluded=s['combined_excluded_labelled_phase_grid_cells']+len(new)
    if excluded+len(remaining)!=total:raise ValueError('Original-prior cover conservation failed')
    for path in (Path(__file__),Path(sys.modules[partition.__module__].__file__)):
        bindings[str(path.relative_to(ROOT))]=current.completed.sha(path)
    current.completed.check(bindings)
    result=dict(schema='completed_lower10_native_union.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        input_and_source_hashes=bindings,dependency_binding=digest(bindings),signed_receipt_sha256=current.SCAN_SHA,
        native6_receipt_sha256=current.NATIVE_SHA,completed_native_tree_receipts=receipts,record_sha256=s['record_sha256'],
        signed_input_labels=len(ctx['states']),unique_native_exclusions=len(unique),duplicate_native_proofs_not_double_counted=duplicates,
        newly_removed_labels=new,already_excluded_by_signed_labels=overlap,newly_removed_count=len(new),already_excluded_count=len(overlap),
        remaining_labelled_phase_grid_cells=len(remaining),remaining_native_grid_cells=len(np.unique(remaining['key'])),
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=excluded,
        joined_partition_sha256=joined,retained_wire_sha256=hashlib.sha256(remaining.tobytes()).hexdigest(),
        all18_original_priors_preserved=True,retained_amplitude_bounds_copied_byte_for_byte=True,
        all_unlisted_native_regions_retained=True,remaining_boxes_are_not_compatibility_witnesses=True,global_recovery_proved=False)
    return result,remaining


def verify(proof,remaining):
    try:
        expected,states=derive();return digest(expected)==digest(proof) and states.tobytes()==remaining.tobytes()
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


def main():
    if OUT.exists():raise FileExistsError(OUT)
    proof,remaining=derive();assert verify(proof,remaining);rejected=[]
    for name,mutate in (
        ('false_remaining_count',lambda q:q.__setitem__('remaining_labelled_phase_grid_cells',0)),
        ('false_global_claim',lambda q:q.__setitem__('global_recovery_proved',True)),
        ('double_counted_native_proof',lambda q:q.__setitem__('unique_native_exclusions',q['unique_native_exclusions']+1))):
        q=deepcopy(proof);mutate(q);assert not verify(q,remaining);rejected.append(name)
    bad=remaining.copy();bad['a0'][0]+=1;assert not verify(proof,bad);rejected.append('changed_retained_amplitude')
    OUT.mkdir();path=OUT/'certificate.json';path.write_text(json.dumps(proof,indent=2)+'\n');remaining.tofile(OUT/'remaining.bin')
    assert verify(json.loads(path.read_text()),np.fromfile(OUT/'remaining.bin',dtype=current.signed.STATE_DTYPE))
    (OUT/'controls.json').write_text(json.dumps(dict(status='PASS',certificate_sha256=current.completed.sha(path),source_sha256=current.completed.sha(__file__),negative_controls=rejected,global_recovery_proved=False),indent=2)+'\n')
    print(json.dumps({k:proof[k] for k in ('status','unique_native_exclusions','newly_removed_count','already_excluded_count','remaining_labelled_phase_grid_cells')}),flush=True)


if __name__=='__main__':main()
