"""Exact union of the completed lower1 global scan and native6 exclusions."""
from pathlib import Path
from copy import deepcopy
import sys,json,hashlib
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex')]
import risley_lattice.validated_arithmetic
import current_second_lower_context as current
from signed512_native_union import partition
from linear_dual import digest
import numpy as np
OUT=HERE/'signed_second_lower1_native6_union'


def derive():
    ctx=current.context();s=ctx['receipt'];n=ctx['native']
    if n['total_original_labelled_phase_grid_cells']!=s['total_original_labelled_phase_grid_cells']:raise ValueError('Different original cover sizes')
    parent_path=BASE/'ibex/global_magnitude/phase_eighth_full.remaining.bin'
    parent=np.fromfile(parent_path,dtype=current.signed.LABEL_DTYPE);codes=parent['key']*np.uint64(512)+parent['phase']
    if np.any(codes[1:]<=codes[:-1]):raise ValueError('Unordered common parent')
    remaining,new,overlap,joined=partition(ctx['states'],n['excluded_labels'],codes)
    total=s['total_original_labelled_phase_grid_cells'];excluded=s['combined_excluded_labelled_phase_grid_cells']+len(new)
    if excluded+len(remaining)!=total:raise ValueError('Original cover conservation failed')
    bindings=dict(ctx['bindings'])
    for path in (Path(__file__),Path(sys.modules[partition.__module__].__file__)):
        bindings[str(path.relative_to(ROOT))]=current.completed.sha(path)
    result=dict(schema='verified_second_lower1_native6_union.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        input_and_source_hashes=bindings,dependency_binding=digest(bindings),signed_receipt_sha256=current.SCAN_SHA,
        native_receipt_sha256=current.NATIVE_SHA,native_controls_sha256=current.NATIVE_CONTROLS_SHA,
        record_sha256=s['record_sha256'],signed_input_labels=len(ctx['states']),newly_removed_labels=new,
        already_excluded_by_signed_labels=overlap,newly_removed_count=len(new),already_excluded_count=len(overlap),
        remaining_labelled_phase_grid_cells=len(remaining),remaining_native_grid_cells=len(np.unique(remaining['key'])),
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=excluded,
        joined_partition_sha256=joined,retained_wire_sha256=hashlib.sha256(remaining.tobytes()).hexdigest(),
        full18_original_priors_and_physical_order_preserved=True,retained_amplitude_bounds_copied_byte_for_byte=True,
        all_unlisted_native_regions_retained=True,remaining_boxes_are_not_compatibility_witnesses=True,global_recovery_proved=False)
    current.completed.check(bindings)
    return result,remaining


def verify(proof,remaining):
    try:
        expected,states=derive()
        return digest(expected)==digest(proof) and states.tobytes()==remaining.tobytes()
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


def main():
    if OUT.exists():raise FileExistsError(OUT)
    proof,remaining=derive();assert verify(proof,remaining);rejected=[]
    for name,change in (
        ('wrong_remaining_count',lambda p:p.__setitem__('remaining_labelled_phase_grid_cells',0)),
        ('false_global_claim',lambda p:p.__setitem__('global_recovery_proved',True)),
        ('missing_removed_label',lambda p:p['newly_removed_labels'].pop()),
        ('changed_phase',lambda p:p['newly_removed_labels'][0].__setitem__('phase',511))):
        q=deepcopy(proof);change(q);assert not verify(q,remaining);rejected.append(name)
    bad=remaining.copy();bad['a0'][0]+=1;assert not verify(proof,bad);rejected.append('changed_retained_amplitude')
    OUT.mkdir();path=OUT/'certificate.json';path.write_text(json.dumps(proof,indent=2)+'\n');remaining.tofile(OUT/'remaining.bin')
    assert verify(json.loads(path.read_text()),np.fromfile(OUT/'remaining.bin',dtype=current.signed.STATE_DTYPE))
    controls=dict(status='PASS',certificate_sha256=current.completed.sha(path),source_sha256=current.completed.sha(__file__),
        serialized_partition_verified=True,negative_controls=rejected,global_recovery_proved=False)
    (OUT/'controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps({k:proof[k] for k in ('status','newly_removed_count','remaining_labelled_phase_grid_cells','global_recovery_proved')}),flush=True)


if __name__=='__main__':main()
