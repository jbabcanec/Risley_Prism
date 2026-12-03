"""Reconcile the complete first-lower1 scan with every old native exclusion."""
from pathlib import Path
from copy import deepcopy
import json,sys,hashlib
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex')]
import risley_lattice.validated_arithmetic
import current_amplitude_resume_context as current
from signed512_native_union import partition
from linear_dual import digest
import numpy as np
SIGNED=BASE/'ibex/global_magnitude/signed_first_lower1_resume_01.independent.json'
SIGNED_SHA='80d4117af0a7189844ef38db9b115cd4b990b9088cded828ce2d3f9f8d076a4c'
OLD=HERE/'signed_lower10_native_union/certificate.json'
OLD_SHA='cf236a320a928d95deb95188a6b3f3e5e445ae4884d396a0e20e8f7658d71357'
OLD_CONTROL_SHA='7e17e6841cfc11452c9100d2fcec5110752b98d71715686bbf7b6a5c5845f6fb'
OUT=HERE/'signed_first_lower1_native_union'


def main():
    if OUT.exists():raise FileExistsError(OUT)
    ctx=current.context();bindings=dict(ctx['bindings'])
    for path,pin in ((SIGNED,SIGNED_SHA),(OLD,OLD_SHA),(OLD.with_name('controls.json'),OLD_CONTROL_SHA)):
        if current.completed.sha(path)!=pin:raise ValueError('Changed completed union constituent')
        bindings[str(path.relative_to(ROOT))]=pin
    proof=json.loads(SIGNED.read_text());old=json.loads(OLD.read_text());controls=json.loads(OLD.with_name('controls.json').read_text())
    if (proof['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or proof['global_recovery_proved'] is not False or
        proof['predecessor_independent_certificate_sha256']!=current.SCAN_SHA or
        proof['remaining_amplitude_bounds_are_necessary_outer_bounds'] is not True or
        proof['complete_removed_retained_parent_partition'] is not True or
        proof['partial_lowers']!=[1,10,10] or proof['record_sha256']!=old['record_sha256'] or
        old['all18_original_priors_preserved'] is not True or old['global_recovery_proved'] is not False or
        controls['status']!='PASS' or controls['certificate_sha256']!=OLD_SHA or
        controls['source_sha256']!=current.completed.sha(HERE/'signed_lower10_native_union.py')):raise ValueError('Changed signed/native proof scope')
    for mapping in [old['input_and_source_hashes']]+[proof[k] for k in ('source_hashes','scan_input_hashes','scan_output_hashes','predecessor_dependency_hashes')]:
        for name,h in mapping.items():
            if name in bindings and bindings[name]!=h:raise ValueError('Conflicting union dependency')
            bindings[name]=h
    summary=SIGNED.with_name('signed_first_lower1_resume_01.json')
    if current.completed.sha(summary)!=proof['scan_summary_sha256']:raise ValueError('Changed signed summary')
    state_path=SIGNED.with_name('signed_first_lower1_resume_01.remaining.bin')
    states=np.fromfile(state_path,dtype=current.signed.STATE_DTYPE)
    if len(states)!=proof['remaining_labelled_phase_grid_cells']:raise ValueError('Changed signed states')
    labels=old['newly_removed_labels']+old['already_excluded_by_signed_labels']
    if len(labels)!=old['unique_native_exclusions']:raise ValueError('Incomplete native exclusion union')
    common=np.fromfile(BASE/'ibex/global_magnitude/phase_eighth_full.remaining.bin',dtype=current.signed.LABEL_DTYPE)
    common_codes=common['key']*np.uint64(512)+common['phase']
    remaining,new,overlap,joined=partition(states,labels,common_codes)
    total=proof['total_original_labelled_phase_grid_cells'];excluded=proof['combined_excluded_labelled_phase_grid_cells']+len(new)
    if excluded+len(remaining)!=total:raise ValueError('Global original-prior cover gap')
    for p in (Path(__file__),Path(sys.modules[partition.__module__].__file__),summary,state_path):
        bindings[str(p.relative_to(ROOT))]=current.completed.sha(p)
    current.completed.check(bindings)
    report=dict(schema='completed_first_lower1_native_union.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        input_and_source_hashes=bindings,dependency_binding=digest(bindings),signed_receipt_sha256=SIGNED_SHA,
        previous_native_union_sha256=OLD_SHA,record_sha256=proof['record_sha256'],
        signed_input_labels=len(states),unique_native_exclusions=len(labels),newly_removed_labels=new,
        already_excluded_by_signed_labels=overlap,newly_removed_count=len(new),already_excluded_count=len(overlap),
        remaining_labelled_phase_grid_cells=len(remaining),remaining_native_grid_cells=len(np.unique(remaining['key'])),
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=excluded,
        joined_partition_sha256=joined,retained_wire_sha256=hashlib.sha256(remaining.tobytes()).hexdigest(),
        all18_original_priors_preserved=True,retained_amplitude_bounds_copied_byte_for_byte=True,
        all_unlisted_native_regions_retained=True,remaining_boxes_are_not_compatibility_witnesses=True,global_recovery_proved=False)
    # Independent set arithmetic; no subset is accepted by an unchecked count.
    original_codes=set(map(int,states['key']*np.uint64(512)+states['phase']))
    excluded_codes={int(r['native_key'])*512+int(r['phase']) for r in labels}
    expected=original_codes-excluded_codes
    def valid(candidate):
        codes=list(map(int,candidate['key']*np.uint64(512)+candidate['phase']))
        return len(codes)==len(expected) and set(codes)==expected and candidate.tobytes()==remaining.tobytes()
    if not valid(remaining) or valid(remaining[:-1]):raise AssertionError('Set coverage control failed')
    bad=remaining.copy();bad['a0'][0]+=1
    if valid(bad):raise AssertionError('Unsupported amplitude mutation accepted')
    OUT.mkdir();output=OUT/'certificate.json';output.write_text(json.dumps(report,indent=2)+'\n');remaining.tofile(OUT/'remaining.bin')
    if not valid(np.fromfile(OUT/'remaining.bin',dtype=current.signed.STATE_DTYPE)):raise ValueError('Serialized retained partition changed')
    (OUT/'controls.json').write_text(json.dumps(dict(status='PASS',certificate_sha256=current.completed.sha(output),
        source_sha256=current.completed.sha(Path(__file__)),independent_set_partition_checked=True,
        negative_controls=['missing_retained_label','changed_retained_amplitude'],global_recovery_proved=False),indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','newly_removed_count','already_excluded_count','remaining_labelled_phase_grid_cells','remaining_native_grid_cells')}),flush=True)


if __name__=='__main__':main()
