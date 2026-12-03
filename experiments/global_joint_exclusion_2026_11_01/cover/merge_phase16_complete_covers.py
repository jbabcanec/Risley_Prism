"""Intersect completed necessary covers and retain their exact common bounds.

Different resolutions are reconciled by the exact child-to-parent map.
No count is compared across resolutions without the factor of eight.
"""
from pathlib import Path
from fractions import Fraction as F
import json,sys,hashlib
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex')]
import risley_lattice.validated_arithmetic
import current_amplitude_resume_context as current
import phase16_amplitude as phase16
from linear_dual import digest
import numpy as np
FIRST=BASE/'ibex/global_magnitude/signed_first_lower1_phase16_01.independent.json'
FIRST_SHA='71e29ce4bf51c3f87be1237edf6dc3b0edf2569f8afc6fe94bf9cb758ea05949'
TAIL=BASE/'ibex/global_magnitude/signed_first_lower1_phase16_tail.independent.json'
TAIL_SHA='3cd7da834b6d0f4c1f06e786bce11967c2d4bfa99382073e1ff9a38329fd73c5'
COARSE=HERE/'signed_first_lower1_native_union/certificate.json'
COARSE_SHA='07df7edd91d174b65c27b36c47880313162988d2b2125a9dda0d1a9c3a9dd73e'
OUT=HERE/'phase16_first_lower1_merged'


def codes(states,bins):return states['key']*np.uint64(bins)+states['phase']


def reconcile(first,tail,coarse):
    a,b,c=codes(first,4096),codes(tail,4096),codes(coarse,512)
    for v in (a,b,c):
        if np.any(v[1:]<=v[:-1]):raise ValueError('Unordered or repeated cover labels')
    shared,ia,ib=np.intersect1d(a,b,assume_unique=True,return_indices=True)
    joined=first[ia].copy();other=tail[ib]
    parent_codes=joined['key']*np.uint64(512)+phase16.coarsen(joined['phase'])
    at=np.searchsorted(c,parent_codes);within=at<len(c)
    within[within]&=c[at[within]]==parent_codes[within]
    coarse_removed=int((~within).sum());joined=joined[within];other=other[within];at=at[within]
    for j in range(3):
        joined['a'+str(j)]=np.maximum(np.maximum(joined['a'+str(j)],other['a'+str(j)]),coarse['a'+str(j)][at])
        joined['b'+str(j)]=np.minimum(np.minimum(joined['b'+str(j)],other['b'+str(j)]),coarse['b'+str(j)][at])
    empty=np.zeros(len(joined),dtype=bool);contradictions=[]
    for j in range(3):
        bad=joined['a'+str(j)]>joined['b'+str(j)]
        for index in np.flatnonzero(bad&~empty):
            contradictions.append(dict(native_key=int(joined['key'][index]),phase=int(joined['phase'][index]),
                amplitude_index=j,necessary_lower=int(joined['a'+str(j)][index]),necessary_upper=int(joined['b'+str(j)][index])))
        empty|=bad
    retained=joined[~empty]
    # Set accounting is independent of the searchsorted/intersect implementation.
    expected=(set(map(int,a))&set(map(int,b)))
    coarse_set=set(map(int,c))
    expected={v for v in expected if (v//4096)*512+int(phase16.coarsen(np.uint32(v%4096))) in coarse_set}
    expected-={r['native_key']*4096+r['phase'] for r in contradictions}
    if set(map(int,codes(retained,4096)))!=expected or len(retained)!=len(expected):raise ValueError('Independent set partition mismatch')
    return retained,dict(first_only_removed_count=len(first)-len(shared),coarse_removed_after_fine_intersection=coarse_removed,
        incompatible_amplitude_intersections=len(contradictions),amplitude_contradictions=contradictions,
        common_labels_before_coarse_and_amplitude_checks=len(shared))


def main():
    if OUT.exists():raise FileExistsError(OUT)
    control_path=HERE/'phase16_cover_merge_controls.json';control=json.loads(control_path.read_text())
    if (control['status']!='PASS' or control['merge_source_sha256']!=current.completed.sha(Path(__file__)) or
        control['source_sha256']!=current.completed.sha(HERE/'check_phase16_cover_merge.py')):raise ValueError('Missing current closed-boundary merge controls')
    ctx=current.context();bindings=dict(ctx['bindings']);fine=[]
    def add(path,pin=None):
        h=current.completed.sha(path);name=str(path.relative_to(ROOT))
        if pin is not None and h!=pin:raise ValueError('Changed completed cover receipt')
        if name in bindings and bindings[name]!=h:raise ValueError('Conflicting completed cover dependency')
        bindings[name]=h
    for path,pin,prefix in ((FIRST,FIRST_SHA,'signed_first_lower1_phase16_01'),(TAIL,TAIL_SHA,'signed_first_lower1_phase16_tail')):
        add(path,pin);proof=json.loads(path.read_text())
        if (proof['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or proof['global_recovery_proved'] is not False or
            proof['phase_bins_per_prism']!=16 or proof['exact_closed_children_per_parent']!=8 or
            proof['exact_parent_subdivision_freshly_reconstructed'] is not True or
            proof['predecessor_independent_certificate_sha256']!=current.SCAN_SHA or
            proof['record_sha256']!=ctx['receipt']['record_sha256'] or
            proof['remaining_amplitude_bounds_are_necessary_outer_bounds'] is not True or
            proof['complete_removed_retained_parent_partition'] is not True):raise ValueError('Wrong fine cover scope')
        for field in ('source_hashes','scan_input_hashes','scan_output_hashes','predecessor_dependency_hashes'):
            for name,h in proof[field].items():
                if name in bindings and bindings[name]!=h:raise ValueError('Conflicting fine proof dependency')
                bindings[name]=h
        summary=path.with_name(prefix+'.json');add(summary,proof['scan_summary_sha256'])
        state_path=path.with_name(prefix+'.remaining.bin');add(state_path)
        states=np.fromfile(state_path,dtype=current.signed.STATE_DTYPE)
        if len(states)!=proof['remaining_labelled_phase_grid_cells']:raise ValueError('Fine count differs')
        fine.append((proof,states))
    add(COARSE,COARSE_SHA);coarse=json.loads(COARSE.read_text());coarse_path=COARSE.with_name('remaining.bin');add(coarse_path)
    if (coarse['all18_original_priors_preserved'] is not True or coarse['global_recovery_proved'] is not False or
        coarse['record_sha256']!=ctx['receipt']['record_sha256'] or current.completed.sha(coarse_path)!=coarse['retained_wire_sha256']):raise ValueError('Wrong completed coarse cover')
    for name,h in coarse['input_and_source_hashes'].items():
        if name in bindings and bindings[name]!=h:raise ValueError('Conflicting coarse proof dependency')
        bindings[name]=h
    coarse_states=np.fromfile(coarse_path,dtype=current.signed.STATE_DTYPE)
    if len(coarse_states)!=coarse['remaining_labelled_phase_grid_cells']:raise ValueError('Coarse count differs')
    remaining,details=reconcile(fine[0][1],fine[1][1],coarse_states)
    total=8*coarse['total_original_labelled_phase_grid_cells']
    if any(q['total_original_labelled_phase_grid_cells']!=total for q,s in fine):raise ValueError('Different original complete grid')
    for p in (Path(__file__),Path(phase16.__file__),control_path,HERE/'check_phase16_cover_merge.py'):add(p)
    current.completed.check(bindings)
    result=dict(schema='merged_complete_necessary_phase16_covers.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        input_and_source_hashes=bindings,dependency_binding=digest(bindings),first_receipt_sha256=FIRST_SHA,tail_receipt_sha256=TAIL_SHA,
        coarse_native_union_sha256=COARSE_SHA,record_sha256=coarse['record_sha256'],phase_bins_per_prism=16,
        remaining_labelled_phase_grid_cells=len(remaining),remaining_native_grid_cells=len(np.unique(remaining['key'])),
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=total-len(remaining),
        equivalent_coarse_label_volume=str(F(len(remaining),8)),retained_wire_sha256=hashlib.sha256(remaining.tobytes()).hexdigest(),
        all18_original_priors_preserved=True,all_untested_regions_retained=True,
        every_amplitude_intersection_necessary=True,independent_set_partition_checked=True,
        remaining_boxes_are_not_compatibility_witnesses=True,global_recovery_proved=False,**details)
    OUT.mkdir();path=OUT/'certificate.json';path.write_text(json.dumps(result,indent=2)+'\n');remaining.tofile(OUT/'remaining.bin')
    if current.completed.sha(OUT/'remaining.bin')!=result['retained_wire_sha256']:raise ValueError('Serialized merged wire changed')
    (OUT/'controls.json').write_text(json.dumps(dict(status='PASS',certificate_sha256=current.completed.sha(path),
        source_sha256=current.completed.sha(Path(__file__)),exact_original_grid_conservation_checked=True,
        independent_set_partition_checked=True,global_recovery_proved=False),indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('remaining_labelled_phase_grid_cells','remaining_native_grid_cells',
        'equivalent_coarse_label_volume','incompatible_amplitude_intersections')}),flush=True)


if __name__=='__main__':main()
