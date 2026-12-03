"""Exact union of completed signed512 and native15 whole-label exclusions.

The two literal completed receipts are reused only with their CURRENT full
dependency gates. This does not repeat the2,250,462 signed trace updates or
the archived interval batch. Each old native exclusion is matched against
the complete common phase-eighth parent and the new signed survivor labels.
The result copies every retained signed amplitude interval byte for byte.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(BASE/'ibex')]
import verify_signed_amplitude_v2 as signed
import verify_signed_native_batch as native
import numpy as np
from linear_dual import digest

SIGNED=BASE/'ibex/global_magnitude/signed512_full.independent.json'
SIGNED_SHA='88ea5ce6b9094ff0ddaa30e40cd8e587b8077ee44b6fc1403cf6765e38384690'
NATIVE=BASE/'ibex/signed_native512/certificate.json'
NATIVE_SHA='d4303e58168a7fa2e132e023ca984290ec188510c0b333938fdc590c69104bf7'
CONTROLS=NATIVE.with_name('certificate_controls.json')
CONTROLS_SHA='7d2072843a5b40898e9de95936746ab6fdaebe158f2008c8751b9a087d0797cd'
OUT=HERE/'signed512_native15_union'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def codes(states):
    if states.dtype!=signed.STATE_DTYPE or states.ndim!=1:raise ValueError('Expected exact signed60byte wire states')
    if np.any(states['key']>=64*1400**3) or np.any(states['phase']>=512):raise ValueError('Native key or eighth phase outside original domain')
    result=states['key']*np.uint64(512)+states['phase']
    if len(result)>1 and np.any(result[1:]<=result[:-1]):raise ValueError('Signed labels must be distinct and ordered')
    for j in range(3):
        lo,hi=states['a'+str(j)],states['b'+str(j)]
        if np.any(lo<0) or np.any(lo>hi) or np.any(hi>331804472):raise ValueError('Invalid necessary amplitude endpoints')
    return result


def partition(states,native_labels,parent_codes):
    """Exact finite-set union, independently preserving every surviving row."""
    before=codes(states);keep=np.ones(len(states),bool);present=[];already=[];seen=set()
    for item in native_labels:
        key,phase=item['native_key'],item['phase']
        if type(key) is not int or type(phase) is not int or not 0<=key<64*1400**3 or not 0<=phase<512:
            raise ValueError('Invalid native exclusion label')
        code=key*512+phase
        if code in seen:raise ValueError('Repeated native exclusion')
        seen.add(code);parent_at=int(np.searchsorted(parent_codes,code))
        if parent_at==len(parent_codes) or int(parent_codes[parent_at])!=code:raise ValueError('Native exclusion is outside the common complete parent')
        at=int(np.searchsorted(before,code));entry=dict(id=item['id'],native_key=key,phase=phase)
        if at<len(before) and int(before[at])==code:
            keep[at]=False;entry['signed_row_index']=at;present.append(entry)
        else:already.append(entry)
    remaining=states[keep].copy();after=codes(remaining)
    removed=np.asarray([int(row['native_key'])*512+int(row['phase']) for row in present],dtype=np.uint64)
    joined=np.sort(np.concatenate((after,removed)))
    if not np.array_equal(joined,before) or len(after)+len(removed)!=len(before):raise ValueError('Union removed/retained partition gap')
    if len(joined)>1 and np.any(joined[1:]<=joined[:-1]):raise ValueError('Union counted a label twice')
    if remaining.tobytes()!=states[keep].tobytes():raise ValueError('Retained amplitude state changed')
    return remaining,present,already,hashlib.sha256(joined.tobytes()).hexdigest()


def prerequisites():
    for path,expected in ((SIGNED,SIGNED_SHA),(NATIVE,NATIVE_SHA),(CONTROLS,CONTROLS_SHA)):
        if sha(path)!=expected:raise ValueError('Changed completed union input receipt')
    s=json.loads(SIGNED.read_text());n=json.loads(NATIVE.read_text());control=json.loads(CONTROLS.read_text())
    summary_path=SIGNED.with_name('signed512_full.json');summary=json.loads(summary_path.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):signed.hashes(s[field])
    if sha(summary_path)!=s['scan_summary_sha256']:raise ValueError('Signed scan summary changed')
    parent,record_path,optical_path,lower_path,optical,parent_labels,_,_=signed.prerequisites(summary)
    if (s['schema']!='independently_replayed_signed_shared_amplitude_scan.v2' or s['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or
        s['complete_removed_retained_parent_partition'] is not True or s['remaining_amplitude_bounds_are_necessary_outer_bounds'] is not True or
        s['global_recovery_proved'] is not False or s['record_sha256']!=sha(record_path) or
        s['optical_certificate_sha256']!=sha(optical_path) or tuple(s['partial_caps'])!=(512,512,512) or
        tuple(s['partial_lowers'])!=(0,0,10)):raise ValueError('Signed receipt scope differs')
    native_key,selected,native_bindings=native.current_key()
    if (native_key!=n['dependency_binding'] or digest(native_bindings)!=digest(n['input_and_source_hashes']) or
        n['schema']!='verified_signed_native_interval_batch.v1' or n['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or
        n['original_record_sha256']!=s['record_sha256'] or n['global_recovery_proved'] is not False or
        n['original18_native_scope_preserved_by_composed_necessary_bounds'] is not True or
        n['all_full_physical_prism_orders_preserved'] is not True or n['all_processed_contractions_freshly_executed'] is not True or
        n['total_original_labelled_phase_grid_cells']!=s['total_original_labelled_phase_grid_cells']):
        raise ValueError('Native receipt is not the same original-prior problem')
    if (control['status']!='PASS' or control['proof_sha256']!=NATIVE_SHA or control['source_sha256']!=sha(native.__file__) or
        control['serialized_proof'] is not True or control['cache_return_mutation_rejected'] is not True or
        control['global_recovery_proved'] is not False):raise ValueError('Native complete replay controls changed')
    selection_by_id={cell['id']:cell for cell in selected['cells']}
    if len(n['excluded_labels'])!=n['excluded_label_count'] or n['excluded_label_count']!=15:raise ValueError('Native exclusion accounting changed')
    for row in n['excluded_labels']:
        selected_cell=selection_by_id[row['id']]
        if (row['native_key'],row['phase'])!=(selected_cell['native_key'],selected_cell['phase']):raise ValueError('Native certificate relabelled the verified selection')
    old_signed=json.loads((BASE/'ibex/global_magnitude/signed_full.independent.json').read_text())
    if old_signed['predecessor_independent_certificate_sha256']!=s['predecessor_independent_certificate_sha256']:
        raise ValueError('Old and new native labels have different phase parents')
    states_path=SIGNED.with_name('signed512_full.remaining.bin')
    if states_path.stat().st_size%60:raise ValueError('Truncated signed states')
    states=np.fromfile(states_path,dtype=signed.STATE_DTYPE)
    if len(states)!=s['remaining_labelled_phase_grid_cells']:raise ValueError('Signed survivor count differs')
    parent_codes=parent_labels['key']*np.uint64(512)+parent_labels['phase']
    if len(parent_codes)>1 and np.any(parent_codes[1:]<=parent_codes[:-1]):raise ValueError('Unordered common phase parent')
    bindings=dict(native_bindings)
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):
        for name,value in s[field].items():
            if name in bindings and bindings[name]!=value:raise ValueError('Conflicting union source/artifact binding')
            bindings[name]=value
    for path in (Path(__file__),Path(signed.__file__),Path(native.__file__),SIGNED,NATIVE,CONTROLS,summary_path,states_path,optical_path,lower_path):
        bindings[str(path.relative_to(ROOT))]=sha(path)
    # The optical current key includes the reconstructed first512 basis and
    # every transitive first/second/third/lower/positive dependency.
    optical_key=signed.optical_gate.current_key(json.loads(record_path.read_text()))[0]
    return digest((bindings,optical_key,native_key)),s,n,states,parent_codes,bindings


def derive():
    initial,s,n,states,parent_codes,bindings=prerequisites()
    remaining,present,already,partition_hash=partition(states,n['excluded_labels'],parent_codes)
    combined=s['combined_excluded_labelled_phase_grid_cells']+len(present);total=s['total_original_labelled_phase_grid_cells']
    if combined+len(remaining)!=total:raise ValueError('Original full-label cover conservation failed')
    proof=dict(schema='verified_signed512_native15_union.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        dependency_binding=initial,input_and_source_hashes=bindings,signed_receipt_sha256=SIGNED_SHA,native_receipt_sha256=NATIVE_SHA,
        native_controls_sha256=CONTROLS_SHA,record_sha256=s['record_sha256'],common_phase_parent_sha256=s['predecessor_independent_certificate_sha256'],
        signed_input_labels=len(states),native_old_excluded_labels=len(n['excluded_labels']),newly_removed_labels=present,
        already_excluded_by_signed_labels=already,newly_removed_count=len(present),already_excluded_count=len(already),
        remaining_labelled_phase_grid_cells=len(remaining),remaining_native_grid_cells=len(np.unique(remaining['key'])),
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=combined,
        original_prior_excluded_volume_fraction=str(F(combined,total)),complete_removed_retained_signed_partition=True,
        joined_partition_sha256=partition_hash,retained_wire_sha256=hashlib.sha256(remaining.tobytes()).hexdigest(),
        retained_wire_format='<QIqqqqqq: unchanged signed amplitude intervals;60bytes',
        retained_amplitude_bounds_copied_byte_for_byte=True,all_unlisted_native_regions_retained=True,
        full18_original_priors_and_physical_order_preserved=True,unchanged_signed_trace_or_native_interval_batches_repeated=False,
        arithmetic_trust='Completed exact integer signed trace and completed live archived-IBEX native batch; current full dependencies checked; this union uses exact integer labels',
        contracted_amplitude_volume_not_counted=True,remaining_boxes_are_not_compatibility_witnesses=True,global_recovery_proved=False)
    final,*_=prerequisites()
    if final!=initial:raise ValueError('Union dependencies changed during construction')
    return proof,remaining


def verify(proof,states):
    try:
        rebuilt,remaining=derive()
        return digest(rebuilt)==digest(proof) and states.dtype==signed.STATE_DTYPE and states.shape==remaining.shape and states.tobytes()==remaining.tobytes()
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,IndexError):return False


if __name__=='__main__':
    from unittest.mock import patch
    if OUT.exists():raise FileExistsError(OUT)
    start=time.perf_counter()
    with patch.object(signed,'run',side_effect=AssertionError('Unchanged signed trace replay repeated')), \
         patch.object(native,'derive',side_effect=AssertionError('Unchanged native interval batch repeated')):
        proof,states=derive()
    before=np.fromfile(SIGNED.with_name('signed512_full.remaining.bin'),dtype=signed.STATE_DTYPE)
    parent_labels=np.fromfile(BASE/'ibex/global_magnitude/phase_eighth_full.remaining.bin',dtype=signed.LABEL_DTYPE)
    parent_codes=parent_labels['key']*np.uint64(512)+parent_labels['phase']
    native_labels=json.loads(NATIVE.read_text())['excluded_labels'];rebuilt,*_=partition(before,native_labels,parent_codes)
    if states.tobytes()!=rebuilt.tobytes():raise AssertionError('Independent union partition changed')
    rejected=[]
    def refuse(name,fn):
        try:fn()
        except (ValueError,TypeError,IndexError):rejected.append(name);return
        raise AssertionError('Accepted corrupted union control: '+name)
    refuse('duplicated_native_exclusion',lambda:partition(before,native_labels+[native_labels[0]],parent_codes))
    bad=before.copy();bad[[0,1]]=bad[[1,0]]
    refuse('unordered_signed_input',lambda:partition(bad,native_labels,parent_codes))
    bad=before.copy();bad['a0'][0]=bad['b0'][0]+1
    refuse('invalid_amplitude_interval',lambda:partition(bad,native_labels,parent_codes))
    # Exercise the public output/schema verifier against the already computed
    # authoritative result; do not repeat expensive unchanged ancestor gates
    # merely for these local corruption controls.
    with patch.object(sys.modules[__name__],'derive',return_value=(proof,rebuilt)):
        if not verify(proof,states):raise AssertionError('Canonical union rejected')
        for name,bad in (('omitted_retained_label',states[:-1]),('duplicated_retained_label',np.concatenate((states,states[:1])))):
            if verify(proof,bad):raise AssertionError('False complement accepted')
            rejected.append(name)
        bad=states.copy();bad['a0'][0]+=1
        if verify(proof,bad):raise AssertionError('Changed retained bound accepted')
        rejected.append('changed_retained_amplitude_bound')
        bad_proof=dict(proof,global_recovery_proved=True)
        if verify(bad_proof,states):raise AssertionError('False global conclusion accepted')
        rejected.append('false_global_conclusion')
    expected={(300,15594676926,325),(306,15594676918,327),(308,15594676919,326),(464,15594676919,327)}
    if {(v['id'],v['native_key'],v['phase']) for v in proof['newly_removed_labels']}!=expected or len(states)!=71792:
        raise AssertionError('Independent overlap differs from the separately reported four labels')
    OUT.mkdir()
    states.tofile(OUT/'remaining.bin');(OUT/'certificate.json').write_text(json.dumps(proof,indent=2)+'\n')
    if sha(OUT/'remaining.bin')!=proof['retained_wire_sha256'] or digest(json.loads((OUT/'certificate.json').read_text()))!=digest(proof):
        raise AssertionError('Serialized union certificate or complement changed')
    controls=dict(status='PASS',exact_partition=True,retained_rows=len(states),source_sha256=sha(__file__),
        certificate_sha256=sha(OUT/'certificate.json'),wire_sha256=sha(OUT/'remaining.bin'),seconds=time.perf_counter()-start,
        negative_controls=rejected,unchanged_signed_trace_and_native_batch_calls_forbidden=True,
        actual_full_dependency_gates_checked_before_and_after=True,
        cached_expected_proof_used_only_for_output_tamper_controls=True,global_recovery_proved=False)
    (OUT/'controls.json').write_text(json.dumps(controls,indent=2)+'\n');print(json.dumps(controls),flush=True)
