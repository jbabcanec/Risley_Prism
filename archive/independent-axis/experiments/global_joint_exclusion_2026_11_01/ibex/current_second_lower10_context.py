"""Current complete lower10 scan and native6 lemmas with full byte closure."""
from pathlib import Path
from copy import deepcopy
import sys,json
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'algebra'),str(BASE/'cover')]
import risley_lattice.validated_arithmetic
import directed_signed_output_magnitude_v6 as optical
import verify_signed_amplitude_v6 as signed
import completed_native17_closure as completed
from linear_dual import digest
import numpy as np

SCAN=HERE/'global_magnitude/signed_second_lower10_full.independent.json'
SCAN_SHA='50e7edf5b3429b954b2c0ba3c5a3bba4d6e79151b8468d04bfcb4142bcbc24b0'
NATIVE=HERE/'signed_later_native512/certificate.json'
NATIVE_SHA='800793b0afa975af03bc19eb6ae7b4763863382b38c00cd9dffeee2ac3ea8ce9'
NATIVE_CONTROLS_SHA='78c6ab696a6140afa24724160fdf5047bc90e94959ecb22d792b6a641684003d'
OPTICAL_SHA='1cbb970d811fd264a76190058c5995ffbf78c45c60571835cbbc95ff15179abd'
_CACHE=None


def context():
    global _CACHE
    if _CACHE is not None:
        completed.check(_CACHE['bindings']);return deepcopy(_CACHE)
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());_,base=optical.current_key(record);bindings=dict(base['closure'])
    def add(path,want=None):
        path=Path(path);h=completed.sha(path);name=str(path.relative_to(ROOT))
        if want is not None and h!=want:raise ValueError('Changed literal completed scan/native receipt')
        if name in bindings and bindings[name]!=h:raise ValueError('Conflicting current closure')
        bindings[name]=h
    control_path=NATIVE.with_name('certificate_controls.json')
    for path,h in ((SCAN,SCAN_SHA),(NATIVE,NATIVE_SHA),(control_path,NATIVE_CONTROLS_SHA)):add(path,h)
    receipt=json.loads(SCAN.read_text());native=json.loads(NATIVE.read_text());control=json.loads(control_path.read_text())
    if (receipt['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or receipt['global_recovery_proved'] is not False or
        receipt['partial_caps']!=[512,384,256] or receipt['partial_lowers']!=[0,10,10] or
        receipt['record_sha256']!=completed.sha(record_path) or receipt['optical_certificate_sha256']!=OPTICAL_SHA or
        receipt['remaining_amplitude_bounds_are_necessary_outer_bounds'] is not True or
        receipt['full_original_native_prior_preserved_by_necessary_contractions'] is not True):raise ValueError('Wrong lower10 scan scope')
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):
        for name,h in receipt[field].items():add(signed.path(name),h)
    summary_path=SCAN.with_name('signed_second_lower10_full.json');add(summary_path,receipt['scan_summary_sha256'])
    summary=json.loads(summary_path.read_text());optical_path=signed.path(summary['optical_certificate_path']);add(optical_path,OPTICAL_SHA)
    if digest(json.loads(optical_path.read_text()))!=digest(optical.derive(record)):raise ValueError('Completed lower10 optical composition changed')
    if (native['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or native['global_recovery_proved'] is not False or
        native['excluded_label_count']!=6 or len(native['excluded_labels'])!=6 or
        native['original_record_sha256']!=receipt['record_sha256'] or
        native['original18_native_scope_preserved_by_composed_necessary_bounds'] is not True or
        native['all_processed_contractions_freshly_executed'] is not True or
        control['status']!='PASS' or control['proof_sha256']!=NATIVE_SHA or control['serialized_proof'] is not True):raise ValueError('Wrong native6 completed scope')
    for name,h in native['input_and_source_hashes'].items():add(completed.resolve(name),h)
    add(BASE/'cover/verify_signed_later_native_batch.py',control['source_sha256'])
    state_path=SCAN.with_name('signed_second_lower10_full.remaining.bin');add(state_path)
    if state_path.stat().st_size%60:raise ValueError('Truncated current amplitude state')
    states=np.fromfile(state_path,dtype=signed.STATE_DTYPE);codes=states['key']*np.uint64(512)+states['phase']
    if len(states)!=receipt['remaining_labelled_phase_grid_cells'] or np.any(codes[1:]<=codes[:-1]):raise ValueError('Invalid current remaining labels')
    for path in (Path(__file__),Path(optical.__file__),Path(signed.__file__),record_path):add(path)
    completed.check(bindings)
    _CACHE=dict(record=record,receipt=receipt,native=native,states=states,codes=codes,state_path=state_path,
        bindings=bindings,dependency_binding=digest(bindings),all_current_completed_proof_dependencies_checked=True)
    return deepcopy(_CACHE)
