"""Frozen completed union of the two fine scans and earlier native proofs."""
from pathlib import Path
from copy import deepcopy
import json
import current_amplitude_resume_context as previous
from linear_dual import digest
import numpy as np
HERE=previous.HERE;BASE=previous.BASE;ROOT=previous.ROOT
completed=previous.completed;signed=previous.signed
SCAN=BASE/'cover/phase16_first_lower1_merged/certificate.json'
SCAN_SHA='f061700ca3ce740b00bd7faed481dcde9b7a9aaddba6daa5de6752a92d2bec53'
CONTROLS_SHA='10d5123ba3da1a41342aea9dc8c259a740069b798a0d555eb494f795d3ca8a42'
OPTICAL_SHA='1342684ca86101248b93b7653716af8b988f4d07d216b64ddddf650867a772c1'
_CACHE=None


def context():
    global _CACHE
    if _CACHE is not None:
        completed.check(_CACHE['bindings']);return deepcopy(_CACHE)
    control_path=SCAN.with_name('controls.json')
    if completed.sha(SCAN)!=SCAN_SHA or completed.sha(control_path)!=CONTROLS_SHA:raise ValueError('Changed completed fine cover receipt')
    proof=json.loads(SCAN.read_text());control=json.loads(control_path.read_text())
    if (proof['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or proof['global_recovery_proved'] is not False or
        proof['phase_bins_per_prism']!=16 or proof['all18_original_priors_preserved'] is not True or
        proof['all_untested_regions_retained'] is not True or proof['every_amplitude_intersection_necessary'] is not True or
        proof['independent_set_partition_checked'] is not True or proof['remaining_labelled_phase_grid_cells']!=278368 or
        control['status']!='PASS' or control['certificate_sha256']!=SCAN_SHA or
        control['source_sha256']!=completed.sha(BASE/'cover/merge_phase16_complete_covers.py')):raise ValueError('Different completed fine cover scope')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    if completed.sha(record_path)!=proof['record_sha256']:raise ValueError('Different observation record')
    state_path=SCAN.with_name('remaining.bin')
    if completed.sha(state_path)!=proof['retained_wire_sha256'] or state_path.stat().st_size%60:raise ValueError('Changed fine amplitude state')
    states=np.fromfile(state_path,dtype=signed.STATE_DTYPE);codes=states['key']*np.uint64(4096)+states['phase']
    if len(states)!=278368 or np.any(states['phase']>=4096) or np.any(codes[1:]<=codes[:-1]):raise ValueError('Invalid fine retained labels')
    bindings=dict(proof['input_and_source_hashes'])
    for path in (SCAN,control_path,state_path,record_path,Path(__file__)):
        name=str(path.relative_to(ROOT));h=completed.sha(path)
        if name in bindings and bindings[name]!=h:raise ValueError('Conflicting completed fine dependency')
        bindings[name]=h
    completed.check(bindings)
    _CACHE=dict(record=json.loads(record_path.read_text()),receipt=proof,states=states,codes=codes,
        state_path=state_path,bindings=bindings,dependency_binding=digest(bindings),all_current_completed_proof_dependencies_checked=True)
    return deepcopy(_CACHE)
