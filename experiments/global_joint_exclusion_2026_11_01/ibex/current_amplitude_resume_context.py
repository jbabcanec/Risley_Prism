"""Retain all 8,926 independently replayed continuation contractions."""
from pathlib import Path
from copy import deepcopy
import json
import current_second_lower10_context as previous
from linear_dual import digest
import numpy as np
ROOT=previous.ROOT;BASE=previous.BASE;HERE=previous.HERE
completed=previous.completed;signed=previous.signed
SCAN=HERE/'global_magnitude/signed_lower10_resume_01.independent.json'
SCAN_SHA='a96ea632effc633be859a8d382f0a19f69564e8791a703c9bddd4657679c38cb'
OPTICAL_SHA=previous.OPTICAL_SHA
_CACHE=None


def context():
    global _CACHE
    if _CACHE is not None:
        completed.check(_CACHE['bindings']);return deepcopy(_CACHE)
    ctx=previous.context();bindings=dict(ctx['bindings'])
    if completed.sha(SCAN)!=SCAN_SHA:raise ValueError('Changed completed continuation receipt')
    receipt=json.loads(SCAN.read_text())
    if (receipt['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or
        receipt['predecessor_independent_certificate_sha256']!=previous.SCAN_SHA or
        receipt['record_sha256']!=ctx['receipt']['record_sha256'] or
        receipt['inherited_necessary_amplitude_intervals_preserved'] is not True or
        receipt['remaining_amplitude_bounds_are_necessary_outer_bounds'] is not True or
        receipt['complete_removed_retained_parent_partition'] is not True or
        receipt['counts']['removed_phase_cells']!=0 or receipt['counts']['bound_updates']!=8926 or
        receipt['partial_caps']!=[512,384,256] or receipt['partial_lowers']!=[0,10,10] or
        receipt['optical_certificate_sha256']!=OPTICAL_SHA or receipt['global_recovery_proved'] is not False):raise ValueError('Wrong completed continuation scope')
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes','predecessor_dependency_hashes'):
        for name,h in receipt[field].items():
            if name in bindings and bindings[name]!=h:raise ValueError('Conflicting continuation dependency')
            bindings[name]=h
    summary=SCAN.with_name('signed_lower10_resume_01.json')
    if completed.sha(summary)!=receipt['scan_summary_sha256']:raise ValueError('Changed continuation summary')
    state_path=SCAN.with_name('signed_lower10_resume_01.remaining.bin')
    if state_path.stat().st_size%60:raise ValueError('Truncated continued states')
    states=np.fromfile(state_path,dtype=signed.STATE_DTYPE)
    if len(states)!=len(ctx['states']) or len(states)!=receipt['remaining_labelled_phase_grid_cells']:raise ValueError('Changed continued cover size')
    for field in ('key','phase'):
        if not np.array_equal(states[field],ctx['states'][field]):raise ValueError('Continued cover labels changed')
    for j in range(3):
        if (np.any(states['a'+str(j)]<ctx['states']['a'+str(j)]) or
            np.any(states['b'+str(j)]>ctx['states']['b'+str(j)]) or
            np.any(states['a'+str(j)]>states['b'+str(j)])):raise ValueError('Invalid continued amplitude interval')
    for path in (SCAN,summary,state_path,Path(__file__)):
        bindings[str(path.relative_to(ROOT))]=completed.sha(path)
    completed.check(bindings)
    ctx.update(receipt=receipt,states=states,state_path=state_path,bindings=bindings,dependency_binding=digest(bindings))
    _CACHE=deepcopy(ctx);return deepcopy(ctx)
