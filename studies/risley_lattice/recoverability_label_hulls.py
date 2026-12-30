"""Fresh complete-label wedge/phase projection of the registered prior cover.

The signed speed projection alone discards information: every retained label
already has a strictly positive wedge-amplitude lower bound.  This adapter
replays the original angle grid and projects all labels within each ordered
speed assignment.  It neither excludes new cases nor evaluates optical states.
All projected intervals are necessary DATA consequences, not extra priors.
"""
from fractions import Fraction as F
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from . import recoverability_prior_cuts as cuts
from . import global_cover_bound as evidence


SCHEMA = 'complete_label_assignment_hulls.v1'


def _pair(value):
    value = F(value)
    return [value.numerator,value.denominator]


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _key(path):
    return str(path.relative_to(evidence.ROOT)).replace('\\','/')


def _read_bound(path,dependencies):
    wire = path.read_bytes()
    if _sha(wire) != dependencies.get(_key(path)):
        raise ValueError('Changed complete-cover dependency: '+_key(path))
    return wire


def _assignment_membership(state,proof):
    """Reconstruct the same closed integer cells, retaining every label once."""
    bands,joint = cuts._project_state(state)
    cuts._tangent_endpoints(bands)
    if bands != proof['bands'] or joint != proof['joint_assignments']:
        raise ValueError('Retained state no longer matches the complete speed projection')
    old = state['key']//np.uint64(2)
    coarse,first,second = old//64,(old//8)%8,old%8
    categories = (coarse//1400**2,(coarse//1400)%1400,coarse%1400)
    membership = np.full((len(state),3),-1,dtype=np.int16)
    for j,category in enumerate(categories):
        n = (4*((category%700).astype(np.int64)-350)
             +2*((first>>j)&1).astype(np.int64)+((second>>j)&1).astype(np.int64))
        if j == 0:
            n = 2*n+(state['key']%2).astype(np.int64)
        for band in bands[j]:
            mask = ((category>=700) if band['wedge_sign']==1 else (category<700))
            mask = mask & (n>=band['lower_bin']) & (n<band['upper_bin_exclusive'])
            if np.any(membership[mask,j]!=-1) or np.any(n[mask]+1>band['upper_bin_exclusive']):
                raise ValueError('Overlapping assignment or lost closed speed endpoint')
            membership[mask,j] = band['band_id']
    if np.any(membership<0):
        raise ValueError('A retained label was not assigned')
    return membership


def project_assignment_hulls(prepared_cuts):
    """Project a genuine in-process prepared cover, rechecking its byte closure.

    Imported JSON is never accepted as proof authority.  A NOT_APPLICABLE
    prepared cover returns no hulls; its caller must retain the original prior.
    """
    if type(prepared_cuts) is not cuts.PreparedSpeedCuts:
        raise TypeError('A genuine prepare_necessary_speed_cuts snapshot is required')
    proof = prepared_cuts.evidence
    base = dict(schema=SCHEMA,status='NOT_APPLICABLE',assignments=[],
        input_sha256=proof['input_sha256'],input_binding=proof['input_binding'],
        candidate_or_truth_read=False,optical_forward_calls=0,optimizer_calls=0,
        original_full_prior_preserved=True,additional_prior_assumptions=False,
        physical_feasibility_proved=False,requested_accuracy_proved=False,
        source_sha256=_sha(Path(__file__).read_bytes()))
    if proof['status'] != 'APPLIED':
        return dict(base,reason='no_applicable_registered_complete_cover')
    flags = ('every_retained_label_projected','constraints_are_necessary_data_consequences',
             'original_full_prior_preserved','closed_native_grid_cells_preserved',
             'physical_prism_order_preserved')
    if (any(proof.get(flag) is not True for flag in flags)
            or proof['retained_labels_projected'] != cuts.EXPECTED_LABELS
            or proof['joint_assignment_count'] != 6
            or len(proof['joint_assignments']) != 6):
        raise ValueError('Wrong complete-cover scope')
    dependencies = proof['dependency_hashes']
    if len(dependencies) != cuts.EXPECTED_DEPENDENCIES or cuts._digest(dependencies) != proof['dependency_binding_sha256']:
        raise ValueError('Incomplete proof dependency closure')
    # Recheck all bytes even if the immutable preparation predates this call.
    for name,expected in dependencies.items():
        if evidence.sha(evidence._path(name)) != expected:
            raise ValueError('Changed transitive cover dependency: '+name)
    state_path = evidence.RECEIPT.with_name('signed_first_speed_half_01.remaining.bin')
    wire = _read_bound(state_path,dependencies)
    if len(wire) != cuts.EXPECTED_LABELS*cuts.STATE_DTYPE.itemsize:
        raise ValueError('Retained state has the wrong byte length')
    state = np.frombuffer(wire,dtype=cuts.STATE_DTYPE)
    membership = _assignment_membership(state,proof)
    directory = evidence.BASE/'algebra'
    source_path = directory/'native_amplitude_angles_v2.py'
    grid_path = directory/'native_amplitude_angle_grid_v2.json'
    _read_bound(source_path,dependencies)
    grid_bytes = _read_bound(grid_path,dependencies)
    grid = json.loads(grid_bytes)
    original_path = list(sys.path)
    try:
        sys.path[:0] = [str(directory),str(evidence.BASE/'ibex'),str(evidence.BASE/'cover')]
        angles = importlib.import_module('native_amplitude_angles_v2')
        if Path(angles.__file__).resolve() != source_path.resolve():
            raise ValueError('Angle-grid verifier imported from a different path')
        # degree_indices also checks source hashes. This explicit verify call
        # forces a fresh numerical-proof replay even when its cache is warm.
        if not angles.verify(grid):
            raise ValueError('Exact angle grid failed fresh replay')
        low = np.stack([state['a'+str(j)] for j in range(3)],axis=1)
        high = np.stack([state['b'+str(j)] for j in range(3)],axis=1)
        angle_low,angle_high = angles.degree_indices(low,high,grid)
    finally:
        sys.path[:] = original_path
    assignments,seen = [],np.zeros(len(state),dtype=np.uint8)
    for number,item in enumerate(proof['joint_assignments']):
        ids = item['band_ids']
        selected = np.all(membership==np.asarray(ids),axis=1)
        count = int(np.count_nonzero(selected))
        if count != item['retained_labels'] or count == 0:
            raise ValueError('Assignment label count changed')
        seen[selected] += 1
        wedges,phases,amplitudes = [],[],[]
        for j in range(3):
            lo = F(int(angle_low[selected,j].min()),128)
            hi = F(int(angle_high[selected,j].max()),128)
            sign = proof['bands'][j][ids[j]]['wedge_sign']
            pair = (lo,hi) if sign==1 else (-hi,-lo)
            wedges.append(list(map(_pair,pair)))
            phase = ((state['phase'][selected]>>(4*j))&15).astype(np.int64)
            pair = (-18+F(9*int(phase.min()),4),-18+F(9*(int(phase.max())+1),4))
            phases.append(list(map(_pair,pair)))
            amplitudes.append(list(map(_pair,(F(int(low[selected,j].min()),2**30),
                                               F(int(high[selected,j].max()),2**30)))))
        assignments.append(dict(index=number,band_ids=ids,retained_labels=count,
            native_wedge_bounds_exact=wedges,native_phase_bounds_exact=phases,
            sine_absolute_amplitude_bounds_exact=amplitudes,
            intervals_closed=True,all_selected_labels_enclosed=True))
    if np.any(seen!=1) or sum(row['retained_labels'] for row in assignments)!=len(state):
        raise ValueError('Projected union lost or duplicated retained labels')
    # Byte-check directly used evidence again after arithmetic, avoiding a
    # time-of-check/time-of-use gap in long lived application processes.
    _read_bound(state_path,dependencies);_read_bound(grid_path,dependencies);_read_bound(source_path,dependencies)
    return dict(base,status='APPLIED',reason='complete_label_amplitude_phase_projection',
        assignments=assignments,retained_labels_projected=len(state),
        all_labels_covered_exactly_once=True,physical_order_preserved=True,
        all_label_minimum_abs_wedge_exact=[_pair(F(int(angle_low[:,j].min()),128)) for j in range(3)],
        all_label_minimum_abs_sine_exact=[_pair(F(int(low[:,j].min()),2**30)) for j in range(3)],
        zero_amplitude_lower_bound_label_counts=[int(np.count_nonzero(low[:,j]==0)) for j in range(3)],
        state_sha256=_sha(wire),grid_sha256=_sha(grid_bytes),
        angle_verifier_sha256=_sha(source_path.read_bytes()),
        receipt_sha256=proof['receipt_sha256'],dependency_binding_sha256=proof['dependency_binding_sha256'],
        dependencies_checked=len(dependencies),exact_grid_freshly_replayed=True,
        native_angles_remain_continuous=True,
        transfer_condition=proof['transfer'])


def prepare_assignment_hulls(observations, *, eta, model=cuts.MODEL, grid=cuts.GRID):
    """Observations-only convenience entry; authenticate a fresh cover first."""
    return project_assignment_hulls(cuts.prepare_necessary_speed_cuts(
        observations,eta=eta,model=model,grid=grid))
