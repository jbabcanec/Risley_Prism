"""Exact native scope for LP requests selected from the verified temporal cover.

Selection does not certify the selected boxes as compatible. It preserves every
original nuisance coordinate, with only an optional independently proved global
beam-Y lower bound. Binary64 request boxes round outwards from exact native boxes.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,math,sys
import numpy as np

HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(BASE/'cover'));sys.path.insert(0,str(BASE/'algebra'))
from risley_lattice.exact_prior import export_prior
import verify_magnitude_phase_quarters as quarter
import zero_time_beam_bound as beam
from linear_dual import digest

QUARTER_RECEIPT_SHA='e2bb35b7e4c0fa6d3a9cbb6e9d209dca8cfcecf0829ec9a55b323dab910fe255'
CHILDREN=('ibex/first_face_upper_v4/certificate.json',
          'algebra/second_partial_upper_512_v4_checkpoint_01.json',
          'algebra/third_partial_upper_512_v2_checkpoint_01.json')
sha=quarter.sha


def _receipt(record):
    path=BASE/'ibex/global_magnitude/phase_quarter_full.independent.json'
    if sha(path)!=QUARTER_RECEIPT_SHA:raise ValueError('Unrecognized completed quarter frontier')
    proof=json.loads(path.read_text())
    for key in ('source_hashes','scan_input_hashes','scan_output_hashes'):quarter.check_hashes(proof[key])
    summary=BASE/'ibex/global_magnitude/phase_quarter_full.json'
    if sha(summary)!=proof['scan_summary_sha256']:raise ValueError('Changed quarter scan summary')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    if sha(record_path)!=proof['record_sha256']:raise ValueError('Changed frozen actual record')
    quarter.prerequisites(record,BASE/'algebra/directed_magnitude_v3_proved/optical_certificate.json',[BASE/p for p in CHILDREN])
    surviving_path=BASE/'ibex/global_magnitude/phase_quarter_full.remaining.bin'
    states=np.fromfile(surviving_path,dtype='<u8').reshape(-1,2)
    if len(states)!=proof['remaining_native_grid_cells']:raise ValueError('Changed survivor count')
    return proof,states,dict(quarter_receipt_sha256=sha(path),quarter_summary_sha256=sha(summary),
        quarter_survivors_sha256=sha(surviving_path),record_sha256=sha(record_path),
        optical_certificate_sha256=quarter.OPTICAL_SHA)


def native_cell(fine_key,phase):
    """Original ordered .005-Hz speed/9-degree phase cell, all nuisance priors."""
    if type(fine_key) is not int or not 0<=fine_key<8*1400**3:raise ValueError('Invalid fine key')
    if type(phase) is not int or not 0<=phase<64:raise ValueError('Invalid quarter phase')
    cell=[tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates']]
    coarse,child=divmod(fine_key,8)
    categories=(coarse//1400**2,(coarse//1400)%1400,coarse%1400)
    for j,category in enumerate(categories):
        n=2*(category%700-350)+((child>>j)&1)
        cell[j]=(F(n,200),F(n+1,200))
        cell[3+j]=(F(-18),F(0)) if category<700 else (F(0),F(18))
        q=(phase>>(2*j))&3;cell[6+j]=(F(-18+9*q),F(-9+9*q))
    return tuple(cell)


def outward(pair):
    a,b=map(F,pair);lo=float(a);hi=float(b)
    if F(lo)>a:lo=math.nextafter(lo,-math.inf)
    if F(hi)<b:hi=math.nextafter(hi,math.inf)
    if not math.isfinite(lo) or not math.isfinite(hi) or not F(lo)<=a<=b<=F(hi):raise ValueError('Outward conversion failed')
    return lo,hi


def build_selection(choices,beam_clip=True):
    if type(beam_clip) is not bool:raise ValueError('Beam clipping flag must be boolean')
    if not isinstance(choices,(tuple,list)) or not choices:raise ValueError('Nonempty ordered choices required')
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    receipt,states,binding=_receipt(record)
    beam_proof=beam.derive(record) if beam_clip else None
    if beam_clip and not beam.verify(record,beam_proof):raise ValueError('Fresh beam theorem failed')
    ids=set();labels=set();cells=[];canonical=[]
    for choice in choices:
        if not isinstance(choice,dict) or set(choice)!={'id','fine_key','phase'}:raise ValueError('Exactly id/fine_key/phase are required')
        cid,key,phase=(choice[k] for k in ('id','fine_key','phase'))
        if type(cid) is not int or cid<0 or cid in ids:raise ValueError('Invalid or repeated cell id')
        full=native_cell(key,phase)
        if (key,phase) in labels:raise ValueError('Repeated selected native phase cell')
        index=int(np.searchsorted(states[:,0],np.uint64(key)))
        if index==len(states) or int(states[index,0])!=key or not(int(states[index,1])&(1<<phase)):
            raise ValueError('Selected quarter label is absent from verified survivors')
        exact=list(full)
        if beam_clip:exact[15]=(max(exact[15][0],F(beam_proof['closed_outer_lower'])),exact[15][1])
        if any(a>b for a,b in exact):raise ValueError('Beam clipping eliminated chosen cell')
        exact=tuple(exact);outer=tuple(outward(pair) for pair in exact)
        cells.append(dict(id=cid,fine_key=key,phase=phase,full_original_native_cell=full,exact_native_cell=exact,box=outer))
        canonical.append(dict(id=cid,fine_key=key,phase=phase));ids.add(cid);labels.add((key,phase))
    sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(quarter.__file__),ROOT/'risley_lattice/exact_prior.py',HERE/'linear_dual.py')}
    if beam_proof:sources.update(beam_proof['source_hashes'])
    quarter.check_hashes(sources)
    return dict(schema='verified_temporal_native_LP_selection.v1',choices=canonical,beam_clip=beam_clip,cells=cells,
        source_hashes=sources,completed_frontier_binding=binding,global_beam_certificate=beam_proof,
        global_beam_complement_proved_incompatible=beam_clip,full_nuisance_prior_except_proved_global_beam_cut=True,
        optical_candidate_or_truth_used=False,selected_cells_are_not_compatibility_witnesses=True,
        unselected_cells_remain_unresolved=True,global_recovery_proved=False)


def verify_selection(selected):
    if not isinstance(selected,dict):raise ValueError('Selection object required')
    expected=build_selection(selected['choices'],selected['beam_clip'])
    if digest(selected)!=digest(expected):raise ValueError('Selection differs from exact native reconstruction')
    return dict(schema='exact_temporal_native_selection_validation.v1',selection_binding=digest(expected),
        completed_frontier_binding=expected['completed_frontier_binding'],source_hashes=expected['source_hashes'],
        selected_cells=len(expected['cells']),complete_original_native_boxes_reconstructed=True,
        current_survivor_mask_membership_verified=True,binary_request_boxes_enclose_exact_native_cells=True,
        global_beam_complement_proved_incompatible=expected['global_beam_complement_proved_incompatible'],
        all_unselected_cells_retained=True,global_recovery_proved=False)
