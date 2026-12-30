"""Current stronger signed frontier composed with completed native bound lemmas."""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
import json,sys
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(HERE),str(BASE/'cover'),str(BASE/'algebra')]
import completed_native17_closure as completed
import verify_signed_amplitude_v4 as signed
import native_amplitude_angles_v2 as angles
import zero_face_full_beam_bounds as beam
from linear_dual import digest
import numpy as np

SIGNED_SHA='64e861f4ac308aac1a665650058136483e5af2fde50d3d112abb92da1407f6f5'
BEAM_SHA='fd737e4c81cb7d0c43deab159ae39de3252ef238ab33c28db68dca88169dcee4'
ANGLE_SHA='d4d9e03d9608f4a5356e1d803505fbe00c2276b4bff758393d3e0d6e957c0a4f'


def context():
    base=completed.current();bindings=dict(base['bindings']);record=base['record']
    receipt_path=HERE/'global_magnitude/signed_later384_256_full.independent.json'
    summary_path=receipt_path.with_name('signed_later384_256_full.json');state_path=receipt_path.with_name('signed_later384_256_full.remaining.bin')
    angle_path=BASE/'algebra/native_amplitude_angle_grid_v2.json'
    beam_path=BASE/'algebra/zero_face_full_beam_bounds_verified/certificate.json';array_path=beam_path.with_name('bounds.npz')
    for p,h in ((receipt_path,SIGNED_SHA),(angle_path,ANGLE_SHA),(beam_path,BEAM_SHA)):
        if completed.sha(p)!=h:raise ValueError('Changed completed stronger-frontier prerequisite')
    receipt=json.loads(receipt_path.read_text());summary=json.loads(summary_path.read_text())
    if (receipt['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or receipt['global_recovery_proved'] is not False or
        receipt['record_sha256']!=completed.sha(ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json') or
        receipt['remaining_amplitude_bounds_are_necessary_outer_bounds'] is not True or
        receipt['full_original_native_prior_preserved_by_necessary_contractions'] is not True or
        tuple(receipt['partial_caps'])!=(512,384,256) or tuple(receipt['partial_lowers'])!=(0,0,10) or
        receipt['scan_summary_sha256']!=completed.sha(summary_path)):
        raise ValueError('Stronger signed receipt has another scope')
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):
        signed.hashes(receipt[field])
        for name,h in receipt[field].items():
            name=str(signed.path(name).relative_to(ROOT))
            if name in bindings and bindings[name]!=h:raise ValueError('Conflicting stronger-frontier input')
            bindings[name]=h
    optical_path=signed.path(summary['optical_certificate_path'])
    if completed.sha(optical_path)!='82a7415e77c5cfef4a266c24e88cc23107559cc0c52396e3ce80e8c8d18b05bc':raise ValueError('Unknown completed signed optical proof')
    optical=json.loads(optical_path.read_text());completed.check(optical['artifact_hashes'])
    for name,h in optical['artifact_hashes'].items():
        if name in bindings and bindings[name]!=h:raise ValueError('Conflicting optical closure')
        bindings[name]=h
    if 'packaging_recovery' in summary:
        recovery=HERE/'recover_signed_scan_manifest.py';want=summary['packaging_recovery']['recovery_source_sha256']
        if completed.sha(recovery)!=want:raise ValueError('Changed manifest recovery source')
        bindings[str(recovery.relative_to(ROOT))]=want
    grid=json.loads(angle_path.read_text());proof=json.loads(beam_path.read_text())
    with np.load(array_path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    if beam.old.array_digest(arrays)!=proof['output_array_binding'] or proof['all_parent_labels_retained'] is not True:
        raise ValueError('Changed completed all-parent native beam bounds')
    for p in (Path(__file__),Path(completed.__file__),Path(signed.__file__),receipt_path,summary_path,state_path,angle_path,beam_path,array_path):
        bindings[str(p.relative_to(ROOT))]=completed.sha(p)
    completed.check(bindings)
    sources={name:h for name,h in bindings.items() if Path(name).suffix=='.py'}
    return digest(bindings),dict(record=record,receipt=receipt,grid=grid,beam=proof,arrays=arrays,state_path=state_path,
        sources=sources,artifacts=bindings,completed_full_beam_and_angle_lemmas_reused_with_current_closure=True)
