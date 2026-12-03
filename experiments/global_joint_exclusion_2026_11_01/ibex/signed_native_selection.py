"""Exact native requests from the proved signed-amplitude/eighth frontier.

All other native priors remain broad. Amplitude and beam restrictions are
composed necessary outer bounds, not assumed calibrations. Selection is by
angle-width product only, with no candidate or generating-parameter read.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import argparse,hashlib,json,math,os,sys
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=HERE.parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path[:0]=[str(ROOT),str(BASE/'cover'),str(BASE/'algebra'),str(BASE/'spectral')]
import numpy as np
import verify_signed_amplitude as signed
import native_amplitude_angles_v2 as angles
import zero_face_order_bounds as zero
from risley_lattice.exact_prior import export_prior
from linear_dual import digest
from check_sampled_sign_cones import decode,encode

SIGNED_SHA='90ab3c730ca6d6a405bf575083753d33e1e367a1191cef2d91e5882ba02a7ce8'
ANGLE_SHA='d4d9e03d9608f4a5356e1d803505fbe00c2276b4bff758393d3e0d6e957c0a4f'
ZERO_SHA='fbc11a134509682088d2098dea730895ad84fe768a62714de8751ab0e0938248'
_CACHE={}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def native_cell(key,phase):
    if type(key) is not int or not 0<=key<64*1400**3:raise ValueError('Invalid depth2 ordered native key')
    if type(phase) is not int or not 0<=phase<512:raise ValueError('Invalid eighth phase label')
    cell=[tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates']]
    coarse=key//64;first=(key//8)%8;second=key%8
    categories=(coarse//1400**2,(coarse//1400)%1400,coarse%1400)
    for j,c in enumerate(categories):
        n=4*(c%700-350)+2*((first>>j)&1)+((second>>j)&1)
        cell[j]=(F(n,400),F(n+1,400));cell[3+j]=(F(-18),F(0)) if c<700 else (F(0),F(18))
        p=(phase>>(3*j))&7;cell[6+j]=(F(-18)+F(9*p,2),F(-18)+F(9*(p+1),2))
    return tuple(cell),categories

def outward(pair):
    lo,hi=map(F,pair);a,b=float(lo),float(hi)
    if F(a)>lo:a=math.nextafter(a,-math.inf)
    if F(b)<hi:b=math.nextafter(b,math.inf)
    if not math.isfinite(a) or not math.isfinite(b) or not F(a)<=lo<=hi<=F(b):raise ValueError('Native outer rounding failed')
    return a,b

def context():
    """Freshly check every current ancestor even when canonical rows are cached."""
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    receipt_path=HERE/'global_magnitude/signed_full.independent.json';summary_path=HERE/'global_magnitude/signed_full.json';state_path=HERE/'global_magnitude/signed_full.remaining.bin'
    angle_path=BASE/'algebra/native_amplitude_angle_grid_v2.json';zero_path=BASE/'algebra/zero_face_order_bounds_verified/certificate.json';array_path=zero_path.with_name('bounds.npz')
    for path,expected in ((receipt_path,SIGNED_SHA),(angle_path,ANGLE_SHA),(zero_path,ZERO_SHA)):
        if sha(path)!=expected:raise ValueError('Unrecognized completed proof: '+str(path))
    receipt=json.loads(receipt_path.read_text());summary=json.loads(summary_path.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):signed.hashes(receipt[field])
    if sha(summary_path)!=receipt['scan_summary_sha256'] or sha(record_path)!=receipt['record_sha256']:raise ValueError('Signed record/summary changed')
    signed.prerequisites(summary)  # includes full current optical and predecessor chain
    if (receipt['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or receipt['remaining_amplitude_bounds_are_necessary_outer_bounds'] is not True or
        receipt['full_original_native_prior_preserved_by_necessary_contractions'] is not True or receipt['global_recovery_proved'] is not False):raise ValueError('Wrong signed proof scope')
    grid=json.loads(angle_path.read_text());signed.hashes(grid['source_hashes'])
    beam=json.loads(zero_path.read_text());bridge,_,_=zero.foundations(record)
    if zero.digest(bridge)!=zero.digest(beam['bridge']):raise ValueError('Zero-reference transitive foundation changed')
    if sha(ROOT/beam['witness_path'])!=beam['witness_file_sha256']:raise ValueError('Zero-reference witness changed')
    with np.load(array_path,allow_pickle=False) as archive:arrays={k:archive[k].copy() for k in archive.files}
    if zero.array_digest(arrays)!=beam['output_array_binding']:raise ValueError('Zero-reference bound array changed')
    sources=dict(receipt['source_hashes']);sources.update(grid['source_hashes']);sources.update(bridge['source_hashes'])
    for path in (Path(__file__),ROOT/'risley_lattice/exact_prior.py',HERE/'linear_dual.py'):
        sources[str(path.relative_to(ROOT))]=sha(path)
    artifacts=dict(bridge['artifact_hashes'])
    for path in (record_path,receipt_path,summary_path,state_path,angle_path,zero_path,array_path,ROOT/beam['witness_path']):artifacts[str(path.relative_to(ROOT))]=sha(path)
    key=digest(dict(sources=sources,artifacts=artifacts))
    return key,dict(record=record,receipt=receipt,grid=grid,beam=beam,arrays=arrays,state_path=state_path,sources=sources,artifacts=artifacts)

def build_selection(count=512):
    if type(count) is not int or not 1<=count<=78815:raise ValueError('Positive bounded selection count required')
    key,ctx=context();cache_key=(key,count)
    if cache_key in _CACHE:return deepcopy(_CACHE[cache_key])
    if not angles.verify(ctx['grid']):raise ValueError('Exact native inverse grid replay failed')
    if not zero.verify(ctx['record'],ctx['beam'],ctx['arrays']):raise ValueError('Whole zero-reference native bound replay failed')
    state=np.fromfile(ctx['state_path'],dtype=signed.STATE_DTYPE)
    if ctx['state_path'].stat().st_size%60 or len(state)!=ctx['receipt']['remaining_labelled_phase_grid_cells']:raise ValueError('Truncated or changed signed frontier')
    code=state['key']*np.uint64(512)+state['phase']
    if (np.any(state['key']>=64*1400**3) or np.any(state['phase']>=512) or np.any(code[1:]<=code[:-1])):raise ValueError('Invalid ordered signed labels')
    lows=np.stack([state['a'+str(j)] for j in range(3)],axis=1);highs=np.stack([state['b'+str(j)] for j in range(3)],axis=1)
    if lows.dtype.kind!='i' or highs.dtype.kind!='i':raise ValueError('Exact signed integer amplitude endpoints required')
    lower,upper=angles.degree_indices(lows,highs,ctx['grid'])
    widths=upper-lower
    # Each width is at most2304, so this exact integer product fits int64.
    if np.any(widths<0) or np.any(widths>2304):raise ValueError('Invalid inverse-angle width')
    scores=np.prod(widths,dtype=np.int64,axis=1)
    order=sorted(range(len(state)),key=lambda i:(int(scores[i]),int(state[i]['key']),int(state[i]['phase'])))[:count]
    arrays=ctx['arrays'];beam_codes=arrays['key']*np.uint64(512)+arrays['phase']
    if (arrays['beam_lower_eighth_degrees'].shape!=(len(beam_codes),2) or np.any(beam_codes[1:]<=beam_codes[:-1])):raise ValueError('Invalid ordered zero-reference labels')
    cells=[]
    for cid,i in enumerate(order,1):
        native_key=int(state[i]['key']);phase=int(state[i]['phase']);full,categories=native_cell(native_key,phase);retained=list(full)
        for j,c in enumerate(categories):
            a,b=F(int(lower[i,j]),128),F(int(upper[i,j]),128)
            retained[3+j]=(a,b) if c>=700 else (-b,-a)
        at=int(np.searchsorted(beam_codes,code[i]))
        if at==len(beam_codes) or beam_codes[at]!=code[i]:raise ValueError('Signed label absent from verified zero-reference cover')
        eighth=int(arrays['beam_lower_eighth_degrees'][at,1]);beam_floor=F(eighth,8)
        if not -25<=beam_floor<=25:raise ValueError('Invalid zero-reference beam floor')
        retained[15]=(max(full[15][0],beam_floor),full[15][1])
        if any(not a<=c<=d<=b for (a,b),(c,d) in zip(full,retained)):raise ValueError('Necessary native contraction escaped original label')
        for j in (*range(3),*range(6,15),16,17):
            if retained[j]!=full[j]:raise ValueError('An unproved nuisance coordinate was changed')
        retained=tuple(retained)
        cells.append(dict(id=cid,native_key=native_key,phase=phase,signed_row_index=i,
            angle_width_product_grid_units=int(scores[i]),native_speed_width=F(1,400),native_phase_width=F(9,2),
            amplitude_integer_bounds=tuple((int(lows[i,j]),int(highs[i,j])) for j in range(3)),
            absolute_angle_degree_indices=tuple((int(lower[i,j]),int(upper[i,j])) for j in range(3)),
            beam_y_lower_eighth_degrees=eighth,full_original_native_cell=full,exact_native_cell=retained,
            box=tuple(outward(p) for p in retained)))
    final_key,_=context()
    if final_key!=key:raise ValueError('A proof dependency changed during native selection')
    result=dict(schema='verified_signed_amplitude_native_selection.v1',count=count,cells=cells,
        selection_rule='smallest exact product of three necessary angle-index widths; ties ordered native key then phase',
        completed_signed_receipt_sha256=SIGNED_SHA,angle_grid_sha256=ANGLE_SHA,zero_face_receipt_sha256=ZERO_SHA,
        source_hashes=deepcopy(ctx['sources']),artifact_hashes=deepcopy(ctx['artifacts']),dependency_binding=key,
        input_surviving_labels=len(state),unselected_labels_retained=len(state)-count,
        original_native_unknowns=18,physical_prism_order_preserved=True,all_other_nuisance_priors_unchanged=True,
        amplitude_and_beam_changes_are_proved_necessary_outer_bounds=True,
        full_closed_speed_and_phase_labels_retained=True,unknown_angles_are_continuous=True,
        candidate_used_for_selection=False,generating_truth_read=False,selected_cells_are_not_compatibility_witnesses=True,
        no_new_exclusions_from_selection=True,global_recovery_proved=False)
    _CACHE[cache_key]=deepcopy(result);return deepcopy(result)

def verify_selection(selection):
    if not isinstance(selection,dict):raise ValueError('Selection object required')
    rebuilt=build_selection(selection.get('count'))
    if digest(selection)!=digest(rebuilt):raise ValueError('Native selection differs from complete proof reconstruction')
    return dict(status='VERIFIED_NECESSARY_NATIVE_SELECTION',count=rebuilt['count'],dependency_binding=rebuilt['dependency_binding'],
        completed_signed_receipt_sha256=SIGNED_SHA,full_original_scope_preserved=True,all_unselected_labels_retained=True,global_recovery_proved=False)

def request_text(selection,count=None):
    cells=selection['cells'] if count is None else selection['cells'][:count]
    if not cells:raise ValueError('No requested native cells')
    return 'RISLEY_IBEX_FRONTIER_V1 '+str(selection['count']+1)+' '+str(len(cells))+'\n'+''.join(str(c['id'])+' '+' '.join(float(v).hex() for p in c['box'] for v in p)+'\n' for c in cells)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=HERE/'signed_native512');a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    selected=build_selection(512);validation=verify_selection(selected);a.output.mkdir(parents=True)
    (a.output/'selection.json').write_text(json.dumps(selected,default=encode,indent=2)+'\n')
    (a.output/'requests512.tsv').write_text(request_text(selected),encoding='utf8',newline='\n')
    (a.output/'requests64.tsv').write_text(request_text(selected,64),encoding='utf8',newline='\n')
    (a.output/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(dict(status=validation['status'],cells=512,selected_unique_native_keys=len({c['native_key'] for c in selected['cells']}),
        beam_lower_min=min(c['beam_y_lower_eighth_degrees'] for c in selected['cells'])/8,
        selection_sha256=sha(a.output/'selection.json'),source_sha256=sha(Path(__file__)),global_recovery_proved=False)),flush=True)

if __name__=='__main__':main()
