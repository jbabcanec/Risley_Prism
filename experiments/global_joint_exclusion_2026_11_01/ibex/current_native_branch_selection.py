"""Revisit current surviving native labels with bounded complete-tree search.

Start only from completed necessary native contractions, then intersect with
the new proved amplitude-angle bounds. Every unselected label remains in
the global complement. No fitted parameters or generating truth are read.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import risley_lattice.validated_arithmetic
import current_second_lower_context as current
import signed_native_selection as geometry
import native_amplitude_angles_v2 as angles
from linear_dual import digest
from check_sampled_sign_cones import decode,encode
import numpy as np

HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
_CACHE={}


def build(count=64):
    if type(count) is not int or not 1<=count<=506:raise ValueError('Bounded current native cohort required')
    ctx=current.context();grid_path=BASE/'algebra/native_amplitude_angle_grid_v2.json'
    if current.completed.sha(grid_path)!='d4d9e03d9608f4a5356e1d803505fbe00c2276b4bff758393d3e0d6e957c0a4f':raise ValueError('Changed completed angle grid')
    bindings=dict(ctx['bindings'])
    for path in (Path(__file__),Path(geometry.__file__),Path(angles.__file__),grid_path):bindings[str(path.relative_to(ROOT))]=current.completed.sha(path)
    key=digest((bindings,count))
    if key in _CACHE:
        current.completed.check(bindings);return deepcopy(_CACHE[key])
    grid=json.loads(grid_path.read_text())
    if not angles.verify(grid):raise ValueError('Native angle grid proof failed')
    states=ctx['states'];codes=ctx['codes'];chosen=[]
    for row in sorted(ctx['native']['retained_selected_boxes'],key=lambda r:r['id']):
        native_key,phase=row['native_key'],row['phase'];code=native_key*512+phase;at=int(np.searchsorted(codes,code))
        if at==len(codes) or int(codes[at])!=code:continue
        # This previously checked whole label is deliberately not selected;
        # skipping work does not itself remove it from the global cover.
        if (native_key,phase)==(56083035320,417):continue
        state=states[at];full,categories=geometry.native_cell(native_key,phase)
        contracted=tuple(tuple(F(float.fromhex(v)) for v in p) for p in row['box_hex'])
        exact=[(max(a,c),min(b,d)) for (a,b),(c,d) in zip(full,contracted)]
        lows=np.asarray([state['a'+str(j)] for j in range(3)],dtype=np.int64);highs=np.asarray([state['b'+str(j)] for j in range(3)],dtype=np.int64)
        lower,upper=angles.degree_indices(lows,highs,grid)
        for j,category in enumerate(categories):
            a,b=F(int(lower[j]),128),F(int(upper[j]),128)
            if category<700:a,b=-b,-a
            oldlo,oldhi=exact[3+j];exact[3+j]=(max(a,oldlo),min(b,oldhi))
        if any(a>b for a,b in exact):raise ValueError('Empty necessary intersection requires separate proof')
        chosen.append(dict(id=row['id'],native_key=native_key,phase=phase,full_original_native_cell=full,
            completed_native_necessary_box=contracted,exact_native_cell=tuple(exact),box=tuple(geometry.outward(p) for p in exact),
            current_amplitude_integer_bounds=tuple((int(lows[j]),int(highs[j])) for j in range(3))))
        if len(chosen)==count:break
    if len(chosen)!=count:raise ValueError('Not enough current retained native controls')
    current.completed.check(bindings)
    proof=dict(schema='current_lower1_native_branch_selection.v1',count=count,cells=chosen,dependency_binding=digest(bindings),
        input_and_source_hashes=bindings,current_signed_receipt_sha256=current.SCAN_SHA,completed_native_receipt_sha256=current.NATIVE_SHA,
        original_native_unknowns=18,only_proved_necessary_restrictions_composed=True,all_unselected_labels_retained=True,
        candidate_read=False,generating_truth_read=False,global_recovery_proved=False)
    _CACHE[key]=deepcopy(proof);return deepcopy(proof)


def verify(proof):return digest(build(proof['count']))==digest(proof)


def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=64);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    proof=build(a.count);assert verify(proof);a.output.mkdir(parents=True)
    (a.output/'selection.json').write_text(json.dumps(proof,default=encode,indent=2)+'\n')
    for cell in proof['cells']:
        text='RISLEY_IBEX_FRONTIER_V1 513 1\n'+str(cell['id'])+' '+' '.join(float(v).hex() for p in cell['box'] for v in p)+'\n'
        (a.output/f"cell_{cell['id']}.tsv").write_text(text,encoding='utf8',newline='\n')
    print(json.dumps(dict(count=len(proof['cells']),selection_sha256=current.completed.sha(a.output/'selection.json'),global_recovery_proved=False)),flush=True)


if __name__=='__main__':main()
