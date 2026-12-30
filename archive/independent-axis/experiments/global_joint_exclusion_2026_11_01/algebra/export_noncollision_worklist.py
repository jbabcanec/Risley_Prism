"""Exact complete worklist of the phase remainder outside collision tubes.

Selection reads only the certified-grid labels and the explicit collision
predicate. The numerical candidate is not read. The rest of the parent's
phase cover must be retained separately; this is not a global certificate.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT))
from risley_lattice.exact_prior import export_prior
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__=='__main__':
    summary_path=HERE.parent/'ibex/global_magnitude/phase_full.json';summary=json.loads(summary_path.read_text())
    keys_path=summary_path.with_suffix('.remaining.bin');key_hash=sha(keys_path)
    if summary['output_hashes'][str(keys_path.relative_to(ROOT)).replace('\\','/')]!=key_hash:raise ValueError('Changed complete phase remainder')
    raw=np.fromfile(keys_path,dtype='<u4').reshape(-1,2)
    if len(raw)!=summary['result']['remaining_native_cells'] or summary['result']['processed_rows']!=22750:raise ValueError('Different phase scope')
    prior=tuple(tuple(F(*v) for v in r['native_interval']) for r in export_prior()['coordinates'])
    cells=[];selected=[];labels=set()
    for packed,mask in raw:
        key=int(packed);mask=int(mask);ids=(key//1400**2,(key//1400)%1400,key%1400);bins=tuple(i%700 for i in ids)
        zero=any(b in (349,350) for b in bins)
        near=any(abs(bins[i]-bins[j])<=2 or abs(bins[i]+bins[j]-699)<=2 for i,j in ((0,1),(1,2),(0,2)))
        if zero or near:continue
        selected.append(key)
        for phase in range(8):
            if not mask&(1<<phase):continue
            label=key*8+phase
            if label in labels:raise ValueError('Repeated selected phase label')
            labels.add(label);box=list(prior)
            for j in range(3):
                box[j]=(F(bins[j]-350,100),F(bins[j]-349,100))
                box[3+j]=(F(0),F(18)) if ids[j]>=700 else (-F(18),F(0))
                box[6+j]=(F(0),F(18)) if phase&(1<<j) else (-F(18),F(0))
            if any(not a<=c<=d<=b for (a,b),(c,d) in zip(prior,box)):raise ValueError('Native worklist leaves prior')
            cells.append(dict(id=len(cells),parent_packed_key=key,parent_phase_label=phase,unique_parent_label=label,
                native_box=[[str(a),str(b)] for a,b in box]))
    result=dict(schema='exact_noncollision_native_worklist.v1',parent_summary_sha256=sha(summary_path),parent_survivor_sha256=key_hash,
        parent_proof_status_when_exported=summary['proof_status'],parent_exclusion_receipt_must_be_checked_by_consumer=True,
        original_prior=[[str(a),str(b)] for a,b in prior],original_native_coordinate_count=18,
        selection_predicate='Every retained .01 speed box disjoint from Ni=0 and from all |Ni-Nj|<=.01 and |Ni+Nj|<=.01',
        selected_native_grid_cells=len(selected),selected_native_phase_cells=len(cells),cells=cells,
        all_unselected_parent_cells_retained_separately=True,no_fitted_local_prior=True,candidate_or_truth_read=False,
        source_sha256=sha(__file__),exact_prior_source_sha256=sha(ROOT/'risley_lattice/exact_prior.py'),
        independent_component_diagnostic_not_used_for_selection=True,global_recovery_proved=False)
    if sha(keys_path)!=key_hash:raise ValueError('Parent changed during worklist export')
    out=HERE/'phase_full_noncollision_native_worklist.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('cells','original_prior')}),flush=True)
