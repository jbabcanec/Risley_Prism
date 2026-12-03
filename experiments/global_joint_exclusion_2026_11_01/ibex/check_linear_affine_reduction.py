"""Exact substitution controls, including essential point-output equalities."""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import json,time
import linear_affine_reduction as reduced
import linear_probe as lp
from linear_relaxation_primitives import plain


def main():
    start=time.perf_counter()
    operators=[['-',2,0,1],['+',3,0,1],['*',5,3,4],['*',6,5,5],['copy',7,0,-1]]
    bounds=[(-1,1),(-1,1),(0,0),(-2,2),(2,2),(-4,4),(0,16),(-1,1)]
    rows,b,proof=reduced.construct(operators,bounds);expr,kept,_,_=reduced.representations(operators,bounds)
    checked=0
    for k in range(-20,21):
        x=F(k,20);values=[x,x,F(0),2*x,F(2),4*x,16*x*x,x];free=[values[j] for j in kept]
        for j,(terms,offset) in expr.items():assert offset+sum(c*values[i] for i,c in terms.items())==values[j]
        for row in rows:assert sum(c*free[j] for j,c in row['coefficients'])<=row['rhs']
        checked+=1
    assert len(b)<len(bounds) and reduced.verify(operators,bounds,rows,b,proof)
    corrupt=deepcopy(rows);corrupt[0]['rhs']+=1;assert not reduced.verify(operators,bounds,corrupt,b,proof)
    # The fixed result is not a disposable constant: x-y=0 is impossible on
    # these separated input intervals. It must survive affine reduction.
    bad_bounds=[(1,2),(-2,-1),(0,0)]
    contradiction,bb,pp=reduced.construct([['-',2,0,1]],bad_bounds)
    report=lp.search(contradiction,bb,2)
    assert report['exact_dual']['infeasibility_proved'] and lp.dual.verify(contradiction,bb,report['exact_dual'])
    # Arbitrary rational affine constants, cancellation, and support-limit
    # fallback all retain the same actual graph values.
    more=[(F(-1),F(1)),(F(1,3),F(1,3)),(F(-1,3),F(1,3)),(F(-4,3),F(4,3))]
    ops=[['*',2,0,1],['+',3,0,2]]
    rr,rb,rp=reduced.construct(ops,more,max_terms=1)
    for k in range(-13,14):
        x=F(k,13);values=[x,F(1,3),x/3,4*x/3];free=[values[j] for j in rp['retained_original_indices']]
        assert all(sum(c*free[j] for j,c in row['coefficients'])<=row['rhs'] for row in rr)
    result=dict(status='PASS',exact_graph_points=checked+27,original_variables=len(bounds),reduced_variables=len(b),
        point_output_infeasibility_preserved=True,positive_exact_dual_margin=str(report['exact_dual']['exact_margin']),
        mutated_row_rejected=True,source_sha256=lp.sha(Path(reduced.__file__)),controls_source_sha256=lp.sha(Path(__file__)),
        seconds=time.perf_counter()-start,global_recovery_proved=False)
    out=Path(__file__).with_suffix('.json')
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
