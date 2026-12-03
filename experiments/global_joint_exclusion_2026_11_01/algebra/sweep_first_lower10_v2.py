"""Close the pending cover before descending into difficult subtrees.

Every selected pending box is evaluated once. Optional bisection is one
level only; all unselected and unresolved regions remain explicit. This
keeps a difficult first root from starving immediately closable siblings.
"""
from pathlib import Path
from fractions import Fraction as F
from math import prod
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,time,hashlib,os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import first_partial_lower_scaled10_v2_certificate as gate
import first_partial_lower_scaled10_certificate as previous
from native_direction_caps import ROOT,plain,digest


def evaluate(arguments):
    pending,root,R,bits,split=arguments;rows=[];remaining=[];weights=(1,1,3,3,F(1,4),F(1,2),1)
    for path,box in pending:
        cells=[(path,box)]
        if split and len(path)<240:
            j=max(range(7),key=lambda k:weights[k]*(box[k][1]-box[k][0])/(root[k][1]-root[k][0]))
            mid=sum(box[j])/2;left,right=list(box),list(box);left[j]=(box[j][0],mid);right[j]=(mid,box[j][1])
            rows.append(dict(path=path,cell=box,kind='split',dimension=j,midpoint=mid))
            cells=[(path+'0',tuple(left)),(path+'1',tuple(right))]
        for child_path,child_box in cells:
            value=gate.kernel.enclosure(child_box,0,R,bits=bits)
            if value['kind']!='bounded' or value['partial_lower']>=10:
                rows.append(dict(path=child_path,cell=child_box,**value))
            else:remaining.append((child_path,child_box))
    return rows,remaining,len(pending)


def fresh(arguments):
    leaves,R,bits=arguments
    for row in leaves:
        actual=gate.kernel.enclosure(gate.cell(row['cell']),0,R,bits=bits)
        if digest(actual)!=digest({k:v for k,v in row.items() if k not in ('path','cell')}):raise ValueError('Fresh completed leaf arithmetic differs')
    return len(leaves)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=3);ap.add_argument('--max-cells',type=int,default=60000);ap.add_argument('--bisect',action='store_true');a=ap.parse_args()
    if a.output.exists() or a.output.with_suffix('.proposal.json').exists():raise FileExistsError(a.output)
    if not 1<=a.workers<=3 or not 1<=a.max_cells<=60000:raise ValueError('Bounded breadth pass required')
    started=time.perf_counter();record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    seed=json.loads(a.resume.read_text());base=gate.basis(record,0,seed['bits'],F(10))
    old=seed['schema']=='recorded_first_Qbar2_Q0_scaled_H_scalar_partial_lower10.v1'
    expected=previous.basis(record,0,seed['bits'],F(10)) if old else base
    if any(digest(seed[k])!=digest(v) for k,v in expected.items()):raise ValueError('Changed pending cover native foundation')
    (previous if old else gate).audit(seed,arithmetic=False)
    root=gate.cell(base['auxiliary_domain']);R=F(base['output_strip_abs_upper']);pending=[(r['path'],gate.cell(r['cell'])) for r in seed['pending']]
    pending.sort(key=lambda p:prod(b-a for a,b in p[1]),reverse=True)
    selected=pending[:a.max_cells];remaining=pending[a.max_cells:];rows=list(seed['rows']);finished=0;new_closed=0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(evaluate,(selected[i:i+512],root,R,seed['bits'],a.bisect)) for i in range(0,len(selected),512)]
        for future in as_completed(jobs):
            extra,left,count=future.result();rows.extend(extra);remaining.extend(left);finished+=count
            new_closed+=sum(r['kind']!='split' for r in extra)
            if finished%4096==0 or finished==len(selected):print(json.dumps(dict(evaluated=finished,selected=len(selected),newly_closed=new_closed)),flush=True)
    leaves=[r for r in rows if r['kind']!='split'];bounded=[r for r in leaves if r['kind']=='bounded']
    result=dict(base,rows=rows,pending=[dict(path=p,cell=c) for p,c in remaining],visited_nodes=len(rows),bounded_leaves=len(bounded),
        impossible_leaves=len(leaves)-len(bounded),pending_cells=len(remaining),complete=not remaining,
        closed_auxiliary_fraction=sum((prod(b-a for a,b in gate.cell(r['cell'])) for r in leaves),F(0))/prod(b-a for a,b in root),
        smallest_leaf_lower=min((F(r['partial_lower']) for r in bounded),default=None),
        status='COMPLETE_POINTWISE_PARTIAL_LOWER' if not remaining else 'PARTIAL_LOWER_CHECKPOINT',
        uniform_partial_bound_proved=False,every_terminal_leaf_arithmetic_replayed=False,
        all_physical_scalar_states_in_output_strip=True,global_recovery_proved=False,
        pending_roots_evaluated_once=len(selected),newly_closed_regions=new_closed,one_level_bisection=a.bisect,
        resume_sha256=hashlib.sha256(a.resume.read_bytes()).hexdigest(),producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        build_seconds=time.perf_counter()-started)
    gate.audit(result,arithmetic=False)
    if not remaining:
        a.output.with_suffix('.proposal.json').write_text(json.dumps(plain(result),separators=(',',':'))+'\n')
        replayed=0;start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            jobs=[pool.submit(fresh,(leaves[i:i+1024],R,seed['bits'])) for i in range(0,len(leaves),1024)]
            for future in as_completed(jobs):
                replayed+=future.result()
                if replayed%16384==0 or replayed==len(leaves):print(json.dumps(dict(fresh_complete_leaves_replayed=replayed,total=len(leaves))),flush=True)
        if replayed!=len(leaves):raise ValueError('Fresh complete replay has a gap')
        result.update(uniform_partial_bound_proved=True,every_terminal_leaf_arithmetic_replayed=True,arithmetic_replay_seconds=time.perf_counter()-start)
    a.output.write_text(json.dumps(plain(result),separators=(',',':'))+'\n')
    print(json.dumps({k:plain(result[k]) for k in ('status','visited_nodes','pending_cells','closed_auxiliary_fraction','newly_closed_regions','uniform_partial_bound_proved','build_seconds')}),flush=True)


if __name__=='__main__':main()
