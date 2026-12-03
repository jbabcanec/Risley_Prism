"""Independent pending subtrees proposed in parallel; full checker unchanged.

Workers receive disjoint closed pending cells. Their output never carries a
theorem flag. The parent reassembles the exact partition, and completion
still requires a fresh replay of every old and new terminal leaf.
"""
from pathlib import Path
from fractions import Fraction as F
from math import prod
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,time,hashlib,os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import first_partial_lower_scaled10_certificate as gate
from native_direction_caps import ROOT,HERE,plain,digest


def refine(arguments):
    stack,root,R,bits,seconds=arguments;rows=[];start=time.perf_counter();weights=(1,1,3,3,F(1,4),F(1,2),1);deferred=[]
    while stack and time.perf_counter()-start<seconds:
        path,box=stack.pop();value=gate.kernel.enclosure(box,0,R,bits=bits)
        if value['kind']!='bounded' or value['partial_lower']>=10:
            rows.append(dict(path=path,cell=box,**value));continue
        if len(path)>=240:deferred.append((path,box));continue
        j=max(range(7),key=lambda k:weights[k]*(box[k][1]-box[k][0])/(root[k][1]-root[k][0]))
        mid=sum(box[j])/2;left,right=list(box),list(box);left[j]=(box[j][0],mid);right[j]=(mid,box[j][1])
        rows.append(dict(path=path,cell=box,kind='split',dimension=j,midpoint=mid));stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    return rows,stack+deferred,time.perf_counter()-start


def replay_leaf_batch(arguments):
    leaves,R,bits=arguments
    for row in leaves:
        fresh=gate.kernel.enclosure(gate.cell(row['cell']),0,R,bits=bits)
        expected={k:v for k,v in row.items() if k not in ('path','cell')}
        if digest(fresh)!=digest(expected):raise ValueError('Fresh terminal leaf arithmetic changed')
    return len(leaves)


def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=40);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if a.output.exists() or a.output.with_suffix('.proposal.json').exists():raise FileExistsError(a.output)
    if not 1<=a.workers<=3 or not 0<a.seconds<=50:raise ValueError('Bounded local parallel producer required')
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());seed=json.loads(a.resume.read_text())
    base=gate.basis(record,0,seed['bits'],F(10))
    if any(digest(seed[k])!=digest(v) for k,v in base.items()):raise ValueError('Different resumed domain/source')
    gate.audit(seed,arithmetic=False);root=gate.cell(base['auxiliary_domain']);R=F(base['output_strip_abs_upper'])
    pending=[(r['path'],gate.cell(r['cell'])) for r in seed['pending']]
    pending.sort(key=lambda r:prod(b-a for a,b in r[1]),reverse=True);groups=[[] for _ in range(a.workers)]
    for i,item in enumerate(pending):groups[i%a.workers].append(item)
    for group in groups:group.reverse()
    rows=list(seed['rows']);remaining=[];started=time.perf_counter();workers=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(refine,(group,root,R,seed['bits'],a.seconds)) for group in groups]
        for f in as_completed(futures):
            extra,left,seconds=f.result();rows.extend(extra);remaining.extend(left);workers.append(dict(new_nodes=len(extra),pending=len(left),seconds=seconds))
    leaves=[r for r in rows if r['kind']!='split'];bounded=[r for r in leaves if r['kind']=='bounded'];total=prod(b-a for a,b in root)
    result=dict(base,rows=rows,pending=[dict(path=p,cell=b) for p,b in remaining],visited_nodes=len(rows),bounded_leaves=len(bounded),
        impossible_leaves=len(leaves)-len(bounded),pending_cells=len(remaining),complete=not remaining,
        closed_auxiliary_fraction=sum((prod(b-a for a,b in gate.cell(r['cell'])) for r in leaves),F(0))/total,
        smallest_leaf_lower=min((F(r['partial_lower']) for r in bounded),default=None),
        status='COMPLETE_POINTWISE_PARTIAL_LOWER' if not remaining else 'PARTIAL_LOWER_CHECKPOINT',
        uniform_partial_bound_proved=False,every_terminal_leaf_arithmetic_replayed=False,
        all_physical_scalar_states_in_output_strip=True,global_recovery_proved=False,workers=workers,
        build_seconds=time.perf_counter()-started,resume_sha256=hashlib.sha256(a.resume.read_bytes()).hexdigest(),
        producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    gate.audit(result,arithmetic=False)
    if not remaining:
        a.output.with_suffix('.proposal.json').write_text(json.dumps(plain(result),separators=(",",":"))+'\n')
        print(json.dumps(dict(stage='fresh_complete_leaf_replay',terminal_leaves=len(leaves))),flush=True)
        started=time.perf_counter();replayed=0
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            tasks=[pool.submit(replay_leaf_batch,(leaves[j:j+2048],R,seed['bits'])) for j in range(0,len(leaves),2048)]
            for future in as_completed(tasks):
                replayed+=future.result()
                if replayed%16384==0 or replayed==len(leaves):print(json.dumps(dict(fresh_terminal_leaves_replayed=replayed,total=len(leaves))),flush=True)
        if replayed!=len(leaves):raise ValueError('Incomplete fresh terminal replay')
        gate.audit(result,arithmetic=False)
        result.update(uniform_partial_bound_proved=True,every_terminal_leaf_arithmetic_replayed=True,arithmetic_replay_seconds=time.perf_counter()-started)
    a.output.write_text(json.dumps(plain(result),separators=(",",":"))+'\n')
    print(json.dumps({k:plain(result[k]) for k in ('status','visited_nodes','pending_cells','closed_auxiliary_fraction','uniform_partial_bound_proved','build_seconds')}),flush=True)


if __name__=='__main__':main()
