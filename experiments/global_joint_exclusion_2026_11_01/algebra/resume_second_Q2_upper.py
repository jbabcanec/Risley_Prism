"""Bounded continuation producer for the unchanged complete-only Q2 checker.

The producer is not trusted: the frozen checker reconstructs the complete
tree and freshly evaluates every terminal cell before a complete result.
"""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import argparse,json,time,hashlib
import second_partial_Q2_upper_certificate as gate
from native_direction_caps import ROOT,HERE,plain,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=35);p.add_argument('--nodes',type=int,default=65535);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not 0<a.seconds<=55 or not 0<a.nodes<=1000000:raise ValueError('Bounded continuation required')
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());prior=json.loads(a.resume.read_text())
    base=gate.basis(record,prior['face_index'],prior['bits'],prior['uniform_partial_upper'])
    if any(digest(prior[k])!=digest(v) for k,v in base.items()):raise ValueError('Changed continuation domain or source')
    gate.audit(prior,arithmetic=False)
    domain=gate.cell(base['auxiliary_domain']);R=F(base['output_strip_abs_upper']);target=F(base['uniform_partial_upper'])
    rows=list(prior['rows']);stack=[(r['path'],gate.cell(r['cell'])) for r in prior['pending']];deferred=[]
    weights=(1,3,3,F(1,2),1);start=time.perf_counter();added=0
    while stack and added<a.nodes and time.perf_counter()-start<a.seconds:
        path,box=stack.pop();value=gate.kernel.enclosure(box,1,R,bits=prior['bits']);added+=1
        if value['kind']!='bounded' or value['partial_upper']<=target:
            rows.append(dict(path=path,cell=box,**value));continue
        if len(path)>=288:deferred.append((path,box));continue
        j=max(range(5),key=lambda i:weights[i]*(box[i][1]-box[i][0])/(domain[i][1]-domain[i][0]))
        mid=sum(box[j])/2;left,right=list(box),list(box);left[j]=(box[j][0],mid);right[j]=(mid,box[j][1])
        rows.append(dict(path=path,cell=box,kind='split',dimension=j,midpoint=mid));stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    stack.extend(deferred);leaves=[r for r in rows if r['kind']!='split'];bounded=[r for r in leaves if r['kind']=='bounded']
    result=dict(base,rows=rows,pending=[dict(path=p,cell=c) for p,c in stack],visited_nodes=len(rows),bounded_leaves=len(bounded),
        impossible_leaves=len(leaves)-len(bounded),pending_cells=len(stack),complete=not stack,
        closed_auxiliary_fraction=sum((prod(b-a for a,b in gate.cell(r['cell'])) for r in leaves),F(0))/prod(b-a for a,b in domain),
        largest_leaf_upper=max((F(r['partial_upper']) for r in bounded),default=None),new_nodes=added,build_seconds=time.perf_counter()-start,
        status='COMPLETE_POINTWISE_PARTIAL_UPPER' if not stack else 'PARTIAL_UPPER_CHECKPOINT',uniform_partial_bound_proved=False,
        every_terminal_leaf_arithmetic_replayed=False,all_physical_scalar_states_in_output_strip=True,partial_nonnegativity_proved_here=False,
        continuation_input_sha256=hashlib.sha256(a.resume.read_bytes()).hexdigest(),producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    gate.audit(result,arithmetic=False)
    if not stack:
        replay=time.perf_counter();gate.audit(result,arithmetic=True)
        result.update(uniform_partial_bound_proved=True,every_terminal_leaf_arithmetic_replayed=True,arithmetic_replay_seconds=time.perf_counter()-replay)
    a.output.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps({k:plain(result[k]) for k in ('status','visited_nodes','pending_cells','closed_auxiliary_fraction','uniform_partial_bound_proved','build_seconds')}),flush=True)


if __name__=='__main__':main()
