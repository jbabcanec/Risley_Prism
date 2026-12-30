"""Complete exact covers for quantitative second/third output partial lowers."""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import argparse,hashlib,json,time
import first_partial_lower_scaled10_v2 as kernel
from native_direction_caps import ROOT,HERE,plain,digest


def cell(value):return tuple(tuple(map(F,p)) for p in value)


def basis(record,face,bits,target):
    base=kernel.foundations(record,face,bits=bits,target=F(target))
    base['schema']='recorded_first_Qbar2_Q0_scaled_H_scalar_partial_lower10.v2'
    base['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    base['foundation_binding']=digest(base)
    return base


def audit(cert,*,arithmetic=True):
    root=cell(cert['auxiliary_domain']);pending={'':root};bounded=invalid=0;volume=F(0);smallest=None
    R=F(cert['output_strip_abs_upper']);target=F(cert['uniform_partial_lower'])
    for row in cert['rows']:
        path=row['path']
        if path not in pending:raise ValueError('Missing or repeated parent')
        box=pending.pop(path)
        if cell(row['cell'])!=box:raise ValueError('Changed lower-bound box')
        if row['kind']=='split':
            j=row['dimension'];mid=F(row['midpoint'])
            if type(j) is not int or not 0<=j<len(root) or not box[j][0]<mid<box[j][1]:raise ValueError('Invalid split')
            left,right=list(box),list(box);left[j]=(box[j][0],mid);right[j]=(mid,box[j][1])
            pending[path+'0']=tuple(left);pending[path+'1']=tuple(right);continue
        if row['kind'] not in ('bounded','nonphysical','output_strip_impossible'):raise ValueError('Unknown lower-bound leaf')
        if arithmetic:
            fresh=kernel.enclosure(box,cert['face_index'],R,bits=cert['bits'])
            if digest(fresh)!=digest({k:v for k,v in row.items() if k not in ('path','cell')}):raise ValueError('Changed lower-bound arithmetic')
        if row['kind']=='bounded':
            value=F(row['partial_lower'])
            if value<target:raise ValueError('Lower-bound leaf does not close')
            bounded+=1;smallest=value if smallest is None else min(smallest,value)
        else:invalid+=1
        volume+=prod(b-a for a,b in box)
    reported={r['path']:cell(r['cell']) for r in cert['pending']}
    if len(reported)!=len(cert['pending']) or reported!=pending:raise ValueError('Missing unresolved region')
    total=prod(b-a for a,b in root)
    if volume+sum((prod(b-a for a,b in c) for c in pending.values()),F(0))!=total:raise ValueError('Lower cover volume gap')
    counts=dict(visited_nodes=len(cert['rows']),bounded_leaves=bounded,impossible_leaves=invalid,pending_cells=len(pending),
        complete=not pending,closed_auxiliary_fraction=volume/total,smallest_leaf_lower=smallest)
    for k,v in counts.items():
        if digest(cert[k])!=digest(v):raise ValueError('Changed lower counter: '+k)
    return counts


def derive(record,face,target,*,bits=96,nodes=65535,seconds=55,resume=None):
    base=basis(record,face,bits,target);root=base['auxiliary_domain'];R=base['output_strip_abs_upper'];target=F(target)
    if resume is None:rows=[];stack=[('',root)]
    else:
        if any(digest(resume[k])!=digest(v) for k,v in base.items()):raise ValueError('Changed lower checkpoint scope')
        audit(resume,arithmetic=False);rows=list(resume['rows']);stack=[(r['path'],cell(r['cell'])) for r in resume['pending']]
    start=time.perf_counter();added=0;weights=(1,1,3,3,F(1,4),F(1,2),1)
    while stack and added<nodes and time.perf_counter()-start<seconds:
        path,box=stack.pop();value=kernel.enclosure(box,face,R,bits=bits);added+=1
        if value['kind']!='bounded' or value['partial_lower']>=target:
            rows.append(dict(path=path,cell=box,**value));continue
        j=max(range(len(root)),key=lambda i:weights[i]*(box[i][1]-box[i][0])/(root[i][1]-root[i][0]))
        mid=sum(box[j])/2;left,right=list(box),list(box);left[j]=(box[j][0],mid);right[j]=(mid,box[j][1])
        rows.append(dict(path=path,cell=box,kind='split',dimension=j,midpoint=mid));stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    leaves=[r for r in rows if r['kind']!='split'];bounded=[r for r in leaves if r['kind']=='bounded'];total=prod(b-a for a,b in root)
    result=dict(base,rows=rows,pending=[dict(path=p,cell=c) for p,c in stack],visited_nodes=len(rows),bounded_leaves=len(bounded),
        impossible_leaves=len(leaves)-len(bounded),pending_cells=len(stack),complete=not stack,
        closed_auxiliary_fraction=sum((prod(b-a for a,b in cell(r['cell'])) for r in leaves),F(0))/total,
        smallest_leaf_lower=min((F(r['partial_lower']) for r in bounded),default=None),new_nodes=added,build_seconds=time.perf_counter()-start,
        status='COMPLETE_POINTWISE_PARTIAL_LOWER' if not stack else 'PARTIAL_LOWER_CHECKPOINT',uniform_partial_bound_proved=False,
        every_terminal_leaf_arithmetic_replayed=False,all_physical_scalar_states_in_output_strip=True,global_recovery_proved=False)
    audit(result,arithmetic=False)
    if not stack:
        started=time.perf_counter();audit(result,arithmetic=True)
        result.update(uniform_partial_bound_proved=True,every_terminal_leaf_arithmetic_replayed=True,arithmetic_replay_seconds=time.perf_counter()-started)
    return result


def verify(record,cert):
    try:
        if cert['complete'] is not True or cert['pending_cells']!=0 or cert['pending']:return False
        if cert['status']!='COMPLETE_POINTWISE_PARTIAL_LOWER' or cert['uniform_partial_bound_proved'] is not True or cert['every_terminal_leaf_arithmetic_replayed'] is not True:return False
        if cert['all_physical_scalar_states_in_output_strip'] is not True or cert['global_recovery_proved'] is not False:return False
        base=basis(record,cert['face_index'],cert['bits'],F(cert['uniform_partial_lower']))
        if any(digest(cert[k])!=digest(v) for k,v in base.items()):return False
        for name,h in base['source_hashes'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:return False
        audit(cert,arithmetic=True);return True
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--face',type=int,choices=(0,),required=True);ap.add_argument('--lower',type=F,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seconds',type=float,default=55);ap.add_argument('--nodes',type=int,default=65535);ap.add_argument('--resume',type=Path);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    result=derive(record,a.face,a.lower,nodes=a.nodes,seconds=a.seconds,resume=json.loads(a.resume.read_text()) if a.resume else None)
    a.output.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps({k:plain(result[k]) for k in ('status','visited_nodes','bounded_leaves','impossible_leaves','pending_cells','closed_auxiliary_fraction','build_seconds','uniform_partial_bound_proved')}),flush=True)
