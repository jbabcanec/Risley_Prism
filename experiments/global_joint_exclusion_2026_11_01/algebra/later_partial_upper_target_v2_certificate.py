"""Generic-target, complete-only adapter for the versioned later-v5 enclosure.

This isolated version adds a rational target parameter. It retains the exact
original native prior and the generic scalar output strip, and delegates the
closed-tree and every-leaf arithmetic replay to the frozen audited v4 checker.
A partial checkpoint is never accepted as a derivative-bound certificate.
"""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import argparse,hashlib,json,time
import later_partial_upper_512_v4_certificate as original
import later_partial_upper_v5 as kernel
from native_direction_caps import ROOT,HERE,plain,digest

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cell(value):return tuple(tuple(map(F,p)) for p in value)

def basis(record,face,bits,target):
    target=F(target)
    if not 0<target<=1024:raise ValueError('Positive rational target at most1024 required')
    if type(face) is not int or face not in (1,2):raise ValueError('Only the second or third face is supported')
    base=kernel.foundations(record,face,bits=bits,target=target)
    expected=((-F(7,2),F(7,2)),)*3+((-F(18),F(18)),)*6+((F(1.3),F(1.8)),)*3+((F(50),F(200)),(F(2),F(15)))+((-F(25),F(25)),)*2+((-F(5),F(5)),)*2
    if base['original_prior']!=expected:raise ValueError('The exact original native box is required')
    base['schema']='recorded_later_scalar_partial_upper_target.v2'
    for p in (Path(__file__),Path(original.__file__)):base['source_hashes'][str(p.relative_to(ROOT))]=sha(p)
    base['foundation_binding']=digest(base)
    return base

def audit(certificate,*,arithmetic=True):
    domain=cell(certificate['auxiliary_domain']);pending={'':domain};bounded=invalid=0;volume=F(0);largest=None
    R=F(certificate['output_strip_abs_upper']);target=F(certificate['uniform_partial_upper'])
    for row in certificate['rows']:
        path=row['path']
        if path not in pending:raise ValueError('Missing/repeated partial-upper parent')
        box=pending.pop(path)
        if cell(row['cell'])!=box:raise ValueError('Changed partial-upper box')
        if row['kind']=='split':
            j=row['dimension'];mid=F(row['midpoint'])
            if type(j) is not int or not 0<=j<len(domain) or not box[j][0]<mid<box[j][1]:raise ValueError('Invalid partial-upper split')
            left,right=list(box),list(box);left[j]=(box[j][0],mid);right[j]=(mid,box[j][1])
            pending[path+'0']=tuple(left);pending[path+'1']=tuple(right);continue
        if row['kind'] not in ('bounded','nonphysical','output_strip_impossible'):raise ValueError('Unknown upper leaf')
        if arithmetic:
            fresh=kernel.enclosure(box,certificate['face_index'],R,bits=certificate['bits'])
            actual={k:v for k,v in row.items() if k not in ('path','cell')}
            if digest(fresh)!=digest(actual):raise ValueError('Partial-upper arithmetic changed')
        if row['kind']=='bounded':
            upper=F(row['partial_upper'])
            if upper>target:raise ValueError('Unclosed upper bound leaf')
            bounded+=1;largest=upper if largest is None else max(largest,upper)
        else:invalid+=1
        volume+=prod(b-a for a,b in box)
    reported={r['path']:cell(r['cell']) for r in certificate['pending']}
    if len(reported)!=len(certificate['pending']) or reported!=pending:raise ValueError('Unresolved upper-bound region changed/dropped')
    total=prod(b-a for a,b in domain)
    if volume+sum((prod(b-a for a,b in p) for p in pending.values()),F(0))!=total:raise ValueError('Partial-upper cover volume gap')
    expected=dict(visited_nodes=len(certificate['rows']),bounded_leaves=bounded,impossible_leaves=invalid,
        pending_cells=len(pending),complete=not pending,closed_auxiliary_fraction=volume/total,largest_leaf_upper=largest)
    for key,value in expected.items():
        if digest(certificate[key])!=digest(value):raise ValueError('Changed partial-upper counter: '+key)
    return expected


def derive(record,*,face_index=2,target=F(384),bits=96,max_nodes=65535,seconds=35):
    if type(max_nodes) is not int or max_nodes<=0 or not 0<seconds<=35:raise ValueError('One bounded run of at most35seconds required')
    base=basis(record,face_index,bits,target);domain=base['auxiliary_domain'];R=base['output_strip_abs_upper'];target=base['uniform_partial_upper']
    rows=[];stack=[('',domain)];deferred=[];start=time.perf_counter();weights=(1,3,3,F(1,2),1) if face_index==1 else (1,3,1)
    while stack and len(rows)<max_nodes and time.perf_counter()-start<seconds:
        path,box=stack.pop();result=kernel.enclosure(box,face_index,R,bits=bits)
        if result['kind']!='bounded' or result['partial_upper']<=target:
            rows.append(dict(path=path,cell=box,**result));continue
        # Scheduling guard only: unresolved precision-boundary cells remain
        # explicitly in the full cover instead of generating unbounded depth.
        if len(path)>=288:
            deferred.append((path,box));continue
        j=max(range(len(domain)),key=lambda i:weights[i]*(box[i][1]-box[i][0])/(domain[i][1]-domain[i][0]))
        mid=sum(box[j])/2;left,right=list(box),list(box);left[j]=(box[j][0],mid);right[j]=(mid,box[j][1])
        rows.append(dict(path=path,cell=box,kind='split',dimension=j,midpoint=mid));stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    stack.extend(deferred)
    leaves=[r for r in rows if r['kind']!='split'];bounded=[r for r in leaves if r['kind']=='bounded'];total=prod(b-a for a,b in domain)
    result=dict(base,rows=rows,pending=[dict(path=p,cell=c) for p,c in stack],visited_nodes=len(rows),
        bounded_leaves=len(bounded),impossible_leaves=len(leaves)-len(bounded),pending_cells=len(stack),complete=not stack,
        closed_auxiliary_fraction=sum((prod(b-a for a,b in cell(r['cell'])) for r in leaves),F(0))/total,
        largest_leaf_upper=max((F(r['partial_upper']) for r in bounded),default=None),new_nodes=len(rows),build_seconds=time.perf_counter()-start,
        status='COMPLETE_POINTWISE_PARTIAL_UPPER' if not stack else 'PARTIAL_UPPER_CHECKPOINT',
        uniform_partial_bound_proved=False,every_terminal_leaf_arithmetic_replayed=False,
        all_physical_scalar_states_in_output_strip=True,partial_nonnegativity_proved_here=False)
    audit(result,arithmetic=False)
    if not stack:
        replay=time.perf_counter();audit(result,arithmetic=True)
        result['uniform_partial_bound_proved']=True;result['every_terminal_leaf_arithmetic_replayed']=True
        result['arithmetic_replay_seconds']=time.perf_counter()-replay
    return result

def verify(record,certificate):
    try:
        if (certificate['complete'] is not True or certificate['pending_cells']!=0 or certificate['pending'] or
            certificate['status']!='COMPLETE_POINTWISE_PARTIAL_UPPER' or certificate['uniform_partial_bound_proved'] is not True or
            certificate['every_terminal_leaf_arithmetic_replayed'] is not True or
            certificate['all_physical_scalar_states_in_output_strip'] is not True or certificate['partial_nonnegativity_proved_here'] is not False):return False
        base=basis(record,certificate['face_index'],certificate['bits'],certificate['uniform_partial_upper'])
        if any(digest(certificate[k])!=digest(v) for k,v in base.items()):return False
        audit(certificate,arithmetic=True);return True
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--face',type=int,choices=(1,2),default=2);p.add_argument('--target',default='384');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=35);p.add_argument('--nodes',type=int,default=65535);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    result=derive(record,face_index=a.face,target=F(a.target),seconds=a.seconds,max_nodes=a.nodes)
    a.output.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps({k:plain(result[k]) for k in ('status','uniform_partial_upper','visited_nodes','bounded_leaves','impossible_leaves','pending_cells','closed_auxiliary_fraction','uniform_partial_bound_proved','global_recovery_proved')}),flush=True)
