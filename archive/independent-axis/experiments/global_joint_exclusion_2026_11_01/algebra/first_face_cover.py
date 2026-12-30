"""Complete-or-explicitly-partial exact cover for the first-face kernel."""
from pathlib import Path
from fractions import Fraction as F
from math import prod
import argparse,json,hashlib,time
import first_face_monotonicity as kernel
from native_direction_caps import digest,ROOT,plain


def sources():
    names=(Path(__file__),Path(kernel.__file__),Path(kernel.__file__).with_name('last_face_monotonicity.py'))
    result=kernel.direction(bits=96)['source_hashes']
    result.update({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in names})
    return result


def build(*,bits=96,node_limit=131071):
    root=kernel.domain(bits);stack=[('',root)];rows=[];start=time.perf_counter()
    while stack and len(rows)<node_limit:
        path,cell=stack.pop();bound=kernel.enclosure(cell,bits)
        if bound['kind']!='unresolved':rows.append(dict(path=path,**bound));continue
        j=max(range(7),key=lambda i:(cell[i][1]-cell[i][0])/(root[i][1]-root[i][0]))
        mid=(cell[j][0]+cell[j][1])/2;left,right=list(cell),list(cell)
        left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        rows.append(dict(path=path,kind='split',dimension=j,midpoint=mid))
        stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
        if len(rows)%10000==0:print(json.dumps(dict(processed=len(rows),pending=len(stack),seconds=time.perf_counter()-start)),flush=True)
    result=dict(schema='first_face_scaled_derivative_cover.v1',bits=bits,source_hashes=sources(),
        original_prior=kernel.direction(bits=bits)['original_prior'],domain=root,rows=rows,
        first_face_monotonicity_proved=not stack,all_face_monotonicity_proved=False,
        global_recovery_proved=False,seconds=time.perf_counter()-start)
    result['partition']=audit(result,arithmetic=False)
    result['status']='COMPLETE_FIRST_FACE_PROOF' if not stack else 'PARTIAL_DERIVATIVE_COVER'
    return result


def audit(report,*,arithmetic=True):
    if report['source_hashes']!=sources():raise ValueError('Changed first-face proof source')
    bits=report['bits'];root=tuple(tuple(map(F,p)) for p in report['domain'])
    if root!=kernel.domain(bits):raise ValueError('Changed first-face prior domain')
    if tuple(tuple(map(F,p)) for p in report['original_prior'])!=kernel.direction(bits=bits)['original_prior']:
        raise ValueError('Changed original native prior')
    pending={'':root};counts=dict(positive_derivative=0,nonphysical=0,split=0);positive_min=None;closed=F(0)
    for row in report['rows']:
        path=row['path']
        if path not in pending:raise ValueError('Missing, repeated or retired parent')
        cell=pending.pop(path);kind=row['kind']
        if kind=='split':
            j=row['dimension'];mid=F(row['midpoint'])
            if type(j) is not int or not 0<=j<7 or not cell[j][0]<mid<cell[j][1]:raise ValueError('Invalid closed split')
            left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
            pending[path+'0']=tuple(left);pending[path+'1']=tuple(right)
        else:
            if kind not in ('positive_derivative','nonphysical'):raise ValueError('Unproved leaf')
            claimed={k:v for k,v in row.items() if k!='path'}
            if arithmetic and digest(claimed)!=digest(kernel.enclosure(cell,bits)):raise ValueError('Leaf arithmetic did not replay')
            if kind=='positive_derivative':
                lower=F(row['scaled_derivative_lower'])
                if lower<=0:raise ValueError('Nonpositive derivative accepted')
                positive_min=lower if positive_min is None else min(positive_min,lower)
            closed+=prod(b-a for a,b in cell)
        counts[kind]+=1
    total=prod(b-a for a,b in root);remaining=sum((prod(b-a for a,b in cell) for cell in pending.values()),F(0))
    if closed+remaining!=total:raise ValueError('Incomplete partition accounting')
    if report['first_face_monotonicity_proved']!=(not pending):raise ValueError('False proof completion')
    return dict(counts=counts,pending_cells=len(pending),remaining_domain_volume_fraction=remaining/total,
        minimum_positive_leaf_lower=positive_min,complete=not pending)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--nodes',type=int,default=131071);ap.add_argument('--bits',type=int,default=96)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    report=build(bits=args.bits,node_limit=args.nodes)
    args.output.write_text(json.dumps(plain(report),separators=(',',':'))+'\n')
    print(json.dumps(plain({k:v for k,v in report.items() if k not in ('rows','source_hashes','original_prior','domain')})),flush=True)


if __name__=='__main__':main()
