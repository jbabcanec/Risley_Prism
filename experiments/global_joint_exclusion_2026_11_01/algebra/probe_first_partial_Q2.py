"""Bounded, source-bound exact first-Qbar2 cover proposal; never a proof gate."""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import argparse,hashlib,json,time
import first_partial_Q2 as kernel
from native_direction_caps import ROOT,HERE,plain,digest

def probe(record,cap=F(384),bits=96,seconds=35,nodes=65535):
    basis=kernel.foundations(record);R=basis['output_radius'];root=kernel.rays.domain(bits)
    basis['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stack=[('',root)];deferred=[];rows=[];start=time.perf_counter()
    weights=(F(1),F(1),F(3),F(3),F(1,4),F(1,2),F(1))
    while stack and len(rows)<nodes and time.perf_counter()-start<seconds:
        path,box=stack.pop();result=kernel.enclosure(box,R,bits=bits,cap=cap)
        if result['kind']=='unresolved':
            if len(path)>=288:
                deferred.append((path,box));continue
            j=max(range(7),key=lambda i:weights[i]*(box[i][1]-box[i][0])/(root[i][1]-root[i][0]))
            mid=sum(box[j])/2;left,right=list(box),list(box);left[j]=(box[j][0],mid);right[j]=(mid,box[j][1])
            rows.append(dict(path=path,cell=box,kind='split',dimension=j,midpoint=mid))
            stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
        else:rows.append(dict(path=path,cell=box,**result))
    stack.extend(deferred);leaves=[r for r in rows if r['kind']!='split']
    volume=prod(b-a for a,b in root);closed=sum((prod(b-a for a,b in r['cell']) for r in leaves),F(0))
    assert closed+sum((prod(b-a for a,b in box) for _,box in stack),F(0))==volume
    for path,expected in basis['source_hashes'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:raise ValueError('Changed probe source')
    return dict(schema='first_partial_Q2_bounded_cover_proposal.v1',status='PROPOSAL_ONLY',foundations=basis,
        auxiliary_domain=root,uniform_partial_upper=cap,bits=bits,rows=rows,pending=[dict(path=p,cell=c) for p,c in stack],
        counts={kind:sum(r['kind']==kind for r in rows) for kind in ('split','proved_upper','nonphysical','output_infeasible')},
        visited_nodes=len(rows),pending_cells=len(stack),closed_auxiliary_fraction=closed/volume,
        build_seconds=time.perf_counter()-start,complete_proposal=not stack,
        complete_certificate_emitted=False,global_recovery_proved=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--target',type=F,default=F(384));ap.add_argument('--seconds',type=float,default=35)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    result=probe(record,a.target,seconds=a.seconds)
    a.output.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps(plain({k:result[k] for k in ('status','counts','visited_nodes','pending_cells','closed_auxiliary_fraction','build_seconds','complete_proposal')})),flush=True)
