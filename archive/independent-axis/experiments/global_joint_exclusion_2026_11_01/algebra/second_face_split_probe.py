"""Bounded split-strategy diagnostic on saved unresolved auxiliary cells."""
from fractions import Fraction as F
from math import prod
from pathlib import Path
import json,time,argparse
import second_face_x_monotonicity as cover
import second_face_air_probe as kernel

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--weights',default='1,3,3,1/2,1');p.add_argument('--nodes',type=int,default=20000);p.add_argument('--seconds',type=float,default=25)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    r=json.loads(a.input.read_text());domain=cover.decode_cell(r['air_chart_domain']);stack=[cover.decode_cell(row['cell']) for row in r['pending']]
    weights=tuple(F(q) for q in a.weights.split(','));start=time.perf_counter();visited=pos=invalid=0;volume=F(0)
    initial=sum((prod(b-a for a,b in c) for c in stack),F(0))
    while stack and visited<a.nodes and time.perf_counter()-start<a.seconds:
        cell=stack.pop();v=kernel.enclosure(cell,r['bits']);visited+=1
        if v is None or v>0:
            invalid+=v is None;pos+=v is not None;volume+=prod(b-a for a,b in cell);continue
        j=max(range(5),key=lambda i:weights[i]*(cell[i][1]-cell[i][0])/(domain[i][1]-domain[i][0]))
        mid=sum(cell[j])/2;left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1]);stack.extend((tuple(right),tuple(left)))
    result=dict(weights=list(map(str,weights)),visited=visited,positive=pos,nonphysical=invalid,pending=len(stack),seconds=time.perf_counter()-start,
        additional_closed_fraction=str(volume/prod(b-a for a,b in domain)),pending_fraction_closed=str(volume/initial),complete=not stack,
        global_recovery_proved=False,recorded_cover=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
