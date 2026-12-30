"""Matched bounded split-policy comparison; optical kernel is unchanged."""
from fractions import Fraction as F
from math import prod
from pathlib import Path
import hashlib,json,time
import first_face_air_chart_probe as air

WEIGHTS=(F(1),F(1),F(3),F(3),F(1,4),F(1,2),F(1))


def probe(bits=96,node_limit=20000):
    root=air.domain(bits);stack=[('',root)];counts=dict(positive_derivative=0,nonphysical=0,split=0)
    root_volume=prod(b-a for a,b in root);closed=F(0);worst=None;start=time.perf_counter()
    while stack and sum(counts.values())<node_limit:
        path,cell=stack.pop();bound=air.enclosure(cell,bits)
        if bound['kind']!='unresolved':
            counts[bound['kind']]+=1;closed+=prod(b-a for a,b in cell)
            if bound['kind']=='positive_derivative':
                value=bound['scaled_derivative_lower'];worst=value if worst is None else min(worst,value)
            continue
        j=max(range(7),key=lambda i:WEIGHTS[i]*(cell[i][1]-cell[i][0])/(root[i][1]-root[i][0]))
        mid=(cell[j][0]+cell[j][1])/2;left,right=list(cell),list(cell)
        left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1]);counts['split']+=1
        stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    return dict(bits=bits,node_limit=node_limit,counts=counts,pending_cells=len(stack),
        remaining_auxiliary_domain_volume_fraction=str(1-closed/root_volume),
        minimum_positive_leaf_lower=None if worst is None else str(worst),seconds=time.perf_counter()-start,
        traversal_closed=not stack,complete_certificate_emitted=False,
        volume_scope='Auxiliary ray-component chart only; not native prior coverage')


def main():
    record=json.loads((air.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    binding=air.capped.foundations(record)
    for path in (Path(__file__),Path(air.__file__)):
        binding['source_hashes'][str(path.relative_to(air.ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    baseline_path=Path(air.__file__).with_suffix('.json')
    baseline_bytes=baseline_path.read_bytes();baseline=json.loads(baseline_bytes)
    report=probe()
    for name,digest in binding['source_hashes'].items():
        if hashlib.sha256((air.ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed probe source')
    result=dict(status='conditional_X_order_air_weighted_probe',**binding,weights=list(map(str,WEIGHTS)),
        baseline_sha256=hashlib.sha256(baseline_bytes).hexdigest(),baseline_probe=baseline['probe'],probe=report,
        complete_certificate_emitted=False,temporal_order_disjunction_proved=False,global_recovery_proved=False)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],weights=result['weights'],probe=report)))


if __name__=='__main__':main()
