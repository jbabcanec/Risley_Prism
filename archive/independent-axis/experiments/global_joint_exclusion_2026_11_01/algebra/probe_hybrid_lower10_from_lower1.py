"""Refine only lower10-inconclusive leaves of the completed lower1 partition."""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import json,hashlib
import second_partial_lower10_hybrid_certificate as gate
from native_direction_caps import ROOT,HERE,plain,digest


def main():
    output=HERE/'second_partial_lower10_hybrid_01.json'
    if output.exists():raise FileExistsError(output)
    source=HERE/'second_partial_lower1_hybrid_02.json'
    if hashlib.sha256(source.read_bytes()).hexdigest()!='25e1dec6613bfb55898349fb3539219da17f45d3f4491dc10a25e625723e3cf0':raise ValueError('Changed completed starting partition')
    old=json.loads(source.read_text());record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    base=gate.basis(record,1,80,F(10))
    if digest(base['auxiliary_domain'])!=digest(old['auxiliary_domain']):raise ValueError('Changed lower10 native auxiliary domain')
    rows=[];pending=[]
    for row in old['rows']:
        if row['kind']=='bounded' and F(row['partial_lower'])<10:pending.append(dict(path=row['path'],cell=row['cell']))
        else:rows.append(row)
    pending.sort(key=lambda r:prod(b-a for a,b in gate.cell(r['cell'])))
    leaves=[r for r in rows if r['kind']!='split'];bounded=[r for r in leaves if r['kind']=='bounded']
    total=prod(b-a for a,b in gate.cell(base['auxiliary_domain']))
    seed=dict(base,rows=rows,pending=pending,visited_nodes=len(rows),bounded_leaves=len(bounded),impossible_leaves=len(leaves)-len(bounded),
        pending_cells=len(pending),complete=not pending,closed_auxiliary_fraction=sum((prod(b-a for a,b in gate.cell(r['cell'])) for r in leaves),F(0))/total,
        smallest_leaf_lower=min((F(r['partial_lower']) for r in bounded),default=None))
    gate.audit(seed,arithmetic=False)
    result=gate.derive(record,1,F(10),bits=80,nodes=1000000,seconds=45,resume=seed)
    result.update(proposal_partition_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        lower1_theorem_not_assumed_to_imply_lower10=True)
    output.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps({k:plain(result[k]) for k in ('status','visited_nodes','pending_cells','closed_auxiliary_fraction','uniform_partial_bound_proved','build_seconds')}),flush=True)


if __name__=='__main__':main()
