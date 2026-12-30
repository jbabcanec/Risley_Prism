"""Reuse a partition, not an upper theorem, for a new lower-bound proposal.

The completed Qbar2 upper cover stores the SAME kernel's lower enclosures.
The unchanged lower checker must freshly replay every leaf before completion.
All lower-inconclusive leaves are retained and refined; no upper-bound
certificate alone is treated as a positive lower bound.
"""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import argparse,json,hashlib,time
import second_partial_Q2_lower_certificate as gate
from native_direction_caps import ROOT,HERE,plain,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--lower',type=F,default=F(1));p.add_argument('--seconds',type=float,default=45)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not 0<a.seconds<=55:raise ValueError('Bounded probe required')
    source=HERE/'second_partial_upper384_Q2_checkpoint_04.json'
    if hashlib.sha256(source.read_bytes()).hexdigest()!='f9cd2270db83740b0a676e7b647265e26016cac3d83301097dfc3f0422bb3068':raise ValueError('Changed partition')
    upper=json.loads(source.read_text());record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    base=gate.basis(record,1,96,a.lower)
    if digest(base['auxiliary_domain'])!=digest(upper['auxiliary_domain']):raise ValueError('Different auxiliary root')
    rows=[];pending=[]
    for r in upper['rows']:
        if r['kind']=='bounded' and F(r['partial_lower'])<a.lower:pending.append(dict(path=r['path'],cell=r['cell']))
        else:rows.append(r)
    leaves=[r for r in rows if r['kind']!='split'];bounded=[r for r in leaves if r['kind']=='bounded']
    total=prod(b-a for a,b in gate.cell(base['auxiliary_domain']))
    seed=dict(base,rows=rows,pending=pending,visited_nodes=len(rows),bounded_leaves=len(bounded),
        impossible_leaves=len(leaves)-len(bounded),pending_cells=len(pending),complete=not pending,
        closed_auxiliary_fraction=sum((prod(b-a for a,b in gate.cell(r['cell'])) for r in leaves),F(0))/total,
        smallest_leaf_lower=min((F(r['partial_lower']) for r in bounded),default=None))
    gate.audit(seed,arithmetic=False)
    result=gate.derive(record,1,a.lower,bits=96,nodes=1000000,seconds=a.seconds,resume=seed)
    result.update(proposal_partition_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        proposal_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        initial_pending_from_upper_partition=len(pending),upper_theorem_not_used_as_lower=True)
    a.output.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps({k:plain(result[k]) for k in ('status','pending_cells','visited_nodes','closed_auxiliary_fraction','uniform_partial_bound_proved','build_seconds')}),flush=True)


if __name__=='__main__':main()
