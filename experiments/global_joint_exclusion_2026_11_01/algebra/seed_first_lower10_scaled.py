"""Reopen every lower1 leaf that does not itself prove lower10."""
from pathlib import Path
from fractions import Fraction as F
from math import prod
import json,hashlib
import first_partial_lower_scaled_certificate as old
import first_partial_lower_scaled10_certificate as new
from native_direction_caps import ROOT,HERE,plain,digest


def main():
    source=HERE/'first_partial_lower1_scaled_03.json';output=HERE/'first_partial_lower10_scaled_seed.json'
    if output.exists():raise FileExistsError(output)
    proof=json.loads(source.read_text());record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    old.audit(proof,arithmetic=False)
    if not proof['complete'] or proof['pending']:raise ValueError('Completed lower1 partition required')
    basis=new.basis(record,0,proof['bits'],F(10));root=new.cell(basis['auxiliary_domain'])
    if new.cell(proof['auxiliary_domain'])!=root:raise ValueError('Changed native auxiliary domain')
    rows=[];pending=[]
    for row in proof['rows']:
        if row['kind']=='bounded' and F(row['partial_lower'])<10:
            pending.append(dict(path=row['path'],cell=row['cell']))
        else:rows.append(row)
    leaves=[r for r in rows if r['kind']!='split'];bounded=[r for r in leaves if r['kind']=='bounded']
    result=dict(basis,rows=rows,pending=pending,visited_nodes=len(rows),bounded_leaves=len(bounded),
        impossible_leaves=len(leaves)-len(bounded),pending_cells=len(pending),complete=False,
        closed_auxiliary_fraction=sum((prod(b-a for a,b in new.cell(r['cell'])) for r in leaves),F(0))/prod(b-a for a,b in root),
        smallest_leaf_lower=min(F(r['partial_lower']) for r in bounded),status='PARTIAL_LOWER_CHECKPOINT',
        uniform_partial_bound_proved=False,every_terminal_leaf_arithmetic_replayed=False,
        all_physical_scalar_states_in_output_strip=True,global_recovery_proved=False,
        completed_lower1_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        all_insufficient_lower_leaves_reopened=True,producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    new.audit(result,arithmetic=False)
    output.write_text(json.dumps(plain(result),separators=(',',':'))+'\n')
    print(json.dumps(dict(pending_cells=len(pending),closed_auxiliary_fraction=str(result['closed_auxiliary_fraction']))),flush=True)


if __name__=='__main__':main()
