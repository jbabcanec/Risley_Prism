"""Continue the unresolved complement of the original lower1 partition.

Old terminal values are proposals only. Completion requires the hybrid
checker's fresh arithmetic on every old and new terminal leaf.
"""
from fractions import Fraction as F
from pathlib import Path
import json,hashlib
import second_partial_lower_hybrid_certificate as gate
import later_partial_lower_certificate as old
from native_direction_caps import ROOT,HERE,plain,digest


def main():
    output=HERE/'second_partial_lower1_hybrid_01.json'
    if output.exists():raise FileExistsError(output)
    path=HERE/'second_partial_lower1_v1_04.json';seed=json.loads(path.read_text())
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    original=old.basis(record,1,80,F(1))
    if any(digest(seed[k])!=digest(v) for k,v in original.items()):raise ValueError('Changed old partial domain')
    old.audit(seed,arithmetic=False)
    base=gate.basis(record,1,80,F(1))
    seed.update(base)
    for row in seed['rows']:
        if row['kind']!='split':row['kernel_route']='legacy_inverse_first_ray'
    gate.audit(seed,arithmetic=False)
    result=gate.derive(record,1,F(1),bits=80,nodes=1000000,seconds=45,resume=seed)
    result.update(proposal_partial_cover_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps({k:plain(result[k]) for k in ('status','pending_cells','visited_nodes','closed_auxiliary_fraction','uniform_partial_bound_proved','build_seconds')}),flush=True)


if __name__=='__main__':main()
