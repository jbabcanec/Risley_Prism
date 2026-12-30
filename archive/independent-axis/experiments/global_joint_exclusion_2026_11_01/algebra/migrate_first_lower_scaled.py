"""Retain the complete old partition while strengthening pending leaf tests."""
from pathlib import Path
import json,hashlib
import first_partial_lower_hybrid_certificate as old
import first_partial_lower_scaled_certificate as new
from native_direction_caps import ROOT,HERE,plain,digest


def main():
    source=HERE/'first_partial_lower1_hybrid_02.json';output=HERE/'first_partial_lower1_scaled_seed.json'
    if output.exists():raise FileExistsError(output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());seed=json.loads(source.read_text())
    before=old.basis(record,0,seed['bits'],1)
    if any(digest(seed[k])!=digest(v) for k,v in before.items()):raise ValueError('Old first-lower checkpoint scope changed')
    old.audit(seed,arithmetic=False);after=new.basis(record,0,seed['bits'],1)
    for field in ('record_binding','original_prior','auxiliary_domain','output_strip_abs_upper','uniform_partial_lower','bits'):
        if digest(before[field])!=digest(after[field]):raise ValueError('Hybrid changed the closed original domain')
    proof=dict(seed,**after);proof['migrated_checkpoint_sha256']=hashlib.sha256(source.read_bytes()).hexdigest();proof['migration_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if proof['complete']:raise ValueError('This migration only preserves an explicitly partial checkpoint')
    proof['uniform_partial_bound_proved']=False;proof['every_terminal_leaf_arithmetic_replayed']=False
    new.audit(proof,arithmetic=False);output.write_text(json.dumps(plain(proof),separators=(",",":"))+'\n')
    print(json.dumps(dict(status='PARTIAL_HYBRID_SEED',visited_nodes=proof['visited_nodes'],pending_cells=proof['pending_cells'],global_recovery_proved=False)),flush=True)


if __name__=='__main__':main()
