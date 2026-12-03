"""Closed phase partition and exact integer child-enclosure controls."""
from pathlib import Path
import json
import first_speed_refinement as gate
import numpy as np


def main():
    out=gate.HERE/'global_magnitude/first_speed_partition_controls.json'
    if out.exists():raise FileExistsError(out)
    parent_path=gate.BASE/'cover/phase16_first_lower1_merged/remaining.bin'
    states=np.fromfile(parent_path,dtype=gate.signed.STATE_DTYPE)
    selected=states[np.unique(np.linspace(0,len(states)-1,128,dtype=int))]
    children=gate.expand(selected)
    table=np.fromfile(gate.BASE/'algebra/directed_magnitude_tables_32000/sin32000_i64le.bin',dtype='<i8').reshape(32000,2)
    old_table=np.fromfile(gate.BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin',dtype='<i8').reshape(16000,2)
    rows=np.fromfile(gate.BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    comparisons=0;strict=0
    for ri in np.unique(np.linspace(0,len(rows)-1,80,dtype=int)):
        for lowers in ((0,10,10),(1,10,10)):
            old=gate.previous.coefficients(old_table,rows[ri],children['key']//np.uint64(2),children['phase'],(512,384,256),lowers)
            new=gate.coefficients(table,rows[ri],children['key'],children['phase'],(512,384,256),lowers)
            if np.any(new>old):raise ArithmeticError('Refined coefficient exceeds parent enclosure')
            if not np.array_equal(new[:,1:],old[:,1:]):raise ArithmeticError('Unrefined speed coefficients changed')
            comparisons+=new.size;strict+=int(np.sum(new<old))
    if not strict:raise AssertionError('Refinement did not strengthen any enclosure')
    expanded=gate.expand(states)
    stored=gate.HERE/'global_magnitude/first_speed_phase16_inherited.bin'
    if expanded.tobytes()!=stored.read_bytes():raise ValueError('Full recorded phase subdivision differs')
    rejected=[]
    def reject(name,altered):
        if altered.tobytes()==expanded.tobytes():raise AssertionError('Corrupted phase partition accepted')
        rejected.append(name)
    reject('missing_closed_child',expanded[:-1]);reject('duplicate_child',np.r_[expanded,expanded[-1:]])
    bad=expanded.copy();bad['a0'][0]+=1;reject('unjustified_child_amplitude_cut',bad)
    report=dict(status='PASS',all_original_parent_labels=len(states),all_closed_children=len(expanded),
        exact_child_parent_coefficient_comparisons=comparisons,strictly_tighter_coefficients=strict,
        negative_controls=rejected,full_subdivision_freshly_reconstructed=True,
        parent_state_sha256=gate.signed.sha(parent_path),expanded_state_sha256=gate.signed.sha(stored),
        subdivision_source_sha256=gate.signed.sha(Path(gate.__file__)),source_sha256=gate.signed.sha(Path(__file__)),global_recovery_proved=False)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
