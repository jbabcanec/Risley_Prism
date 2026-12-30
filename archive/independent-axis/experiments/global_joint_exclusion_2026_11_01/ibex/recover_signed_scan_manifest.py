"""Recover a proposal manifest after the runner's relative-output path error.

The integer program returned zero and its original runner rechecked inputs,
then failed while expressing relative output paths against an absolute root.
This script reports that failure explicitly. Counts are reconstructed from
complete progress/trace/survivor bytes; only an independent exact replay can
promote any resulting exclusion. Producer elapsed time is unavailable.
"""
from pathlib import Path
import json,hashlib,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent
sys.path.insert(0,str(BASE/'cover'))
import verify_signed_amplitude_v4 as check
import numpy as np


def main():
    prefix=HERE/'global_magnitude/signed_later384_256_full';out=prefix.with_suffix('.json')
    if out.exists():raise FileExistsError(out)
    trace_path=Path(str(prefix)+'.trace.bin');state_path=Path(str(prefix)+'.remaining.bin');progress_path=Path(str(prefix)+'.progress.jsonl')
    assert trace_path.stat().st_size%36==0 and state_path.stat().st_size%60==0
    trace=np.fromfile(trace_path,dtype=check.TRACE_DTYPE);states=np.fromfile(state_path,dtype=check.STATE_DTYPE)
    progress=[json.loads(line) for line in progress_path.read_text().splitlines()]
    assert len(progress)==68250 and all(r['step']==i and r['row']==i%22750 for i,r in enumerate(progress))
    assert np.all(trace['kind']<=3) and np.all(trace['step']<len(progress))
    updates=np.bincount(trace['step'][trace['kind']<3],minlength=len(progress));removals=np.bincount(trace['step'][trace['kind']==3],minlength=len(progress))
    remaining=79734
    for i,row in enumerate(progress):
        assert row['updates']==int(updates[i]) and row['removed']==int(removals[i])
        remaining-=row['removed'];assert row['remaining']==remaining
    assert remaining==len(states)
    binary=HERE/'binaries/a1841e11b75c65179c6b6636bd107923f71617c17b9df3549a6302edbfd7fc54'
    build=json.loads(binary.with_suffix('.json').read_text());source=HERE/'signed_amplitude_scan.cpp';runner=HERE/'run_signed_amplitude_scan.py'
    assert check.sha(binary)==build['binary_sha256'] and check.sha(source)==check.sha(binary.with_suffix('.cpp'))==build['source_sha256']
    parent=HERE/'global_magnitude/phase_eighth_full.json';parent_proof=parent.with_name('phase_eighth_full.independent.json');labels=parent.with_name('phase_eighth_full.remaining.bin')
    table=BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin';meta=table.with_name('certificate.json');rows=BASE/'algebra/directed_magnitude_tables/rows_i64le.bin'
    optical=BASE/'algebra/directed_signed_magnitude_v4_proved/optical_certificate.json'
    result=dict(schema='signed_shared_amplitude_integer_scan.v1',input_phase_cells=79734,removed_phase_cells=int(removals.sum()),
        remaining_phase_cells=len(states),remaining_native_cells=len(np.unique(states['key'])),bound_updates=int(updates.sum()),processed_steps=68250,
        rows_per_pass=22750,requested_passes=3,total_rows=22750,upper_caps=[512,384,256],lower_caps=[0,0,10],
        initial_amplitude_integer_bounds=[0,331804472],integer_scale=2**30,integer_support_bits=128,
        all_untested_survivors_retained=True,global_recovery_proved=False,seconds=None)
    def linux(p):
        s=p.resolve().as_posix();return '/mnt/'+s[0].lower()+s[2:]
    command=[str(binary.relative_to(ROOT)).replace('\\','/'),linux(labels),linux(table),linux(rows),
        str(prefix.relative_to(ROOT)).replace('\\','/'),'240.0','22750','3','512','384','256','0','0','10']
    report=dict(result=result,command=command,build=build,input_hashes={str(p.relative_to(ROOT)):check.sha(p) for p in (labels,parent,parent_proof,table,rows,meta,optical)},
        output_hashes={str(p.relative_to(ROOT)):check.sha(p) for p in (trace_path,state_path,progress_path)},
        runner_source_sha256=check.sha(runner),wall_seconds=None,optical_certificate_path=str(optical.relative_to(ROOT)),
        optical_binding_not_replayed_here=True,proof_status='RECOVERED_PROPOSAL_MANIFEST_PENDING_FULL_EXACT_REPLAY',
        no_new_native_partition=True,native_speed_width_unchanged='1/400',phase_width_degrees='9/2',
        actual_exclusions_proved=False,global_recovery_proved=False,
        packaging_recovery=dict(reason='Original runner failed at output_path.relative_to(ROOT) after producer returned zero and inputs were rechecked',
            complete_progress_trace_and_survivor_counts_reconciled=True,reported_producer_stdout_reconstructed=True,unavailable_elapsed_times_reported_as_null=True,
            recovery_source_sha256=check.sha(Path(__file__))))
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(result=result,manifest_sha256=check.sha(out))),flush=True)


if __name__=='__main__':main()
