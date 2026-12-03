"""Independent .005Hz closed-child cover and integer witness replay.

No dense finer cube is needed. Each predecessor phase label has exactly eight
closed speed children. Explicit uint64 labels account for their full cover.
The predecessor receipt remains fail-closed until its actual replay is pinned.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import verify_magnitude_phase_resume as parent
ROOT=parent.ROOT;BASE=parent.BASE;Q=parent.Q;M=parent.M
sha=parent.sha;check_hashes=parent.check_hashes
# Actual complete independent continuation replay:1,895,873witnesses,26.08s.
TRUSTED_PARENT_SHA='c39afb44051df5f40ac5da8e53ea4e80492fbe500dd55043fb4cacaa6e54dff9'


def sine(table,lo,hi):
    low=np.minimum(table[lo%8000,0],table[hi%8000,0]);high=np.maximum(table[lo%8000,1],table[hi%8000,1])
    maximum=-np.floor_divide(-(lo-2000),8000)<=np.floor_divide(hi-2000,8000)
    minimum=-np.floor_divide(-(lo-6000),8000)<=np.floor_divide(hi-6000,8000)
    wide=hi-lo>=8000
    return np.where(minimum|wide,-Q,low),np.where(maximum|wide,Q,high)


def costs(table,row):
    axis,k,l,sign,_=map(int,row);n=np.arange(-700,700,dtype=np.int64)
    bl,bh=sine(table,(k-l)*n,(k-l)*(n+1));answers=[]
    for half in (0,1):
        shift=2000 if axis else 0
        al,ah=sine(table,(k+l)*n+(-400 if half==0 else 0)+shift,(k+l)*(n+1)+(0 if half==0 else 400)+shift)
        products=np.stack((al*bl,al*bh,ah*bl,ah*bh));low=products.min(axis=0);high=products.max(axis=0)
        if axis==0:rl=np.floor_divide(-2*high,Q);rh=-np.floor_divide(2*low,Q)
        else:rl=np.floor_divide(2*low,Q);rh=-np.floor_divide(-2*high,Q)
        values=np.concatenate((np.maximum(0,rh if sign==-1 else -rl),np.maximum(0,rh if sign==1 else -rl)))
        answers.append(-np.floor_divide(-int(table[400,1])*values,Q))
    result=np.stack(answers)
    if np.any(result<0) or np.any(result>2*Q):raise ValueError('Fine face bound outside integer envelope')
    return result


def partition(prior,removed,remaining):
    if prior.ndim!=2 or prior.shape[1]!=2 or removed.ndim!=2 or removed.shape[1]!=3 or remaining.ndim!=2 or remaining.shape[1]!=2:
        raise ValueError('Invalid fine wire array shape')
    if len(prior) and (np.any(prior[:,0]>=M**3) or np.any(prior[:,1]==0) or np.any(prior[:,1]>255) or np.any(prior[1:,0]<=prior[:-1,0])):
        raise ValueError('Invalid fine predecessor masks')
    if len(removed) and (np.any(removed[:,0]>=8*M**3) or np.any(removed[:,1]>7)):raise ValueError('Invalid removed fine label')
    if len(remaining) and (np.any(remaining[:,0]>=8*M**3) or np.any(remaining[:,1]==0) or np.any(remaining[:,1]>255) or np.any(remaining[1:,0]<=remaining[:-1,0])):
        raise ValueError('Invalid retained fine masks')
    keys=prior[:,0]
    ridx=parent.phase.predecessor_indices(keys,removed[:,0]//8);sidx=parent.phase.predecessor_indices(keys,remaining[:,0]//8)
    if np.any((prior[ridx,1].astype(np.uint64)&(np.uint64(1)<<removed[:,1]))==0):raise ValueError('Removed fine phase absent from parent')
    if np.any(remaining[:,1] & ~prior[sidx,1].astype(np.uint64)):raise ValueError('Fine survivor added an absent parent phase')
    pop=np.array([x.bit_count() for x in range(256)],dtype=np.uint8)
    parent_counts=pop[prior[:,1]];total=8*int(parent_counts.sum(dtype=np.uint64));kept=int(pop[remaining[:,1]].sum(dtype=np.uint64))
    if len(removed)+kept!=total:raise ValueError('Fine child cover has a cardinality gap')
    labels=[removed[:,0]*np.uint64(8)+removed[:,1]]
    for p in range(8):labels.append(remaining[(remaining[:,1]&np.uint64(1<<p))!=0,0]*np.uint64(8)+np.uint64(p))
    union=np.concatenate(labels);union.sort()
    if len(union)>1 and np.any(union[1:]<=union[:-1]):raise ValueError('Duplicate fine child/phase label')
    child_indices=ridx*8+(removed[:,0]%8).astype(np.int64)
    removed_counts=np.bincount(child_indices,minlength=8*len(prior));expected=np.repeat(parent_counts,8)
    if np.any(removed_counts>expected):raise ValueError('Too many phases removed from fine child')
    fully=removed_counts==expected
    if int(fully.sum())!=8*len(prior)-len(remaining):raise ValueError('Fine native count mismatch')
    return dict(input_parent_native_cells=len(prior),input_parent_phase_cells=int(parent_counts.sum(dtype=np.uint64)),
        input_native_cells=8*len(prior),input_phase_cells=total,removed_phase_cells=len(removed),remaining_phase_cells=kept,
        remaining_native_cells=len(remaining),fully_removed_native_cells=int(fully.sum()),closed_speed_children_per_parent=8,
        every_phase_in_exact_parent_mask=True,all_uint64_labels_distinct=True,complete_closed_parent_times8_cover=True,
        sorted_complete_fine_label_sha256=hashlib.sha256(union.tobytes()).hexdigest()),child_indices,fully


def replay(table,rows,removed,processed,caps):
    if len(caps)!=3 or any(type(v) is not int or not 0<v<=4096 for v in caps):raise ValueError('Invalid exact optical caps')
    nr=len(removed)
    if nr and (np.any(removed[:,2]>=processed) or np.any(removed[1:,2]<removed[:-1,2])):raise ValueError('Fine witness row outside prefix/order')
    boundaries=np.r_[0,np.flatnonzero(removed[1:,2]!=removed[:-1,2])+1,nr] if nr else np.array([0]);checked=0;minimum=None;details=[]
    for begin,end in zip(boundaries[:-1],boundaries[1:]):
        r=int(removed[begin,2]);cost=costs(table,rows[r]);threshold=int(rows[r,4]);local=None
        for start in range(int(begin),int(end),1<<20):
            values=removed[start:min(int(end),start+(1<<20))];key=values[:,0].astype(np.int64);phase=values[:,1].astype(np.int64)
            old=key//8;child=key%8;pi=old//(M*M);pj=(old//M)%M;pk=old%M
            i=(pi//700)*1400+2*(pi%700)+(child&1)
            j=(pj//700)*1400+2*(pj%700)+((child>>1)&1)
            k=(pk//700)*1400+2*(pk%700)+((child>>2)&1)
            upper=caps[0]*cost[phase&1,i]+caps[1]*cost[(phase>>1)&1,j]+caps[2]*cost[(phase>>2)&1,k]
            gap=threshold-upper
            if np.any(gap<=0):raise ValueError('Fine removal lacks strict independently reconstructed witness')
            value=int(gap.min());local=value if local is None else min(local,value);checked+=len(values)
        minimum=local if minimum is None else min(minimum,local)
        details.append(dict(row=r,removed_phase_cells=int(end-begin),minimum_strict_fixed_gap=local))
    if checked!=nr:raise ValueError('Fine witness omitted')
    return checked,minimum,details


def run(summary_path,parent_summary,parent_receipt,children_paths):
    started=time.perf_counter();summary_path=Path(summary_path).resolve();parent_summary=Path(parent_summary).resolve();parent_receipt=Path(parent_receipt).resolve()
    children_paths=[Path(p).resolve() for p in children_paths]
    summary=json.loads(summary_path.read_text());result=summary['result']
    runner=BASE/'ibex/run_directed_magnitude_fine_scan.py'
    if sha(runner)!=summary['runner_source_sha256']:raise ValueError('Fine proposal runner provenance changed')
    if TRUSTED_PARENT_SHA is None or sha(parent_receipt)!=TRUSTED_PARENT_SHA:raise ValueError('No recognized completed fine-parent replay receipt')
    pred=json.loads(parent_receipt.read_text())
    if sha(parent_summary)!=pred['scan_summary_sha256']:raise ValueError('Fine parent summary changed')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    parent.predecessor(record)
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):check_hashes(pred[field])
    proof_path=ROOT/summary['optical_certificate_path']
    if sha(proof_path)!=pred['optical_dependency']['optical_certificate_sha256']:
        raise ValueError('Fine scan must retain the verified predecessor optical theorem and its descendants')
    proof,caps,optical=parent.optical(record,proof_path,children_paths)
    if tuple(result['caps'])!=caps:raise ValueError('Fine runtime caps differ from optical theorem')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    old_tables=BASE/'algebra/directed_magnitude_tables'
    _,rows,observations=parent.ancestor.tables_and_rows(record,old_tables,proof)
    table_dir=BASE/'algebra/directed_magnitude_tables_8000';sine_path=table_dir/'sin8000_i64le.bin';meta_path=table_dir/'certificate.json'
    meta=json.loads(meta_path.read_text());check_hashes(meta['source_hashes'])
    if meta['fixed_scale']!=Q or meta['sine_turn_period']!=8000 or sha(sine_path)!=meta['sine_layout']['sha256'] or sha(old_tables/'rows_i64le.bin')!=meta['row_layout']['sha256']:
        raise ValueError('Fine table contract changed')
    table=np.fromfile(sine_path,dtype='<i8').reshape(8000,2)
    if np.any(table[:,0]>table[:,1]) or np.any(table < -Q) or np.any(table>Q):raise ValueError('Invalid refined sine table')
    ctx=parent.ancestor.DyadicContext(256);quarter={0:0,2000:Q,4000:0,6000:-Q}
    for r in range(8000):
        lo,hi=map(int,table[r])
        if r in quarter:
            if (lo,hi)!=(quarter[r],quarter[r]):raise ValueError('Changed exact refined quarter turn')
        else:
            value=ctx.sincos_turns(F(r,8000))[0]
            if not F(lo,Q)<=value.lower<=value.upper<=F(hi,Q):raise ValueError('Refined sine entry failed independent256bit replay')
    prior_path=Path(str(parent_summary.with_suffix(''))+'.remaining.bin');prior=np.fromfile(prior_path,dtype='<u4').reshape(-1,2)
    required=(prior_path,parent_summary,parent_receipt,sine_path,old_tables/'rows_i64le.bin',meta_path,proof_path)
    if {str((ROOT/p).resolve()) for p in summary['input_hashes']}!={str(p.resolve()) for p in required}:raise ValueError('Unexpected fine inputs')
    prefix=summary_path.with_suffix('');rp=Path(str(prefix)+'.removed.bin');sp=Path(str(prefix)+'.remaining.bin');pp=Path(str(prefix)+'.progress.jsonl')
    if {str((ROOT/p).resolve()) for p in summary['output_hashes']}!={str(p.resolve()) for p in (rp,sp,pp)}:raise ValueError('Unexpected fine outputs')
    if rp.stat().st_size%16 or sp.stat().st_size%12:raise ValueError('Truncated packed fine wire file')
    raw=np.fromfile(rp,dtype=np.dtype([('key','<u8'),('phase','<u4'),('row','<u4')],align=False))
    removed=np.column_stack((raw['key'],raw['phase'],raw['row'])).astype(np.uint64)
    raw=np.fromfile(sp,dtype=np.dtype([('key','<u8'),('mask','<u4')],align=False))
    remaining=np.column_stack((raw['key'],raw['mask'])).astype(np.uint64)
    processed=result['processed_rows']
    if type(processed) is not int or not 0<=processed<=len(rows) or result['total_rows']!=len(rows):raise ValueError('Invalid fine row prefix')
    counts,indices,fully=partition(prior,removed,remaining)
    if counts['input_parent_phase_cells']!=pred['remaining_labelled_phase_grid_cells'] or counts['input_parent_native_cells']!=pred['remaining_native_grid_cells']:
        raise ValueError('Fine predecessor universe changed')
    for key,value in counts.items():
        if key.startswith('input_') or key in ('removed_phase_cells','remaining_phase_cells','remaining_native_cells','fully_removed_native_cells','closed_speed_children_per_parent'):
            if type(result[key]) is not int or result[key]!=value:raise ValueError('Fine declared count mismatch: '+key)
    checked,gap,details=replay(table,rows,removed,processed,caps)
    frequencies=np.bincount(removed[:,2].astype(np.int64),minlength=processed) if len(removed) else np.zeros(processed,dtype=np.int64)
    last=np.zeros(8*len(prior),dtype=np.int64)
    if len(removed):np.maximum.at(last,indices,removed[:,2].astype(np.int64))
    native=np.bincount(last[fully],minlength=processed);progress=[json.loads(line) for line in pp.read_text().splitlines()]
    if len(progress)!=processed:raise ValueError('Fine progress prefix incomplete')
    npart=counts['input_phase_cells'];ncell=counts['input_native_cells']
    for r,item in enumerate(progress):
        npart-=int(frequencies[r]);ncell-=int(native[r])
        if item!=dict(row=r,removed_phase_cells=int(frequencies[r]),remaining_phase_cells=npart,remaining_native_cells=ncell):raise ValueError('Fine progress inconsistent with exact witnesses')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):check_hashes(pred[field])
    parent.predecessor(record);parent.optical(record,proof_path,children_paths);check_hashes(meta['source_hashes'])
    if sha(runner)!=summary['runner_source_sha256']:raise ValueError('Fine proposal runner changed during replay')
    total=8*pred['total_original_labelled_phase_grid_cells'];combined=8*pred['combined_excluded_labelled_phase_grid_cells']+checked
    if combined+counts['remaining_phase_cells']!=total:raise ValueError('Fine global cover conservation failed')
    return dict(schema='independently_replayed_fine_speed_magnitude_scan.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        record_sha256=sha(record_path),scan_summary_sha256=sha(summary_path),scan_input_hashes=summary['input_hashes'],scan_output_hashes=summary['output_hashes'],
        predecessor_independent_certificate_sha256=sha(parent_receipt),optical_dependency=optical,partial_caps=caps,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(parent.__file__),Path(parent.phase.__file__),Path(parent.ancestor.__file__),runner,ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')},
        independent_sine_entries_replayed=8000,sine_replay_precision_bits=256,observation_row_replay=observations,
        all_removed_phase_witnesses_independently_replayed=checked,minimum_strict_fixed_gap=gap,partition=counts,
        processed_rows=processed,total_rows=len(rows),witness_row_summary=details,
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=combined,
        remaining_labelled_phase_grid_cells=counts['remaining_phase_cells'],remaining_native_grid_cells=len(remaining),
        original_prior_excluded_volume_fraction=str(F(combined,total)),native_speed_child_width='1/200',
        all_original_closed_children_accounted_for=True,physical_order_preserved=True,full_other_native_priors_retained=True,
        all18_unknown_native_parameters=True,cpp_predicates_or_counts_trusted=False,remaining_cells_are_not_compatibility_witnesses=True,
        actual_partial_exclusions_proved=True,global_recovery_proved=False,seconds=time.perf_counter()-started)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('summary',type=Path);ap.add_argument('--parent-summary',type=Path,required=True);ap.add_argument('--parent-proof',type=Path,required=True)
    ap.add_argument('--children',type=Path,nargs=3,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    report=run(args.summary,args.parent_summary,args.parent_proof,args.children);args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','all_removed_phase_witnesses_independently_replayed','remaining_labelled_phase_grid_cells','remaining_native_grid_cells','seconds')}),flush=True)
