"""Independent .0025-Hz speed refinement of the verified quarter-phase cover.

Every retained old label has eight CLOSED speed children. Exact integer
observation witnesses remove labels; membership, uniqueness and conservation
account for the entire remainder. C++ predicates/counts are not proof inputs.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import verify_magnitude_phase_quarters as parent
ROOT=parent.ROOT;BASE=parent.BASE;Q=parent.Q;M=parent.M;ancestor=parent.ancestor
sha=parent.sha;check_hashes=parent.check_hashes
PARENT_SHA='e2bb35b7e4c0fa6d3a9cbb6e9d209dca8cfcecf0829ec9a55b323dab910fe255'


def prerequisites(record,proof_path,children_paths):
    parent.prerequisites(record,proof_path,children_paths)
    path=BASE/'ibex/global_magnitude/phase_quarter_full.independent.json'
    if sha(path)!=PARENT_SHA:raise ValueError('Unknown completed quarter frontier')
    pred=json.loads(path.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):check_hashes(pred[field])
    summary=BASE/'ibex/global_magnitude/phase_quarter_full.json'
    if sha(summary)!=pred['scan_summary_sha256']:raise ValueError('Quarter summary changed')
    if sha(proof_path)!=pred['optical_certificate_sha256']:raise ValueError('Depth2 must retain the verified quarter optical proof')
    prior=np.fromfile(BASE/'ibex/global_magnitude/phase_quarter_full.remaining.bin',dtype='<u8').reshape(-1,2)
    if len(prior)!=pred['remaining_native_grid_cells']:raise ValueError('Quarter native count changed')
    return pred,prior,json.loads(proof_path.read_text()),(1024,512,512)


def sine(table,lo,hi):
    if np.any(lo>hi):raise ValueError('Reversed sine interval')
    low=np.minimum(table[lo%16000,0],table[hi%16000,0]);high=np.maximum(table[lo%16000,1],table[hi%16000,1])
    maximum=-np.floor_divide(-(lo-4000),16000)<=np.floor_divide(hi-4000,16000)
    minimum=-np.floor_divide(-(lo-12000),16000)<=np.floor_divide(hi-12000,16000)
    wide=hi-lo>=16000
    return np.where(minimum|wide,-Q,low),np.where(maximum|wide,Q,high)


def costs(table,row):
    axis,k,l,sign,_=map(int,row);n=np.arange(-1400,1400,dtype=np.int64)
    bl,bh=sine(table,(k-l)*n,(k-l)*(n+1));out=[]
    for quarter in range(4):
        shift=4000 if axis else 0;offset=-800+400*quarter
        al,ah=sine(table,(k+l)*n+offset+shift,(k+l)*(n+1)+offset+400+shift)
        products=np.stack((al*bl,al*bh,ah*bl,ah*bh));low=products.min(axis=0);high=products.max(axis=0)
        if axis==0:rl=np.floor_divide(-2*high,Q);rh=-np.floor_divide(2*low,Q)
        else:rl=np.floor_divide(2*low,Q);rh=-np.floor_divide(-2*high,Q)
        values=np.concatenate((np.maximum(0,rh if sign==-1 else -rl),np.maximum(0,rh if sign==1 else -rl)))
        out.append(-np.floor_divide(-int(table[800,1])*values,Q))
    result=np.stack(out)
    if np.any(result<0) or np.any(result>2*Q):raise ValueError('Depth2 face outside integer envelope')
    return result


def coordinates(keys):
    """Ordered physical rotor categories, each with 2,800 finer speed bins."""
    keys=np.asarray(keys,dtype=np.int64);root=keys//64;old=(keys//8)%8;new=keys%8
    cats=(root//(M*M),(root//M)%M,root%M)
    return tuple(2800*(cat//700)+4*(cat%700)+2*((old>>j)&1)+((new>>j)&1) for j,cat in enumerate(cats))


def partition(prior,removed,remaining):
    if prior.ndim!=2 or prior.shape[1]!=2 or removed.ndim!=2 or removed.shape[1]!=3 or remaining.ndim!=2 or remaining.shape[1]!=2:
        raise ValueError('Malformed depth2 arrays')
    if len(prior) and (np.any(prior[:,0]>=8*M**3) or np.any(prior[:,1]==0) or np.any(prior[1:,0]<=prior[:-1,0])):
        raise ValueError('Invalid quarter-parent masks')
    if len(removed) and (np.any(removed[:,0]>=64*M**3) or np.any(removed[:,1]>=64)):raise ValueError('Invalid depth2 removal')
    if len(remaining) and (np.any(remaining[:,0]>=64*M**3) or np.any(remaining[:,1]==0) or np.any(remaining[1:,0]<=remaining[:-1,0])):
        raise ValueError('Invalid retained depth2 masks')
    ridx=parent.resume.phase.predecessor_indices(prior[:,0],removed[:,0]//8)
    sidx=parent.resume.phase.predecessor_indices(prior[:,0],remaining[:,0]//8)
    if np.any((prior[ridx,1] & (np.uint64(1)<<removed[:,1]))==0):raise ValueError('Removed child has no retained parent phase')
    if np.any(remaining[:,1]&~prior[sidx,1]):raise ValueError('Depth2 survivor added absent parent phase')
    original=parent.popcount64(prior[:,1]);total=8*int(original.sum(dtype=np.uint64));kept=int(parent.popcount64(remaining[:,1]).sum(dtype=np.uint64))
    if len(removed)+kept!=total:raise ValueError('Depth2 cover cardinality gap')
    labels=[removed[:,0]*np.uint64(64)+removed[:,1]]
    for p in range(64):labels.append(remaining[(remaining[:,1]&np.uint64(1<<p))!=0,0]*np.uint64(64)+np.uint64(p))
    union=np.concatenate(labels);union.sort()
    if len(union)>1 and np.any(union[1:]<=union[:-1]):raise ValueError('Repeated depth2 phase label')
    child_indices=ridx*8+(removed[:,0]%8).astype(np.int64)
    removed_counts=np.bincount(child_indices,minlength=8*len(prior));expected=np.repeat(original,8)
    if np.any(removed_counts>expected):raise ValueError('Too many phases removed from a speed child')
    fully=removed_counts==expected
    if int(fully.sum())!=8*len(prior)-len(remaining):raise ValueError('Depth2 native count mismatch')
    return dict(input_parent_native_cells=len(prior),input_parent_phase_cells=total//8,input_native_cells=8*len(prior),
        input_phase_cells=total,removed_phase_cells=len(removed),remaining_phase_cells=kept,remaining_native_cells=len(remaining),
        fully_removed_native_cells=int(fully.sum()),closed_speed_children_per_parent=8,
        complete_parent_label_times8_partition=True,every_phase_in_retained_parent_mask=True,all_uint64_labels_distinct=True,
        sorted_complete_depth2_label_sha256=hashlib.sha256(union.tobytes()).hexdigest()),child_indices,fully


def replay(table,rows,removed,processed,caps):
    if tuple(caps)!=(1024,512,512):raise ValueError('Unsupported optical caps')
    nr=len(removed)
    if nr and (np.any(removed[:,2]>=processed) or np.any(removed[1:,2]<removed[:-1,2])):raise ValueError('Depth2 witness prefix/order invalid')
    boundaries=np.r_[0,np.flatnonzero(removed[1:,2]!=removed[:-1,2])+1,nr] if nr else np.array([0]);checked=0;minimum=None;details=[]
    for begin,end in zip(boundaries[:-1],boundaries[1:]):
        row=int(removed[begin,2]);value=costs(table,rows[row]);threshold=int(rows[row,4]);local=None
        for at in range(int(begin),int(end),1<<20):
            data=removed[at:min(int(end),at+(1<<20))];p=data[:,1].astype(np.int64);i,j,k=coordinates(data[:,0])
            upper=caps[0]*value[p&3,i]+caps[1]*value[(p>>2)&3,j]+caps[2]*value[(p>>4)&3,k]
            gap=threshold-upper
            if np.any(gap<=0):raise ValueError('Depth2 removal lacks strict independently reconstructed witness')
            v=int(gap.min());local=v if local is None else min(local,v);checked+=len(data)
        minimum=local if minimum is None else min(minimum,local)
        details.append(dict(row=row,removed_phase_cells=int(end-begin),minimum_strict_fixed_gap=local))
    if checked!=nr:raise ValueError('A depth2 witness was omitted')
    return checked,minimum,details


def run(summary_path,children_paths):
    started=time.perf_counter();summary_path=Path(summary_path).resolve();children_paths=[Path(p).resolve() for p in children_paths]
    summary=json.loads(summary_path.read_text());result=summary['result'];runner=BASE/'ibex/run_directed_magnitude_depth2_scan.py'
    if sha(runner)!=summary['runner_source_sha256']:raise ValueError('Depth2 runner changed')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    proof_path=ROOT/summary['optical_certificate_path'];pred,prior,proof,caps=prerequisites(record,proof_path,children_paths)
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    old_tables=BASE/'algebra/directed_magnitude_tables';_,rows,observations=ancestor.tables_and_rows(record,old_tables,proof)
    directory=BASE/'algebra/directed_magnitude_tables_16000';meta_path=directory/'certificate.json';sine_path=directory/'sin16000_i64le.bin'
    meta=json.loads(meta_path.read_text());check_hashes(meta['source_hashes'])
    if meta['fixed_scale']!=Q or meta['sine_turn_period']!=16000 or sha(sine_path)!=meta['sine_layout']['sha256'] or sha(old_tables/'rows_i64le.bin')!=meta['row_layout']['sha256']:
        raise ValueError('Depth2 sine table contract changed')
    table=np.fromfile(sine_path,dtype='<i8').reshape(16000,2)
    if np.any(table[:,0]>table[:,1]) or np.any(table < -Q) or np.any(table>Q):raise ValueError('Invalid depth2 sine table')
    ctx=ancestor.DyadicContext(256);exact={0:0,4000:Q,8000:0,12000:-Q}
    for r in range(16000):
        lo,hi=map(int,table[r])
        if r in exact:
            if (lo,hi)!=(exact[r],exact[r]):raise ValueError('Exact depth2 quarter turn changed')
        else:
            interval=ctx.sincos_turns(F(r,16000))[0]
            if not F(lo,Q)<=interval.lower<=interval.upper<=F(hi,Q):raise ValueError('Depth2 sine failed independent256bit replay')
    inputs=(BASE/'ibex/global_magnitude/phase_quarter_full.remaining.bin',BASE/'ibex/global_magnitude/phase_quarter_full.json',
        BASE/'ibex/global_magnitude/phase_quarter_full.independent.json',sine_path,old_tables/'rows_i64le.bin',meta_path,proof_path)
    if {str((ROOT/p).resolve()) for p in summary['input_hashes']}!={str(p.resolve()) for p in inputs}:raise ValueError('Unexpected depth2 inputs')
    prefix=summary_path.with_suffix('');rp=Path(str(prefix)+'.removed.bin');sp=Path(str(prefix)+'.remaining.bin');pp=Path(str(prefix)+'.progress.jsonl')
    if {str((ROOT/p).resolve()) for p in summary['output_hashes']}!={str(p.resolve()) for p in (rp,sp,pp)}:raise ValueError('Unexpected depth2 outputs')
    if rp.stat().st_size%16 or sp.stat().st_size%16:raise ValueError('Truncated16-byte depth2 file')
    raw=np.fromfile(rp,dtype=np.dtype([('key','<u8'),('phase','<u4'),('row','<u4')],align=False));removed=np.column_stack((raw['key'],raw['phase'],raw['row'])).astype(np.uint64)
    remaining=np.fromfile(sp,dtype='<u8').reshape(-1,2);processed=result['processed_rows']
    if type(processed) is not int or not 0<=processed<=len(rows) or result['total_rows']!=len(rows) or tuple(result['caps'])!=caps:
        raise ValueError('Depth2 row prefix/runtime caps changed')
    count,indices,fully=partition(prior,removed,remaining)
    if count['input_parent_phase_cells']!=pred['remaining_labelled_phase_grid_cells']:raise ValueError('Quarter parent phase count changed')
    for name in ('input_parent_native_cells','input_parent_phase_cells','input_native_cells','input_phase_cells','removed_phase_cells','remaining_phase_cells','remaining_native_cells','fully_removed_native_cells'):
        if type(result[name]) is not int or result[name]!=count[name]:raise ValueError('Depth2 declared count differs: '+name)
    checked,gap,details=replay(table,rows,removed,processed,caps)
    frequencies=np.bincount(removed[:,2].astype(np.int64),minlength=processed) if len(removed) else np.zeros(processed,dtype=np.int64)
    last=np.zeros(8*len(prior),dtype=np.int64)
    if len(removed):np.maximum.at(last,indices,removed[:,2].astype(np.int64))
    native=np.bincount(last[fully],minlength=processed);progress=[json.loads(line) for line in pp.read_text().splitlines()]
    if len(progress)!=processed:raise ValueError('Depth2 progress prefix incomplete')
    nphase=count['input_phase_cells'];ncell=count['input_native_cells']
    for r,item in enumerate(progress):
        nphase-=int(frequencies[r]);ncell-=int(native[r])
        if item!=dict(row=r,removed_phase_cells=int(frequencies[r]),remaining_phase_cells=nphase,remaining_native_cells=ncell):raise ValueError('Depth2 progress disagrees with witnesses')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes']);check_hashes(meta['source_hashes']);prerequisites(record,proof_path,children_paths)
    if sha(runner)!=summary['runner_source_sha256']:raise ValueError('Depth2 runner changed during replay')
    total=8*pred['total_original_labelled_phase_grid_cells'];combined=8*pred['combined_excluded_labelled_phase_grid_cells']+checked
    if combined+count['remaining_phase_cells']!=total:raise ValueError('Depth2 original cover conservation failed')
    return dict(schema='independently_replayed_depth2_speed_magnitude_scan.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        record_sha256=sha(record_path),scan_summary_sha256=sha(summary_path),scan_input_hashes=summary['input_hashes'],scan_output_hashes=summary['output_hashes'],
        predecessor_independent_certificate_sha256=PARENT_SHA,optical_certificate_sha256=parent.OPTICAL_SHA,
        optical_child_certificate_paths=[str(p.relative_to(ROOT)) for p in children_paths],optical_child_certificate_sha256=[sha(p) for p in children_paths],
        prior_completed_optical_and_frontier_replays_reused_with_current_transitive_bindings=True,partial_caps=caps,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(parent.__file__),Path(parent.fine.__file__),Path(parent.resume.__file__),Path(parent.resume.phase.__file__),Path(ancestor.__file__),runner,ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')},
        independent_sine_entries_replayed=16000,sine_replay_precision_bits=256,observation_row_replay=observations,
        all_removed_phase_witnesses_independently_replayed=checked,minimum_strict_fixed_gap=gap,processed_rows=processed,total_rows=len(rows),witness_row_summary=details,partition=count,
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=combined,remaining_labelled_phase_grid_cells=count['remaining_phase_cells'],remaining_native_grid_cells=len(remaining),
        original_prior_excluded_volume_fraction=str(F(combined,total)),native_speed_width='1/400',native_phase_width_degrees=9,speed_refinement_depth=2,
        key_encoding='root=key//64;old_child=(key//8)%8;new_child=key%8;ordered_bin=4*rootbin+2*oldbit+newbit',
        maximum_primitive_absolute_integer=2*Q*Q,maximum_weighted_absolute_integer=sum(caps)*2*Q,
        closed_original_speed_and_phase_cover_complete=True,full_other_native_priors_retained=True,physical_order_preserved=True,all18_unknown_native_parameters=True,
        cpp_predicates_or_counts_trusted=False,remaining_cells_are_not_compatibility_witnesses=True,actual_partial_exclusions_proved=True,
        global_recovery_proved=False,seconds=time.perf_counter()-started)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('summary',type=Path);ap.add_argument('--children',nargs=3,type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    report=run(args.summary,args.children);args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','all_removed_phase_witnesses_independently_replayed','remaining_labelled_phase_grid_cells','remaining_native_grid_cells','seconds')}),flush=True)
