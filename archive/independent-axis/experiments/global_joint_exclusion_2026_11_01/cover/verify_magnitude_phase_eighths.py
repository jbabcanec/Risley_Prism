"""Independent sparse eight-way phase-axis refinement of the .0025-Hz cover.

Each retained quarter label has eight closed phase children. The same 16000
point sine table and exact observation rows were already fully replayed in the
pinned predecessor. Their current bytes and every source binding are checked;
--fresh-table additionally repeats that arithmetic. Every NEW witness and the
entire removed/retained label partition are always independently reconstructed.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import verify_magnitude_speed_depth2 as prior
ROOT=prior.ROOT;BASE=prior.BASE;Q=prior.Q;M=prior.M;ancestor=prior.ancestor
sha=prior.sha;check_hashes=prior.check_hashes
PARENT_SHA='924863029d1c5bc7309eb1120142ebe57cb82eadad9ad06eaf01af582731a9d7'


def prerequisites(record,proof_path,children_paths):
    prior.prerequisites(record,proof_path,children_paths)
    path=BASE/'ibex/global_magnitude/depth2_full.independent.json'
    if sha(path)!=PARENT_SHA:raise ValueError('Unknown completed depth2 proof')
    pred=json.loads(path.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):check_hashes(pred[field])
    summary=BASE/'ibex/global_magnitude/depth2_full.json'
    if sha(summary)!=pred['scan_summary_sha256']:raise ValueError('Depth2 summary changed')
    if sha(proof_path)!=pred['optical_certificate_sha256']:raise ValueError('Eighths must preserve the verified depth2 optical proof')
    masks=np.fromfile(BASE/'ibex/global_magnitude/depth2_full.remaining.bin',dtype='<u8').reshape(-1,2)
    if len(masks)!=pred['remaining_native_grid_cells']:raise ValueError('Depth2 native count changed')
    return pred,masks,json.loads(proof_path.read_text()),(1024,512,512)


def parent_quarter(phase):
    return ((phase>>1)&3)+4*((phase>>4)&3)+16*((phase>>7)&3)


def costs(table,row):
    axis,k,l,sign,_=map(int,row);n=np.arange(-1400,1400,dtype=np.int64)
    bl,bh=prior.sine(table,(k-l)*n,(k-l)*(n+1));out=[]
    for eighth in range(8):
        shift=4000 if axis else 0;offset=-800+200*eighth
        al,ah=prior.sine(table,(k+l)*n+offset+shift,(k+l)*(n+1)+offset+200+shift)
        product=np.stack((al*bl,al*bh,ah*bl,ah*bh));low=product.min(axis=0);high=product.max(axis=0)
        if axis==0:rl=np.floor_divide(-2*high,Q);rh=-np.floor_divide(2*low,Q)
        else:rl=np.floor_divide(2*low,Q);rh=-np.floor_divide(-2*high,Q)
        values=np.concatenate((np.maximum(0,rh if sign==-1 else -rl),np.maximum(0,rh if sign==1 else -rl)))
        out.append(-np.floor_divide(-int(table[800,1])*values,Q))
    result=np.stack(out)
    if np.any(result<0) or np.any(result>2*Q):raise ValueError('Eighth face outside integer envelope')
    return result


def partition(before,removed,remaining):
    if before.ndim!=2 or before.shape[1]!=2 or removed.ndim!=2 or removed.shape[1]!=3 or remaining.ndim!=2 or remaining.shape[1]!=2:
        raise ValueError('Malformed eighth arrays')
    if len(before) and (np.any(before[:,0]>=64*M**3) or np.any(before[:,1]==0) or np.any(before[1:,0]<=before[:-1,0])):
        raise ValueError('Invalid depth2 parent masks')
    if len(removed) and (np.any(removed[:,0]>=64*M**3) or np.any(removed[:,1]>=512)):raise ValueError('Invalid removed eighth label')
    if len(remaining):
        if np.any(remaining[:,0]>=64*M**3) or np.any(remaining[:,1]>=512):raise ValueError('Invalid retained eighth label')
        if np.any(remaining[1:,0]<remaining[:-1,0]) or np.any((remaining[1:,0]==remaining[:-1,0])&(remaining[1:,1]<=remaining[:-1,1])):
            raise ValueError('Eighth survivors must be distinct lexicographically sorted labels')
    ridx=prior.parent.resume.phase.predecessor_indices(before[:,0],removed[:,0])
    sidx=prior.parent.resume.phase.predecessor_indices(before[:,0],remaining[:,0])
    for indices,data in ((ridx,removed),(sidx,remaining)):
        if np.any((before[indices,1]&(np.uint64(1)<<parent_quarter(data[:,1])))==0):raise ValueError('Eighth label has no retained parent quarter')
    original=8*prior.parent.popcount64(before[:,1]);total=int(original.sum(dtype=np.uint64))
    if len(removed)+len(remaining)!=total:raise ValueError('Eighth cover cardinality gap')
    labels=np.concatenate((removed[:,0]*np.uint64(512)+removed[:,1],remaining[:,0]*np.uint64(512)+remaining[:,1]));labels.sort()
    if len(labels)>1 and np.any(labels[1:]<=labels[:-1]):raise ValueError('Repeated eighth label')
    nremoved=np.bincount(ridx,minlength=len(before));fully=nremoved==original
    native_remaining=int(np.count_nonzero(np.r_[True,remaining[1:,0]!=remaining[:-1,0]])) if len(remaining) else 0
    if np.any(nremoved>original) or int(fully.sum())!=len(before)-native_remaining:raise ValueError('Eighth native count mismatch')
    return dict(input_native_cells=len(before),input_parent_phase_cells=total//8,input_phase_cells=total,
        removed_phase_cells=len(removed),remaining_phase_cells=len(remaining),remaining_native_cells=native_remaining,
        fully_removed_native_cells=int(fully.sum()),closed_phase_children_per_parent=8,
        complete_parent_label_times8_partition=True,every_eighth_in_retained_parent_quarter=True,
        all_uint64_labels_distinct=True,sorted_complete_eighth_label_sha256=hashlib.sha256(labels.tobytes()).hexdigest()),ridx,fully


def replay(table,rows,removed,processed,caps):
    if tuple(caps)!=(1024,512,512):raise ValueError('Unsupported optical caps')
    nr=len(removed)
    if nr and (np.any(removed[:,2]>=processed) or np.any(removed[1:,2]<removed[:-1,2])):raise ValueError('Eighth witness row prefix/order invalid')
    boundaries=np.r_[0,np.flatnonzero(removed[1:,2]!=removed[:-1,2])+1,nr] if nr else np.array([0]);checked=0;minimum=None;details=[]
    for begin,end in zip(boundaries[:-1],boundaries[1:]):
        row=int(removed[begin,2]);value=costs(table,rows[row]);threshold=int(rows[row,4]);local=None
        for at in range(int(begin),int(end),1<<20):
            data=removed[at:min(int(end),at+(1<<20))];p=data[:,1].astype(np.int64);i,j,k=prior.coordinates(data[:,0])
            upper=caps[0]*value[p&7,i]+caps[1]*value[(p>>3)&7,j]+caps[2]*value[(p>>6)&7,k]
            gap=threshold-upper
            if np.any(gap<=0):raise ValueError('Eighth removal lacks strict independently reconstructed witness')
            v=int(gap.min());local=v if local is None else min(local,v);checked+=len(data)
        minimum=local if minimum is None else min(minimum,local)
        details.append(dict(row=row,removed_phase_cells=int(end-begin),minimum_strict_fixed_gap=local))
    if checked!=nr:raise ValueError('An eighth witness was omitted')
    return checked,minimum,details


def tables(record,proof,pred,*,fresh=False):
    directory=BASE/'algebra/directed_magnitude_tables_16000';meta_path=directory/'certificate.json';sine_path=directory/'sin16000_i64le.bin'
    row_path=BASE/'algebra/directed_magnitude_tables/rows_i64le.bin';meta=json.loads(meta_path.read_text());check_hashes(meta['source_hashes'])
    # These exact files were the inputs to the pinned, full256-bit predecessor replay.
    for path in (meta_path,sine_path,row_path):
        matches=[value for name,value in pred['scan_input_hashes'].items() if (ROOT/name).resolve()==path.resolve()]
        if matches!=[sha(path)]:raise ValueError('Table/row bytes differ from fully replayed predecessor inputs')
    if meta['fixed_scale']!=Q or meta['sine_turn_period']!=16000 or sha(sine_path)!=meta['sine_layout']['sha256'] or sha(row_path)!=meta['row_layout']['sha256']:
        raise ValueError('Eighth table contract changed')
    table=np.fromfile(sine_path,dtype='<i8').reshape(16000,2);rows=np.fromfile(row_path,dtype='<i8').reshape(-1,5)
    if np.any(table[:,0]>table[:,1]) or np.any(table < -Q) or np.any(table>Q) or len(rows)!=pred['total_rows']:raise ValueError('Invalid fixed tables')
    if fresh:
        _,rebuilt,observations=ancestor.tables_and_rows(record,row_path.parent,proof)
        if not np.array_equal(rows,rebuilt):raise ValueError('Observation rows failed fresh exact reconstruction')
        ctx=ancestor.DyadicContext(256);exact={0:0,4000:Q,8000:0,12000:-Q}
        for r in range(16000):
            lo,hi=map(int,table[r])
            if r in exact:
                if (lo,hi)!=(exact[r],exact[r]):raise ValueError('Exact eighth quarter turn changed')
            else:
                interval=ctx.sincos_turns(F(r,16000))[0]
                if not F(lo,Q)<=interval.lower<=interval.upper<=F(hi,Q):raise ValueError('Sine failed fresh256bit replay')
    return table,rows,dict(mode='fresh_256bit_sine_and_exact_observation_replay' if fresh else 'pinned_full_depth2_arithmetic_receipt_with_current_bytes_and_sources',
        completed_predecessor_receipt_sha256=PARENT_SHA,sine_entries=16000,sine_precision_bits=256,observation_rows=len(rows),
        sine_sha256=sha(sine_path),rows_sha256=sha(row_path),table_metadata_sha256=sha(meta_path),source_hashes=meta['source_hashes'])


def run(summary_path,children_paths,*,fresh_table=False):
    started=time.perf_counter();summary_path=Path(summary_path).resolve();children_paths=[Path(p).resolve() for p in children_paths]
    summary=json.loads(summary_path.read_text());result=summary['result'];runner=BASE/'ibex/run_directed_magnitude_eighth_scan.py'
    if sha(runner)!=summary['runner_source_sha256']:raise ValueError('Eighth runner changed')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    proof_path=ROOT/summary['optical_certificate_path'];pred,before,proof,caps=prerequisites(record,proof_path,children_paths)
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    table,rows,table_receipt=tables(record,proof,pred,fresh=fresh_table)
    directory=BASE/'algebra/directed_magnitude_tables_16000'
    inputs=(BASE/'ibex/global_magnitude/depth2_full.remaining.bin',BASE/'ibex/global_magnitude/depth2_full.json',
        BASE/'ibex/global_magnitude/depth2_full.independent.json',directory/'sin16000_i64le.bin',BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',directory/'certificate.json',proof_path)
    if {str((ROOT/p).resolve()) for p in summary['input_hashes']}!={str(p.resolve()) for p in inputs}:raise ValueError('Unexpected eighth inputs')
    prefix=summary_path.with_suffix('');rp=Path(str(prefix)+'.removed.bin');sp=Path(str(prefix)+'.remaining.bin');pp=Path(str(prefix)+'.progress.jsonl')
    if {str((ROOT/p).resolve()) for p in summary['output_hashes']}!={str(p.resolve()) for p in (rp,sp,pp)}:raise ValueError('Unexpected eighth outputs')
    if rp.stat().st_size%16 or sp.stat().st_size%12:raise ValueError('Truncated eighth wire file')
    raw=np.fromfile(rp,dtype=np.dtype([('key','<u8'),('phase','<u4'),('row','<u4')],align=False));removed=np.column_stack((raw['key'],raw['phase'],raw['row'])).astype(np.uint64)
    raw=np.fromfile(sp,dtype=np.dtype([('key','<u8'),('phase','<u4')],align=False));remaining=np.column_stack((raw['key'],raw['phase'])).astype(np.uint64)
    processed=result['processed_rows']
    if type(processed) is not int or not 0<=processed<=len(rows) or result['total_rows']!=len(rows) or tuple(result['caps'])!=caps:raise ValueError('Eighth row prefix/runtime caps changed')
    count,indices,fully=partition(before,removed,remaining)
    if count['input_parent_phase_cells']!=pred['remaining_labelled_phase_grid_cells']:raise ValueError('Depth2 parent phase count changed')
    for name in ('input_native_cells','input_parent_phase_cells','input_phase_cells','removed_phase_cells','remaining_phase_cells','remaining_native_cells','fully_removed_native_cells'):
        if type(result[name]) is not int or result[name]!=count[name]:raise ValueError('Declared eighth count differs: '+name)
    checked,gap,details=replay(table,rows,removed,processed,caps)
    frequencies=np.bincount(removed[:,2].astype(np.int64),minlength=processed) if len(removed) else np.zeros(processed,dtype=np.int64)
    last=np.zeros(len(before),dtype=np.int64)
    if len(removed):np.maximum.at(last,indices,removed[:,2].astype(np.int64))
    native=np.bincount(last[fully],minlength=processed);progress=[json.loads(line) for line in pp.read_text().splitlines()]
    if len(progress)!=processed:raise ValueError('Eighth progress prefix incomplete')
    nphase=count['input_phase_cells'];ncell=count['input_native_cells']
    for r,item in enumerate(progress):
        nphase-=int(frequencies[r]);ncell-=int(native[r])
        if item!=dict(row=r,removed_phase_cells=int(frequencies[r]),remaining_phase_cells=nphase,remaining_native_cells=ncell):raise ValueError('Eighth progress disagrees with witnesses')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes']);check_hashes(table_receipt['source_hashes']);prerequisites(record,proof_path,children_paths)
    if sha(runner)!=summary['runner_source_sha256']:raise ValueError('Eighth runner changed during replay')
    total=8*pred['total_original_labelled_phase_grid_cells'];combined=8*pred['combined_excluded_labelled_phase_grid_cells']+checked
    if combined+count['remaining_phase_cells']!=total:raise ValueError('Eighth original cover conservation failed')
    return dict(schema='independently_replayed_phase_eighth_magnitude_scan.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        record_sha256=sha(record_path),scan_summary_sha256=sha(summary_path),scan_input_hashes=summary['input_hashes'],scan_output_hashes=summary['output_hashes'],
        predecessor_independent_certificate_sha256=PARENT_SHA,optical_certificate_sha256=prior.parent.OPTICAL_SHA,
        optical_child_certificate_paths=[str(p.relative_to(ROOT)) for p in children_paths],optical_child_certificate_sha256=[sha(p) for p in children_paths],
        prior_completed_optical_and_frontier_replays_reused_with_current_transitive_bindings=True,partial_caps=caps,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(prior.__file__),Path(prior.parent.__file__),Path(prior.parent.fine.__file__),Path(prior.parent.resume.__file__),Path(prior.parent.resume.phase.__file__),Path(ancestor.__file__),runner,ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')},
        table_arithmetic_dependency=table_receipt,all_removed_phase_witnesses_independently_replayed=checked,minimum_strict_fixed_gap=gap,
        processed_rows=processed,total_rows=len(rows),witness_row_summary=details,partition=count,
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=combined,remaining_labelled_phase_grid_cells=count['remaining_phase_cells'],remaining_native_grid_cells=count['remaining_native_cells'],
        original_prior_excluded_volume_fraction=str(F(combined,total)),native_speed_width='1/400',native_phase_width_degrees='9/2',speed_refinement_depth=2,
        phase_encoding='p0+8*p1+64*p2;parent=(p0//2)+4*(p1//2)+16*(p2//2)',
        maximum_primitive_absolute_integer=2*Q*Q,maximum_weighted_absolute_integer=sum(caps)*2*Q,
        closed_original_speed_and_phase_cover_complete=True,full_other_native_priors_retained=True,physical_order_preserved=True,all18_unknown_native_parameters=True,
        cpp_predicates_or_counts_trusted=False,remaining_cells_are_not_compatibility_witnesses=True,actual_partial_exclusions_proved=True,
        global_recovery_proved=False,seconds=time.perf_counter()-started)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('summary',type=Path);ap.add_argument('--children',nargs=3,type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--fresh-table',action='store_true');args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    report=run(args.summary,args.children,fresh_table=args.fresh_table);args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','all_removed_phase_witnesses_independently_replayed','remaining_labelled_phase_grid_cells','remaining_native_grid_cells','seconds')}),flush=True)
