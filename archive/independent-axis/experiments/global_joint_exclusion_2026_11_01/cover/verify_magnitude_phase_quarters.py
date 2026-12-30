"""Independent64-way closed phase cover on the certified .005Hz frontier.

Each retained old half-phase label becomes eight closed quarter-phase labels.
Both the old frontier and the stronger optical lemma are pinned completed
receipts whose current descendant bindings are checked. Every new witness and
the entire finite label partition are independently reconstructed.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import verify_magnitude_fine_scan as fine
resume=fine.parent;ancestor=resume.ancestor;ROOT=fine.ROOT;BASE=fine.BASE;Q=fine.Q;M=fine.M
sha=fine.sha;check_hashes=fine.check_hashes
PARENT_SHA='bff45dd1223726bd421ce085615ceef60dd9f84c5b4a5e00b961d227552b1302'
OPTICAL_SHA='708f02bcb1f35b26410befa6efec9aa6261b21417b55b31c25622c788d45654b'


def recursive_bindings(value):
    if isinstance(value,dict):
        for key,child in value.items():
            if key=='source_hashes' or key.endswith('artifact_hashes'):check_hashes(child)
            else:recursive_bindings(child)
    elif isinstance(value,(list,tuple)):
        for child in value:recursive_bindings(child)


def prerequisites(record,proof_path,child_paths):
    resume.predecessor(record)
    middle=BASE/'ibex/global_magnitude/phase_tighter_full.independent.json'
    if sha(middle)!=fine.TRUSTED_PARENT_SHA:raise ValueError('Changed intermediate phase receipt')
    middle_proof=json.loads(middle.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):check_hashes(middle_proof[field])
    parent_path=BASE/'ibex/global_magnitude/fine_tighter_full.independent.json'
    if sha(parent_path)!=PARENT_SHA:raise ValueError('Unrecognized completed fine frontier')
    pred=json.loads(parent_path.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):check_hashes(pred[field])
    parent_summary=BASE/'ibex/global_magnitude/fine_tighter_full.json'
    if sha(parent_summary)!=pred['scan_summary_sha256']:raise ValueError('Changed fine-parent summary')
    old_optical=BASE/'algebra/directed_magnitude_v2_proved/optical_certificate.json'
    old_children=[ROOT/p for p in pred['optical_dependency']['child_certificate_paths']]
    if sha(old_optical)!=pred['optical_dependency']['optical_certificate_sha256']:raise ValueError('Fine parent optical receipt changed')
    resume.optical(record,old_optical,old_children)
    if sha(proof_path)!=OPTICAL_SHA:raise ValueError('Unrecognized completed stronger optical proof')
    proof=json.loads(proof_path.read_text());children=[json.loads(p.read_text()) for p in child_paths]
    if proof['record_binding']!=ancestor.digest(record) or proof['schema']!='verified_directed_scalar_output_magnitude.v3':raise ValueError('Stronger optical record/schema changed')
    if [ancestor.digest(c) for c in children]!=proof['partial_certificate_bindings']:raise ValueError('Stronger optical child objects changed')
    if tuple(map(F,proof['partial_caps']))!=(F(1024),F(512),F(512)) or proof['necessary_directed_magnitude_proved'] is not True or proof['global_recovery_proved'] is not False:
        raise ValueError('Stronger optical scope changed')
    recursive_bindings(proof)
    for child in children:recursive_bindings(child)
    prior=np.fromfile(BASE/'ibex/global_magnitude/fine_tighter_full.remaining.bin',dtype=np.dtype([('key','<u8'),('mask','<u4')],align=False))
    prior=np.column_stack((prior['key'],prior['mask'])).astype(np.uint64)
    if len(prior)!=pred['remaining_native_grid_cells']:raise ValueError('Parent native cardinality changed')
    return pred,prior,proof,(1024,512,512)


def parent_half(quarter):
    return ((quarter>>1)&1)+2*((quarter>>3)&1)+4*((quarter>>5)&1)


def popcount64(values):
    lookup=np.array([v.bit_count() for v in range(256)],dtype=np.uint8)
    return lookup[np.ascontiguousarray(values,dtype='<u8').view(np.uint8).reshape(-1,8)].sum(axis=1,dtype=np.uint64)


def partition(prior,removed,remaining):
    if prior.ndim!=2 or prior.shape[1]!=2 or removed.ndim!=2 or removed.shape[1]!=3 or remaining.ndim!=2 or remaining.shape[1]!=2:
        raise ValueError('Malformed quarter arrays')
    if len(prior) and (np.any(prior[:,0]>=8*M**3) or np.any(prior[:,1]==0) or np.any(prior[:,1]>255) or np.any(prior[1:,0]<=prior[:-1,0])):
        raise ValueError('Invalid fine-parent masks')
    if len(removed) and (np.any(removed[:,0]>=8*M**3) or np.any(removed[:,1]>=64)):raise ValueError('Invalid quarter removal')
    if len(remaining) and (np.any(remaining[:,0]>=8*M**3) or np.any(remaining[:,1]==0) or np.any(remaining[1:,0]<=remaining[:-1,0])):
        raise ValueError('Invalid retained quarter masks')
    ridx=resume.phase.predecessor_indices(prior[:,0],removed[:,0]);sidx=resume.phase.predecessor_indices(prior[:,0],remaining[:,0])
    if np.any((prior[ridx,1] & (np.uint64(1)<<parent_half(removed[:,1])))==0):raise ValueError('Removed quarter has no retained half-parent')
    allowed=np.zeros(len(prior),dtype=np.uint64)
    for p in range(64):
        half=int(parent_half(p));allowed|=np.where((prior[:,1]&np.uint64(1<<half))!=0,np.uint64(1<<p),np.uint64(0))
    if np.any(remaining[:,1]&~allowed[sidx]):raise ValueError('Quarter survivor added a missing half-parent')
    original_counts=8*popcount64(prior[:,1]);total=int(original_counts.sum(dtype=np.uint64));kept=int(popcount64(remaining[:,1]).sum(dtype=np.uint64))
    if len(removed)+kept!=total:raise ValueError('Quarter cover cardinality gap')
    labels=[removed[:,0]*np.uint64(64)+removed[:,1]]
    for p in range(64):labels.append(remaining[(remaining[:,1]&np.uint64(1<<p))!=0,0]*np.uint64(64)+np.uint64(p))
    union=np.concatenate(labels);union.sort()
    if len(union)>1 and np.any(union[1:]<=union[:-1]):raise ValueError('Repeated quarter label')
    nremoved=np.bincount(ridx,minlength=len(prior));fully=nremoved==original_counts
    if np.any(nremoved>original_counts) or int(fully.sum())!=len(prior)-len(remaining):raise ValueError('Quarter native count mismatch')
    return dict(input_native_cells=len(prior),input_parent_phase_cells=total//8,input_phase_cells=total,
        removed_phase_cells=len(removed),remaining_phase_cells=kept,remaining_native_cells=len(remaining),fully_removed_native_cells=int(fully.sum()),
        closed_phase_children_per_retained_half=8,complete_parent_label_times8_partition=True,
        every_quarter_has_retained_half_parent=True,all_uint64_labels_distinct=True,
        sorted_complete_quarter_label_sha256=hashlib.sha256(union.tobytes()).hexdigest()),ridx,fully


def costs(table,row):
    axis,k,l,sign,_=map(int,row);n=np.arange(-700,700,dtype=np.int64)
    bl,bh=fine.sine(table,(k-l)*n,(k-l)*(n+1));out=[]
    for quarter in range(4):
        shift=2000 if axis else 0;offset=-400+200*quarter
        al,ah=fine.sine(table,(k+l)*n+offset+shift,(k+l)*(n+1)+offset+200+shift)
        product=np.stack((al*bl,al*bh,ah*bl,ah*bh));low=product.min(axis=0);high=product.max(axis=0)
        if axis==0:rl=np.floor_divide(-2*high,Q);rh=-np.floor_divide(2*low,Q)
        else:rl=np.floor_divide(2*low,Q);rh=-np.floor_divide(-2*high,Q)
        values=np.concatenate((np.maximum(0,rh if sign==-1 else -rl),np.maximum(0,rh if sign==1 else -rl)))
        out.append(-np.floor_divide(-int(table[400,1])*values,Q))
    result=np.stack(out)
    if np.any(result<0) or np.any(result>2*Q):raise ValueError('Quarter face outside integer envelope')
    return result


def replay(table,rows,removed,processed,caps):
    nr=len(removed)
    if nr and (np.any(removed[:,2]>=processed) or np.any(removed[1:,2]<removed[:-1,2])):raise ValueError('Quarter witness prefix/order invalid')
    boundary=np.r_[0,np.flatnonzero(removed[1:,2]!=removed[:-1,2])+1,nr] if nr else np.array([0]);checked=0;minimum=None;details=[]
    for begin,end in zip(boundary[:-1],boundary[1:]):
        row=int(removed[begin,2]);value=costs(table,rows[row]);threshold=int(rows[row,4]);local=None
        for at in range(int(begin),int(end),1<<20):
            data=removed[at:min(int(end),at+(1<<20))];key=data[:,0].astype(np.int64);p=data[:,1].astype(np.int64)
            coarse=key//8;child=key%8;pi=coarse//(M*M);pj=(coarse//M)%M;pk=coarse%M
            i=1400*(pi//700)+2*(pi%700)+(child&1);j=1400*(pj//700)+2*(pj%700)+((child>>1)&1);k=1400*(pk//700)+2*(pk%700)+((child>>2)&1)
            upper=caps[0]*value[p&3,i]+caps[1]*value[(p>>2)&3,j]+caps[2]*value[(p>>4)&3,k]
            gap=threshold-upper
            if np.any(gap<=0):raise ValueError('Quarter removal lacks strict independently reconstructed witness')
            v=int(gap.min());local=v if local is None else min(local,v);checked+=len(data)
        minimum=local if minimum is None else min(minimum,local)
        details.append(dict(row=row,removed_phase_cells=int(end-begin),minimum_strict_fixed_gap=local))
    if checked!=nr:raise ValueError('A quarter witness was omitted')
    return checked,minimum,details


def run(summary_path,children_paths):
    started=time.perf_counter();summary_path=Path(summary_path).resolve();child_paths=[Path(p).resolve() for p in children_paths]
    summary=json.loads(summary_path.read_text());result=summary['result']
    runner=BASE/'ibex/run_directed_magnitude_quarter_scan.py'
    if sha(runner)!=summary['runner_source_sha256']:raise ValueError('Quarter runner provenance changed')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    proof_path=ROOT/summary['optical_certificate_path'];pred,prior,proof,caps=prerequisites(record,proof_path,child_paths)
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    old_tables=BASE/'algebra/directed_magnitude_tables';_,rows,observations=ancestor.tables_and_rows(record,old_tables,proof)
    directory=BASE/'algebra/directed_magnitude_tables_8000';meta_path=directory/'certificate.json';sine_path=directory/'sin8000_i64le.bin'
    meta=json.loads(meta_path.read_text());check_hashes(meta['source_hashes'])
    if meta['fixed_scale']!=Q or meta['sine_turn_period']!=8000 or sha(sine_path)!=meta['sine_layout']['sha256'] or sha(old_tables/'rows_i64le.bin')!=meta['row_layout']['sha256']:
        raise ValueError('Quarter sine table contract changed')
    table=np.fromfile(sine_path,dtype='<i8').reshape(8000,2)
    if np.any(table[:,0]>table[:,1]) or np.any(table < -Q) or np.any(table>Q):raise ValueError('Invalid sine table')
    ctx=ancestor.DyadicContext(256);exact={0:0,2000:Q,4000:0,6000:-Q}
    for r in range(8000):
        lo,hi=map(int,table[r])
        if r in exact:
            if (lo,hi)!=(exact[r],exact[r]):raise ValueError('Quarter-turn table entry changed')
        else:
            interval=ctx.sincos_turns(F(r,8000))[0]
            if not F(lo,Q)<=interval.lower<=interval.upper<=F(hi,Q):raise ValueError('Sine entry failed independent256bit replay')
    inputs=(BASE/'ibex/global_magnitude/fine_tighter_full.remaining.bin',BASE/'ibex/global_magnitude/fine_tighter_full.json',
        BASE/'ibex/global_magnitude/fine_tighter_full.independent.json',sine_path,old_tables/'rows_i64le.bin',meta_path,proof_path)
    if {str((ROOT/p).resolve()) for p in summary['input_hashes']}!={str(p.resolve()) for p in inputs}:raise ValueError('Unexpected quarter inputs')
    prefix=summary_path.with_suffix('');rp=Path(str(prefix)+'.removed.bin');sp=Path(str(prefix)+'.remaining.bin');pp=Path(str(prefix)+'.progress.jsonl')
    if {str((ROOT/p).resolve()) for p in summary['output_hashes']}!={str(p.resolve()) for p in (rp,sp,pp)}:raise ValueError('Unexpected quarter outputs')
    if rp.stat().st_size%16 or sp.stat().st_size%16:raise ValueError('Truncated16-byte quarter wire file')
    raw=np.fromfile(rp,dtype=np.dtype([('key','<u8'),('phase','<u4'),('row','<u4')],align=False));removed=np.column_stack((raw['key'],raw['phase'],raw['row'])).astype(np.uint64)
    remaining=np.fromfile(sp,dtype='<u8').reshape(-1,2)
    processed=result['processed_rows']
    if type(processed) is not int or not 0<=processed<=len(rows) or result['total_rows']!=len(rows) or tuple(result['caps'])!=caps:
        raise ValueError('Quarter row prefix or runtime optical caps changed')
    count,indices,fully=partition(prior,removed,remaining)
    if count['input_parent_phase_cells']!=pred['remaining_labelled_phase_grid_cells'] or len(prior)!=pred['remaining_native_grid_cells']:raise ValueError('Parent cardinality changed')
    for key in ('input_native_cells','input_parent_phase_cells','input_phase_cells','removed_phase_cells','remaining_phase_cells','remaining_native_cells','fully_removed_native_cells'):
        if type(result[key]) is not int or result[key]!=count[key]:raise ValueError('Declared quarter count differs: '+key)
    checked,gap,details=replay(table,rows,removed,processed,caps)
    frequencies=np.bincount(removed[:,2].astype(np.int64),minlength=processed) if len(removed) else np.zeros(processed,dtype=np.int64)
    last=np.zeros(len(prior),dtype=np.int64)
    if len(removed):np.maximum.at(last,indices,removed[:,2].astype(np.int64))
    native=np.bincount(last[fully],minlength=processed);progress=[json.loads(line) for line in pp.read_text().splitlines()]
    if len(progress)!=processed:raise ValueError('Quarter progress prefix incomplete')
    nphase=count['input_phase_cells'];ncell=len(prior)
    for r,item in enumerate(progress):
        nphase-=int(frequencies[r]);ncell-=int(native[r])
        if item!=dict(row=r,removed_phase_cells=int(frequencies[r]),remaining_phase_cells=nphase,remaining_native_cells=ncell):raise ValueError('Quarter progress disagrees with actual witness partition')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes']);check_hashes(meta['source_hashes']);prerequisites(record,proof_path,child_paths)
    if sha(runner)!=summary['runner_source_sha256']:raise ValueError('Quarter runner changed during replay')
    total=8*pred['total_original_labelled_phase_grid_cells'];combined=8*pred['combined_excluded_labelled_phase_grid_cells']+checked
    if combined+count['remaining_phase_cells']!=total:raise ValueError('Quarter global cover conservation failed')
    return dict(schema='independently_replayed_phase_quarter_magnitude_scan.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        record_sha256=sha(record_path),scan_summary_sha256=sha(summary_path),scan_input_hashes=summary['input_hashes'],scan_output_hashes=summary['output_hashes'],
        predecessor_independent_certificate_sha256=PARENT_SHA,optical_certificate_sha256=OPTICAL_SHA,
        optical_child_certificate_paths=[str(p.relative_to(ROOT)) for p in child_paths],optical_child_certificate_sha256=[sha(p) for p in child_paths],
        prior_completed_optical_and_frontier_replays_reused_with_current_transitive_bindings=True,partial_caps=caps,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(fine.__file__),Path(resume.__file__),Path(resume.phase.__file__),Path(ancestor.__file__),runner,ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')},
        independent_sine_entries_replayed=8000,sine_replay_precision_bits=256,observation_row_replay=observations,
        all_removed_phase_witnesses_independently_replayed=checked,minimum_strict_fixed_gap=gap,processed_rows=processed,total_rows=len(rows),witness_row_summary=details,partition=count,
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=combined,remaining_labelled_phase_grid_cells=count['remaining_phase_cells'],remaining_native_grid_cells=len(remaining),
        original_prior_excluded_volume_fraction=str(F(combined,total)),native_speed_width='1/200',native_phase_width_degrees=9,
        phase_encoding='q0+4*q1+16*q2; quarters[-18,-9],[-9,0],[0,9],[9,18]',
        maximum_primitive_absolute_integer=2*Q*Q,maximum_weighted_absolute_integer=sum(caps)*2*Q,
        closed_original_phase_cover_complete=True,full_other_native_priors_retained=True,physical_order_preserved=True,all18_unknown_native_parameters=True,
        cpp_predicates_or_counts_trusted=False,remaining_cells_are_not_compatibility_witnesses=True,
        actual_partial_exclusions_proved=True,global_recovery_proved=False,seconds=time.perf_counter()-started)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('summary',type=Path);ap.add_argument('--children',nargs=3,type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    report=run(args.summary,args.children);args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','all_removed_phase_witnesses_independently_replayed','remaining_labelled_phase_grid_cells','remaining_native_grid_cells','seconds')}),flush=True)
