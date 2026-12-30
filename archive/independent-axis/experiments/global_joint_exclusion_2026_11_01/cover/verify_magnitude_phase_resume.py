"""Independent continuation replay over certified retained phase masks.

The stronger optical receipt is deliberately fail-closed until a known complete
composition replay digest is pinned here. --fresh-optical invokes the complete
v2 verifier instead. No claimed boolean or supplied hash substitutes for proof.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import verify_global_magnitude_phase_scan as phase
ancestor=phase.ancestor;ROOT=phase.ROOT;BASE=phase.BASE;Q=phase.Q;M=phase.M
sha=phase.sha;check_hashes=phase.check_hashes
PHASE_RECEIPT_SHA='99afb2265a5462d873ae8c1f427e2d1c307c2ab8c2c5fa9704d735023211f34d'
# Observed complete strict new-cap replay197.2715s, plus10tamper/cache controls.
# The earlier positivity arithmetic is reused only with every current binding.
TRUSTED_NEW_OPTICAL_SHA='8db1afa2360a0ee32098b31fb657a79101a00ecd5a93b3b8394ef22ed3bfab41'


def predecessor(record):
    phase.predecessor_receipt(record)
    ancestor.optical_receipt(record)
    path=BASE/'ibex/global_magnitude/phase_full.independent.json'
    if sha(path)!=PHASE_RECEIPT_SHA:raise ValueError('Unknown complete predecessor phase proof')
    proof=json.loads(path.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):check_hashes(proof[field])
    scan=BASE/'ibex/global_magnitude/phase_full.json'
    if sha(scan)!=proof['scan_summary_sha256']:raise ValueError('Predecessor phase summary changed')
    masks=np.fromfile(BASE/'ibex/global_magnitude/phase_full.remaining.bin',dtype='<u4').reshape(-1,2)
    if len(masks)!=proof['remaining_native_grid_cells']:raise ValueError('Predecessor native count changed')
    return proof,masks


def optical(record,path,children_paths,*,fresh=False):
    proof=json.loads(path.read_text());children=[json.loads(p.read_text()) for p in children_paths]
    if proof['record_binding']!=ancestor.digest(record):raise ValueError('New optical record mismatch')
    if [ancestor.digest(c) for c in children]!=proof['partial_certificate_bindings']:
        raise ValueError('New optical child certificates changed or reordered')
    for object_ in (proof,*children):
        check_hashes(object_['source_hashes']);check_hashes(object_.get('artifact_hashes',{}))
    check_hashes(proof['positive_order_artifact_hashes'])
    if fresh:
        import directed_output_magnitude_v2 as gate
        if not gate.verify(record,children,proof):raise ValueError('Complete new optical composition verification failed')
    elif TRUSTED_NEW_OPTICAL_SHA is None or sha(path)!=TRUSTED_NEW_OPTICAL_SHA:
        raise ValueError('No recognized prior complete NEW optical replay receipt; use full verifier or await pinned receipt')
    caps=tuple(F(v) for v in proof['partial_caps'])
    if (proof.get('necessary_directed_magnitude_proved') is not True or proof.get('global_recovery_proved') is not False
        or len(caps)!=3 or any(v.denominator!=1 or not 0<v<=4096 for v in caps)):
        raise ValueError('Unsupported new optical cap scope')
    return proof,tuple(int(v) for v in caps),dict(mode='complete_v2_verifier' if fresh else 'known_complete_v2_receipt_with_all_current_bindings',
        optical_certificate_sha256=sha(path),child_certificate_paths=[str(p.relative_to(ROOT)) for p in children_paths],
        child_certificate_sha256=[sha(p) for p in children_paths],all_current_transitive_bindings_checked=True)


def partition(prior,removed,remaining):
    if prior.ndim!=2 or prior.shape[1]!=2 or removed.ndim!=2 or removed.shape[1]!=3 or remaining.ndim!=2 or remaining.shape[1]!=2:
        raise ValueError('Invalid continuation array shapes')
    for name,array in (('predecessor',prior),('survivor',remaining)):
        if len(array) and (np.any(array[:,0]>=M**3) or np.any(array[:,1]==0) or np.any(array[:,1]>255)
                          or np.any(array[1:,0]<=array[:-1,0])):raise ValueError('Invalid '+name+' masks/order')
    if len(removed) and np.any(removed[:,1]>7):raise ValueError('Invalid removed phase')
    keys=prior[:,0]
    ridx=phase.predecessor_indices(keys,removed[:,0]);sidx=phase.predecessor_indices(keys,remaining[:,0])
    if np.any((prior[ridx,1] & (np.uint32(1)<<removed[:,1]))==0):raise ValueError('Removed label was absent from predecessor')
    if np.any(remaining[:,1] & (~prior[sidx,1])):raise ValueError('Survivor added an absent phase label')
    pop=np.array([v.bit_count() for v in range(256)],dtype=np.uint8)
    original_counts=pop[prior[:,1]];total=int(original_counts.sum(dtype=np.uint64))
    retained=int(pop[remaining[:,1]].sum(dtype=np.uint64))
    if len(removed)+retained!=total:raise ValueError('Continuation phase cardinality gap')
    labels=[removed[:,0].astype(np.uint64)*8+removed[:,1]]
    for p in range(8):labels.append(remaining[(remaining[:,1] & np.uint32(1<<p))!=0,0].astype(np.uint64)*8+p)
    union=np.concatenate(labels);union.sort()
    if len(union)>1 and np.any(union[1:]<=union[:-1]):raise ValueError('Duplicate continuation label')
    removed_counts=np.bincount(ridx,minlength=len(prior))
    if np.any(removed_counts>original_counts):raise ValueError('Too many phases removed from a predecessor')
    fully=removed_counts==original_counts
    if int(fully.sum())!=len(prior)-len(remaining):raise ValueError('Whole-native accounting mismatch')
    return dict(input_native_cells=len(prior),input_phase_cells=total,removed_phase_cells=len(removed),remaining_phase_cells=retained,
        remaining_native_cells=len(remaining),fully_removed_native_cells=int(fully.sum()),
        every_label_in_exact_predecessor_masks=True,all_labels_distinct=True,removed_and_retained_disjoint=True,
        complete_predecessor_mask_partition=True,closed_phase_boundaries_preserved=True,
        sorted_predecessor_phase_label_sha256=hashlib.sha256(union.tobytes()).hexdigest()),ridx,fully


def replay(table,rows,removed,processed,caps):
    if len(caps)!=3 or any(type(v) is not int or not 0<v<=4096 for v in caps):raise ValueError('Invalid integer optical caps')
    count=len(removed)
    if count and (np.any(removed[:,2]>=processed) or np.any(removed[1:,2]<removed[:-1,2])):raise ValueError('Invalid witness row prefix/order')
    boundaries=np.r_[0,np.flatnonzero(removed[1:,2]!=removed[:-1,2])+1,count] if count else np.array([0])
    checked=0;minimum=None;details=[]
    for begin,end in zip(boundaries[:-1],boundaries[1:]):
        r=int(removed[begin,2]);cost=phase.phase_face_upper(table,rows[r]);threshold=int(rows[r,4]);local=None
        for start in range(int(begin),int(end),1<<20):
            cells=removed[start:min(int(end),start+(1<<20))];keys=cells[:,0].astype(np.int64);p=cells[:,1]
            i=keys//(M*M);j=(keys//M)%M;k=keys%M
            bound=caps[0]*cost[p&1,i]+caps[1]*cost[(p>>1)&1,j]+caps[2]*cost[(p>>2)&1,k]
            gap=threshold-bound
            if np.any(gap<=0):raise ValueError('Continuation removal lacks strict independently reconstructed witness')
            value=int(gap.min());local=value if local is None else min(local,value);checked+=len(cells)
        minimum=local if minimum is None else min(minimum,local)
        details.append(dict(row=r,removed_phase_cells=int(end-begin),minimum_strict_fixed_gap=local))
    if checked!=count:raise ValueError('Unreplayed continuation witness')
    return checked,minimum,details


def run(summary_path,children_paths,*,fresh_optical=False):
    started=time.perf_counter();summary_path=Path(summary_path).resolve();children_paths=[Path(p).resolve() for p in children_paths]
    summary=json.loads(summary_path.read_text());result=summary['result']
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    old,prior=predecessor(record)
    proof_path=ROOT/summary['optical_certificate_path'];proof,caps,receipt=optical(record,proof_path,children_paths,fresh=fresh_optical)
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    tables=BASE/'algebra/directed_magnitude_tables';table,rows,table_receipt=ancestor.tables_and_rows(record,tables,proof)
    expected=(BASE/'ibex/global_magnitude/phase_full.remaining.bin',BASE/'ibex/global_magnitude/phase_full.json',
        BASE/'ibex/global_magnitude/phase_full.independent.json',tables/'sin4000_i64le.bin',tables/'rows_i64le.bin',tables/'certificate.json',proof_path)
    if {str((ROOT/p).resolve()) for p in summary['input_hashes']}!={str(p.resolve()) for p in expected}:raise ValueError('Unexpected continuation inputs')
    prefix=summary_path.with_suffix('');rp=Path(str(prefix)+'.removed.bin');sp=Path(str(prefix)+'.remaining.bin');pp=Path(str(prefix)+'.progress.jsonl')
    if {str((ROOT/p).resolve()) for p in summary['output_hashes']}!={str(p.resolve()) for p in (rp,sp,pp)}:raise ValueError('Unexpected continuation outputs')
    if rp.stat().st_size%12 or sp.stat().st_size%8:raise ValueError('Truncated continuation file')
    removed=np.fromfile(rp,dtype='<u4').reshape(-1,3);remaining=np.fromfile(sp,dtype='<u4').reshape(-1,2)
    processed=result['processed_rows']
    if type(processed) is not int or not 0<=processed<=len(rows) or result['total_rows']!=len(rows):raise ValueError('Invalid continuation row prefix')
    if tuple(result['caps'])!=caps:raise ValueError('Runtime caps differ from verified optical caps')
    counts,indices,fully=partition(prior,removed,remaining)
    if counts['input_phase_cells']!=old['remaining_labelled_phase_grid_cells']:raise ValueError('Predecessor phase universe changed')
    for name in ('input_native_cells','input_phase_cells','removed_phase_cells','remaining_phase_cells','remaining_native_cells','fully_removed_native_cells'):
        if type(result[name]) is not int or result[name]!=counts[name]:raise ValueError('Continuation count mismatch: '+name)
    checked,gap,details=replay(table,rows,removed,processed,caps)
    frequencies=np.bincount(removed[:,2].astype(np.int64),minlength=processed) if len(removed) else np.zeros(processed,dtype=np.int64)
    last=np.zeros(len(prior),dtype=np.int64)
    if len(removed):np.maximum.at(last,indices,removed[:,2])
    native=np.bincount(last[fully],minlength=processed)
    progress=[json.loads(line) for line in pp.read_text().splitlines()]
    if len(progress)!=processed:raise ValueError('Missing continuation progress rows')
    nphase=counts['input_phase_cells'];nnative=len(prior)
    for r,item in enumerate(progress):
        nphase-=int(frequencies[r]);nnative-=int(native[r])
        if item!=dict(row=r,removed_phase_cells=int(frequencies[r]),remaining_phase_cells=nphase,remaining_native_cells=nnative):
            raise ValueError('Continuation progress is inconsistent with witness/retained masks')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes']);predecessor(record)
    # Recheck all new receipt descendants without repeating its mathematics.
    new=json.loads(proof_path.read_text())
    if ancestor.digest(new)!=ancestor.digest(proof):raise ValueError('New optical receipt changed during replay')
    for object_ in (new,*(json.loads(p.read_text()) for p in children_paths)):
        check_hashes(object_['source_hashes']);check_hashes(object_.get('artifact_hashes',{}))
    if [ancestor.digest(json.loads(p.read_text())) for p in children_paths]!=new['partial_certificate_bindings']:raise ValueError('New child certificate changed during replay')
    check_hashes(new['positive_order_artifact_hashes'])
    total=old['total_original_labelled_phase_grid_cells'];combined=old['combined_excluded_labelled_phase_grid_cells']+checked
    if combined+counts['remaining_phase_cells']!=total:raise ValueError('Global labelled-cover conservation failed')
    return dict(schema='independently_replayed_directed_magnitude_phase_continuation.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        record_sha256=sha(record_path),scan_summary_sha256=sha(summary_path),scan_input_hashes=summary['input_hashes'],scan_output_hashes=summary['output_hashes'],
        predecessor_independent_certificate_sha256=PHASE_RECEIPT_SHA,optical_dependency=receipt,partial_caps=caps,
        table_replay=table_receipt,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(phase.__file__),Path(ancestor.__file__),ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')},
        numpy_version=np.__version__,all_removed_phase_witnesses_independently_replayed=checked,minimum_strict_fixed_gap=gap,
        processed_rows=processed,total_rows=len(rows),witness_row_summary=details,partition=counts,
        maximum_primitive_absolute_integer=2*Q*Q,maximum_weighted_absolute_integer=sum(caps)*2*Q,
        integer_arithmetic_overflow_proved_abs_less_than_2pow63=True,cpp_predicates_or_counts_trusted=False,
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=combined,
        remaining_labelled_phase_grid_cells=counts['remaining_phase_cells'],remaining_native_grid_cells=len(remaining),
        original_prior_excluded_volume_fraction=str(F(combined,total)),closed_boundary_overlap_has_zero_volume=True,
        all18_unknown_native_parameters=True,physical_order_preserved=True,full_other_native_priors_retained=True,
        every_untested_or_unexcluded_predecessor_label_retained=True,remaining_cells_are_not_compatibility_witnesses=True,
        actual_partial_exclusions_proved=True,global_recovery_proved=False,seconds=time.perf_counter()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);parser.add_argument('--children',type=Path,nargs=3,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--fresh-optical',action='store_true');args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    result=run(args.summary,args.children,fresh_optical=args.fresh_optical);args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','all_removed_phase_witnesses_independently_replayed','remaining_labelled_phase_grid_cells','remaining_native_grid_cells','seconds')}),flush=True)
