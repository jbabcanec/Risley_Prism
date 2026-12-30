"""Independent fixed-point witnesses and complete closed phase-cover replay.

The C++ phase scanner is only a proposer.  All eight closed phase boxes start
from each previously certified retained speed/wedge cell.  Their labels are
partitioned exactly; physical boxes share their zero-phase boundaries safely.
No phase is treated as known and no surviving cell is a feasibility witness.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import verify_global_magnitude_scan as ancestor
ROOT=ancestor.ROOT;BASE=ancestor.BASE;Q=ancestor.Q;M=ancestor.M
PARENT_SHA='e7683cdabad7d5fc6bbc850f08dde3ef734ab4d27bfdc9f91fc317e4448a4198'
sha=ancestor.sha;check_hashes=ancestor.check_hashes


def predecessor_receipt(record):
    path=BASE/'ibex/global_magnitude/scan60.independent.json'
    if sha(path)!=PARENT_SHA:raise ValueError('No recognized complete predecessor replay receipt')
    proof=json.loads(path.read_text())
    check_hashes(proof['source_hashes']);check_hashes(proof['scan_input_hashes']);check_hashes(proof['scan_output_hashes'])
    summary=BASE/'ibex/global_magnitude/scan60.json'
    if sha(summary)!=proof['scan_summary_sha256']:raise ValueError('Changed predecessor scan summary')
    base=BASE/'ibex/pair_order/proved_1_100_qualified/certificate.json'
    if sha(base)!=ancestor.BASE_PROOF_SHA:raise ValueError('Changed foundational complete base-grid receipt')
    check_hashes(json.loads(base.read_text())['source_hashes'])
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    if sha(record_path)!=proof['record_sha256']:raise ValueError('Predecessor record mismatch')
    if (proof['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or proof['remaining_grid_cells']!=933453
        or proof['processed_rows']!=22750 or proof['actual_partial_exclusions_proved'] is not True
        or proof['global_recovery_proved'] is not False):raise ValueError('Predecessor scope mismatch')
    keys_path=BASE/'ibex/global_magnitude/scan60.remaining.bin'
    keys=np.fromfile(keys_path,dtype='<u4')
    if len(keys)!=proof['remaining_grid_cells'] or np.any(keys[1:]<=keys[:-1]) or np.any(keys>=M**3):
        raise ValueError('Predecessor keys are not the certified complete remainder')
    return proof,keys


def phase_face_upper(table,row):
    """Two phase intervals [-18,0],[0,18], retaining ordered native wedges."""
    axis,k,l,observed_sign,threshold=map(int,row)
    n=np.arange(-350,350,dtype=np.int64)
    b_lo,b_hi=ancestor.sine_interval(table,(k-l)*n,(k-l)*(n+1))
    costs=[]
    for half in (0,1):
        lower_offset=-200 if half==0 else 0
        upper_offset=0 if half==0 else 200
        shift=1000 if axis else 0
        a_lo,a_hi=ancestor.sine_interval(table,(k+l)*n+lower_offset+shift,(k+l)*(n+1)+upper_offset+shift)
        products=np.stack((a_lo*b_lo,a_lo*b_hi,a_hi*b_lo,a_hi*b_hi))
        low=products.min(axis=0);high=products.max(axis=0)
        if axis==0:
            r_lo=np.floor_divide(-2*high,Q);r_hi=-np.floor_divide(2*low,Q)
        else:
            r_lo=np.floor_divide(2*low,Q);r_hi=-np.floor_divide(-2*high,Q)
        negative=np.maximum(0,r_hi if observed_sign==-1 else -r_lo)
        positive=np.maximum(0,r_hi if observed_sign==1 else -r_lo)
        costs.append(-np.floor_divide(-int(table[200,1])*np.concatenate((negative,positive)),Q))
    result=np.stack(costs)
    if np.any(result<0) or np.any(result>2*Q):raise ValueError('Phase face interval outside proved integer envelope')
    return result


def predecessor_indices(keys,values):
    indices=np.searchsorted(keys,values)
    if np.any(indices>=len(keys)):raise ValueError('Phase output key not in predecessor remainder')
    if np.any(keys[indices]!=values):raise ValueError('Phase output key was not retained by predecessor')
    return indices


def phase_partition(keys,removed,remaining):
    """Exact label-set proof, independent of scanner mask or count assertions."""
    if removed.ndim!=2 or removed.shape[1]!=3 or remaining.ndim!=2 or remaining.shape[1]!=2:
        raise ValueError('Malformed phase arrays')
    if len(keys)>1 and np.any(keys[1:]<=keys[:-1]):raise ValueError('Predecessor labels are not distinct')
    if len(removed) and np.any(removed[:,1]>7):raise ValueError('Invalid phase label')
    if len(remaining) and (np.any(remaining[:,1]==0) or np.any(remaining[:,1]>255)
                           or np.any(remaining[1:,0]<=remaining[:-1,0])):
        raise ValueError('Invalid, empty or repeated retained masks')
    removed_indices=predecessor_indices(keys,removed[:,0])
    predecessor_indices(keys,remaining[:,0])
    # A uint32 key can exceed2^31; multiplication by8 MUST use uint64.
    removed_labels=removed[:,0].astype(np.uint64)*8+removed[:,1]
    retained_labels=[]
    for phase in range(8):
        present=(remaining[:,1] & np.uint32(1<<phase))!=0
        retained_labels.append(remaining[present,0].astype(np.uint64)*8+phase)
    retained_count=sum(map(len,retained_labels))
    if len(removed)+retained_count!=8*len(keys):raise ValueError('Incomplete predecessor phase-cover cardinality')
    union=np.concatenate([removed_labels,*retained_labels]);union.sort()
    if len(union)>1 and np.any(union[1:]<=union[:-1]):raise ValueError('Repeated or overlapping phase labels')
    # Every label is in the original finite universe. Equal cardinality and
    # uniqueness now imply no label was silently omitted.
    import hashlib
    counts=np.bincount(removed_indices,minlength=len(keys))
    if np.any(counts>8):raise ValueError('A predecessor cell lost a phase more than once')
    return dict(input_native_cells=len(keys),input_phase_cells=8*len(keys),removed_phase_cells=len(removed),
        remaining_phase_cells=retained_count,remaining_native_cells=len(remaining),
        fully_removed_native_cells=int(np.count_nonzero(counts==8)),
        all_output_keys_in_predecessor=True,all_phase_labels_distinct=True,
        removed_and_retained_labels_disjoint=True,complete_closed_phase_cover=True,
        closed_boundaries_overlap_only_as_cover_boundaries=True,
        partition_method='predecessor membership + unique uint64 key*8+phase labels + equal exact cardinality',
        sorted_complete_phase_label_sha256=hashlib.sha256(union.tobytes()).hexdigest()),removed_indices,counts


def witness_replay(table,rows,removed,processed):
    nr=len(removed)
    if nr and (np.any(removed[:,2]>=processed) or np.any(removed[1:,2]<removed[:-1,2])):
        raise ValueError('Phase witness outside processed row prefix or noncanonical row order')
    boundaries=np.r_[0,np.flatnonzero(removed[1:,2]!=removed[:-1,2])+1,nr] if nr else np.array([0])
    minimum=None;checked=0;details=[]
    for begin,end in zip(boundaries[:-1],boundaries[1:]):
        row_id=int(removed[begin,2]);cost=phase_face_upper(table,rows[row_id]);threshold=int(rows[row_id,4]);local=None
        for at in range(int(begin),int(end),1<<20):
            values=removed[at:min(int(end),at+(1<<20))]
            keys=values[:,0].astype(np.int64);phase=values[:,1]
            i=keys//(M*M);j=(keys//M)%M;k=keys%M
            upper=1024*(4*cost[phase&1,i]+cost[(phase>>1)&1,j]+cost[(phase>>2)&1,k])
            gap=threshold-upper
            if np.any(gap<=0):raise ValueError('Phase removal has no strict independently reconstructed witness')
            value=int(gap.min());local=value if local is None else min(local,value);checked+=len(values)
        minimum=local if minimum is None else min(minimum,local)
        details.append(dict(row=row_id,removed_phase_cells=int(end-begin),minimum_strict_fixed_gap=local))
    if checked!=nr:raise ValueError('A phase witness was not replayed')
    return checked,minimum,details


def run(summary_path,*,fresh_optical=False):
    started=time.perf_counter();summary_path=Path(summary_path).resolve()
    summary=json.loads(summary_path.read_text());result=summary['result']
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    optical,optical_receipt=ancestor.optical_receipt(record,fresh=fresh_optical)
    predecessor,keys=predecessor_receipt(record)
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    tables=BASE/'algebra/directed_magnitude_tables'
    table,rows,table_receipt=ancestor.tables_and_rows(record,tables,optical)
    required=(BASE/'ibex/global_magnitude/scan60.remaining.bin',BASE/'ibex/global_magnitude/scan60.json',
        tables/'sin4000_i64le.bin',tables/'rows_i64le.bin',tables/'certificate.json',
        BASE/'algebra/directed_magnitude_proved/optical_certificate.json')
    if {str((ROOT/p).resolve()) for p in summary['input_hashes']}!={str(p.resolve()) for p in required}:
        raise ValueError('Missing or extra phase inputs')
    prefix=summary_path.with_suffix('')
    removed_path=Path(str(prefix)+'.removed.bin');remaining_path=Path(str(prefix)+'.remaining.bin');progress_path=Path(str(prefix)+'.progress.jsonl')
    if {str((ROOT/p).resolve()) for p in summary['output_hashes']}!={str(p.resolve()) for p in (removed_path,remaining_path,progress_path)}:
        raise ValueError('Missing or extra phase outputs')
    if removed_path.stat().st_size%12 or remaining_path.stat().st_size%8:raise ValueError('Truncated phase file')
    nr=removed_path.stat().st_size//12;nk=remaining_path.stat().st_size//8
    removed=np.fromfile(removed_path,dtype='<u4').reshape(nr,3)
    remaining=np.fromfile(remaining_path,dtype='<u4').reshape(nk,2)
    processed=result['processed_rows']
    if type(processed) is not int or not 0<=processed<=len(rows):raise ValueError('Invalid processed row prefix')
    partition,indices,counts=phase_partition(keys,removed,remaining)
    for name in ('input_native_cells','input_phase_cells','removed_phase_cells','remaining_phase_cells','remaining_native_cells','fully_removed_native_cells'):
        if type(result[name]) is not int or result[name]!=partition[name]:raise ValueError('Declared phase count mismatch: '+name)
    if result['total_rows']!=len(rows):raise ValueError('Changed total observation rows')
    checked,min_gap,witness_rows=witness_replay(table,rows,removed,processed)
    phase_counts=np.bincount(removed[:,2].astype(np.int64),minlength=processed) if nr else np.zeros(processed,dtype=np.int64)
    last_row=np.zeros(len(keys),dtype=np.int64)
    if nr:np.maximum.at(last_row,indices,removed[:,2])
    native_counts=np.bincount(last_row[counts==8],minlength=processed)
    progress=[json.loads(line) for line in progress_path.read_text().splitlines()]
    if len(progress)!=processed:raise ValueError('Incomplete phase progress prefix')
    nphase=partition['input_phase_cells'];nnative=len(keys)
    for row_id,item in enumerate(progress):
        nphase-=int(phase_counts[row_id]);nnative-=int(native_counts[row_id])
        expected=dict(row=row_id,removed_phase_cells=int(phase_counts[row_id]),remaining_phase_cells=nphase,remaining_native_cells=nnative)
        if item!=expected:raise ValueError('Phase progress counters disagree with independently reconstructed partition')
    if (nphase,nnative)!=(partition['remaining_phase_cells'],len(remaining)):raise ValueError('Phase progress omitted survivors')
    if not max(2*Q*Q,6144*2*Q)<2**63:raise AssertionError('Integer overflow envelope failed')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    ancestor.optical_receipt(record,fresh=False);predecessor_receipt(record)
    total=8*M**3;combined=8*predecessor['combined_excluded_grid_cells']+nr
    return dict(schema='independently_replayed_global_directed_magnitude_phase_scan.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        record_sha256=sha(record_path),scan_summary_sha256=sha(summary_path),scan_input_hashes=summary['input_hashes'],scan_output_hashes=summary['output_hashes'],
        predecessor_independent_certificate_sha256=PARENT_SHA,predecessor_mathematical_replay_reused_with_current_bindings=True,
        optical_dependency=optical_receipt,table_replay=table_receipt,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(ancestor.__file__),ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')},
        numpy_version=np.__version__,numpy_int64_used_under_proved_overflow_bounds=True,
        maximum_primitive_absolute_integer=2*Q*Q,maximum_weighted_absolute_integer=6144*2*Q,
        all_removed_phase_witnesses_independently_replayed=checked,minimum_strict_fixed_gap=min_gap,
        processed_rows=processed,total_rows=len(rows),witness_row_summary=witness_rows,partition=partition,
        phase_cells=[{'phase_index':p,'native_phase_intervals':[[-18,0] if ((p>>j)&1)==0 else [0,18] for j in range(3)]} for p in range(8)],
        all_original_phase_values_retained_unless_their_closed_subcell_is_excluded=True,
        equal_phase_interior_volume_fraction='1/8',closed_boundary_overlaps_have_zero_volume=True,
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=combined,
        remaining_labelled_phase_grid_cells=partition['remaining_phase_cells'],remaining_native_grid_cells=len(remaining),
        original_prior_excluded_volume_fraction=str(F(combined,total)),physical_order_preserved=True,
        all18_unknown_native_parameters=True,full_other_native_priors_retained=True,
        remaining_cells_are_not_compatibility_witnesses=True,all_remaining_and_untested_cells_retained=True,
        cpp_predicates_or_counts_trusted=False,actual_partial_exclusions_proved=True,global_recovery_proved=False,
        seconds=time.perf_counter()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--fresh-optical',action='store_true');args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    result=run(args.summary,fresh_optical=args.fresh_optical)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:result[key] for key in ('status','all_removed_phase_witnesses_independently_replayed','remaining_labelled_phase_grid_cells','remaining_native_grid_cells','minimum_strict_fixed_gap','seconds','global_recovery_proved')}),flush=True)
