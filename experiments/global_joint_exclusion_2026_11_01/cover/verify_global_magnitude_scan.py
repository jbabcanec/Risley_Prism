"""Independent exact/NumPy replay of global integer magnitude proposals.

The C++ executable is untrusted: every removed key's witness is reconstructed
from independent integer formulas. Distinctness, packed base-zero membership
and an independently counted base-zero cardinality prove the complete retained
partition. No gigantic unpacked cube is constructed.

Default optical trust is an explicit immutable receipt from the prior complete
cold mathematical replay. Every current descendant source/artifact and embedded
certificate is checked. --fresh-optical additionally reruns the complete gate.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,math,struct,sys,time
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent
sys.path[:0]=[str(ROOT),str(BASE/'algebra'),str(BASE/'spectral'),str(BASE/'ibex')]
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.exact_prior import export_prior,NATIVE_NAMES

Q=1<<30;M=1400;WORDS=22;PERIOD=4000
OPTICAL_SHA='050c39d17bd9d1da08e686a2733b80da46d61ba47ecfd286c63c292b8061c49c'
BASE_PROOF_SHA='89e60cc8af8ef6782c46fc41b5f814e128d37a9b2f176aaca6ed994efc89a45e'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def plain(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def digest(value):return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def check_hashes(values):
    for name,expected in values.items():
        if sha(ROOT/name)!=expected:raise ValueError('Changed bound source/artifact: '+name)


def optical_receipt(record,*,fresh=False):
    path=BASE/'algebra/directed_magnitude_proved/optical_certificate.json'
    if sha(path)!=OPTICAL_SHA:raise ValueError('No recognized prior complete optical replay receipt')
    proof=json.loads(path.read_text())
    if (proof['record_binding']!=digest(record) or proof['necessary_directed_magnitude_proved'] is not True
        or proof['global_recovery_proved'] is not False or tuple(map(F,proof['partial_caps']))!=(F(4096),F(1024),F(1024))):
        raise ValueError('Wrong optical proof scope')
    check_hashes(proof['source_hashes']);check_hashes(proof['positive_order_artifact_hashes'])
    paths=(BASE/'ibex/first_face_upper4096/certificate.json',BASE/'algebra/second_pointwise_partial_upper_checkpoint_03.json',
           BASE/'algebra/third_pointwise_partial_upper_certificate.json')
    children=[json.loads(p.read_text()) for p in paths]
    if [digest(c) for c in children]!=proof['partial_certificate_bindings']:raise ValueError('Changed embedded upper certificates')
    for child in children:
        check_hashes(child['source_hashes']);check_hashes(child.get('artifact_hashes',{}))
    if fresh:
        import directed_output_magnitude as gate
        if not gate.verify(record,children,proof):raise ValueError('Fresh complete optical theorem replay failed')
    return proof,dict(mode='fresh_complete_gate' if fresh else 'known_complete_cold_replay_receipt_with_all_current_bindings',
        optical_certificate_sha256=OPTICAL_SHA,partial_certificate_sha256=[sha(p) for p in paths],
        previous_complete_mathematical_replay_seconds=300.51100709999446,
        unchanged_mathematics_not_repeated=not fresh,transitive_sources_and_artifacts_checked=True)


def tables_and_rows(record,directory,proof):
    meta=json.loads((directory/'certificate.json').read_text());check_hashes(meta['source_hashes'])
    if (meta['fixed_scale']!=Q or meta['sine_turn_period']!=PERIOD or tuple(meta['partial_caps'])!=(4096,1024,1024)):
        raise ValueError('Unexpected fixed-point table scale or caps')
    table_path=directory/'sin4000_i64le.bin';row_path=directory/'rows_i64le.bin'
    if sha(table_path)!=meta['sine_layout']['sha256'] or sha(row_path)!=meta['row_layout']['sha256']:raise ValueError('Changed fixed-point bytes')
    if table_path.stat().st_size!=4000*2*8 or row_path.stat().st_size%40:raise ValueError('Malformed integer table lengths')
    table=np.fromfile(table_path,dtype='<i8').reshape(4000,2);rows=np.fromfile(row_path,dtype='<i8').reshape(-1,5)
    if np.any(table[:,0]>table[:,1]) or np.any(table < -Q) or np.any(table>Q):raise ValueError('Invalid sine bounds')
    # Independent higher-precision containment, not calls to the generator.
    ctx=DyadicContext(256);quarters={0:0,1000:Q,2000:0,3000:-Q}
    for r in range(4000):
        lo,hi=map(int,table[r])
        if r in quarters:
            if (lo,hi)!=(quarters[r],quarters[r]):raise ValueError('Changed exact quarter-turn entry')
        else:
            value=ctx.sincos_turns(F(r,4000))[0]
            if not F(lo,Q)<=value.lower<=value.upper<=F(hi,Q):raise ValueError('Sine table failed independent exact containment')
    if (record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20'
        or tuple(record['native_parameter_names'])!=tuple(NATIVE_NAMES) or record['n_samples']!=200):raise ValueError('Changed record contract')
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    if tuple(zip(map(F,record['prior_lower']),map(F,record['prior_upper'])))!=prior:raise ValueError('Changed original native prior')
    y=tuple(tuple(F(v) for v in row) for row in record['positions']);eta=F(record['eta'])
    if len(y)!=200 or any(len(row)!=2 for row in y) or eta<0:raise ValueError('Invalid observation dimensions/allowance')
    radius=max(abs(v[0]) for v in y)+eta
    if F(proof['output_strip_abs_upper'])!=radius:raise ValueError('Optical strip mismatch')
    qualified=tuple(tuple(k for k,row in enumerate(y) if abs(row[axis])+eta<=radius) for axis in (0,1))
    declared={row['axis']:tuple(row['qualified_samples']) for row in proof['qualified_samples_by_axis']}
    if declared!={a:qualified[a] for a in (0,1)}:raise ValueError('Optical port qualification mismatch')
    expected=[]
    for axis in (0,1):
        for k in qualified[axis]:
            for l in qualified[axis]:
                if l>=k:continue
                delta=y[k][axis]-y[l][axis];sign=1 if delta>=0 else -1;gap=sign*delta-2*eta
                threshold=(Q*gap).__floor__()
                if threshold>0:expected.append((gap,(axis,k,l,sign,threshold)))
    expected.sort(key=lambda item:(-item[0],*item[1][:4]))
    exact=np.array([row for gap,row in expected],dtype=np.int64)
    if rows.shape!=exact.shape or not np.array_equal(rows,exact):raise ValueError('Observation rows/strict floors/order failed independent reconstruction')
    return table,rows,dict(all_4000_sine_entries_exactly_checked=True,independent_precision_bits=256,
        observation_rows_reconstructed=len(rows),qualified_counts=[len(v) for v in qualified],
        sine_sha256=sha(table_path),rows_sha256=sha(row_path),table_certificate_sha256=sha(directory/'certificate.json'))


def sine_interval(table,lo,hi):
    """Independent NumPy floor division on signed integer turn endpoints."""
    low=np.minimum(table[lo%PERIOD,0],table[hi%PERIOD,0]);high=np.maximum(table[lo%PERIOD,1],table[hi%PERIOD,1])
    has_max=-np.floor_divide(-(lo-1000),PERIOD)<=np.floor_divide(hi-1000,PERIOD)
    has_min=-np.floor_divide(-(lo-3000),PERIOD)<=np.floor_divide(hi-3000,PERIOD)
    wide=hi-lo>=PERIOD
    return np.where(has_min|wide,-Q,low),np.where(has_max|wide,Q,high)


def face_upper(table,row):
    axis,k,l,observed_sign,threshold=map(int,row);n=np.arange(-350,350,dtype=np.int64)
    low=(k+l)*n-200+(1000 if axis else 0);high=(k+l)*(n+1)+200+(1000 if axis else 0)
    al,ah=sine_interval(table,low,high);bl,bh=sine_interval(table,(k-l)*n,(k-l)*(n+1))
    products=np.stack((al*bl,al*bh,ah*bl,ah*bh))
    pmin=products.min(axis=0);pmax=products.max(axis=0)
    if axis==0:rlo=np.floor_divide(-2*pmax,Q);rhi=-np.floor_divide(2*pmin,Q)
    else:rlo=np.floor_divide(2*pmin,Q);rhi=-np.floor_divide(-2*pmax,Q)
    # Category order is negative wedges first, then positive wedges. Prism
    # positions are never sorted or permuted.
    reflected_negative=np.maximum(0,rhi if observed_sign==-1 else -rlo)
    reflected_positive=np.maximum(0,rhi if observed_sign==1 else -rlo)
    S=int(table[200,1]);values=np.concatenate((reflected_negative,reflected_positive))
    return -np.floor_divide(-S*values,Q)


def base_membership_and_partition(cube,removed,remaining,base_proof):
    if cube.stat().st_size!=8+M*M*WORDS*8:raise ValueError('Malformed complete base cube')
    with cube.open('rb') as stream:
        if struct.unpack('<II',stream.read(8))!=(M,22750):raise ValueError('Base cube header changed')
    packed=np.memmap(cube,dtype='<u8',mode='r',offset=8,shape=(M*M*WORDS,))
    # Count valid bytes using a byte popcount table; never unpack2.7b bits.
    pop=np.array([v.bit_count() for v in range(256)],dtype=np.uint8)
    byte_rows=packed.view(np.uint8).reshape(M*M,WORDS*8);excluded=0
    for start in range(0,M*M,4096):excluded+=int(pop[byte_rows[start:start+4096,:175]].sum(dtype=np.uint64))
    original=M**3-excluded
    if original!=base_proof['remaining_grid_cells'] or excluded!=base_proof['excluded_grid_cells']:raise ValueError('Base independent packed count mismatch')
    total=len(removed)+len(remaining)
    if total!=original:raise ValueError('Output count does not cover the base remainder')
    for values in (removed[:,0],remaining):
        for start in range(0,len(values),1<<20):
            keys=values[start:start+(1<<20)].astype(np.uint64)
            if np.any(keys>=M**3):raise ValueError('Key outside complete ordered cube')
            row=keys//M;k=keys%M;words=packed[row*WORDS+k//64]
            if np.any((words>>(k%64))&np.uint64(1)):raise ValueError('Output key was already base-excluded')
    union=np.concatenate((removed[:,0],remaining));union.sort()
    if len(union)>1 and np.any(union[1:]<=union[:-1]):raise ValueError('Repeated removed/remaining key or non-disjoint partition')
    if len(remaining)>1 and np.any(remaining[1:]<=remaining[:-1]):raise ValueError('Remaining keys lost stable native order')
    union_hash=hashlib.sha256(union.tobytes()).hexdigest()
    return dict(original_excluded=excluded,original_retained=original,removed=len(removed),remaining=len(remaining),
        every_output_key_was_original_zero=True,all_keys_distinct=True,removed_and_remaining_disjoint=True,
        complete_base_zero_partition=True,partition_method='packed zero membership + unique keys + independently counted equal cardinality',
        sorted_complete_zero_key_sha256=union_hash)


def run(summary_path,*,fresh_optical=False):
    started=time.perf_counter();summary_path=Path(summary_path).resolve();summary=json.loads(summary_path.read_text());result=summary['result']
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    proof,optical=optical_receipt(record,fresh=fresh_optical)
    base_path=BASE/'ibex/pair_order/proved_1_100_qualified/certificate.json'
    if sha(base_path)!=BASE_PROOF_SHA:raise ValueError('No recognized prior completely replayed base-grid proof')
    base_proof=json.loads(base_path.read_text());check_hashes(base_proof['source_hashes'])
    cube=BASE/'ibex/pair_order/cube_1_100_qualified/cube.bin'
    if sha(cube)!=base_proof['cube_sha256'] or sha(record_path)!=base_proof['record_sha256']:raise ValueError('Base proof/cube/record mismatch')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes'])
    table_dir=BASE/'algebra/directed_magnitude_tables';table,rows,table_receipt=tables_and_rows(record,table_dir,proof)
    required_inputs=(cube,table_dir/'sin4000_i64le.bin',table_dir/'rows_i64le.bin',table_dir/'certificate.json')
    if {str((ROOT/name).resolve()) for name in summary['input_hashes']}!={str(p.resolve()) for p in required_inputs}:raise ValueError('Unexpected/missing scan input')
    prefix=summary_path.with_suffix('');removed_path=Path(str(prefix)+'.removed.bin');remaining_path=Path(str(prefix)+'.remaining.bin');progress_path=Path(str(prefix)+'.progress.jsonl')
    if {str((ROOT/name).resolve()) for name in summary['output_hashes']}!={str(p.resolve()) for p in (removed_path,remaining_path,progress_path)}:raise ValueError('Unexpected/missing scan output')
    if removed_path.stat().st_size%8 or remaining_path.stat().st_size%4:raise ValueError('Truncated integer witness file')
    nr=removed_path.stat().st_size//8;nk=remaining_path.stat().st_size//4
    removed=np.memmap(removed_path,dtype='<u4',mode='r',shape=(nr,2)) if nr else np.empty((0,2),dtype='<u4')
    remaining=np.memmap(remaining_path,dtype='<u4',mode='r',shape=(nk,)) if nk else np.empty(0,dtype='<u4')
    processed=result['processed_rows']
    if type(processed) is not int or not 0<=processed<=len(rows):raise ValueError('Invalid complete row prefix')
    if (result['removed'],result['remaining'],result['total_rows'])!=(nr,nk,len(rows)):raise ValueError('Declared scan counts disagree with bytes')
    if nr and (np.any(removed[:,1]>=processed) or np.any(removed[1:,1]<removed[:-1,1])):raise ValueError('Witness row outside prefix or noncanonical order')
    partition=base_membership_and_partition(cube,removed,remaining,base_proof)
    if result['original_retained']!=partition['original_retained']:raise ValueError('Declared base remainder changed')
    boundaries=np.r_[0,np.flatnonzero(removed[1:,1]!=removed[:-1,1])+1,nr] if nr else np.array([0])
    min_gap=None;checked=0;witness_rows=[]
    for begin,end in zip(boundaries[:-1],boundaries[1:]):
        ri=int(removed[begin,1]);cost=face_upper(table,rows[ri]);threshold=int(rows[ri,4])
        if np.any(cost<0) or np.any(cost>2*Q):raise ValueError('Fixed face bound exceeded the proved int64 envelope')
        gap_min=None
        for at in range(int(begin),int(end),1<<20):
            keys=removed[at:min(int(end),at+(1<<20)),0].astype(np.int64);k=keys%M;j=(keys//M)%M;i=keys//(M*M)
            upper=1024*(4*cost[i]+cost[j]+cost[k]);gap=threshold-upper
            if np.any(gap<=0):raise ValueError('A removed key has no strict independently reconstructed witness')
            value=int(gap.min());gap_min=value if gap_min is None else min(gap_min,value);checked+=len(keys)
        min_gap=gap_min if min_gap is None else min(min_gap,gap_min)
        witness_rows.append(dict(row=ri,removed=int(end-begin),minimum_strict_fixed_gap=gap_min))
    if checked!=nr:raise ValueError('A removed witness was not replayed')
    frequencies=np.bincount(removed[:,1].astype(np.int64),minlength=processed) if nr else np.zeros(processed,dtype=np.int64)
    progress=[json.loads(line) for line in progress_path.read_text().splitlines()]
    if len(progress)!=processed:raise ValueError('Incomplete progress row prefix')
    running=partition['original_retained']
    for index,row in enumerate(progress):
        running-=int(frequencies[index])
        if row!={'row':index,'removed':int(frequencies[index]),'remaining':running}:raise ValueError('Progress counters disagree with actual witness partition')
    if running!=nk:raise ValueError('Progress omitted survivors')
    # All overflow-prone operations have these analytic bounds BEFORE use:
    # endpoints<=Q; products<=Q²; doubled products<=2Q²; rotor<=2Q;
    # wedge product<=2Q²; weighted sum<=6144*2Q <2^63.
    if not max(2*Q*Q,6144*2*Q)<2**63:raise AssertionError('Signed-int64 envelope failed')
    check_hashes(summary['input_hashes']);check_hashes(summary['output_hashes']);optical_receipt(record,fresh=False)
    report=dict(schema='independently_replayed_global_directed_magnitude_scan.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        record_sha256=sha(record_path),scan_summary_sha256=sha(summary_path),scan_input_hashes=summary['input_hashes'],scan_output_hashes=summary['output_hashes'],
        base_grid_certificate_sha256=BASE_PROOF_SHA,optical_dependency=optical,table_replay=table_receipt,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')},
        numpy_version=np.__version__,numpy_int64_used_under_proved_overflow_bounds=True,maximum_primitive_absolute_integer=2*Q*Q,
        maximum_weighted_absolute_integer=6144*2*Q,all_removed_witnesses_independently_replayed=checked,
        processed_rows=processed,total_rows=len(rows),minimum_strict_fixed_gap=min_gap,witness_row_summary=witness_rows,
        partition=partition,combined_excluded_grid_cells=partition['original_excluded']+nr,remaining_grid_cells=nk,total_original_grid_cells=M**3,
        original_prior_excluded_volume_fraction=str(F(partition['original_excluded']+nr,M**3)),
        full_native_phase_and_other_priors_retained=True,physical_order_preserved=True,all18_unknown_native_parameters=True,
        remaining_cells_are_not_compatibility_witnesses=True,all_remaining_and_untested_cells_retained=True,
        cpp_predicates_or_counts_trusted=False,first_witness_minimality_not_required=True,
        unchanged_optical_and_base_mathematics_reused_from_known_complete_replay_receipts=True,
        actual_partial_exclusions_proved=True,global_recovery_proved=False,seconds=time.perf_counter()-started)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--fresh-optical',action='store_true');args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    result=run(args.summary,fresh_optical=args.fresh_optical);args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:result[key] for key in ('status','all_removed_witnesses_independently_replayed','remaining_grid_cells','minimum_strict_fixed_gap','seconds','global_recovery_proved')}),flush=True)
