"""Independent exact replay using the stronger completed terminal signed cap.

The new optical theorem descends from the unchanged708... parent theorem;
its certificate SHA is intentionally different. Both current proof chains
are verified, and all parent amplitude boxes restart at the original prior.

Integer amplitude endpoints enclose the REAL numbers Q*abs(sin(ax_i)); they
are not a discretization of those unknowns. Lower endpoints round down and
upper endpoints round up. Every recorded update and strict exclusion is
recomputed with arbitrary-precision integer supports. Untested labels survive.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,os,sys,time
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'.codex-deps'),str(HERE),str(BASE/'algebra')]
import numpy as np
import verify_magnitude_phase_eighths as phase
import directed_signed_output_magnitude_v6 as optical_gate
Q=2**30;M=1400
PARENT_SHA='66e20417e1428d7915a267d509f69eee07ea0089f26e6bb3334acfbaa0dc44d4'
TRACE_DTYPE=np.dtype([('key','<u8'),('phase','<u4'),('step','<u4'),('kind','<u4'),('lo','<i8'),('hi','<i8')],align=False)
STATE_DTYPE=np.dtype([('key','<u8'),('phase','<u4'),('a0','<i8'),('b0','<i8'),('a1','<i8'),('b1','<i8'),('a2','<i8'),('b2','<i8')],align=False)
LABEL_DTYPE=np.dtype([('key','<u8'),('phase','<u4')],align=False)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def path(name):return ROOT/str(name).replace('\\','/')
def hashes(mapping):
    for name,value in mapping.items():
        if sha(path(name))!=value:raise ValueError('Changed signed dependency: '+name)


def coefficients(table,row,keys,phases,uppers,lowers):
    """Vectorized exact rotor intervals only for labels used at this step."""
    axis,k,l,sign,_=map(int,row);indices=phase.prior.coordinates(keys);result=[]
    for j,index in enumerate(indices):
        n=(index%2800).astype(np.int64)-1400;p=((phases>>(3*j))&7).astype(np.int64)
        offset=-800+200*p+(4000 if axis else 0)
        al,ah=phase.prior.sine(table,(k+l)*n+offset,(k+l)*(n+1)+offset+200)
        bl,bh=phase.prior.sine(table,(k-l)*n,(k-l)*(n+1))
        product=np.stack((al*bl,al*bh,ah*bl,ah*bh));a=product.min(axis=0);b=product.max(axis=0)
        if axis==0:rl=np.floor_divide(-2*b,Q);rh=-np.floor_divide(2*a,Q)
        else:rl=np.floor_divide(2*a,Q);rh=-np.floor_divide(-2*b,Q)
        orientation=np.where(index>=2800,sign,-sign);h=np.where(orientation==1,rh,-rl)
        if np.any(h < -2*Q) or np.any(h>2*Q):raise ValueError('Signed rotor outside global envelope')
        result.append(np.where(h>=0,uppers[j]*h,lowers[j]*h))
    return np.stack(result,axis=1)


def apply_event(bounds,c,rhs,kind,declared_lo,declared_hi):
    """Pure arbitrary-precision integer primitive, independent of C++ floats."""
    c=tuple(map(int,c));support=sum(v*(int(bounds[j,1]) if v>=0 else int(bounds[j,0])) for j,v in enumerate(c))
    if kind==3:
        if declared_lo!=0 or declared_hi!=0 or not support<rhs:raise ValueError('Exclusion lacks strict exact support contradiction')
        return rhs-support
    if type(kind) is not int or not 0<=kind<3 or support<rhs:raise ValueError('Invalid amplitude contraction kind or already empty row')
    v=c[kind]
    if not v:raise ValueError('Cannot divide a zero coefficient')
    oldlo,oldhi=map(int,bounds[kind]);other=support-v*(oldhi if v>0 else oldlo)
    if v>0:
        newlo=max(oldlo,(rhs-other)//v);newhi=oldhi
        if newlo==oldlo:raise ValueError('Trace contains a redundant lower update')
    else:
        newlo=oldlo;newhi=min(oldhi,-((-(rhs-other))//v))
        if newhi==oldhi:raise ValueError('Trace contains a redundant upper update')
    if not oldlo<=newlo<=newhi<=oldhi or (declared_lo,declared_hi)!=(newlo,newhi):raise ValueError('Update is not the exact outward necessary bound')
    bounds[kind]=(newlo,newhi);return None


def prerequisites(summary):
    parent_path=BASE/'ibex/global_magnitude/phase_eighth_full.independent.json'
    if sha(parent_path)!=PARENT_SHA:raise ValueError('Unknown completed parent cover')
    parent=json.loads(parent_path.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):hashes(parent[field])
    parent_summary=BASE/'ibex/global_magnitude/phase_eighth_full.json'
    if sha(parent_summary)!=parent['scan_summary_sha256']:raise ValueError('Parent summary changed')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    optical_path=path(summary['optical_certificate_path']);optical=json.loads(optical_path.read_text())
    lower_path=BASE/'algebra/third_partial_lower10_v1.json';lower=json.loads(lower_path.read_text())
    if not optical_gate.verify(record,optical):raise ValueError('Completed terminal-cap signed optical proof does not replay')
    if (optical['schema']!='verified_signed_scalar_output_magnitude.v6' or
        optical['ancestor_upper_optical_receipt_sha256']!=parent['optical_certificate_sha256'] or
        optical['signed_ancestor_receipt_sha256']!=optical_gate.upper.completed.SIGNED_SHA or
        optical['previous_signed_ancestor_receipt_sha256']!=optical_gate.upper.completed.signed.OLD_SIGNED_SHA or
        optical['third_lower_certificate_sha256']!=sha(lower_path)):
        raise ValueError('New signed theorem is not composed over the completed parent optical lemma')
    phase.prerequisites(record,optical_gate.upper.completed.signed.previous.UPPER_PATH,[path(name) for name in parent['optical_child_certificate_paths']])
    table_dir=BASE/'algebra/directed_magnitude_tables_16000';meta_path=table_dir/'certificate.json';sine_path=table_dir/'sin16000_i64le.bin'
    row_path=BASE/'algebra/directed_magnitude_tables/rows_i64le.bin';meta=json.loads(meta_path.read_text());hashes(meta['source_hashes'])
    for p in (meta_path,sine_path,row_path):
        bound=[v for name,v in parent['scan_input_hashes'].items() if path(name).resolve()==p.resolve()]
        if bound!=[sha(p)]:raise ValueError('Table differs from fully checked ancestor input')
    if meta['fixed_scale']!=Q or meta['sine_turn_period']!=16000 or meta['sine_layout']['sha256']!=sha(sine_path) or meta['row_layout']['sha256']!=sha(row_path):raise ValueError('Table contract differs')
    table=np.fromfile(sine_path,dtype='<i8').reshape(16000,2);rows=np.fromfile(row_path,dtype='<i8').reshape(-1,5)
    if np.any(table[:,0]>table[:,1]) or np.any(table < -Q) or np.any(table>Q) or len(rows)!=22750:raise ValueError('Invalid integer table')
    labels_path=BASE/'ibex/global_magnitude/phase_eighth_full.remaining.bin'
    labels=np.fromfile(labels_path,dtype=LABEL_DTYPE)
    if len(labels)!=parent['remaining_labelled_phase_grid_cells']:raise ValueError('Changed predecessor label count')
    required=(labels_path,parent_summary,parent_path,sine_path,row_path,meta_path,optical_path)
    if {path(n).resolve() for n in summary['input_hashes']}!={p.resolve() for p in required}:raise ValueError('Unexpected signed inputs')
    hashes(summary['input_hashes']);hashes(summary['output_hashes'])
    return parent,record_path,optical_path,lower_path,optical,labels,table,rows


def run(summary_path):
    started=time.perf_counter();summary_path=Path(summary_path).resolve();summary=json.loads(summary_path.read_text());r=summary['result']
    runner=BASE/'ibex/run_signed_amplitude_scan.py';source=BASE/'ibex/signed_amplitude_scan.cpp'
    if sha(runner)!=summary['runner_source_sha256'] or sha(source)!=summary['build']['source_sha256']:raise ValueError('Signed producer source changed')
    parent,record_path,optical_path,lower_path,optical,labels,table,rows=prerequisites(summary)
    initial_optical_key=optical_gate.current_key(json.loads(record_path.read_text()))[0]
    exact_uppers=tuple(map(F,optical['partial_caps']));exact_lowers=tuple(map(F,optical['partial_lowers']))
    if (exact_uppers!=optical_gate.upper.CAPS or exact_lowers!=(F(0),F(10),F(10)) or
        any(x.denominator!=1 for x in exact_uppers+exact_lowers)):
        raise ValueError('Exact integral signed derivative bounds required by integer scanner')
    uppers=tuple(map(int,exact_uppers));lowers=tuple(map(int,exact_lowers))
    if tuple(r['upper_caps'])!=uppers or tuple(r['lower_caps'])!=lowers or r['integer_scale']!=Q:raise ValueError('Runtime derivative/scale mismatch')
    limit=r['rows_per_pass'];passes=r['requested_passes'];processed=r['processed_steps']
    if any(type(x) is not int for x in (limit,passes,processed)) or not 0<=limit<=len(rows) or not 1<=passes<=8 or not 0<=processed<=passes*limit or r['total_rows']!=len(rows):raise ValueError('Invalid bounded step prefix')
    prefix=summary_path.with_suffix('');trace_path=Path(str(prefix)+'.trace.bin');state_path=Path(str(prefix)+'.remaining.bin');progress_path=Path(str(prefix)+'.progress.jsonl')
    if {path(n).resolve() for n in summary['output_hashes']}!={p.resolve() for p in (trace_path,state_path,progress_path)}:raise ValueError('Unexpected signed outputs')
    if trace_path.stat().st_size%36 or state_path.stat().st_size%60:raise ValueError('Truncated signed wire record')
    trace=np.fromfile(trace_path,dtype=TRACE_DTYPE);final=np.fromfile(state_path,dtype=STATE_DTYPE)
    code=labels['key']*np.uint64(512)+labels['phase'];trace_code=trace['key']*np.uint64(512)+trace['phase']
    if len(code)>1 and np.any(code[1:]<=code[:-1]):raise ValueError('Parent labels not sorted distinct')
    if np.any(trace['key']>=64*M**3) or np.any(trace['phase']>=512) or np.any(trace['kind']>3):raise ValueError('Trace label/kind outside domain')
    ids=np.searchsorted(code,trace_code)
    if np.any(ids>=len(code)) or np.any(code[ids]!=trace_code):raise ValueError('Trace names absent parent label')
    if np.any(trace['step']>=processed) or (len(trace)>1 and np.any(trace['step'][1:]<trace['step'][:-1])):raise ValueError('Trace step prefix/order invalid')
    S=int(table[800,1]);bounds=np.zeros((len(labels),3,2),dtype=np.int64);bounds[:,:,1]=S;alive=np.ones(len(labels),dtype=bool)
    updates=np.zeros(processed,dtype=np.int64);removed=np.zeros(processed,dtype=np.int64);smallest=None;all_removed=[]
    breaks=np.r_[0,np.flatnonzero(trace['step'][1:]!=trace['step'][:-1])+1,len(trace)] if len(trace) else np.array([0])
    for begin,end in zip(breaks[:-1],breaks[1:]):
        step=int(trace[begin]['step']);used,inverse=np.unique(ids[begin:end],return_inverse=True)
        values=coefficients(table,rows[step%limit],labels['key'][used],labels['phase'][used],uppers,lowers)
        rhs=int(rows[step%limit,4])*Q
        for offset,t in enumerate(trace[begin:end]):
            idx=int(ids[begin+offset]);kind=int(t['kind'])
            if not alive[idx]:raise ValueError('Trace updates an already excluded label')
            gap=apply_event(bounds[idx],values[inverse[offset]],rhs,kind,int(t['lo']),int(t['hi']))
            if gap is None:updates[step]+=1
            else:
                alive[idx]=False;removed[step]+=1;all_removed.append(idx);smallest=gap if smallest is None else min(smallest,gap)
    keep=np.flatnonzero(alive)
    if len(final)!=len(keep) or not np.array_equal(final['key'],labels['key'][keep]) or not np.array_equal(final['phase'],labels['phase'][keep]):raise ValueError('Removed/retained parent partition gap')
    for j in range(3):
        if not np.array_equal(final['a'+str(j)],bounds[keep,j,0]) or not np.array_equal(final['b'+str(j)],bounds[keep,j,1]):raise ValueError('Retained amplitude bound differs from trace')
    progress=[json.loads(line) for line in progress_path.read_text().splitlines()]
    if len(progress)!=processed:raise ValueError('Progress prefix incomplete')
    left=len(labels)
    for step,p in enumerate(progress):
        left-=int(removed[step])
        if p!=dict(step=step,row=step%limit,updates=int(updates[step]),removed=int(removed[step]),remaining=left):raise ValueError('Progress counters differ from exact events')
    counts=dict(input_phase_cells=len(labels),removed_phase_cells=len(all_removed),remaining_phase_cells=len(keep),
        remaining_native_cells=len(np.unique(labels['key'][keep])),bound_updates=int(updates.sum()))
    for k,v in counts.items():
        if type(r[k]) is not int or r[k]!=v:raise ValueError('Signed declared counter differs: '+k)
    if r['initial_amplitude_integer_bounds']!=[0,S]:raise ValueError('Initial amplitude prior differs')
    hashes(summary['input_hashes']);hashes(summary['output_hashes'])
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):hashes(parent[field])
    fresh_record=json.loads(record_path.read_text())
    if optical_gate.current_key(fresh_record)[0]!=initial_optical_key:raise ValueError('Signed optical inputs changed during replay')
    phase.prerequisites(fresh_record,optical_gate.upper.completed.signed.previous.UPPER_PATH,[path(name) for name in parent['optical_child_certificate_paths']])
    hashes(json.loads((BASE/'algebra/directed_magnitude_tables_16000/certificate.json').read_text())['source_hashes'])
    if sha(runner)!=summary['runner_source_sha256'] or sha(source)!=summary['build']['source_sha256']:raise ValueError('Producer changed during replay')
    total=parent['total_original_labelled_phase_grid_cells'];combined=parent['combined_excluded_labelled_phase_grid_cells']+len(all_removed)
    if combined+len(keep)!=total:raise ValueError('Original global cover conservation failed')
    sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(phase.__file__),Path(phase.prior.__file__),Path(optical_gate.__file__),Path(optical_gate.lower_gate.__file__),Path(optical_gate.lower_gate.kernel.__file__),Path(optical_gate.upper.__file__),Path(optical_gate.upper.completed.__file__),Path(optical_gate.upper.second.__file__),Path(optical_gate.upper.third.__file__),runner,source)}
    return dict(schema='independently_replayed_signed_shared_amplitude_scan.v6',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        record_sha256=sha(record_path),scan_summary_sha256=sha(summary_path),scan_input_hashes=summary['input_hashes'],scan_output_hashes=summary['output_hashes'],
        predecessor_independent_certificate_sha256=PARENT_SHA,optical_certificate_sha256=sha(optical_path),third_lower_certificate_sha256=sha(lower_path),
        parent_upper_optical_receipt_sha256=optical['ancestor_upper_optical_receipt_sha256'],
        signed_ancestor_receipt_sha256=optical_gate.upper.completed.SIGNED_SHA,
        terminal_complete_certificate_sha256=optical_gate.upper.CHILDREN[1][3],
        second_complete_certificate_sha256=optical_gate.upper.CHILDREN[0][3],
        first_complete_arithmetic_receipt_sha256=optical_gate.upper.completed.upper.first.FIRST_RECEIPT_SHA,
        new_signed_theorem_reintegrates_completed_partial_bounds_over_same_parent_domain=True,
        source_hashes=sources,counts=counts,partial_caps=uppers,partial_lowers=lowers,processed_steps=processed,rows_per_pass=limit,
        exact_integer_contractions_replayed=counts['bound_updates'],strict_empty_labels_replayed=len(all_removed),minimum_strict_integer_support_gap=smallest,
        amplitude_scale=Q,amplitudes_are_real_unknowns_with_outward_integer_endpoints=True,initial_amplitude_upper=S,
        remaining_amplitude_bounds_are_necessary_outer_bounds=True,complete_removed_retained_parent_partition=True,
        total_original_labelled_phase_grid_cells=total,combined_excluded_labelled_phase_grid_cells=combined,remaining_labelled_phase_grid_cells=len(keep),
        remaining_native_grid_cells=counts['remaining_native_cells'],original_prior_excluded_volume_fraction=str(F(combined,total)),
        contracted_amplitude_volume_not_counted=True,full_original_native_prior_preserved_by_necessary_contractions=True,
        all18_unknown_native_parameters=True,physical_order_preserved=True,cpp_predicates_or_counts_trusted=False,
        remaining_cells_are_not_compatibility_witnesses=True,global_recovery_proved=False,seconds=time.perf_counter()-started)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('summary',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    report=run(a.summary);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','counts','minimum_strict_integer_support_gap','seconds')}),flush=True)
