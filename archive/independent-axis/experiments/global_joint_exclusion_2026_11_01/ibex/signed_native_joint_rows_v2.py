"""Keep selected signed amplitude inequalities as joint native constraints.

The completed exact signed proof gives c*(Q*abs(sin(ax))) >= threshold*Q.
Dividing by Q^2 yields sum((c_j/Q)*abs(sin(ax_j)))>=threshold/Q.
Wedge signs are fixed by each ORIGINAL labelled cell; unknowns stay continuous.
Ranking picks useful necessary rows; it never asserts a remaining cell feasible.
"""
from pathlib import Path
from fractions import Fraction as F
from math import gcd
import argparse,hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE/'cover'),str(HERE)]
import verify_signed_amplitude_v4 as signed
from linear_dual import digest
import numpy as np

RECEIPT_SHA='64e861f4ac308aac1a665650058136483e5af2fde50d3d112abb92da1407f6f5'


def plain(v):
    if isinstance(v,F):return str(v)
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    return v


def context():
    import current_later_native_context as current
    key,ctx=current.context();bindings=dict(ctx['artifacts'])
    table_path=BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin'
    row_path=BASE/'algebra/directed_magnitude_tables/rows_i64le.bin'
    for p in (table_path,row_path,ctx['state_path']):
        name=str(p.relative_to(ROOT))
        if name not in bindings or signed.sha(p)!=bindings[name]:raise ValueError('Unbound current joint-row input')
    table=np.fromfile(table_path,dtype='<i8').reshape(16000,2)
    rows=np.fromfile(row_path,dtype='<i8').reshape(-1,5)
    states=np.fromfile(ctx['state_path'],dtype=signed.STATE_DTYPE)
    if len(states)!=ctx['receipt']['remaining_labelled_phase_grid_cells']:raise ValueError('Changed current survivor set')
    codes=states['key']*np.uint64(512)+states['phase']
    if np.any(codes[1:]<=codes[:-1]):raise ValueError('Unordered joint-row labels')
    for p in (Path(__file__),Path(signed.__file__),Path(current.__file__)):
        bindings[str(p.relative_to(ROOT))]=signed.sha(p)
    return digest(bindings),dict(bindings=bindings,record_sha256=ctx['receipt']['record_sha256'],states=states,codes=codes,table=table,rows=rows)


def select_rows(key,phase,ctx,count=16):
    if type(key) is not int or type(phase) is not int or not 0<=key<64*1400**3 or not 0<=phase<512:
        raise ValueError('An original ordered speed/sign/phase label is required')
    if type(count) is not int or not 4<=count<=128:raise ValueError('Four to128 joint rows required')
    code=key*512+phase;at=int(np.searchsorted(ctx['codes'],code))
    if at==len(ctx['states']) or int(ctx['codes'][at])!=code:raise ValueError('Label is absent from the completed frontier')
    state=ctx['states'][at];lo=[int(state['a'+str(j)]) for j in range(3)];hi=[int(state['b'+str(j)]) for j in range(3)]
    keys=np.asarray([key],dtype=np.uint64);phases=np.asarray([phase],dtype=np.uint32);choices={}
    for ri,row in enumerate(ctx['rows']):
        c=tuple(map(int,signed.coefficients(ctx['table'],row,keys,phases,(512,384,256),(0,0,10))[0]))
        rhs=int(row[4])*signed.Q;support=sum(v*(hi[j] if v>=0 else lo[j]) for j,v in enumerate(c));gap=support-rhs
        if gap<0:raise ValueError('Completed fixed-point state contradicts a row')
        width=sum(abs(v)*(hi[j]-lo[j]) for j,v in enumerate(c))
        if not width:continue
        divisor=gcd(gcd(abs(c[0]),abs(c[1])),abs(c[2]));direction=tuple(v//divisor for v in c)
        entry=(F(gap,width),ri,c,int(row[4]),int(row[0]),gap,width)
        # Collinear rows: keep the strongest right-hand side in that direction.
        old=choices.get(direction)
        if old is None or F(entry[3],divisor)>F(old[3],gcd(gcd(abs(old[2][0]),abs(old[2][1])),abs(old[2][2]))):choices[direction]=entry
    ranked=sorted(choices.values());chosen=[];used=set()
    for axis in (0,1):
        for item in [v for v in ranked if v[4]==axis][:count//4]:chosen.append(item);used.add(item[1])
    for item in ranked:
        if len(chosen)>=count:break
        if item[1] not in used:chosen.append(item);used.add(item[1])
    chosen.sort(key=lambda v:v[1]);coarse=key//64;categories=(coarse//1400**2,(coarse//1400)%1400,coarse%1400)
    signs=tuple(1 if v>=700 else -1 for v in categories)
    result=[]
    for score,ri,c,threshold,axis,gap,width in chosen:
        result.append(dict(row_index=ri,observation_row=tuple(map(int,ctx['rows'][ri])),integer_coefficients=c,
            native_signed_sine_coefficients=tuple(F(c[j]*signs[j],signed.Q) for j in range(3)),
            lower=F(threshold,signed.Q),absolute_support_upper=F(sum(abs(v) for v in c)*31,100*signed.Q),
            relative_box_support_slack=score,integer_support_gap=gap,integer_box_support_width=width))
    return dict(native_key=key,phase=phase,wedge_signs=signs,amplitude_integer_bounds=tuple(zip(lo,hi)),rows=result,
        row_selection='smallest exact support-slack / box-width; strongest collinear row; quarter quota per observed axis',
        every_returned_row_is_necessary_on_full_original_label=True,continuous_native_angles=True,global_recovery_proved=False)


def build(labels,count=16):
    initial,ctx=context();rows=[select_rows(k,p,ctx,count) for k,p in labels]
    if len({(r['native_key'],r['phase']) for r in rows})!=len(rows):raise ValueError('Repeated labelled input')
    final,_=context()
    if final!=initial:raise ValueError('Joint-row proof inputs changed')
    return dict(schema='verified_joint_signed_native_rows.v2',dependency_binding=initial,input_and_source_hashes=ctx['bindings'],
        completed_signed_receipt_sha256=RECEIPT_SHA,record_sha256=ctx['record_sha256'],labels=rows,requested_rows_per_label=count,
        original_native_unknowns=18,only_necessary_label_conditional_constraints=True,unselected_labels_remain_unresolved=True,
        candidate_or_truth_read=False,global_recovery_proved=False)


def verify(proof):
    try:
        rebuilt=build([(v['native_key'],v['phase']) for v in proof['labels']],proof['requested_rows_per_label'])
        return digest(plain(rebuilt))==digest(proof)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


def append_to_dag(g,label):
    """Caller MUST verify the complete row proof and match its request label."""
    from risley_lattice.exact_prior import NATIVE_NAMES
    wedge=[g.op('sin',g.mul(NATIVE_NAMES[3+j],'degree_aux')) for j in range(3)];bindings=[]
    for row in label['rows']:
        coefficients=tuple(F(v) for v in row['native_signed_sine_coefficients'])
        expression=g.add(*(g.mul(str(c),w) for c,w in zip(coefficients,wedge)))
        g.bound(expression,F(row['lower']),F(row['absolute_support_upper']),'proved_label_conditional_signed_amplitude_row')
        bindings.append(dict(row_index=row['row_index'],node=expression))
    return bindings


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--labels',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=16);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    start=time.perf_counter();labels=[tuple(map(int,v.split(':'))) for v in a.labels.split(',')];proof=build(labels,a.count)
    a.output.write_text(json.dumps(plain(proof),indent=2)+'\n')
    print(json.dumps(dict(labels=len(proof['labels']),joint_rows=sum(len(v['rows']) for v in proof['labels']),seconds=time.perf_counter()-start,proof_sha256=signed.sha(a.output))),flush=True)
