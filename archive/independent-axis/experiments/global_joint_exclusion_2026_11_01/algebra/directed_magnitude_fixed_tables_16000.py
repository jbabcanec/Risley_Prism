"""Exact .0025-Hz trigonometric table; all prior table versions stay frozen.

N in[n/400,(n+1)/400], n=-1400..1399. The average-angle factor has
denominator16000, with quarter-phase offsets[-800,-400],[-400,0],[0,400],
[400,800]. The difference factor has no native phase offset. Observed row
thresholds and Q=2^30 are unchanged. A table is not an exclusion certificate.
"""
from fractions import Fraction as F
from pathlib import Path
import json,os,sys,time
_here=Path(__file__).resolve().parent;_root=_here.parents[2]
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[_key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(_root/'.codex-deps'))
sys.path.insert(0,str(_root))
import directed_magnitude_fixed_tables_8000 as parent
from risley_lattice.validated_arithmetic import DyadicContext
ROOT=parent.ROOT;HERE=parent.HERE;RECORD=parent.RECORD;Q=1<<30;PERIOD=16000
OUT=HERE/'directed_magnitude_tables_16000';ROWS=parent.ROWS
sha=parent.sha;digest=parent.digest;encode=parent.encode;ceildiv=parent.ceildiv
pack_rows=parent.pack_rows


def sources():
    result=parent.sources();result[str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    return result


def sine_table(bits=128):
    ctx=DyadicContext(bits);exact={0:0,4000:Q,8000:0,12000:-Q};rows=[]
    for r in range(PERIOD):
        if r in exact:rows.append((exact[r],exact[r]));continue
        value=ctx.sincos_turns(F(r,PERIOD))[0]
        rows.append((max(-Q,(Q*value.lower).__floor__()),min(Q,(Q*value.upper).__ceil__())))
    return tuple(rows)


def sine_range(table,lo,hi):
    if type(lo) is not int or type(hi) is not int or lo>hi:raise ValueError('Exact ordered integer endpoints required')
    if hi-lo>=PERIOD:return -Q,Q
    lower=min(table[lo%PERIOD][0],table[hi%PERIOD][0]);upper=max(table[lo%PERIOD][1],table[hi%PERIOD][1])
    if ceildiv(lo-4000,PERIOD)<=(hi-4000)//PERIOD:upper=Q
    if ceildiv(lo-12000,PERIOD)<=(hi-12000)//PERIOD:lower=-Q
    return lower,upper


def rotor_difference(table,n,k,l,axis,quarter):
    if not -1400<=n<1400 or not 0<=l<k<200 or axis not in (0,1) or type(quarter) is not int or not 0<=quarter<4:
        raise ValueError('Invalid depth2 rotor interval')
    shift=4000 if axis else 0
    a=sine_range(table,(k+l)*n-800+400*quarter+shift,(k+l)*(n+1)-400+400*quarter+shift)
    b=sine_range(table,(k-l)*n,(k-l)*(n+1));values=[x*y for x in a for y in b]
    lo,hi=min(values),max(values)
    return ((-2*hi)//Q,ceildiv(-2*lo,Q)) if axis==0 else ((2*lo)//Q,ceildiv(2*hi,Q))


def metadata(record,directory,table,rows):
    y,eta,prior,radius,qualified=parent.record_contract(record);directory=Path(directory)
    return dict(schema='exact_directed_magnitude_16000_tables.v1',model='independent_axis',clock='ideal_k_over_20',
        record_binding=digest(record),record_file_sha256=sha(RECORD),original_prior=prior,source_hashes=sources(),
        fixed_scale=Q,sine_turn_period=PERIOD,generation_precision_bits=128,
        sine_layout=dict(path='sin16000_i64le.bin',rows=16000,columns=['lower','upper'],dtype='signed_int64_little_endian',header_bytes=0,sha256=sha(directory/'sin16000_i64le.bin')),
        row_layout=dict(path=str(ROWS.relative_to(ROOT)),relative_to='workspace_root',rows=len(rows),
            columns=['axis','k','l','observed_sign','observed_difference_lower_fixed'],dtype='signed_int64_little_endian',header_bytes=0,sha256=sha(ROWS)),
        original8000_certificate_sha256=sha(parent.OUT/'certificate.json'),observation_rows_reused_byte_for_byte=True,
        wedge_sine_index=800,wedge_sine_upper_fixed=table[800][1],speed_bin_n_range=(-1400,1399),
        speed_bin_native_interval='[n/400,(n+1)/400]',mean_angle_quarter_phase_offsets=((-800,-400),(-400,0),(0,400),(400,800)),
        quarter_turn_indices=(4000,12000),Y_cosine_shift=4000,
        qualified_samples_by_axis=[dict(axis=a,samples=list(qualified[a])) for a in (0,1)],
        output_strip_abs_upper=radius,eta=eta,
        speed_child_rule='Each [n/200,(n+1)/200] is covered by [(2n+b)/400,(2n+b+1)/400], b=0,1',
        original_closed_speed_boxes_covered_by_eight_children=True,optical_caps_must_be_checked_by_consumer=True,
        refined_scan_run=False,actual_exclusions_proved=False,global_recovery_proved=False)


def build(record,directory=OUT):
    directory=Path(directory)
    if directory.exists() and any(directory.iterdir()):raise FileExistsError('Frozen refined table already exists')
    directory.mkdir(parents=True,exist_ok=True);parent.record_contract(record)
    rows=parent.old.observation_rows(record)
    if ROWS.read_bytes()!=pack_rows(rows,5):raise ValueError('Original observed-row bytes changed')
    table=sine_table(128);(directory/'sin16000_i64le.bin').write_bytes(pack_rows(table,2))
    result=metadata(record,directory,table,rows)
    (directory/'certificate.json').write_text(json.dumps(result,indent=2,default=encode)+'\n')
    return result


def verify(record,certificate,directory=OUT):
    try:
        directory=Path(directory);parent.record_contract(record)
        if certificate['source_hashes']!=sources():return False
        table=sine_table(128);rows=parent.old.observation_rows(record)
        if (directory/'sin16000_i64le.bin').read_bytes()!=pack_rows(table,2) or ROWS.read_bytes()!=pack_rows(rows,5):return False
        return digest(certificate)==digest(metadata(record,directory,table,rows))
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    start=time.perf_counter();record=json.loads(RECORD.read_text());proof=build(record)
    print(json.dumps(dict(sine_rows=16000,observed_rows=proof['row_layout']['rows'],source_sha256=sha(__file__),
        certificate_sha256=sha(OUT/'certificate.json'),seconds=time.perf_counter()-start,actual_exclusions_proved=False)),flush=True)
