"""Independent .005-Hz refinement table; the 4000-point sources stay frozen.

Q is unchanged.  The raw sine file is8000x2 little-endian signed int64.
N in[n/200,(n+1)/200], n=-700..699. Mean-angle phase offsets are[-400,400]
in units1/8000 turn; half-phase offsets[-400,0] and[0,400]. Quarter-turn
extrema are2000/6000 and the Y cosine shift is2000. S=sin18 is index400.
The original22,750-row binary is reused byte-for-byte because observations,
error allowance and qualifying output strip do not depend on speed-grid size.

No refined scan or exclusion is performed or authorized by these tables.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json
import directed_magnitude_fixed_tables as old
from risley_lattice.validated_arithmetic import DyadicContext

ROOT=old.ROOT;HERE=old.HERE;RECORD=old.RECORD;Q=1<<30;PERIOD=8000
OUT=HERE/'directed_magnitude_tables_8000';ROWS=old.OUT/'rows_i64le.bin'
sha=old.sha;digest=old.digest;encode=old.encode;ceildiv=old.ceildiv
pack_rows=old.pack_rows;unpack_rows=old.unpack_rows


def sources():
    result=old.sources();result[str(Path(__file__).relative_to(ROOT))]=sha(__file__);return result


def record_contract(record):
    if digest(record)!=digest(json.loads(RECORD.read_text())):raise ValueError('Frozen record bytes and supplied observations differ')
    return old.contract(record)


def sine_table(bits=128):
    ctx=DyadicContext(bits);quarter={0:0,2000:Q,4000:0,6000:-Q};table=[]
    for r in range(PERIOD):
        if r in quarter:table.append((quarter[r],quarter[r]));continue
        value=ctx.sincos_turns(F(r,PERIOD))[0]
        table.append((max(-Q,(Q*value.lower).__floor__()),min(Q,(Q*value.upper).__ceil__())))
    return tuple(table)


def sine_range(table,lo,hi):
    if type(lo) is not int or type(hi) is not int or lo>hi:raise ValueError('Ordered exact grid endpoints required')
    if hi-lo>=PERIOD:return -Q,Q
    lower=min(table[lo%PERIOD][0],table[hi%PERIOD][0]);upper=max(table[lo%PERIOD][1],table[hi%PERIOD][1])
    if ceildiv(lo-2000,PERIOD)<=(hi-2000)//PERIOD:upper=Q
    if ceildiv(lo-6000,PERIOD)<=(hi-6000)//PERIOD:lower=-Q
    return lower,upper


def rotor_difference(table,n,k,l,axis,phase=(-400,400)):
    if not -700<=n<700 or not 0<=l<k<200 or axis not in (0,1) or not -400<=phase[0]<=phase[1]<=400:raise ValueError('Refined grid/phase scope invalid')
    shift=2000 if axis else 0
    a=sine_range(table,(k+l)*n+phase[0]+shift,(k+l)*(n+1)+phase[1]+shift)
    b=sine_range(table,(k-l)*n,(k-l)*(n+1));p=[x*y for x in a for y in b]
    low,high=min(p),max(p)
    return ((-2*high)//Q,ceildiv(-2*low,Q)) if axis==0 else ((2*low)//Q,ceildiv(2*high,Q))


def metadata(record,directory,table,rows):
    y,eta,prior,radius,qualified=record_contract(record);directory=Path(directory)
    return dict(schema='exact_directed_magnitude_8000_tables.v1',model='independent_axis',clock='ideal_k_over_20',
        record_binding=digest(record),record_file_sha256=sha(RECORD),original_prior=prior,source_hashes=sources(),
        fixed_scale=Q,sine_turn_period=PERIOD,generation_precision_bits=128,
        sine_layout=dict(path='sin8000_i64le.bin',rows=8000,columns=['lower','upper'],dtype='signed_int64_little_endian',header_bytes=0,sha256=sha(directory/'sin8000_i64le.bin')),
        row_layout=dict(path=str(ROWS.relative_to(ROOT)),relative_to='workspace_root',rows=len(rows),
            columns=['axis','k','l','observed_sign','observed_difference_lower_fixed'],dtype='signed_int64_little_endian',header_bytes=0,sha256=sha(ROWS)),
        original4000_certificate_sha256=sha(old.OUT/'certificate.json'),observation_rows_reused_byte_for_byte=True,
        wedge_sine_index=400,wedge_sine_upper_fixed=table[400][1],speed_bin_n_range=(-700,699),
        speed_bin_native_interval='[n/200,(n+1)/200]',mean_angle_full_phase_offsets=(-400,400),
        mean_angle_half_phase_offsets=((-400,0),(0,400)),quarter_turn_indices=(2000,6000),Y_cosine_shift=2000,
        qualified_samples_by_axis=[dict(axis=a,samples=list(qualified[a])) for a in (0,1)],
        output_strip_abs_upper=radius,eta=eta,
        speed_child_rule='For old bin[n/100,(n+1)/100], child b=0,1 is[(2n+b)/200,(2n+b+1)/200]',
        original_closed_speed_boxes_covered_by_eight_children=True,
        optical_caps_must_be_checked_by_consumer=True,refined_scan_run=False,actual_exclusions_proved=False,global_recovery_proved=False)


def build(record,directory=OUT):
    directory=Path(directory)
    if directory.exists() and any(directory.iterdir()):raise FileExistsError('Frozen refined table output exists')
    directory.mkdir(parents=True,exist_ok=True);record_contract(record)
    rows=old.observation_rows(record)
    if ROWS.read_bytes()!=pack_rows(rows,5):raise ValueError('Reused observation row bytes changed')
    table=sine_table(128);(directory/'sin8000_i64le.bin').write_bytes(pack_rows(table,2))
    result=metadata(record,directory,table,rows)
    (directory/'certificate.json').write_text(json.dumps(result,indent=2,default=encode)+'\n');return result


def verify(record,certificate,directory=OUT):
    try:
        directory=Path(directory);record_contract(record)
        if certificate['source_hashes']!=sources() or certificate['sine_turn_period']!=PERIOD or certificate['fixed_scale']!=Q:return False
        table=sine_table(128);rows=old.observation_rows(record)
        if (directory/'sin8000_i64le.bin').read_bytes()!=pack_rows(table,2) or ROWS.read_bytes()!=pack_rows(rows,5):return False
        fine=sine_table(256)
        if any(not lo<=a<=b<=hi for (lo,hi),(a,b) in zip(table,fine)):return False
        return digest(certificate)==digest(metadata(record,directory,table,rows))
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    import time
    started=time.perf_counter();record=json.loads(RECORD.read_text());proof=build(record)
    print(json.dumps(dict(sine_rows=8000,observation_rows=proof['row_layout']['rows'],wedge_sine_upper_fixed=proof['wedge_sine_upper_fixed'],
        source_sha256=sha(__file__),seconds=time.perf_counter()-started,refined_scan_run=False)),flush=True)
