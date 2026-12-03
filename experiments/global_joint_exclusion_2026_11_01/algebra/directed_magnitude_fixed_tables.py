"""Exact fixed-point tables for the original 0.01-Hz native speed grid.

The raw files contain little-endian signed int64 values, with no header.
sin4000_i64le.bin has 4000 rows (lower,upper), scaled by Q=2**30.
rows_i64le.bin has rows (axis,k,l,observed_sign,observed_lower_fixed).

For N in [n/100,(n+1)/100], k>l, and native phase in [-18,18]:
  A_turns in [((k+l)*n-200)/4000,((k+l)*(n+1)+200)/4000],
  B_turns in [(k-l)*n/4000,(k-l)*(n+1)/4000].
The X rotor difference is -2 sin(2pi A)sin(2pi B), and the Y
difference is 2 cos(2pi A)sin(2pi B). Inclusive quarter-turn extrema
are handled with exact integer division, even for negative endpoints.
Fixed-point products always round outward. The largest primitive product
is 2*Q**2=2**61; weighted sums with caps(4096,1024,1024) also fit int64.

This module certifies only the tables/arithmetic. Actual exclusions require
the separate complete optical directed-magnitude theorem for these caps.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import argparse,hashlib,json,struct,sys,time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.exact_prior import export_prior

Q=1<<30;PERIOD=4000;CAPS=(4096,1024,1024)
RECORD=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
OUT=HERE/'directed_magnitude_tables'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encode(value):
    if isinstance(value,F):return dict(numerator=value.numerator,denominator=value.denominator)
    raise TypeError(type(value))
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),default=encode)
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()
def sources():
    paths=(Path(__file__),ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def ceildiv(a,b):return -((-a)//b)


def contract(record):
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong independent-axis ideal clock')
    prior=tuple(tuple(F(*v) for v in r['native_interval']) for r in export_prior()['coordinates'])
    declared=tuple(zip(map(F,record['prior_lower']),map(F,record['prior_upper'])))
    if declared!=prior:raise ValueError('Original prior changed')
    if prior[:3]!=((-F(7,2),F(7,2)),)*3 or prior[3:9]!=((-F(18),F(18)),)*6:raise ValueError('Native grid/phase/wedge scope changed')
    y=tuple(tuple(F(v) for v in row) for row in record['positions']);eta=F(record['eta'])
    if len(y)!=200 or any(len(row)!=2 for row in y) or eta<0:raise ValueError('Frozen 200-point record required')
    radius=max(abs(row[0]) for row in y)+eta
    qualified=tuple(tuple(k for k,row in enumerate(y) if abs(row[axis])+eta<=radius) for axis in (0,1))
    return y,eta,prior,radius,qualified


def sine_table(bits=128):
    ctx=DyadicContext(bits);table=[];quarters={0:0,1000:Q,2000:0,3000:-Q}
    for r in range(PERIOD):
        if r in quarters:table.append((quarters[r],quarters[r]));continue
        s=ctx.sincos_turns(F(r,PERIOD))[0]
        lo=(Q*s.lower).__floor__();hi=(Q*s.upper).__ceil__()
        table.append((max(-Q,lo),min(Q,hi)))
    return tuple(table)


def observation_rows(record):
    y,eta,prior,radius,qualified=contract(record);rows=[]
    for axis in (0,1):
        ids=qualified[axis]
        for k in ids:
            for l in ids:
                if l>=k:break
                delta=y[k][axis]-y[l][axis];sign=1 if delta>=0 else -1
                gap=sign*delta-2*eta;lower=(Q*gap).__floor__()
                if lower>0:rows.append((gap,(axis,k,l,sign,lower)))
    rows.sort(key=lambda row:(-row[0],*row[1][:4]))
    return tuple(row for gap,row in rows)


def pack_rows(rows,columns):
    if any(len(row)!=columns for row in rows):raise ValueError('Wrong table row width')
    return b''.join(struct.pack('<'+'q'*columns,*row) for row in rows)
def unpack_rows(data,columns):
    size=8*columns
    if len(data)%size:raise ValueError('Truncated int64 table')
    return tuple(struct.iter_unpack('<'+'q'*columns,data))


def sine_range(table,lo,hi):
    if type(lo) is not int or type(hi) is not int or lo>hi:raise ValueError('Ordered integer turn-grid endpoints required')
    if hi-lo>=PERIOD:return -Q,Q
    lower=min(table[lo%PERIOD][0],table[hi%PERIOD][0]);upper=max(table[lo%PERIOD][1],table[hi%PERIOD][1])
    if ceildiv(lo-1000,PERIOD)<=(hi-1000)//PERIOD:upper=Q
    if ceildiv(lo-3000,PERIOD)<=(hi-3000)//PERIOD:lower=-Q
    return lower,upper


def rotor_difference(table,n,k,l,axis):
    if type(n) is not int or not -350<=n<350 or type(k) is not int or type(l) is not int or not 0<=l<k<200 or axis not in (0,1):raise ValueError('Wrong native bin/sample/axis')
    lo=(k+l)*n-200;hi=(k+l)*(n+1)+200
    if axis==1:lo+=1000;hi+=1000
    a=sine_range(table,lo,hi);b=sine_range(table,(k-l)*n,(k-l)*(n+1))
    values=[x*y for x,y in product(a,b)];pmin=min(values);pmax=max(values)
    if axis==0:return (-2*pmax)//Q,ceildiv(-2*pmin,Q)
    return (2*pmin)//Q,ceildiv(2*pmax,Q)


def positive_face_upper(table,n,k,l,axis,sign):
    if sign not in (-1,1):raise ValueError('Signed reflected wedge required')
    lo,hi=rotor_difference(table,n,k,l,axis);upper=hi if sign==1 else -lo
    return ceildiv(table[200][1]*max(0,upper),Q)


def metadata(record,directory,table,rows):
    directory=Path(directory);y,eta,prior,radius,qualified=contract(record)
    table_path=directory/'sin4000_i64le.bin';row_path=directory/'rows_i64le.bin'
    return dict(schema='exact_directed_magnitude_fixed_tables.v1',model='independent_axis',clock='ideal_k_over_20',
        record_binding=digest(record),record_file_sha256=sha(RECORD),original_prior=prior,
        source_hashes=sources(),fixed_scale=Q,sine_turn_period=PERIOD,generation_precision_bits=128,
        sine_layout=dict(path=table_path.name,rows=4000,columns=['lower','upper'],dtype='signed_int64_little_endian',header_bytes=0,sha256=sha(table_path)),
        row_layout=dict(path=row_path.name,rows=len(rows),columns=['axis','k','l','observed_sign','observed_difference_lower_fixed'],dtype='signed_int64_little_endian',header_bytes=0,sha256=sha(row_path)),
        row_order='descending exact abs(observed difference)-2eta, then axis,k,l,sign',
        observed_lower_rounding='floor(Q*(sign*(observed[k,axis]-observed[l,axis])-2eta))',
        sine_endpoint_rounding='floor(Q*128bit_lower), ceil(Q*128bit_upper); exact quarter turns',
        wedge_sine_upper_fixed=table[200][1],wedge_sine_index=200,
        speed_bin_n_range=(-350,349),speed_bin_native_interval='[n/100,(n+1)/100]',
        native_phase_interval=(-18,18),partial_caps=CAPS,
        qualified_samples_by_axis=[dict(axis=axis,samples=list(qualified[axis])) for axis in (0,1)],
        output_strip_abs_upper=radius,eta=eta,
        maximum_primitive_integer_product=2*Q*Q,
        maximum_weighted_integer_sum=sum(CAPS)*2*Q,
        optical_partial_caps_proved_here=False,actual_exclusions_proved=False,global_recovery_proved=False)


def build(record,directory=OUT):
    directory=Path(directory)
    if directory.exists() and any(directory.iterdir()):raise FileExistsError('Frozen table output already exists')
    directory.mkdir(parents=True,exist_ok=True)
    contract(record);table=sine_table(128);rows=observation_rows(record)
    (directory/'sin4000_i64le.bin').write_bytes(pack_rows(table,2));(directory/'rows_i64le.bin').write_bytes(pack_rows(rows,5))
    result=metadata(record,directory,table,rows)
    (directory/'certificate.json').write_text(json.dumps(result,indent=2,default=encode)+'\n')
    return result


def verify(record,certificate,directory=OUT,*,point_bits=192):
    try:
        directory=Path(directory);y,eta,prior,radius,qualified=contract(record)
        if certificate['schema']!='exact_directed_magnitude_fixed_tables.v1' or certificate['source_hashes']!=sources():return False
        if certificate['record_binding']!=digest(record) or certificate['record_file_sha256']!=sha(RECORD):return False
        if certificate['fixed_scale']!=Q or certificate['sine_turn_period']!=PERIOD or tuple(certificate['partial_caps'])!=CAPS:return False
        if certificate['optical_partial_caps_proved_here'] is not False or certificate['actual_exclusions_proved'] is not False or certificate['global_recovery_proved'] is not False:return False
        # Rebuild metadata rather than trusting unvalidated secondary fields.
        table=sine_table(128);rows=observation_rows(record)
        expected_table=pack_rows(table,2);expected_rows=pack_rows(rows,5)
        for layout,expected in ((certificate['sine_layout'],expected_table),(certificate['row_layout'],expected_rows)):
            p=directory/layout['path']
            if p.parent.resolve()!=directory.resolve() or p.read_bytes()!=expected or sha(p)!=layout['sha256']:return False
        if certificate['sine_layout']['rows']!=4000 or certificate['row_layout']['rows']!=len(rows) or certificate['wedge_sine_upper_fixed']!=table[200][1]:return False
        if certificate['qualified_samples_by_axis']!=[dict(axis=a,samples=list(qualified[a])) for a in (0,1)]:return False
        # Independent higher-precision point enclosure of EVERY table entry.
        independent=sine_table(point_bits)
        if any(not lo<=a<=b<=hi for (lo,hi),(a,b) in zip(table,independent)):return False
        return digest(certificate)==digest(metadata(record,directory,table,rows))
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args()
    start=time.perf_counter();record=json.loads(RECORD.read_text());certificate=build(record,args.output)
    print(json.dumps(dict(status='BUILT_EXACT_TABLES',sine_rows=4000,observation_rows=certificate['row_layout']['rows'],
        qualified=[len(row['samples']) for row in certificate['qualified_samples_by_axis']],
        wedge_sine_upper_fixed=certificate['wedge_sine_upper_fixed'],seconds=time.perf_counter()-start)),flush=True)
