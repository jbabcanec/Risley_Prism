"""Exact, source-bound outer linear rows for a bounded scalar DAG.

Rows mean sum(c_i*x_i)<=rhs. Rational rows are mathematical necessities;
binary_outer compensates EVERY coefficient rounding on the declared box
before rounding the right side upward. Numerical LP infeasibility alone
is not a certificate: the caller must still check an exact dual witness.

Trig values at rational radians use a rigorously enclosed turn conversion.
If t is its rational midpoint, |sin(x)-sin(2*pi*t)| and the cosine analogue
are bounded by the certified |x-2*pi*t|. No rounded pi identity is assumed.
Taylor strips use a global second-derivative bound. Chords/tangents are
added only on an interval with a proved curvature sign.
"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib,json,math,sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.validated_arithmetic import DyadicContext


def plain(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def digest(value):return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _q(value):
    if isinstance(value,bool):raise ValueError('Boolean is not a scalar bound')
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Finite scalar required')
    return F(value)


def _iv(bounds,index):
    if type(index) is not int or not 0<=index<len(bounds):raise ValueError('Valid DAG node index required')
    pair=bounds[index]
    if len(pair)!=2:raise ValueError('Two finite bounds required')
    lo,hi=map(_q,pair)
    if lo>hi:raise ValueError('Reversed node bounds')
    return lo,hi


def _row(coefficients,rhs,rule):
    if not isinstance(rule,str) or not rule:raise ValueError('Named relaxation rule required')
    combined={}
    for index,value in coefficients:
        if type(index) is not int or index<0:raise ValueError('Nonnegative integer node index required')
        combined[index]=combined.get(index,F(0))+_q(value)
    return dict(coefficients=[(i,c) for i,c in sorted(combined.items()) if c],rhs=_q(rhs),rule=rule)


def _unique(rows):
    seen=set();out=[]
    for row in rows:
        key=(tuple(row['coefficients']),row['rhs'])
        if key not in seen:seen.add(key);out.append(row)
    return out


def _multiply(out,a,b,bounds):
    l,u=_iv(bounds,a);L,U=_iv(bounds,b)
    rows=[_row(((a,L),(b,l),(out,-1)),l*L,'multiply:lower_ll'),
          _row(((a,U),(b,u),(out,-1)),u*U,'multiply:lower_uu'),
          _row(((out,1),(a,-L),(b,-u)),-u*L,'multiply:upper_ul'),
          _row(((out,1),(a,-U),(b,-l)),-l*U,'multiply:upper_lu')]
    if a==b:
        m=(l+u)/2
        rows.extend((_row(((a,2*m),(out,-1)),m*m,'square:midpoint_tangent'),
                     _row(((out,-1),),0,'square:nonnegative')))
    return _unique(rows)


def _square_interval(lo,hi):return (F(0) if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))


@lru_cache(maxsize=8192)
def sincos_radians_point(value,bits=96):
    """Canonical rigorous point enclosures, returned as immutable tuples."""
    value=_q(value)
    if type(bits) is not int or not 64<=bits<=256:raise ValueError('64..256 dyadic bits required')
    if value==0:return (F(0),F(0)),(F(1),F(1)),F(0),F(0)
    ctx=DyadicContext(bits);pi=ctx.pi();turns=ctx.interval(value)/(2*pi);mid=turns.midpoint
    s,c=ctx.sincos_turns(mid)
    error=ctx.interval(value)-2*pi*mid;allowance=max(abs(error.lower),abs(error.upper))
    sb=(max(F(-1),s.lower-allowance),min(F(1),s.upper+allowance))
    cb=(max(F(-1),c.lower-allowance),min(F(1),c.upper+allowance))
    if sb[0]>sb[1] or cb[0]>cb[1]:raise ArithmeticError('Empty trigonometric enclosure')
    return sb,cb,mid,allowance


def _point(kind,value,bits):
    s,c,turn,allowance=sincos_radians_point(value,bits)
    if kind=='sin':f,df=s,c
    elif kind=='cos':f,df=c,(-s[1],-s[0])
    elif kind=='tan':
        if c[0]<=0:raise ValueError('Tangent point not on the proved positive-cosine branch')
        vals=[a/b for a in s for b in c];f=min(vals),max(vals)
        sq=_square_interval(*f);df=1+sq[0],1+sq[1]
    else:raise ValueError('Unknown trigonometric primitive')
    return dict(argument=value,value=f,derivative=df,turn_midpoint=turn,radian_roundtrip_allowance=allowance)


def _trig_data(kind,a,bounds,bits):
    lo,hi=_iv(bounds,a);mid=(lo+hi)/2;radius=(hi-lo)/2
    if kind=='tan':
        maximum=max(abs(lo),abs(hi))
        if maximum>F(2,5):return None
        T=maximum/(1-maximum*maximum/2)
        curvature=2*T*(1+T*T)
        shape='convex' if lo>=0 else 'concave' if hi<=0 else None
    else:
        curvature=F(1);pi_lower=DyadicContext(bits).pi().lower
        if kind=='cos':shape='concave' if max(abs(lo),abs(hi))<=pi_lower/2 else None
        else:shape='concave' if 0<=lo<=hi<=pi_lower else 'convex' if -pi_lower<=lo<=hi<=0 else None
    return dict(interval=(lo,hi),midpoint=mid,radius=radius,second_derivative_abs_upper=curvature,
        curvature_shape=shape,midpoint_evaluation=_point(kind,mid,bits),
        endpoints=(_point(kind,lo,bits),_point(kind,hi,bits)) if shape and lo<hi else ())


def _trig(kind,out,a,bounds,bits):
    data=_trig_data(kind,a,bounds,bits)
    if data is None:return []
    lo,hi=data['interval'];m=data['midpoint'];h=data['radius'];point=data['midpoint_evaluation']
    fl,fu=point['value'];dl,du=point['derivative'];d=(dl+du)/2
    error=(du-d)*h+data['second_derivative_abs_upper']*h*h/2
    rows=[_row(((out,1),(a,-d)),fu-d*m+error,kind+':taylor_upper'),
          _row(((out,-1),(a,d)),-fl+d*m+error,kind+':taylor_lower')]
    shape=data['curvature_shape']
    if shape:
        # Tangent at the midpoint plus both endpoints, with certified
        # derivative/value uncertainty retained on the entire argument box.
        points=(point,*data['endpoints'])
        for j,p in enumerate(points):
            t=p['argument'];v0,v1=p['value'];d0,d1=p['derivative'];slope=(d0+d1)/2
            correction=(d1-slope)*max(abs(lo-t),abs(hi-t))
            if shape=='concave':rows.append(_row(((out,1),(a,-slope)),v1-slope*t+correction,kind+':concave_tangent_'+str(j)))
            else:rows.append(_row(((out,-1),(a,slope)),-v0+slope*t+correction,kind+':convex_tangent_'+str(j)))
        if lo<hi:
            left,right=data['endpoints']
            index=0 if shape=='concave' else 1
            f0,f1=left['value'][index],right['value'][index];slope=(f1-f0)/(hi-lo);intercept=f0-slope*lo
            if shape=='concave':rows.append(_row(((out,-1),(a,slope)),-intercept,kind+':concave_chord'))
            else:rows.append(_row(((out,1),(a,-slope)),intercept,kind+':convex_chord'))
    return _unique(rows)


def relax(kind,out,a,b,bounds,*,bits=96):
    """Return canonical rational <= rows; unsupported tangent boxes yield[]."""
    if type(bits) is not int or not 64<=bits<=256:raise ValueError('64..256 dyadic bits required')
    if type(b) is not int:raise ValueError('Integer operand or unary sentinel required')
    _iv(bounds,out);_iv(bounds,a)
    unary=kind in ('copy','neg','sqrt','sin','cos','tan','abs') or (kind in ('+','-') and b==-1)
    if unary:
        if b!=-1:raise ValueError('Unary node must have b=-1')
    else:_iv(bounds,b)
    if kind=='copy' or (kind=='+' and b==-1):
        return [_row(((out,1),(a,-1)),0,'copy:upper'),_row(((out,-1),(a,1)),0,'copy:lower')]
    if kind=='neg' or (kind=='-' and b==-1):
        return [_row(((out,1),(a,1)),0,'negative:upper'),_row(((out,-1),(a,-1)),0,'negative:lower')]
    if kind in ('+','-'):
        sign=-1 if kind=='+' else 1;coeff=((out,1),(a,-1),(b,sign))
        return [_row(coeff,0,'affine:upper'),_row(((i,-v) for i,v in coeff),0,'affine:lower')]
    if kind=='*':return _multiply(out,a,b,bounds)
    if kind=='/':
        return [dict(row,rule='division_as_product:'+row['rule']) for row in _multiply(a,out,b,bounds)]
    if kind=='sqrt':
        rows=[dict(row,rule='sqrt_as_square:'+row['rule']) for row in _multiply(a,out,out,bounds)]
        rows.append(_row(((out,-1),),0,'sqrt:principal_nonnegative'))
        return _unique(rows)
    if kind in ('sin','cos','tan'):return _trig(kind,out,a,bounds,bits)
    if kind=='abs':
        lo,hi=_iv(bounds,a)
        if lo>=0:return [dict(r,rule='abs_nonnegative:'+r['rule']) for r in relax('copy',out,a,-1,bounds,bits=bits)]
        if hi<=0:return [dict(r,rule='abs_nonpositive:'+r['rule']) for r in relax('neg',out,a,-1,bounds,bits=bits)]
        slope=(hi+lo)/(hi-lo);intercept=-2*lo*hi/(hi-lo)
        return [_row(((a,1),(out,-1)),0,'abs:lower_positive'),
                _row(((a,-1),(out,-1)),0,'abs:lower_negative'),
                _row(((out,1),(a,-slope)),intercept,'abs:secant_upper')]
    raise ValueError('Unsupported primitive: '+str(kind))


def _binary(value,*,upward=False):
    value=_q(value)
    try:v=float(value)
    except OverflowError:raise ValueError('Coefficient does not fit finite binary64') from None
    if not math.isfinite(v):raise ValueError('Coefficient does not fit finite binary64')
    if upward and F(v)<value:v=math.nextafter(v,math.inf)
    if not math.isfinite(v):raise ValueError('Outward binary64 value overflowed')
    return F(v),v.hex()


def binary_outer(row,bounds):
    """Round coefficients, compensate over the box, then round rhs UP."""
    canonical=_row(row['coefficients'],row['rhs'],row['rule']);rhs=canonical['rhs']
    coefficients=[];adjustments=[];hexes=[]
    for i,c in canonical['coefficients']:
        lo,hi=_iv(bounds,i);d,hex_value=_binary(c);delta=d-c
        correction=max(delta*lo,delta*hi);rhs+=correction
        if d:coefficients.append((i,d));hexes.append((i,hex_value))
        adjustments.append(dict(node=i,exact_original=c,binary_coefficient=d,
            coefficient_error=delta,rhs_correction=correction,interval=(lo,hi)))
    rounded,rhs_hex=_binary(rhs,upward=True)
    return dict(coefficients=coefficients,rhs=rounded,rule=canonical['rule'],
        binary64_coefficients_exact=True,coefficient_hex=hexes,rhs_hex=rhs_hex,
        exact_rhs_after_coefficient_compensation=rhs,rhs_rounding_allowance=rounded-rhs,
        coefficient_adjustments=adjustments)


def sources():
    files=(Path(__file__),ROOT/'risley_lattice/validated_arithmetic.py')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def certify(kind,out,a,b,bounds,*,bits=96):
    rows=relax(kind,out,a,b,bounds,bits=bits);indices=sorted({out,a,*(() if b==-1 else (b,))})
    inputs=dict(kind=kind,out=out,a=a,b=b,bits=bits,node_bounds=[(i,_iv(bounds,i)) for i in indices])
    trig=_trig_data(kind,a,bounds,bits) if kind in ('sin','cos','tan') else None
    return plain(dict(schema='exact_bounded_primitive_relaxation.v1',inputs=inputs,source_hashes=sources(),
        exact_rows=rows,binary_outer_rows=[binary_outer(row,bounds) for row in rows],
        trigonometric_justification=trig,unsupported_tangent_box=(kind=='tan' and trig is None),
        inequality='sum(coefficients[i]*node[i])<=rhs',only_outer_necessary_rows=True,
        infeasibility_proved=False,existence_proved=False))


def verify(kind,out,a,b,bounds,certificate,*,bits=96):
    try:return digest(certify(kind,out,a,b,bounds,bits=bits))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False
