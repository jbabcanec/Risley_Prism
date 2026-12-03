"""Conditional outer-cell localization from a sign-design anchor fiber.

Exact generic arithmetic only. This kernel never evaluates optics or certifies
the optical provenance of the supplied anchor residual/transport hypotheses.
"""
from collections.abc import Mapping
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json

SCHEMA='seven-degree-outer-profile-v12'
KEYS={'outer_box','inner_box','anchor_outer','anchor_inner','anchor_distance',
      'sign_margin','anchor_residual','allowance','outer_variation','source_tag'}


def _q(x):
    if isinstance(x,bool) or not isinstance(x,(int,F)):
        raise ValueError('exact integer or Fraction required')
    return F(x)


def _vector(x,n):
    if not isinstance(x,(tuple,list)) or len(x)!=n:raise ValueError('wrong vector dimension')
    return tuple(map(_q,x))


def _box(x,n):
    if not isinstance(x,(tuple,list)) or len(x)!=n:raise ValueError('wrong box dimension')
    out=tuple(_vector(pair,2) for pair in x)
    if any(lo>hi for lo,hi in out):raise ValueError('reversed interval')
    return out


def _plain(x):
    if type(x) is F:return ['rational',x.numerator,x.denominator]
    if type(x) is int:return ['integer',x]
    if type(x) is bool:return ['boolean',x]
    if x is None or type(x) is str:return x
    if isinstance(x,Mapping):
        if any(type(k) is not str for k in x):raise ValueError('string keys required')
        return {k:_plain(x[k]) for k in sorted(x)}
    if type(x) is tuple:return ['tuple',[_plain(v) for v in x]]
    if type(x) is list:return ['list',[_plain(v) for v in x]]
    raise ValueError('unsupported certificate value')


def _digest(x):
    return sha256(json.dumps(_plain(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _context(context):
    if not isinstance(context,Mapping) or set(context)!=KEYS:raise ValueError('wrong context keys')
    out=dict(outer_box=_box(context['outer_box'],13),inner_box=_box(context['inner_box'],5),
             anchor_outer=_vector(context['anchor_outer'],13),anchor_inner=_vector(context['anchor_inner'],5))
    for k in ('anchor_distance','sign_margin','anchor_residual','allowance','outer_variation'):
        out[k]=_q(context[k])
    if out['anchor_distance']<=0 or not 0<out['sign_margin']<=1:raise ValueError('positive distance and sign margin required')
    if any(out[k]<0 for k in ('anchor_residual','allowance','outer_variation')):raise ValueError('negative error bound')
    if any(not lo<=a<=hi for a,(lo,hi) in zip(out['anchor_inner'],out['inner_box'])):
        raise ValueError('inner anchor must lie in declared domain')
    if context['source_tag'] is not None and type(context['source_tag']) is not str:raise ValueError('source tag must be a string')
    out['source_tag']=context['source_tag']
    return out


def localize_profile_cell(context):
    """Return the exact v11 weighted ball and its coordinate hull.

    The five inner coordinates are (A1,A2,A3,pX,pY). The thirteen outer
    coordinates remain in their entire caller-owned box. Anchor hardware
    need not lie in that box. Actual-source hypotheses remain unverified.
    """
    c=_context(context)
    w=c['anchor_distance']*c['sign_margin']/50
    radius=F(8,3)*(c['anchor_residual']+c['allowance']+c['outer_variation'])
    radii=(radius/w,)*3+(radius,)*2
    box=tuple((max(lo,a-r),min(hi,a+r)) for (lo,hi),a,r in zip(c['inner_box'],c['anchor_inner'],radii))
    constraints=[]
    for wedge_signs in product((-1,1),repeat=3):
        for axis in (0,1):
            for source_sign in (-1,1):
                coeff=tuple(w*s for s in wedge_signs)+tuple(F(source_sign if axis==j else 0) for j in (0,1))
                rhs=radius+sum(q*a for q,a in zip(coeff,c['anchor_inner']))
                constraints.append((coeff,rhs))
    out=dict(schema=SCHEMA,kind='conditional_localization',context=c,
             context_sha256=_digest(c),weight=w,radius=radius,inner_box=box,
             halfspaces=tuple(constraints),outer_box=c['outer_box'],retained_coordinate_count=18,
             source_binding_verified=False,physical_existence_proved=False,
             outer_identifiability_proved=False)
    out['certificate_sha256']=_digest(out)
    return out


def verify_profile_cell(context,certificate):
    try:
        actual=localize_profile_cell(context)
        return certificate==actual and _digest(certificate)==_digest(actual)
    except (ValueError,TypeError,KeyError,OverflowError):return False


def linear_residual_gate(context,localization,coefficients,constant,*,model_error=0,row_allowance=None):
    """Bound a signed residual minorant on the localized coupled domain.

    Additional source premise: actual signed residual is at least
    constant+coefficients.inner-model_error throughout the entire outer
    cell and localized inner set. No inference of this premise is made.
    Only a strict positive margin returns conditional_exclusion.
    """
    if not verify_profile_cell(context,localization):raise ValueError('localization does not replay')
    c=_context(context);a=_vector(coefficients,5);constant=_q(constant);error=_q(model_error)
    allowance=c['allowance'] if row_allowance is None else _q(row_allowance)
    if error<0 or allowance<0:raise ValueError('negative error or allowance')
    weight=localization['weight'];radius=localization['radius']
    dual=max(max(abs(x)/weight for x in a[:3]),sum(abs(x) for x in a[3:]))
    anchor_value=constant+sum(x*y for x,y in zip(a,c['anchor_inner']))
    ball_lower=anchor_value-radius*dual
    box_lower=constant+sum(min(q*lo,q*hi) for q,(lo,hi) in zip(a,localization['inner_box']))
    lower=max(ball_lower,box_lower)-error
    out=dict(schema=SCHEMA,kind='conditional_linear_residual_gate',
             localization_sha256=localization['certificate_sha256'],
             coefficients=a,constant=constant,model_error=error,row_allowance=allowance,
             dual_norm=dual,weighted_ball_lower=ball_lower,coordinate_box_lower=box_lower,
             signed_residual_lower=lower,strict_margin=lower-allowance,
             status='conditional_exclusion' if lower>allowance else 'unresolved',
             source_binding_verified=False,physical_existence_proved=False,
             outer_identifiability_proved=False)
    out['certificate_sha256']=_digest(out)
    return out


def verify_linear_residual_gate(context,localization,coefficients,constant,certificate,*,model_error=0,row_allowance=None):
    try:
        actual=linear_residual_gate(context,localization,coefficients,constant,
                                   model_error=model_error,row_allowance=row_allowance)
        return certificate==actual and _digest(certificate)==_digest(actual)
    except (ValueError,TypeError,KeyError,OverflowError):return False
