"""Whole-domain signed-minorant consequence of the v11 anchor modulus.

This is NOT valid for a minorant certified only on an eta-localized set.
The actual optical provenance of every premise remains unverified here.
"""
from fractions import Fraction as F
from .seven_degree_outer_profile_v12_2026_09_27 import _context,_vector,_q,_digest


def global_minorant_profile_bound(context,coefficients,constant,*,model_error=0):
    """Bound the full residual infimum from a globally valid affine minorant.

    The caller must prove that the full maximum residual t satisfies
    t >= constant+coefficients.inner-model_error for EVERY point of the
    entire outer-cell x original-inner-domain product.
    """
    c=_context(context);a=_vector(coefficients,5);constant=_q(constant);error=_q(model_error)
    if error<0:raise ValueError('negative model error')
    w=c['anchor_distance']*c['sign_margin']/50
    dual=max(max(abs(q)/w for q in a[:3]),sum(abs(q) for q in a[3:]))
    k=F(8,3)*dual
    anchor=constant+sum(q*x for q,x in zip(a,c['anchor_inner']))
    numerator=anchor-error-k*(c['anchor_residual']+c['outer_variation'])
    denominator=1+k
    feedback=numerator/denominator
    original_box=constant-error+sum(min(q*lo,q*hi) for q,(lo,hi) in zip(a,c['inner_box']))
    lower=max(F(0),feedback,original_box)
    out=dict(schema='seven-degree-profile-feedback-v12',context=c,context_sha256=_digest(c),
             coefficients=a,constant=constant,model_error=error,weight=w,dual_norm=dual,
             feedback_numerator=numerator,feedback_denominator=denominator,
             feedback_lower=feedback,original_box_lower=original_box,profile_lower=lower,
             minorant_domain='entire_outer_cell_times_original_inner_domain',
             status='conditional_exclusion' if lower>c['allowance'] else 'unresolved',
             source_binding_verified=False,physical_existence_proved=False,
             outer_identifiability_proved=False)
    out['certificate_sha256']=_digest(out)
    return out


def verify_global_minorant_profile_bound(context,coefficients,constant,certificate,*,model_error=0):
    try:
        actual=global_minorant_profile_bound(context,coefficients,constant,model_error=model_error)
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,OverflowError):return False
