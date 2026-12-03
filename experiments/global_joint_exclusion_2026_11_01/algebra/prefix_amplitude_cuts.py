"""Ordered native amplitude cuts retaining negative prism increments.

Let r_i=sigma*s_i, p_i=max(r_i,0), m_i=min(r_i,0),
h_i=sqrt(ng_i²-1), l_i=ng_i-1. Since l_i<=Delta_i<=h_i,
r_i*Delta_i<=h_i*p_i+l_i*m_i. Therefore each actual reflected prefix
horizontal ray is at most B_j=sigma*sin(beta)+sum_(i<=j)(h_i*p_i+l_i*m_i).
Use Z=max(B_0,B_1,B_2,B_3). The old affine output U(z) applies whenever
Z<=z. The actual-record threshold certificates thus imply Z>threshold.

This preserves physical prism order and improves the old all-positive sum:
old_Z-B_j=sum_(i>j)h_i*p_i-sum_(i<=j)l_i*m_i>=0 for every j.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
from rotor_amplitude_cuts import (HERE,ROOT,derive as positive_derive,
    verify as positive_verify,plain,digest,q,DyadicContext)

def derive(record):
    base=positive_derive(record)
    sources=dict(base['source_hashes'])
    sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(format='ordered_native_signed_prefix_amplitude_v1',model='independent_axis',clock='ideal_k_over_20',
        canonical_record_sha256=digest(record),exact_eta=base['exact_eta'],n_samples=base['n_samples'],
        source_hashes=sources,positive_only_certificate_binding=digest(base),
        original_prior=base['original_prior'],ports=base['ports'],one_seventh_ports=base['one_seventh_ports'],
        physical_prism_order=(0,1,2),prefix_count=4,
        increment_upper='sqrt(ng_i^2-1)*max(sign*s_i,0)+(ng_i-1)*min(sign*s_i,0)',
        initial_prefix='sign*sin(beta_axis)',Z='max(B0,B1,B2,B3)',
        positive_part='(s+abs(s))/2',negative_part='(s-abs(s))/2',max_formula='(a+b+abs(a-b))/2',
        strict_necessary_relation='Z>port.threshold',closed_outer_relation='Z>=port.threshold',
        all18_native_parameters_free=True,no_extra_decision_variables=True,
        signed_and_zero_wedges_retained=True,prism_permutations_not_identified=True,
        candidate_read=False,truth_read=False,global_recovery_proved=False)

def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False

def select_ports(record,certificate,indices):
    if not verify(record,certificate):raise ValueError('Prefix record/source/certificate mismatch')
    indices=tuple(indices)
    if len(set(indices))!=len(indices) or any(type(k) is not int or not 0<=k<record['n_samples'] for k in indices):raise ValueError('Bad sample selection')
    return tuple(dict(p) for p in certificate['ports'] if p['sample'] in set(indices))

def candidate_cut_intervals(theta,certificate,bits=96):
    theta=tuple(map(q,theta));ctx=DyadicContext(bits);I=ctx.interval
    if len(theta)!=18 or any(not q(lo)<=v<=q(hi) for v,(lo,hi) in zip(theta,certificate['original_prior'])):raise ValueError('Native candidate outside prior')
    wedge=[ctx.sincos_turns(theta[3+i]/360)[0] for i in range(3)]
    beam=[ctx.sincos_turns(theta[14+a]/360)[0] for a in range(2)]
    high=[I(theta[9+i]**2-1).sqrt() for i in range(3)];low=[I(theta[9+i]-1) for i in range(3)]
    rows=[]
    for port in certificate['ports']:
        k,axis,sign=port['sample'],port['axis'],port['sign']
        prefix=sign*beam[axis];prefixes=[prefix];old=prefix
        for i in range(3):
            sn,cs=ctx.sincos_turns(theta[i]*F(k,20)+theta[6+i]/360)
            r=sign*wedge[i]*(cs if axis==0 else sn)
            positive=I(max(F(0),r.lower),max(F(0),r.upper))
            negative=I(min(F(0),r.lower),min(F(0),r.upper))
            old+=high[i]*positive
            prefix+=high[i]*positive+low[i]*negative;prefixes.append(prefix)
        lo=max(v.lower for v in prefixes);hi=max(v.upper for v in prefixes)
        rows.append(dict(sample=k,axis=axis,sign=sign,threshold=q(port['threshold']),
            prefix_intervals=tuple((v.lower,v.upper) for v in prefixes),Z_interval=(lo,hi),
            previous_positive_only_interval=(old.lower,old.upper),
            strict_retention_proved=lo>q(port['threshold']),
            certified_point_bound_improvement=max(F(0),old.lower-hi)))
    return tuple(rows)
