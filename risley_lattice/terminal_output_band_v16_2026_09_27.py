"""Exact scalar terminal band constants and center-free rotor necessities.

No observation, optical inverse, root isolation or forward map is evaluated.
Generic rectangle provenance is an explicit external obligation.
"""
from fractions import Fraction as F
from itertools import combinations

from .partial_generator_catalog_v14_2026_09_27 import _q,_digest
from .algebraic_graph import Polynomial as P,Constraint

CONTACT_RATIO=F(3,11)
SLOPE_CAPS={'native18':F(1,3),'terminal15':F(27,100)}


def _pair(value):
    if type(value) not in (tuple,list) or len(value)!=2:raise ValueError('Exact interval pair required')
    lo,hi=map(_q,value)
    if lo>hi:raise ValueError('Reversed interval')
    return lo,hi


def terminal_band_constants(distance_interval,output_interval,*,terminal_cap='native18'):
    """Conditional empty-or-interval inverse bound, without a center root.

    The intervals must enclose the actual candidate distance/output band.
    This routine supplies arithmetic only, not those optical premises.
    """
    d=_pair(distance_interval);y=_pair(output_interval)
    if d[0]<=0 or terminal_cap not in SLOPE_CAPS:raise ValueError('Positive distance and recognized terminal prior required')
    M=SLOPE_CAPS[terminal_cap];r=CONTACT_RATIO;W=max(abs(y[0]),abs(y[1]))
    derivative=F(3,10)*((1-M*r)*d[0]-(M+r)*W)
    result=dict(schema='terminal-output-band-v16',distance_interval=d,output_interval=y,
        terminal_cap=terminal_cap,projected_slope_cap=M,contact_ratio_upper=r,
        output_to_distance_band=(1-M*r)/(M+r),effective_sine_derivative_lower=derivative,
        status='conditional_inverse_interval' if derivative>0 else 'unresolved',
        compatible_sine_diameter_upper=(y[1]-y[0])/derivative if derivative>0 else None,
        diameter_is_per_fixed_upstream_fiber=True,whole_upstream_union_diameter_proved=False,
        quartic_L_lower=F(8,11)*(d[0]-M*W) if derivative>0 else None,
        center_root_required=False,root_existence_proved=False,
        source_binding_verified=False,all15_other_coordinates_retained=True,
        physical_existence_proved=False)
    result['certificate_sha256']=_digest(result)
    return result


def verify_terminal_band_constants(distance_interval,output_interval,certificate,**kwargs):
    try:
        expected=terminal_band_constants(distance_interval,output_interval,**kwargs)
        return certificate==expected and _digest(certificate)==_digest(expected)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def _defect_polynomials(ports,i,j):
    xi,yi=map(P.variable,ports[i]);xn,yn=map(P.variable,ports[i+1])
    xj,yj=map(P.variable,ports[j]);xm,ym=map(P.variable,ports[j+1])
    return (xn*xj-yn*yj-xi*xm+yi*ym,
            xn*yj+yn*xj-xi*ym-yi*xm)


def _multiply(a,b):
    products=(a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1])
    return min(products),max(products)


def _range(polynomial,box):
    lo=hi=F(0)
    for monomial,coefficient in polynomial.terms.items():
        term=(F(1),F(1))
        for index in set(monomial):
            exponent=monomial.count(index);a,b=box[index]
            if exponent%2:power=(a**exponent,b**exponent)
            else:power=(F(0) if a<=0<=b else min(a**exponent,b**exponent),max(a**exponent,b**exponent))
            term=_multiply(term,power)
        a,b=term[0]*coefficient,term[1]*coefficient
        lo+=min(a,b);hi+=max(a,b)
    return lo,hi


def recurrence_rectangle_gate(rectangles,*,pairs=None,max_pairs=1000):
    """Necessary single-rotor test for any whole-cell enclosing rectangles.

    Exact rotor recurrence implies z_(i+1)z_j-z_i z_(j+1)=0. A strict
    rectangle contradiction eliminates every rotor speed at once. No
    division by amplitude, assumed center inverse or feasible verdict occurs.
    """
    rects=tuple(tuple(_pair(v) for v in row) for row in rectangles)
    if len(rects)<3 or any(len(row)!=2 for row in rects):raise ValueError('At least three complex rectangles required')
    if type(max_pairs) is not int or max_pairs<0:raise ValueError('Nonnegative pair budget required')
    selected=tuple(combinations(range(len(rects)-1),2)) if pairs is None else tuple(tuple(pair) for pair in pairs)
    if len(set(selected))!=len(selected) or any(len(pair)!=2 or any(type(v) is not int for v in pair) or not 0<=pair[0]<pair[1]<len(rects)-1 for pair in selected):raise ValueError('Distinct ordered adjacent-pair indices required')
    box=tuple(value for row in rects for value in row);ports=tuple((2*k,2*k+1) for k in range(len(rects)))
    rows=[];excluded=False
    for i,j in selected[:max_pairs]:
        polynomials=_defect_polynomials(ports,i,j);ranges=tuple(_range(p,box) for p in polynomials)
        contradiction=any(lo>0 or hi<0 for lo,hi in ranges)
        rows.append(dict(pair=(i,j),real_interval=ranges[0],imaginary_interval=ranges[1],strict_contradiction=contradiction))
        excluded=excluded or contradiction
    result=dict(schema='terminal-rotor-rectangle-v16',rectangles=rects,pairs=selected,max_pairs=max_pairs,
        checks=tuple(rows),status='conditional_exclusion' if excluded else 'unresolved',
        unprocessed_pair_count=max(0,len(selected)-max_pairs),
        all_speed_phase_values_tested_by_necessary_identity=True,zero_amplitude_retained=True,
        native_speed_phase_membership_proved=False,source_binding_verified=False,
        rectangle_provenance_verified=False,center_root_required=False,physical_existence_proved=False)
    result['certificate_sha256']=_digest(result)
    return result


def verify_recurrence_rectangle_gate(rectangles,certificate,**kwargs):
    try:
        expected=recurrence_rectangle_gate(rectangles,**kwargs)
        return certificate==expected and _digest(certificate)==_digest(expected)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def compile_terminal_recurrence_constraints(graph,*,pairs=None,max_pairs=1000):
    """Source-only quadratic consequences of the actual last rotor identities.

    This does not bind any implicit optical inverse or data-derived rectangle.
    The full original source and all native constraints remain obligations.
    """
    from .reduced_rotor_ports import reduced_graph_rotor_problem
    from .output_geometry_bridge_2026_09_27 import _fingerprint
    source=_fingerprint(graph)
    port=reduced_graph_rotor_problem(graph,graph.rational_bounds,prism_index=2)
    out=dict(schema='terminal-rotor-source-v16',status='unresolved',reason=None,
        source_fingerprint=source,constraints=(),all18_coordinates_retained=True,
        physical_order_preserved=True,source_constraints_replaced=False,
        implicit_inverse_rectangles_verified=False,physical_existence_proved=False)
    if port['status']!='ready':out['reason']=port['reason'];return out
    count=graph.n_samples
    if type(max_pairs) is not int or max_pairs<0:raise ValueError('Nonnegative pair budget required')
    selected=tuple((i,i+1) for i in range(max(0,count-2))) if pairs is None else tuple(tuple(v) for v in pairs)
    if len(set(selected))!=len(selected) or any(len(v)!=2 or any(type(i) is not int for i in v) or not 0<=v[0]<v[1]<count-1 for v in selected):raise ValueError('Distinct valid adjacent-pair indices required')
    if len(selected)>max_pairs:out['reason']='pair cap; no source constraints emitted';return out
    rows=[]
    for i,j in selected:
        real,imag=_defect_polynomials(port['port_indices'],i,j)
        rows.extend((Constraint(f'v16:terminal_hankel:{i}:{j}:real',real,'eq'),Constraint(f'v16:terminal_hankel:{i}:{j}:imag',imag,'eq')))
    if _fingerprint(graph)!=source:out['reason']='source changed during symbolic compilation';return out
    out.update(status='ready',pairs=selected,max_pairs=max_pairs,constraints=tuple(rows),
        source_variable_names=tuple(graph.variable_names),terminal_port_indices=port['port_indices'],
        source_rotor_identities=port['verified_rotor_identities'],
        representation='homogeneous tangent normals; common sine scale cancels',
        original_native_phase_speed_constraints_required=True,
        time_step=graph.dt,zero_wedge_branch_preserved=True)
    return out


def verify_terminal_recurrence_constraints(graph,certificate,*,pairs=None,max_pairs=1000):
    try:
        actual=compile_terminal_recurrence_constraints(graph,pairs=pairs,max_pairs=max_pairs)
        def plain(value):
            result=dict(value)
            result['constraints']=tuple(dict(label=c.label,relation=c.relation,polynomial=c.polynomial.export()) for c in value['constraints'])
            return result
        a,b=plain(actual),plain(certificate)
        return actual['status']=='ready' and a==b and _digest(a)==_digest(b)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
