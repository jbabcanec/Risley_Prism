"""Global scan-coordinate/exit-root inequalities on the full optical prior.

No record or physical state is evaluated. Symbolic |Y| auxiliaries connect
the exact model outputs to the second and third transmitted exit roots.
The source binding accepts the original graph and constraint-preserving
extensions whose original coordinate bounds only became tighter.
"""
from copy import deepcopy
from fractions import Fraction as F

from .algebraic_graph import Polynomial as P, Constraint
from .reduced_transfer_graph import ReducedTransferGraph, build_reduced_transfer_graph
from .output_geometry_bridge_2026_09_27 import _fingerprint

GAIN=F(11,8)
SECOND_SOURCE_CAP=F(13039,320)
SECOND_SOURCE_ERROR=F(3585725,4032)
SECOND_COEFFICIENT=F(4063517,4032)
TERMINAL_POSITION_CAP=F(115521,512)
TERMINAL_ERROR=F(192535,512)
SECOND_THRESHOLD=F(45)
TERMINAL_THRESHOLD=F(150)


def _q(x):
    if isinstance(x,bool) or not isinstance(x,(int,F)):
        raise ValueError('Exact int/Fraction required')
    return F(x)


def exit_margins_from_amplitude(radius):
    """If a model coordinate obeys |Y|<=radius, its roots obey these bounds.

    Supplying a sound bound on the exact compatible model output is a caller
    obligation. No observations are accepted or evaluated by this function.
    The root E equals R*chi with R<=211/200 on the declared angular outer prior.
    Noninformative amplitudes give zero, never an exclusion or a prior change.
    """
    radius=_q(radius)
    if radius<0:raise ValueError('Nonnegative model-output amplitude required')
    second=max(F(0),(SECOND_THRESHOLD-radius)/SECOND_COEFFICIENT)
    third=max(F(0),(TERMINAL_THRESHOLD-radius)/(TERMINAL_THRESHOLD+3*radius+4*TERMINAL_ERROR))
    chi=tuple(F(200,211)*v for v in (second,third))
    return dict(model_output_abs_upper=radius,second_E_lower=second,third_E_lower=third,
        second_chi_lower=chi[0],third_chi_lower=chi[1],
        second_chi_squared_lower=chi[0]**2,third_chi_squared_lower=chi[1]**2,
        both_later_exit_roots_positive=radius<SECOND_THRESHOLD,
        physical_coordinates_fixed=0,physical_existence_claimed=False,
        observations_evaluated=0,physical_states_evaluated=0)


def margin_constraints(abs_output_index,second_root_index,third_root_index,*,label='output_margin'):
    """Algebraic kernel; the source hypotheses must be established separately."""
    indices=(abs_output_index,second_root_index,third_root_index)
    if len(set(indices))!=3 or any(type(j) is not int or j<0 for j in indices):
        raise ValueError('Three distinct nonnegative variable indices required')
    w,e2,e3=map(P.variable,indices)
    return (Constraint(label+':second_exit',w+SECOND_COEFFICIENT*e2-SECOND_THRESHOLD,'ge'),
        Constraint(label+':third_exit',(TERMINAL_THRESHOLD+4*TERMINAL_ERROR)*e3+3*w*e3+w-TERMINAL_THRESHOLD,'ge'))


def _recognized_cell(graph,bounds):
    if not isinstance(graph,ReducedTransferGraph) or type(graph.n_samples) is not int or graph.n_samples<1:
        raise ValueError('Full reduced optical graph required')
    reference=build_reduced_transfer_graph(graph.n_samples)
    n=len(reference.variable_names);count=len(graph.variable_names)
    if (graph.variable_names[:n]!=reference.variable_names or len(set(graph.variable_names))!=count or
        graph.physical_names!=reference.physical_names or graph.priors!=reference.priors or
        graph.dt!=reference.dt or graph.output_indices!=reference.output_indices or
        set(graph.rational_bounds)!=set(range(count))):
        raise ValueError('Native source names/priors/sampling/output metadata changed')
    rows=tuple(graph.equalities)+tuple(graph.inequalities)
    by_label={c.label:c for c in rows}
    if len(by_label)!=len(rows):raise ValueError('Unique constraint labels required')
    for c in rows:
        for monomial,coefficient in c.polynomial.terms.items():
            _q(coefficient)
            if any(type(j) is not int or not 0<=j<count for j in monomial):
                raise ValueError('Invalid source coordinate')
    for c in tuple(reference.equalities)+tuple(reference.inequalities):
        actual=by_label.get(c.label)
        if actual is None or actual.relation!=c.relation or actual.polynomial.terms!=c.polynomial.terms:
            raise ValueError('Required optical source obligation changed: '+c.label)
    for j,(lo,hi) in graph.rational_bounds.items():
        lo,hi=_q(lo),_q(hi)
        if lo>hi:raise ValueError('Ordered graph bounds required')
        if j<n and not reference.rational_bounds[j][0]<=lo<=hi<=reference.rational_bounds[j][1]:
            raise ValueError('Original optical coordinate bound broadened')
    values=graph.rational_bounds if bounds is None else bounds
    if len(values)!=count:raise ValueError('One interval per source coordinate required')
    cell=tuple(tuple(_q(v) for v in values[j]) for j in range(count))
    if any(len(pair)!=2 or not graph.rational_bounds[j][0]<=pair[0]<=pair[1]<=graph.rational_bounds[j][1]
           for j,pair in enumerate(cell)):
        raise ValueError('Cell leaves the complete source graph bounds')
    return cell


def build_output_margin_graph(graph,bounds=None,*,ports,max_ports=400):
    """Add |Y| and two global root inequalities per selected (axis,sample)."""
    meta=dict(optical_record_evaluations=0,physical_state_evaluations=0,
        optical_forward_calls=0,optical_contractor_visits=0,physical_existence_claimed=False)
    try:
        if type(max_ports) is not int or max_ports<0:raise ValueError('Nonnegative port cap required')
        before=_fingerprint(graph);cell=_recognized_cell(graph,bounds)
        ports=tuple(tuple(p) for p in ports)
        if not ports or len(set(ports))!=len(ports) or any(len(p)!=2 or any(type(j) is not int for j in p)
            or p[0] not in (0,1) or not 0<=p[1]<graph.n_samples for p in ports):
            raise ValueError('Distinct axis/sample ports required')
        if len(ports)>max_ports:return dict(meta,status='unresolved',reason='port_cap',graph=None)
        extended=deepcopy(graph);extended.rational_bounds=dict(enumerate(cell))
        index={name:j for j,name in enumerate(graph.variable_names)}
        descriptors=[]
        for axis,k in ports:
            yi=graph.output_indices[k][axis];Y=P.variable(yi)
            e2=index[f'prism_{axis}_{k}_1_E'];e3=index[f'prism_{axis}_{k}_2_E']
            lo,hi=cell[yi];abslo=F(0) if lo<=0<=hi else min(abs(lo),abs(hi))
            name=f'otm_{axis}_{k}_abs_output'
            if name in index:raise ValueError('Output-margin namespace collision')
            w=extended._assign_bounded(name,Y*Y,(abslo,max(abs(lo),abs(hi))),root=True)
            wi=extended._index(w)
            extended.inequalities.extend(margin_constraints(wi,e2,e3,label=f'otm_{axis}_{k}'))
            descriptors.append(dict(axis=axis,sample=k,output=yi,abs_output=wi,second_E=e2,third_E=e3))
        rows=tuple(extended.equalities)+tuple(extended.inequalities)
        if len({c.label for c in rows})!=len(rows):raise ValueError('Derived namespace collision')
        if _fingerprint(graph)!=before:raise ValueError('Source graph changed')
        return dict(meta,status='ready',reason='necessary_output_to_transmission_extension',graph=extended,
            source_fingerprint=before,source_cell=cell,ports=ports,
            extended_fingerprint=_fingerprint(extended),descriptors=tuple(descriptors),
            added_variables=len(ports),added_equalities=len(ports),added_inequalities=3*len(ports),
            retained_physical_coordinates=18,all_original_obligations_retained=True,
            added_margin_assumption=False,zero_wedges_retained=True,
            critical_branches_retained_when_output_permits=True)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        return dict(meta,status='unresolved',reason=str(error),graph=None)


def verify_output_margin_graph(graph,bounds,certificate):
    try:
        if certificate['status']!='ready' or _fingerprint(graph)!=certificate['source_fingerprint']:return False
        cell=_recognized_cell(graph,bounds)
        if cell!=certificate['source_cell']:return False
        rebuilt=build_output_margin_graph(graph,cell,ports=certificate['ports'],max_ports=len(certificate['ports']))
        return (rebuilt['status']=='ready' and rebuilt['extended_fingerprint']==certificate['extended_fingerprint'] and
            _fingerprint(certificate['graph'])==rebuilt['extended_fingerprint'])
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def output_margins_for_cell(graph,bounds,certificate):
    """Inherit only within the complete source cell; |Y| bounds are local."""
    try:
        if not verify_output_margin_graph(graph,certificate['source_cell'],certificate):raise ValueError('Invalid extension')
        target=_recognized_cell(graph,bounds)
        if any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(target,certificate['source_cell'])):
            raise ValueError('Outside source cell')
        extended=deepcopy(certificate['graph']);extended.rational_bounds.update(dict(enumerate(target)))
        return dict(status='ready',graph=extended,physical_existence_claimed=False,
                    physical_state_evaluations=0,optical_contractor_visits=0)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        return dict(status='unresolved',graph=None,reason=str(error),physical_existence_claimed=False)
