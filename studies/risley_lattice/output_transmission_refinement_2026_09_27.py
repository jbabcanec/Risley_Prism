"""Sharper global output/second-exit cut, preserving the earlier graph lift.

The theorem is proved in OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md.
No optical observation or state is evaluated. All arithmetic is rational.
"""
from copy import deepcopy
from fractions import Fraction as F

from .algebraic_graph import Polynomial as P, Constraint
from .output_transmission_margins_2026_09_27 import (
    _q, _recognized_cell, _fingerprint, build_output_margin_graph,
    exit_margins_from_amplitude as original_exit_margins_from_amplitude)

SECOND_THRESHOLD=F(165063,3125)
SECOND_COEFFICIENT=F(1024942546639,995400000)


def exit_margins_from_amplitude(radius):
    """Necessary root bounds under a justified ORIGINAL-frame |Y| upper cap."""
    result=original_exit_margins_from_amplitude(radius)
    radius=_q(radius)
    second=max(F(0),(SECOND_THRESHOLD-radius)/SECOND_COEFFICIENT)
    chi=F(200,211)*second
    result.update(second_E_lower=second,second_chi_lower=chi,
        second_chi_squared_lower=chi*chi,
        both_later_exit_roots_positive=radius<SECOND_THRESHOLD)
    return result


def refined_second_constraint(abs_output_index,second_root_index,*,label):
    """Kernel requires the source hypotheses; use the graph builder normally."""
    if (type(abs_output_index) is not int or type(second_root_index) is not int or
        min(abs_output_index,second_root_index)<0 or abs_output_index==second_root_index):
        raise ValueError('Distinct nonnegative variable indices required')
    return Constraint(label,P.variable(abs_output_index)+
        SECOND_COEFFICIENT*P.variable(second_root_index)-SECOND_THRESHOLD,'ge')


def build_refined_output_margin_graph(graph,bounds=None,*,ports,max_ports=400):
    """Preserve both old cuts and append one sharper second-root cut per port."""
    base=build_output_margin_graph(graph,bounds,ports=ports,max_ports=max_ports)
    if base['status']!='ready':return base
    try:
        extended=base['graph']
        labels={c.label for c in extended.equalities+extended.inequalities}
        for p in base['descriptors']:
            label=f"otm_refined_{p['axis']}_{p['sample']}:second_exit"
            if label in labels:raise ValueError('Refined output-margin namespace collision')
            labels.add(label)
            extended.inequalities.append(refined_second_constraint(
                p['abs_output'],p['second_E'],label=label))
        base.update(reason='refined_necessary_output_to_transmission_extension',
            extended_fingerprint=_fingerprint(extended),
            added_inequalities=4*len(base['ports']),
            refinement_threshold=SECOND_THRESHOLD,refinement_coefficient=SECOND_COEFFICIENT)
        return base
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        return dict(status='unresolved',reason=str(error),graph=None,
            optical_record_evaluations=0,physical_state_evaluations=0,
            optical_forward_calls=0,optical_contractor_visits=0,
            physical_existence_claimed=False)


def verify_refined_output_margin_graph(graph,bounds,certificate):
    try:
        if certificate['status']!='ready' or _fingerprint(graph)!=certificate['source_fingerprint']:return False
        cell=_recognized_cell(graph,bounds)
        if cell!=certificate['source_cell']:return False
        rebuilt=build_refined_output_margin_graph(graph,cell,
            ports=certificate['ports'],max_ports=len(certificate['ports']))
        fields=('source_fingerprint','source_cell','ports','extended_fingerprint','descriptors',
            'added_variables','added_equalities','added_inequalities','retained_physical_coordinates',
            'all_original_obligations_retained','added_margin_assumption','zero_wedges_retained',
            'critical_branches_retained_when_output_permits','refinement_threshold','refinement_coefficient',
            'optical_record_evaluations','physical_state_evaluations','optical_forward_calls',
            'optical_contractor_visits','physical_existence_claimed')
        return (rebuilt['status']=='ready' and all(certificate[key]==rebuilt[key] for key in fields) and
            _fingerprint(certificate['graph'])==rebuilt['extended_fingerprint'])
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def refined_output_margins_for_cell(graph,bounds,certificate):
    """Inherit absolute-value bounds only inside the entire original source cell."""
    try:
        if not verify_refined_output_margin_graph(graph,certificate['source_cell'],certificate):
            raise ValueError('Invalid refined extension')
        target=_recognized_cell(graph,bounds)
        if any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(target,certificate['source_cell'])):
            raise ValueError('Outside source cell')
        extended=deepcopy(certificate['graph']);extended.rational_bounds.update(dict(enumerate(target)))
        return dict(status='ready',graph=extended,physical_existence_claimed=False,
            physical_state_evaluations=0,optical_contractor_visits=0)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        return dict(status='unresolved',graph=None,reason=str(error),physical_existence_claimed=False)
