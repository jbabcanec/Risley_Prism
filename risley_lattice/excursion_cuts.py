"""Compile a proved scan-excursion exclusion into full-18 graph constraints.

The six linear constraints form a UNION of branches, never a conjunction.
The quadratic cut is a weaker necessary consequence usable without branching.
No inverse solver is run here.
"""
from fractions import Fraction as F
from .algebraic_graph import Constraint, Polynomial
from .reduced_transfer_graph import ReducedTransferGraph
from .scan_excursion import exclude_small_wedges, certified_radius_on_grid


def certified_excursion_cuts(graph, observations, eta, *, radius=None):
    """Return a verified quadratic cut and six alternative strict branches.

Only a ReducedTransferGraph built with the proved physical prior is supported.
No-exclusion returns None/empty constraints, never an infeasibility claim.
"""
    if not isinstance(graph, ReducedTransferGraph) or len(observations) != graph.n_samples:
        raise ValueError('Expected matching observations and a reduced transfer graph')
    needed = {9:(F(13,10),F(181,100)),10:(F(13,10),F(181,100)),
              11:(F(13,10),F(181,100)),12:(F(50),F(200)),13:(F(2),F(15)),
              14:(-F(1,2),F(1,2)),15:(-F(1,2),F(1,2)),16:(F(-5),F(5)),17:(F(-5),F(5))}
    for index,(lower,upper) in needed.items():
        lo,hi=graph.rational_bounds[index]
        if not lower <= lo <= hi <= upper:
            raise ValueError('Graph exceeds the proved excursion prior')
    if graph.physical_names[3:6] != ['a1','a2','a3']:
        raise ValueError('Unsupported transformed wedge coordinates')
    proof=(certified_radius_on_grid(observations,eta) if radius is None else
           exclude_small_wedges(observations,eta,radius))
    if not proof['excluded']:
        return dict(certificate=proof,quadratic_cut=None,alternative_branches=(),
                    branches_are_a_union=True)
    r=proof['radius']; variables=[Polynomial.variable(i) for i in (3,4,5)]
    cut=Constraint('excursion:necessary_wedge_energy',
                   sum((a*a for a in variables),Polynomial.constant(0))-r*r,'ge')
    branches=tuple(Constraint(f'excursion:prism_{i+1}:sign_{sign}',sign*a-r,'gt')
                   for i,a in enumerate(variables) for sign in (-1,1))
    return dict(certificate=proof,quadratic_cut=cut,alternative_branches=branches,
                branches_are_a_union=True,exact_energy_lower=r*r,
                quadratic_cut_is_weaker_than_disjunction=True)
