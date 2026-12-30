"""Prior-derived direction and transfer bounds, without optical evaluation.

The overlay below applies to the existing rational ANGULAR OUTER graph with
its exact stored-binary native glass endpoints. Native18/25-degree constants
are a separate descriptor and are never applied to that larger outer graph.
Every original coordinate and constraint remains required.
"""
from fractions import Fraction as F

from .algebraic_graph import Polynomial as P, Constraint
from .reduced_transfer_graph import ReducedTransferGraph, build_reduced_transfer_graph


NUP=F(1801,1000)
OUTER_T_LOWER=(F(51,100),F(9,100),F(27,10000))
OUTER_U_ABS=(F(43,50),F(19919,20000),F(199999271,200000000))
OUTER_GLASS_SLOPE=(F(3,8),F(9,10),F(6,5))
GAIN_CAP=(F(11,8),F(2),F(2))
OUTER_SHIFT_CAP=tuple(a*b for a,b in zip(GAIN_CAP,OUTER_GLASS_SLOPE))
OUTER_SLOPE_CAP=(F(17,10),F(166,15),F(10000,27))
OUTER_OUTPUT_CAP=F(32216945,432)


def _exact(value):
    if isinstance(value,bool) or not isinstance(value,(int,F)):
        raise ValueError('Exact int/Fraction required')
    return F(value)


def _recognized_source(graph):
    """Bind every required polynomial, guard, variable and native prior.

    Additional constraints may strengthen the reference graph. Original
    equations/guards cannot be omitted or replaced. No operation evaluator
    or forward witness is called; the reference builder is purely symbolic.
    """
    if not isinstance(graph,ReducedTransferGraph):
        raise ValueError('Expected the full reduced-transfer graph')
    if type(graph.n_samples) is not int or graph.n_samples<1 or graph.dt!=F(1,20):
        raise ValueError('Unrecognized sample-time contract')
    reference=build_reduced_transfer_graph(graph.n_samples)
    if (graph.variable_names!=reference.variable_names or graph.physical_names!=reference.physical_names or
            graph.rational_bounds!=reference.rational_bounds or graph.priors!=reference.priors):
        raise ValueError('Source names, outer bounds or native priors changed')
    for original,current in ((reference.equalities,graph.equalities),(reference.inequalities,graph.inequalities)):
        by_label={}
        for c in current:
            by_label.setdefault(c.label,[]).append(c)
            for monomial,coefficient in c.polynomial.terms.items():
                _exact(coefficient)
                if any(type(j) is not int or not 0<=j<len(graph.variable_names) for j in monomial):
                    raise ValueError('Malformed polynomial coordinate')
        for expected in original:
            matches=by_label.get(expected.label,())
            if (len(matches)!=1 or matches[0].relation!=expected.relation or
                    matches[0].polynomial.terms!=expected.polynomial.terms):
                raise ValueError('Required source constraint changed: '+expected.label)
    return reference


def native_margin_descriptor():
    """Native18-degree wedge/25-degree beam theorem; not an outer-graph overlay."""
    glass_slope=(F(7,20),F(4,5),F(6,5))
    return dict(scope='native wedge <=18 degrees and beam-axis angle <=25 degrees',
        applies_to_rational_angular_outer_graph=False,requires_original_angular_priors=True,
        first_exit_root_lower=F(81,250),first_air_horizontal_abs=F(4,5),
        air_vertical_lower=(F(3,5),F(16,125),F(256,46875)),
        air_slope_abs=(F(4,3),F(31,4),F(46875,256)),
        glass_slope_abs=glass_slope,
        transfer_shift_abs=tuple(a*b for a,b in zip(GAIN_CAP,glass_slope)),
        output_abs=F(5920027,160),continuous_glass_upper_used=NUP,
        physical_parameters_fixed=0,added_transmission_margin=False,
        optical_record_evaluations=0,physical_state_evaluations=0)


def build_outer_margin_overlay(graph,bounds=None):
    """Return necessary quadratic cuts and tighter bounds for a complete cell.

    Supplied cell bounds must already enclose the caller's compatible points.
    The graph itself is unchanged. Original constraints/priors stay required;
    the returned cuts do not replace them. A nonempty result is unresolved.
    """
    try:
        reference=_recognized_source(graph)
        count=len(graph.variable_names)
        pairs=reference.rational_bounds if bounds is None else bounds
        pairs=[pairs[j] for j in range(count)] if isinstance(pairs,dict) else list(pairs)
        if len(pairs)!=count or any(len(pair)!=2 for pair in pairs):
            raise ValueError('One exact ordered pair per graph coordinate required')
        original=tuple(tuple(_exact(x) for x in pair) for pair in pairs)
        for j,(lo,hi) in enumerate(original):
            a,b=reference.rational_bounds[j]
            if not a<=lo<=hi<=b:
                raise ValueError('Cell leaves the declared source graph bounds')
        box=dict(enumerate(original))
        index={name:j for j,name in enumerate(graph.variable_names)}
        derived={}
        cuts=[]

        def cap(name,lo,hi):
            j=index[name]
            lo,hi=F(lo),F(hi)
            derived[j]=(lo,hi)
            before=box[j]
            box[j]=(max(before[0],lo),min(before[1],hi))

        def variable(name):
            return P.variable(index[name])

        for i in range(3):
            cap(f'kappa_{i}',F(69,100),NUP*NUP-1)
            cap(f'rho_{i}',F(69,100),F(10,9)*(NUP*NUP-1))
        for axis in range(2):
            cap(f'beam_norm_{axis}',1,F(28,25))
            cap(f'beam_X_{axis}',-F(4473,10000),F(4473,10000))
            for k in range(graph.n_samples):
                incoming=variable(f'beam_X_{axis}')
                for i in range(3):
                    prefix=f'prism_{axis}_{k}_{i}'
                    B,u,t=[variable(prefix+suffix) for suffix in ('_B','_u','_t')]
                    n=variable(f'n{i+1}')
                    cuts.append(Constraint(prefix+':prior_quadratic_forward',3*t+incoming*incoming-1,'ge'))
                    cuts.append(Constraint(prefix+':prior_forward_support',B*t+u*incoming-1,'ge'))
                    cuts.append(Constraint(prefix+':prior_root_forward',2*B*t-t*t+incoming*incoming-1,'ge'))
                    cuts.append(Constraint(prefix+':prior_index_forward',2*n*t-t*t+incoming*incoming-1,'ge'))
                    cap(prefix+'_Q',1,F(211,200))
                    cap(prefix+'_B',(F(61,50),F(97,100),F(167,200))[i],NUP)
                    cap(prefix+'_u',-OUTER_U_ABS[i],OUTER_U_ABS[i])
                    cap(prefix+'_t',OUTER_T_LOWER[i],1)
                    cap(prefix+'_C',F(711,2500),min(F(3,2),NUP-OUTER_T_LOWER[i]))
                    cap(prefix+'_D',F(83,100),F(19,10))
                    cap(prefix+'_E',F(213,1000) if i==0 else F(0),F(211,200))
                    cap(prefix+'_den',OUTER_T_LOWER[i]*F(83,100),F(19,10))
                    cap(prefix+'_Bg',-OUTER_SHIFT_CAP[i],OUTER_SHIFT_CAP[i])
                    cap(prefix+'_T',-OUTER_SLOPE_CAP[i],OUTER_SLOPE_CAP[i])
                    incoming=u
                prefix=f'output_{axis}_{k}'
                cap(prefix+'_H2',-F(453,160),F(453,160))
                cap(prefix+'_H',-F(129,16),F(129,16))
                cap(prefix+'_J2',-F(217,15),F(217,15))
                cap(prefix+'_J',-F(434,15),F(434,15))
                cap(prefix+'_y',-OUTER_OUTPUT_CAP,OUTER_OUTPUT_CAP)
        empty=next((j for j,(lo,hi) in box.items() if lo>hi),None)
        return dict(status='excluded' if empty is not None else 'ready',
            bounds=None if empty is not None else box,extra_constraints=tuple(cuts),
            original_bounds=original,derived_bounds=derived,
            empty_coordinate=empty,compatible_points_preserved=True,
            scope='existing rational angular outer graph; exact native stored-binary glass',
            native18_25_improvements_applied=False,added_transmission_margin=False,
            retained_physical_indices=tuple(range(18)),retained_coordinate_count=count,
            original_constraints_retained=True,source_graph_unchanged=True,
            nonempty_physical_existence_claimed=False,physical_parameters_fixed=0,
            optical_record_evaluations=0,physical_state_evaluations=0,
            full18_recovery_claimed=False)
    except (AttributeError,KeyError,TypeError,ValueError,IndexError) as error:
        return dict(status='unresolved',reason=str(error),bounds=None,extra_constraints=(),
            compatible_points_preserved=True,optical_record_evaluations=0,
            physical_state_evaluations=0,full18_recovery_claimed=False)
