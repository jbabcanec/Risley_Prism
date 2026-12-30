"""Static QF_NRA adapter for the frozen exact optical graph.

The exporter below copies exact_smt_graph.export_smt, omitting only the
unused nested-let quantified body. All emitted declarations, definitions,
assertions, SMT text, optical guards and original metadata remain identical.
The original scientific source is untouched and its executed helpers pinned.
No monkeypatching or runtime source rewriting is used.
"""
from collections import Counter
from fractions import Fraction as F
import hashlib
from pathlib import Path

from . import exact_smt_graph as optical
from .exact_smt_graph import PHYSICAL_NAMES, SMTGraph, exact, complex_multiply, complex_power, _prior_constraints

ROOT=Path(__file__).resolve().parents[1]
HELPER_PINS={
    'risley_lattice/exact_smt_graph.py': '8dc49da4319524bca7f94097e69b4fc53e7ac9b65d9fe456c18ba6128b1b4930',
    'risley_lattice/exact_prior.py': '6ac43d580fb9058d4d777f12ed2c7e625b1699b0e0feb821256aff0c5b007be8',
}


def _check_helpers():
    if Path(optical.__file__).resolve()!=ROOT/'risley_lattice/exact_smt_graph.py':
        raise ValueError('Frozen optical helper imported from a different path')
    for name, expected in HELPER_PINS.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Changed frozen optical helper: '+name)


def _export_smt(indices, *, observations=None, eta=None, include_check_sat=True, prefix=''):
    """Return SMT-LIB text and exact metadata, without invoking a backend.

    indices are distinct nonnegative integers on the fixed grid t=k/20.
    observations is None (free y_x_k,y_y_k symbols) or an exact mapping
    k -> (int/Fraction,int/Fraction). eta=None is a free nonnegative symbol;
    otherwise it is a supplied exact nonnegative constant. No physical
    calibration values are accepted: all eighteen coordinates remain unknown.
    """
    indices=tuple(indices)
    if not indices or any(isinstance(k,bool) or not isinstance(k,int) or k<0 for k in indices) or len(set(indices))!=len(indices):
        raise ValueError('Distinct nonnegative integer sample indices required')
    if observations is not None:
        if set(observations)!=set(indices):raise ValueError('Observation indices must match exactly')
        observations={k:tuple(exact(value) for value in observations[k]) for k in indices}
        if any(len(pair)!=2 for pair in observations.values()):raise ValueError('Each sample needs two coordinates')
    if eta is not None:
        eta=exact(eta)
        if eta<0:raise ValueError('Negative allowance')
    g=SMTGraph(prefix)
    physical={name:g.declare(name,'physical_unknown') for name in PHYSICAL_NAMES}
    prior=_prior_constraints(g)
    allowance=g.declare('eta','free_observation_allowance') if eta is None else g.constant(eta)
    g.constrain('>=',allowance,g.constant(0),'allowance_nonnegative')
    records=[]
    for k in indices:
        rotors=[];denominators=[]
        for prism in range(1,4):
            a,p,h=[physical[f'{kind}{prism}'] for kind in ('a','p','h')]
            re,im=complex_multiply(g,complex_power(g,(g.constant(1),p),2),
                                   complex_power(g,(g.constant(1),h),2*k))
            denominator=g.mul(g.add(g.constant(1),g.mul(p,p)),
                              g.power(g.add(g.constant(1),g.mul(h,h)),k))
            u=g.declare(f'u_{prism}_{k}','sample_rotor_coordinate')
            w=g.declare(f'w_{prism}_{k}','sample_rotor_coordinate')
            g.constrain('=',g.mul(u,denominator),g.mul(a,re),u+':rotor')
            g.constrain('=',g.mul(w,denominator),g.mul(a,im),w+':rotor')
            g.constrain('>',denominator,g.constant(0),f'rotor_denominator_{prism}_{k}')
            rotors.append((u,w));denominators.append(denominator)
        output_symbols=[];axis_records=[]
        for axis in ('x','y'):
            X=physical[f'b_{axis}'];H=g.add(g.constant(1),g.mul(X,X))
            position=g.add(physical[f'source_{axis}'],g.mul(g.constant(6),X))
            observation=(g.declare(f'y_{axis}_{k}','free_observation_coordinate') if observations is None
                         else g.constant(observations[k][0 if axis=='x' else 1]))
            positions=[];roots=[]
            for j in range(3):
                prism_prefix=f'{axis}_{k}_{j+1}'
                V,W=rotors[j] if axis=='x' else tuple(reversed(rotors[j]))
                n=physical[f'n{j+1}'];r=g.add(g.constant(1),g.mul(V,V),g.mul(W,W))
                Q=g.positive_root(g.add(g.constant(1),g.mul(W,W)),'Q_'+prism_prefix)
                B=g.positive_root(g.sub(g.mul(n,n,H),g.mul(X,X)),'B_'+prism_prefix)
                A=g.add(g.mul(Q,X),g.mul(V,B))
                E=g.positive_root(g.sub(g.mul(r,H),g.mul(A,A)),'E_'+prism_prefix)
                Xnext=g.sub(g.mul(Q,A),g.mul(V,E));Znext=g.add(g.mul(V,A),g.mul(Q,E))
                D=g.sub(g.mul(Q,B),g.mul(V,X))
                g.constrain('>',Znext,g.constant(0),prism_prefix+':forward')
                g.constrain('!=',D,g.constant(0),prism_prefix+':intersection')
                next_position=g.declare('P_'+prism_prefix,'sample_local_position')
                gap=physical['d_W' if j==2 else 'gap']
                rhs=g.add(g.mul(r,E,g.add(g.mul(B,position),g.mul(g.constant(3),X))),
                          g.mul(gap,Xnext,D))
                g.constrain('=',g.mul(Znext,D,next_position),rhs,prism_prefix+':local_transfer')
                position=next_position;X=Xnext;H=g.mul(r,r,H)
                positions.append(position);roots.extend((Q,B,E))
            g.constrain('>=',position,g.sub(observation,allowance),f'{axis}_{k}:observation_lower')
            g.constrain('<=',position,g.add(observation,allowance),f'{axis}_{k}:observation_upper')
            output_symbols.append(position)
            axis_records.append(dict(axis=axis,local_positions=positions,positive_roots=roots,
                                     output_symbol=position,observation_expression=observation))
        records.append(dict(index=k,rotor_coordinates=rotors,rotor_denominators=denominators,
                            axes=axis_records,outputs=output_symbols))
    if include_check_sat:g.lines.append('(check-sat)')
    text='\n'.join(g.lines)+'\n'
    roles=Counter(g.declarations.values())
    source_names=['risley_lattice/exact_smt_graph.py','risley_lattice/exact_prior.py',
                  'risley_lattice/exact_optical_axis.py','paper/EXPLICIT_OPTICAL_RELATION.md']
    root=Path(__file__).resolve().parents[1]
    metadata=dict(format='exact-optical-qf-nra-graph-v1',physical_unknowns=list(physical.values()),
                  physical_symbol_mapping=physical,instance_prefix=prefix,
                  exact_uniform_dt=[1,20],sample_indices=list(indices),coordinate_prior=prior,
                  declarations=g.declarations,records=records,constraints=g.constraints,
                  definitions=g.definitions,
                  statistics=dict(physical_unknowns=18,declared_real_symbols=len(g.declarations),
                                  declaration_roles=dict(roles),named_polynomial_definitions=len(g.definitions),
                                  assertions=len(g.constraints),max_assertion_degree_after_define_fun_inlining=max(
                                      entry['degree_upper_after_inlining'] for entry in g.constraints),
                                  max_optical_assertion_degree_after_inlining=max(entry['degree_upper_after_inlining']
                                      for entry in g.constraints if any(token in entry['label'] for token in
                                                                     (':square',':local_transfer',':forward',':intersection'))),
                                  smtlib_bytes=len(text.encode('utf-8'))),
                  auxiliary_uniqueness='The four cap roots are isolated; positive rotor denominators fix U/W; sequential positive roots fix the transmitted trace; nonzero Z*D fixes each local position.',
                  auxiliaries_eliminated=False,strict_physical_branch=True,
                  observations_are_symbolic=observations is None,allowance_is_symbolic=eta is None,
                  source_hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in source_names},
                  smtlib_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  backend_invocations=0,optical_model_evaluations=0,inverse_solver_calls=0,archive_records_read=0,
                  scope='Exact compatibility graph only; no backend decision, projected uniqueness, native accuracy certificate, or complete inverse selector.')
    assertions=[entry['smt_expression'] for entry in g.constraints]
    # The QF_NRA consumer never uses the quantified nested-let body.
    body=None
    auxiliary_roles={'sample_rotor_coordinate','positive_optical_root','sample_local_position'}
    auxiliary=[name for name,role in g.declarations.items() if role in auxiliary_roles]
    shared=[name for name,role in g.declarations.items() if role not in auxiliary_roles|{'physical_unknown'}]
    return dict(smt2=text,metadata=metadata,preamble=['(set-logic QF_NRA)','(set-option :produce-models true)'],
                declarations=[f'(declare-fun {name} () Real)' for name in g.declarations],
                definitions=[f'(define-fun {row["name"]} () Real {row["smt_body"]})' for row in g.definitions],
                assertions=[f'(assert {expression})' for expression in assertions],
                assertion_expressions=assertions,physical_variables=list(physical.values()),
                auxiliary_variables=auxiliary,shared_variables=shared,
                quantified_instance_variables=list(physical.values())+auxiliary,
                body_with_local_definitions=body)


def export_graph(indices, prefix='', *, observations=None, eta=None):
    """Byte-equivalent QF_NRA parts without constructing an unused quantified body."""
    _check_helpers()
    result=_export_smt(indices, observations=observations, eta=eta,
                       include_check_sat=False, prefix=prefix)
    result['construction_metadata']=dict(
        adapter='static_qfnra_export_without_quantified_body',
        quantified_body_constructed=False, quantified_body_unavailable=True,
        mathematical_constraints_changed=False, frozen_helpers_checked=True,
        frozen_helper_hashes=dict(HELPER_PINS),
        adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return result
