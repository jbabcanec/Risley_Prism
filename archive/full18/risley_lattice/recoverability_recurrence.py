"""Exact recurrence and root-sharing optical graph, independent of the legacy exporter.

Every physical coordinate retains the original prior. For the ideal k/20
clock, a shared one-step rational rotation generates all required rotors.
The derived invariant U_k^2+W_k^2=a^2 hoists 1+a^2 out of every optical trace.
Repeated identical strictly positive roots are represented by one variable.
Sparse records create only intermediate rotor states, never unobserved
optical or data constraints. This is an equivalent existential graph, not a
relaxation or a recovery result. No candidate or synthetic truth is read.
"""
from collections import Counter
from fractions import Fraction as F
import hashlib
from pathlib import Path

from . import exact_smt_graph as optical
from .exact_smt_graph import PHYSICAL_NAMES, SMTGraph, exact, _prior_constraints
# Only exact sparse polynomial arithmetic is reused; that module's separate
# historical prior/model constructors are never called.
from .algebraic_graph import Polynomial as P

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


class RecurrenceGraph(SMTGraph):
    """Share positive roots only when their radicands are syntactically identical."""
    def __init__(self, prefix=''):
        super().__init__(prefix)
        self.root_cache={}; self.root_reuses=[]

    def positive_root(self, radicand, name):
        if radicand in self.root_cache:
            root=self.root_cache[radicand]
            self.root_reuses.append(dict(requested_name=self.prefix+name,
                shared_root=root, radicand=radicand, reason='unique strictly positive root'))
            return root
        root=super().positive_root(radicand,name)
        self.root_cache[radicand]=root
        return root


def identities():
    """Exact polynomial remainders for the base, step, norm and root claims."""
    h,p,a,c,s,u,w,un,wn,D,re,im,x,z=[P.variable(j) for j in range(14)]
    q=1+h*h; hc=1-h*h; hs=2*h
    qp=1+p*p; pc=1-p*p; ps=2*p
    nr=c*u-s*w; ni=s*u+c*w
    checks={
        'rotation_numerator_norm': hc*hc+hs*hs-q*q,
        'phase_numerator_norm': pc*pc+ps*ps-qp*qp,
        'normalized_rotation_norm': q*q*(c*c+s*s-1)-((q*c-hc)*(q*c+hc)+(q*s-hs)*(q*s+hs)),
        'anchor_norm': qp*qp*(u*u+w*w-a*a)-((qp*u-a*pc)*(qp*u+a*pc)+(qp*w-a*ps)*(qp*w+a*ps)),
        'step_norm': nr*nr+ni*ni-(u*u+w*w)-(c*c+s*s-1)*(u*u+w*w),
        'real_step_denominator': q*un-hc*u+hs*w-(q*(un-nr)+u*(q*c-hc)-w*(q*s-hs)),
        'imag_step_denominator': q*wn-hs*u-hc*w-(q*(wn-ni)+u*(q*s-hs)+w*(q*c-hc)),
        'real_closed_power_induction': D*q*un-a*(hc*re-hs*im)-(D*(q*un-hc*u+hs*w)+hc*(D*u-a*re)-hs*(D*w-a*im)),
        'imag_closed_power_induction': D*q*wn-a*(hs*re+hc*im)-(D*(q*wn-hs*u-hc*w)+hs*(D*u-a*re)+hc*(D*w-a*im)),
        'positive_root_uniqueness_factor': x*x-z*z-(x-z)*(x+z),
        'radial_hoist': (1+u*u+w*w)-(1+a*a)-(u*u+w*w-a*a),
    }
    if any(value.terms for value in checks.values()):
        raise ArithmeticError('Exact recurrence identity failed')
    return dict(exact_zero_remainders={name:value.export() for name,value in checks.items()},
        denominator_facts=['1+h^2 >= 1 > 0 for every real speed chart h',
                           '1+p^2 >= 1 > 0 for every real phase chart p'],
        base='U0*(1+p^2)=a*(1-p^2); W0*(1+p^2)=2*a*p',
        step='U_next=C*U-S*W; W_next=S*U+C*W',
        rotation='C*(1+h^2)=1-h^2; S*(1+h^2)=2*h',
        induction='(U_k+iW_k)=a*(1+ip)^2*(1+ih)^(2k)/((1+p^2)*(1+h^2)^k)',
        norm='U_k^2+W_k^2=a^2 for every nonnegative integer k',
        root_uniqueness='x^2=z^2 and x,z>0 imply (x-z)*(x+z)=0 with x+z>0, hence x=z',
        no_native_coordinate_fixed=True, no_extra_physical_condition=True)


def _rotor_trajectories(g, physical, maximum_index):
    trajectories=[[] for _ in range(maximum_index+1)]
    step_denominators=[]; anchor_denominators=[]; radial_norms=[]
    one,zero,two=g.constant(1),g.constant(0),g.constant(2)
    for prism in range(1,4):
        a,p,h=[physical[f'{kind}{prism}'] for kind in ('a','p','h')]
        q=g.add(one,g.mul(h,h)); qp=g.add(one,g.mul(p,p))
        c=g.declare(f'rotation_c_{prism}','shared_rotation_constant')
        s=g.declare(f'rotation_s_{prism}','shared_rotation_constant')
        g.constrain('=',g.mul(q,c),g.sub(one,g.mul(h,h)),f'rotation_{prism}:cosine')
        g.constrain('=',g.mul(q,s),g.mul(two,h),f'rotation_{prism}:sine')
        g.constrain('>',q,zero,f'rotation_{prism}:positive_denominator')
        g.constrain('>',qp,zero,f'anchor_{prism}:positive_denominator')
        u=g.declare(f'u_{prism}_0','sample_rotor_coordinate')
        w=g.declare(f'w_{prism}_0','sample_rotor_coordinate')
        g.constrain('=',g.mul(qp,u),g.mul(a,g.sub(one,g.mul(p,p))),f'anchor_{prism}:real')
        g.constrain('=',g.mul(qp,w),g.mul(two,a,p),f'anchor_{prism}:imaginary')
        trajectories[0].append((u,w))
        for k in range(1,maximum_index+1):
            un=g.declare(f'u_{prism}_{k}','sample_rotor_coordinate')
            wn=g.declare(f'w_{prism}_{k}','sample_rotor_coordinate')
            g.constrain('=',un,g.sub(g.mul(c,u),g.mul(s,w)),f'rotor_{prism}_{k}:real_step')
            g.constrain('=',wn,g.add(g.mul(s,u),g.mul(c,w)),f'rotor_{prism}_{k}:imaginary_step')
            u,w=un,wn;trajectories[k].append((u,w))
        step_denominators.append(q);anchor_denominators.append(qp)
        radial_norms.append(g.add(one,g.mul(a,a)))
    return trajectories,step_denominators,anchor_denominators,radial_norms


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
    g=RecurrenceGraph(prefix)
    physical={name:g.declare(name,'physical_unknown') for name in PHYSICAL_NAMES}
    prior=_prior_constraints(g)
    allowance=g.declare('eta','free_observation_allowance') if eta is None else g.constant(eta)
    g.constrain('>=',allowance,g.constant(0),'allowance_nonnegative')
    trajectories, step_denominators, anchor_denominators, radial_norms = _rotor_trajectories(g, physical, max(indices))
    records=[]
    for k in indices:
        rotors=trajectories[k]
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
                n=physical[f'n{j+1}'];r=radial_norms[j]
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
        records.append(dict(index=k,rotor_coordinates=rotors,rotor_step_denominators=step_denominators, rotor_anchor_denominators=anchor_denominators,
                            axes=axis_records,outputs=output_symbols))
    if include_check_sat:g.lines.append('(check-sat)')
    text='\n'.join(g.lines)+'\n'
    roles=Counter(g.declarations.values())
    source_names=['risley_lattice/exact_smt_graph.py','risley_lattice/exact_prior.py',
                  'risley_lattice/exact_optical_axis.py','paper/EXPLICIT_OPTICAL_RELATION.md','risley_lattice/recoverability_recurrence.py','risley_lattice/algebraic_graph.py']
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
                  auxiliary_uniqueness='Positive anchor/step denominators uniquely fix C,S and all rotor states by induction; identical positive roots are shared; nonzero Z*D fixes each observed local position.',
                  auxiliaries_eliminated=False,strict_physical_branch=True,
                  observations_are_symbolic=observations is None,allowance_is_symbolic=eta is None,
                  source_hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in source_names},
                  smtlib_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  backend_invocations=0,optical_model_evaluations=0,inverse_solver_calls=0,archive_records_read=0,
                  scope='Exact compatibility graph only; no backend decision, projected uniqueness, native accuracy certificate, or complete inverse selector.')
    metadata['recurrence_contract']=dict(
        all_observed_samples_retained=True, observed_sample_indices=list(indices),
        rotor_state_indices=list(range(max(indices)+1)),
        optical_constraints_only_at_observed_samples=True,
        exact_rotation_norm_derived_not_reasserted=True,
        shared_radial_norms=radial_norms,
        positive_root_reuse_count=len(g.root_reuses), positive_root_reuses=g.root_reuses,
        unique_extension_equivalent_to_frozen_graph=True,
        identity_proof=identities())
    assertions=[entry['smt_expression'] for entry in g.constraints]
    # The QF_NRA consumer never uses the quantified nested-let body.
    body=None
    auxiliary_roles={'sample_rotor_coordinate','shared_rotation_constant','positive_optical_root','sample_local_position'}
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
    """Equivalent original-prior graph using unique recurrent auxiliary states."""
    _check_helpers();identities()
    result=_export_smt(indices, observations=observations, eta=eta,
                       include_check_sat=False, prefix=prefix)
    result['construction_metadata']=dict(
        adapter='exact_rotor_recurrence_shared_positive_roots_and_radial_norm',
        quantified_body_constructed=False, quantified_body_unavailable=True,
        mathematical_constraints_reencoded=True, existential_physical_relation_unchanged=True,
        frozen_helpers_checked=True, frozen_helper_hashes=dict(HELPER_PINS),
        adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return result
