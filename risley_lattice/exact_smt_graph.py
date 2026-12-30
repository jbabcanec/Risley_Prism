"""Small exact QF_NRA optical graph with explicitly retained auxiliaries.

Eighteen physical parameters remain free. Shared isolated algebraic constants
encode the original prior; per sample, six rotor coordinates, eighteen positive
roots and six local positions are auxiliary reals. Other polynomial expressions
are named define-fun abbreviations, not additional free variables. All roots,
rotors and positions are unique once a strict physical parameter vector is fixed.

This exports a compatibility problem, not the quantified complete inverse.
There is no optical point evaluation, backend invocation, or archive access.
"""
from collections import Counter
from fractions import Fraction as F
import hashlib
import importlib.util
from pathlib import Path
import sys


PHYSICAL_NAMES = ('h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
                  'd_W','gap','b_x','b_y','source_x','source_y')


def exact(value):
    if isinstance(value, bool) or not isinstance(value, (int,F)):
        raise TypeError('Use int or Fraction; convert stored floats explicitly with Fraction.from_float')
    return F(value)


def rational(value):
    value=exact(value)
    numerator=abs(value.numerator)
    body=str(numerator) if value.denominator==1 else f'(/ {numerator} {value.denominator})'
    return f'(- {body})' if value<0 else body


def _prior_module():
    name='_exact_smt_graph_prior'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name('exact_prior.py'))
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return sys.modules[name]


class SMTGraph:
    """Hash-consed scalar polynomial abbreviations and named constraints."""
    def __init__(self,prefix=''):
        if prefix and (not prefix.replace('_','').isalnum() or prefix[0].isdigit()):raise ValueError('Unsafe instance prefix')
        self.prefix=prefix;self.symbols={}
        self.lines=['(set-logic QF_NRA)','(set-option :produce-models true)']
        self.declarations={};self.expressions={};self.degrees={};self.constraints=[]
        self.definitions=[];self.counter=0

    def declare(self,name,role):
        if not name.replace('_','').isalnum() or name[0].isdigit():raise ValueError('Unsafe SMT symbol')
        logical_name=name
        if role not in ('shared_algebraic_prior_constant','free_observation_allowance','free_observation_coordinate'):
            name=self.prefix+name
        if name in self.declarations:raise ValueError('Repeated SMT declaration: '+name)
        self.lines.append(f'(declare-fun {name} () Real)')
        self.declarations[name]=role;self.degrees[name]=1
        self.symbols[logical_name]=name
        return name

    def constant(self,value):
        text=rational(value);self.degrees[text]=0;return text

    def expression(self,op,children):
        children=tuple(children)
        if len(children)==1:return children[0]
        key=(op,children)
        if key in self.expressions:return self.expressions[key]
        name=f'{self.prefix}e_{self.counter}';self.counter+=1
        degree=sum(self.degrees[x] for x in children) if op=='*' else max(self.degrees[x] for x in children)
        self.lines.append(f'(define-fun {name} () Real ({op} {" ".join(children)}))')
        self.expressions[key]=name;self.degrees[name]=degree
        self.definitions.append(dict(name=name,op=op,children=children,smt_body=f'({op} {" ".join(children)})',
                                     degree_upper_after_inlining=degree))
        return name

    def add(self,*children):return self.expression('+',children) if children else self.constant(0)
    def mul(self,*children):return self.expression('*',children) if children else self.constant(1)
    def neg(self,child):return self.mul(self.constant(-1),child)
    def sub(self,left,right):return self.add(left,self.neg(right))

    def power(self,child,exponent):
        if isinstance(exponent,bool) or not isinstance(exponent,int) or exponent<0:raise ValueError('Nonnegative integer power required')
        result=self.constant(1)
        while exponent:
            if exponent&1:result=self.mul(result,child)
            exponent>>=1
            if exponent:child=self.mul(child,child)
        return result

    def constrain(self,relation,left,right,label):
        if relation not in ('=','>','>=','<','<=','!='):raise ValueError('Unsupported relation')
        text=f'(not (= {left} {right}))' if relation=='!=' else f'({relation} {left} {right})'
        name=f'{self.prefix}constraint_{len(self.constraints)}'
        self.lines.append(f'(assert (! {text} :named {name}))')
        self.constraints.append(dict(name=name,label=label,relation=relation,left=left,right=right,smt_expression=text,
                                     degree_upper_after_inlining=max(self.degrees[left],self.degrees[right])))

    def positive_root(self,radicand,name):
        root=self.declare(name,'positive_optical_root')
        self.constrain('=',self.mul(root,root),radicand,name+':square')
        self.constrain('>',root,self.constant(0),name+':positive')
        return root


def complex_multiply(g,left,right):
    x,y=left;u,v=right
    return g.sub(g.mul(x,u),g.mul(y,v)),g.add(g.mul(x,v),g.mul(y,u))


def complex_power(g,value,exponent):
    result=(g.constant(1),g.constant(0))
    while exponent:
        if exponent&1:result=complex_multiply(g,result,value)
        exponent>>=1
        if exponent:value=complex_multiply(g,value,value)
    return result


def _prior_constraints(g):
    prior_module=_prior_module();prior=prior_module.export_prior()
    cap_names={}
    for cap in prior_module.CAPS.values():
        cap.validate()
        symbol=g.declare('cap_'+cap.name,'shared_algebraic_prior_constant');cap_names[cap.name]=symbol
        polynomial=g.constant(cap.polynomial[-1])
        for coefficient in reversed(cap.polynomial[:-1]):
            polynomial=g.add(g.mul(polynomial,symbol),g.constant(coefficient))
        g.constrain('=',polynomial,g.constant(0),cap.name+':defining_polynomial')
        g.constrain('>',symbol,g.constant(cap.lower),cap.name+':isolating_lower')
        g.constrain('<',symbol,g.constant(cap.upper),cap.name+':isolating_upper')
    for row in prior['coordinates']:
        name=g.symbols[row['transformed_name']]
        for side,relation in (('lower','>='),('upper','<=')):
            endpoint=row[side]
            if endpoint['kind']=='rational':bound=g.constant(F(*endpoint['value']))
            else:
                bound=cap_names[endpoint['positive_reference_cap']]
                if endpoint['sign']<0:bound=g.neg(bound)
            g.constrain(relation,name,bound,name+':prior_'+side)
    return prior


def export_smt(indices, *, observations=None, eta=None, include_check_sat=True, prefix=''):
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
    body='(and '+' '.join(assertions)+')'
    # SMT-LIB let bindings are simultaneous. Nest them in dependency order
    # instead of placing dependent DAG nodes in one parallel binding list.
    for definition in reversed(g.definitions):
        body=f'(let (({definition["name"]} {definition["smt_body"]})) {body})'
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
    """Reusable instance parts; does not append check-sat or invoke a backend.

    physical_variables and auxiliary_variables are instance-prefixed. The four
    isolated cap constants and symbolic observations/eta are shared. Use
    body_with_local_definitions INSIDE an enclosing quantifier; definitions
    are dependency-ordered nested lets, so references bind to quantified
    parameters rather than shadowed global declared constants.
    """
    return export_smt(indices,observations=observations,eta=eta,include_check_sat=False,prefix=prefix)
