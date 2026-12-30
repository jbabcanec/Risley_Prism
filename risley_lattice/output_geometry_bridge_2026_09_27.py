"""Division-free shared-geometry consequences of the actual output equations.

Only symbolic graph algebra and exact rational outer bounds are used. No
observation, optical state, or physical witness is evaluated. All source graph
constraints and eighteen shared physical coordinates remain obligations.
"""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json

from .algebraic_graph import Polynomial as P, Constraint
from .reduced_transfer_graph import ReducedTransferGraph


NATIVE_NAMES = ('h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
                'd_W','gap','b_x','b_y','source_x','source_y')


def _q(value):
    if isinstance(value,bool) or not isinstance(value,(int,F)):
        raise ValueError('Exact integer/Fraction bounds required')
    return F(value)


def _fingerprint(graph):
    data = dict(names=graph.variable_names,physical=graph.physical_names,
                samples=graph.n_samples,dt=str(graph.dt),outputs=graph.output_indices,
                bounds=[(j,str(lo),str(hi)) for j,(lo,hi) in sorted(graph.rational_bounds.items())],
                priors=[(p.variable,p.lower.kind,str(p.lower.value),p.lower.sign,
                         p.upper.kind,str(p.upper.value),p.upper.sign) for p in graph.priors],
                constraints=[(c.label,c.relation,[(m,str(a)) for m,a in sorted(c.polynomial.terms.items())])
                             for c in tuple(graph.equalities)+tuple(graph.inequalities)])
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def _mul(a,b):
    values = [x*y for x in a for y in b]
    return min(values),max(values)


def _range(polynomial,bounds,bit_cap):
    lo=hi=F(0)
    for monomial,coefficient in polynomial.terms.items():
        term=(coefficient,coefficient)
        if len(monomial)==2 and monomial[0]==monomial[1]:
            a,b=bounds[monomial[0]]
            term=_mul(term,(F(0) if a<=0<=b else min(a*a,b*b),max(a*a,b*b)))
        else:
            for j in monomial:
                term=_mul(term,bounds[j])
        lo+=term[0];hi+=term[1]
        if max(lo.numerator.bit_length(),lo.denominator.bit_length(),
               hi.numerator.bit_length(),hi.denominator.bit_length())>bit_cap:
            raise ArithmeticError('rational_bit_limit')
    return lo,hi


def _source_cell(graph,bounds):
    if (not isinstance(graph,ReducedTransferGraph) or
        tuple(graph.variable_names[:18])!=NATIVE_NAMES or tuple(graph.physical_names)!=NATIVE_NAMES):
        raise ValueError('Expected the full eighteen-coordinate reduced graph')
    n=len(graph.variable_names)
    if len(set(graph.variable_names))!=n or set(graph.rational_bounds)!=set(range(n)):
        raise ValueError('Unique names and complete original rational bounds required')
    pairs=graph.rational_bounds if bounds is None else bounds
    pairs=[pairs[j] for j in range(n)]
    cell=tuple(tuple(_q(x) for x in p) for p in pairs)
    if any(len(p)!=2 or p[0]>p[1] or p[0]<graph.rational_bounds[j][0] or p[1]>graph.rational_bounds[j][1]
           for j,p in enumerate(cell)):
        raise ValueError('Input cell must be contained in declared graph bounds')
    return cell


def _output_port(graph,axis,sample,index,constraints):
    prefix=f'output_{axis}_{sample}'
    needed=(prefix+'_K',prefix+'_H',prefix+'_J',prefix+'_y',f'prism_{axis}_{sample}_2_T')
    if any(name not in index for name in needed):
        raise ValueError('Missing exact output coefficient port')
    K,H,J,Y,T=map(lambda name:P.variable(index[name]),needed)
    if graph.output_indices[sample][axis]!=index[prefix+'_y']:
        raise ValueError('Output index/name mismatch')
    equation=Y-K*(P.variable(16+axis)+6*P.variable(14+axis))-3*H-P.variable(13)*J-P.variable(12)*T
    label=prefix+'_y:value'
    if label not in constraints or constraints[label].relation!='eq' or constraints[label].polynomial.terms!=equation.terms:
        raise ValueError('Actual shared output equation does not match the expected polynomial')
    return dict(K=K,H=H,J=J,Y=Y,T=T,label=label)


def build_output_geometry_bridge(graph,bounds=None,*,pairs,pivots=(),
                                 max_pairs=16,max_pivots=8,max_syzygies=128,
                                 max_rational_bits=16384):
    """Append necessary quadratic consequences on a supplied whole cell.

    ``pairs`` contains (axis,first_sample,second_sample). ``pivots`` contains
    two indices into pairs, without a nonzero determinant assumption. The
    returned graph is a copy and is valid only with the returned source cell
    or its subsets. Narrow input bounds must already be independently valid.
    Every equation and guard actually present in the source graph is copied.
    Constraints supplied separately to a contractor, including observation
    inequalities, must also be supplied to the extended contractor.
    """
    caps=(max_pairs,max_pivots,max_syzygies,max_rational_bits)
    if any(type(v) is not int or v<0 for v in caps) or max_rational_bits<1:
        raise ValueError('Nonnegative integer resource caps and positive bit cap required')
    cell=_source_cell(graph,bounds)
    pairs=tuple(tuple(p) for p in pairs);pivots=tuple(tuple(p) for p in pivots)
    if (any(len(p)!=3 or any(type(v) is not int for v in p) or p[0] not in (0,1) or
            not 0<=p[1]<graph.n_samples or not 0<=p[2]<graph.n_samples or p[1]==p[2] for p in pairs) or
        len(set(pairs))!=len(pairs)):
        raise ValueError('Distinct within-axis sample pairs required')
    if (any(len(p)!=2 or any(type(v) is not int for v in p) or p[0]==p[1] or
            any(not 0<=v<len(pairs) for v in p) for p in pivots) or len(set(pivots))!=len(pivots)):
        raise ValueError('Distinct pairs of valid pair indices required')
    source_hash=_fingerprint(graph)
    base=dict(source_fingerprint=source_hash,source_cell=cell,pairs=pairs,pivots=pivots,
              retained_physical_coordinates=18,physical_existence_claimed=False,
              optical_record_evaluations=0,optical_forward_calls=0,
              actual_optical_graph_contracted=False,requires_nonzero_determinant=False)
    if len(pairs)>max_pairs or len(pivots)>max_pivots or len(pivots)*max(0,len(pairs)-2)>max_syzygies:
        return dict(base,status='unresolved',reason='construction_cap',graph=None)
    original_constraints=tuple(graph.equalities)+tuple(graph.inequalities)
    if len({c.label for c in original_constraints})!=len(original_constraints):
        raise ValueError('Unique constraint labels required for exact identity proofs')
    index={name:j for j,name in enumerate(graph.variable_names)}
    source_constraints={c.label:c for c in original_constraints}
    ports={key:_output_port(graph,*key,index,source_constraints)
           for axis,r,s in pairs for key in ((axis,r),(axis,s))}
    result=deepcopy(graph)
    result.rational_bounds={j:p for j,p in enumerate(cell)}
    constraints=source_constraints.copy()
    definitions=[];identities=[];cones=[];pair_ports=[];pivot_ports=[]
    d,g=P.variable(12),P.variable(13)

    def assign(name,polynomial):
        name='ogb_'+name
        if name in result.variable_names:
            raise ValueError('Bridge namespace collision')
        interval=_range(polynomial,result.rational_bounds,max_rational_bits)
        p=result._assign_bounded(name,polynomial,interval)
        label=name+':value'
        constraints[label]=result.equalities[-1]
        definitions.append(dict(label=label,index=result._index(p),polynomial=polynomial))
        return p,label

    def identity(label,polynomial,terms):
        label='ogb_'+label
        residual=polynomial
        for parent,multiplier in terms:
            if constraints[parent].relation!='eq':
                raise AssertionError('Only exact equations may generate an identity')
            residual=residual-multiplier*constraints[parent].polynomial
        if residual.terms:
            raise AssertionError('Failed all-domain polynomial identity')
        if polynomial.degree>2:
            raise AssertionError('Lifted bridge must remain quadratic')
        c=Constraint(label,polynomial,'eq');result.equalities.append(c);constraints[label]=c
        identities.append(dict(label=label,terms=tuple(terms)))
        return label

    try:
        for i,(axis,r,s) in enumerate(pairs):
            a,b=ports[axis,r],ports[axis,s]
            D,ld=assign(f'pair_{i}_D',b['K']*a['T']-a['K']*b['T'])
            G,lg=assign(f'pair_{i}_G',b['K']*a['J']-a['K']*b['J'])
            R,lr=assign(f'pair_{i}_R',b['K']*(a['Y']-3*a['H'])-a['K']*(b['Y']-3*b['H']))
            label=identity(f'pair_{i}:shared_geometry',R-d*D-g*G,
                ((lr,P.constant(1)),(ld,-d),(lg,-g),(a['label'],b['K']),(b['label'],-a['K'])))
            pair_ports.append(dict(D=D,G=G,R=R,label=label))
        for i,(j,k) in enumerate(pivots):
            a,b=pair_ports[j],pair_ports[k]
            Delta,l0=assign(f'pivot_{i}_Delta',a['D']*b['G']-b['D']*a['G'])
            Nd,l1=assign(f'pivot_{i}_Nd',a['R']*b['G']-b['R']*a['G'])
            Ng,l2=assign(f'pivot_{i}_Ng',a['D']*b['R']-b['D']*a['R'])
            ed=identity(f'pivot_{i}:distance',Nd-d*Delta,
                ((l1,P.constant(1)),(l0,-d),(a['label'],b['G']),(b['label'],-a['G'])))
            eg=identity(f'pivot_{i}:gap',Ng-g*Delta,
                ((l2,P.constant(1)),(l0,-g),(b['label'],a['D']),(a['label'],-b['D'])))
            for coordinate,numerator,relation in ((12,Nd,ed),(13,Ng,eg)):
                lo,hi=cell[coordinate];v=P.variable(coordinate)
                cone=(numerator-lo*Delta)*(hi*Delta-numerator)
                e=constraints[relation].polynomial
                if (cone-Delta*Delta*(v-lo)*(hi-v)-e*((hi+lo-2*v)*Delta-e)).terms:
                    raise AssertionError('Failed sign-free box cone identity')
                label=f'ogb_pivot_{i}:box_cone_{coordinate}'
                result.inequalities.append(Constraint(label,cone,'ge'))
                cones.append(dict(label=label,coordinate=coordinate,interval=(lo,hi),
                                  determinant=Delta,numerator=numerator,relation=relation))
            for h,c in enumerate(pair_ports):
                if h not in (j,k):
                    identity(f'pivot_{i}:consistency_{h}',Delta*c['R']-Nd*c['D']-Ng*c['G'],
                             ((c['label'],Delta),(ed,-c['D']),(eg,-c['G'])))
            pivot_ports.append(dict(Delta=Delta,Nd=Nd,Ng=Ng,distance_relation=ed,gap_relation=eg))
    except ArithmeticError:
        return dict(base,status='unresolved',reason='rational_bit_limit',graph=None)
    if _fingerprint(graph)!=source_hash:
        return dict(base,status='unresolved',reason='source_graph_changed',graph=None)
    return dict(base,status='ready',reason='necessary_symbolic_extension',graph=result,
                extended_fingerprint=_fingerprint(result),definitions=tuple(definitions),
                identities=tuple(identities),cones=tuple(cones),pair_ports=tuple(pair_ports),pivot_ports=tuple(pivot_ports),
                added_variables=len(result.variable_names)-len(graph.variable_names),
                added_equalities=len(result.equalities)-len(graph.equalities),
                added_inequalities=len(result.inequalities)-len(graph.inequalities),
                all_source_constraints_retained=True,all_derived_relations_degree_at_most_two=True)


def verify_output_geometry_bridge(graph,bounds,bridge):
    """Reconstruct the actual scoped extension; reject malformed/stale results."""
    try:
        if bridge['status']!='ready' or _fingerprint(graph)!=bridge['source_fingerprint']:
            return False
        cell=_source_cell(graph,bounds)
        if cell!=bridge['source_cell']:
            return False
        expected=build_output_geometry_bridge(graph,cell,pairs=bridge['pairs'],pivots=bridge['pivots'],
            max_pairs=len(bridge['pairs']),max_pivots=len(bridge['pivots']),
            max_syzygies=len(bridge['pivots'])*max(0,len(bridge['pairs'])-2))
        return (expected['status']=='ready' and _fingerprint(bridge['graph'])==expected['extended_fingerprint'] and
                bridge['extended_fingerprint']==expected['extended_fingerprint'])
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):
        return False


def bridge_for_cell(graph,target_bounds,bridge):
    """Attach a verified extension only to its certified source cell/subsets.

    Returned auxiliary bounds cover the original source cell; no new optical
    evaluation is used when narrowing the original coordinates. Broader or
    stale cells remain unresolved and receive no extension.
    """
    try:
        source=bridge['source_cell']
        if not verify_output_geometry_bridge(graph,source,bridge):
            return dict(status='unresolved',reason='invalid_bridge',graph=None)
        target=_source_cell(graph,target_bounds)
        if any(lo<a or hi>b for (lo,hi),(a,b) in zip(target,source)):
            return dict(status='unresolved',reason='outside_source_cell',graph=None)
        result=deepcopy(bridge['graph'])
        result.rational_bounds.update({j:p for j,p in enumerate(target)})
        return dict(status='ready',reason='scoped_necessary_extension',graph=result,
                    bounds=tuple(result.rational_bounds[j] for j in range(len(result.variable_names))),
                    physical_existence_claimed=False,all_source_constraints_retained=True,
                    optical_record_evaluations=0,optical_forward_calls=0)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):
        return dict(status='unresolved',reason='invalid_cell_or_bridge',graph=None)
