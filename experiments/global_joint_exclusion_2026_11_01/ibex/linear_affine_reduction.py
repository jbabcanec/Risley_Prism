"""Exact elimination of affine DAG helpers before the outer linear program.

Every original graph solution maps to the retained coordinates. Eliminated
affine identities are substituted EXACTLY, and every eliminated helper's
interval bounds remain as inequalities. Point-valued outputs do not cause
their defining constraints to be dropped. Numerical rounding is performed
only after exact substitution, with the existing compensated row routine.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,math,time
import linear_relaxation_primitives as primitive
import linear_dual as dual


def combine(terms,constant=F(0)):
    out={}
    for scale,(coefficients,offset) in terms:
        constant+=scale*offset
        for j,c in coefficients.items():out[j]=out.get(j,F(0))+scale*c
    return {j:c for j,c in out.items() if c},constant


def representations(operators,bounds,max_terms=12):
    if type(max_terms) is not int or not 1<=max_terms<=128:raise ValueError('Bounded affine support required')
    bounds=tuple(tuple(map(F,p)) for p in bounds)
    if any(a>b for a,b in bounds):raise ValueError('Reversed helper box')
    outputs={row[1] for row in operators}
    if len(outputs)!=len(operators):raise ValueError('Repeated operator output')
    expression={};kept=[];eliminated=[];skipped=set()
    def retain(j):
        if bounds[j][0]==bounds[j][1]:expression[j]=({},bounds[j][0])
        else:expression[j]=({j:F(1)},F(0));kept.append(j)
    for j in range(len(bounds)):
        if j not in outputs:retain(j)
    for index,(kind,out,a,b) in enumerate(operators):
        if a not in expression or (b>=0 and b not in expression):raise ValueError('Graph is not topological')
        if out in expression:raise ValueError('Repeated affine output')
        exact=None
        if kind=='copy' or (kind=='+' and b==-1):exact=expression[a]
        elif kind=='neg' or (kind=='-' and b==-1):exact=combine(((-F(1),expression[a]),))
        elif kind in ('+','-'):exact=combine(((F(1),expression[a]),(F(1) if kind=='+' else -F(1),expression[b])))
        elif kind=='*':
            if bounds[a][0]==bounds[a][1]:exact=combine(((bounds[a][0],expression[b]),))
            elif bounds[b][0]==bounds[b][1]:exact=combine(((bounds[b][0],expression[a]),))
        elif kind=='/' and bounds[b][0]==bounds[b][1] and bounds[b][0]:exact=combine(((1/bounds[b][0],expression[a]),))
        if bounds[out][0]==bounds[out][1]:
            retain(out)
            # A point constraint x-y=0 must remain unless the affine identity
            # already evaluates identically to that point.
            if exact is not None and exact==expression[out]:skipped.add(index)
        elif exact is not None and len(exact[0])<=max_terms:
            expression[out]=(dict(exact[0]),exact[1]);eliminated.append(out);skipped.add(index)
        else:retain(out)
    if len(expression)!=len(bounds):raise ValueError('Missing helper representation')
    return expression,tuple(sorted(kept)),tuple(eliminated),skipped


def substitute(row,expressions,renumber):
    coeff,constant=combine(((F(c),expressions[j]) for j,c in row['coefficients']))
    return primitive._row(((renumber[j],c) for j,c in coeff.items()),F(row['rhs'])-constant,'exact_affine_substitution:'+row['rule'])


def construct(operators,bounds,max_terms=12):
    start=time.perf_counter();bounds=tuple(tuple(map(F,p)) for p in bounds)
    expr,kept,eliminated,skipped=representations(operators,bounds,max_terms)
    renumber={j:i for i,j in enumerate(kept)};new_bounds=tuple(bounds[j] for j in kept);rows=[];seen=set();raw=0
    def add(exact):
        nonlocal raw
        raw+=1;converted=substitute(exact,expr,renumber)
        outer=primitive.binary_outer(converted,new_bounds)
        core={k:outer[k] for k in ('coefficients','rhs','rule')}
        magnitude=max([abs(core['rhs']),*(abs(v) for _,v in core['coefficients'])])
        exponent=max(0,math.frexp(float(magnitude))[1]) if magnitude else 0;scale=F(1,1<<exponent)
        scaled=[(j,c*scale) for j,c in core['coefficients']];rhs=core['rhs']*scale
        if all(F(float(v))==v for _,v in scaled) and F(float(rhs))==rhs:core=dict(coefficients=scaled,rhs=rhs,rule=core['rule'])
        key=(tuple(core['coefficients']),core['rhs'])
        if key in seen or (not core['coefficients'] and core['rhs']>=0):return
        seen.add(key);rows.append(core)
    for index,(kind,out,a,b) in enumerate(operators):
        if index not in skipped:
            for row in primitive.relax(kind,out,a,b,bounds,bits=96):add(row)
    for out in eliminated:
        lo,hi=bounds[out]
        add(primitive._row(((out,F(1)),),hi,'eliminated_helper_upper'))
        add(primitive._row(((out,-F(1)),),-lo,'eliminated_helper_lower'))
    proof=dict(schema='exact_affine_DAG_outer_reduction.v1',retained_original_indices=kept,eliminated_affine_helpers=eliminated,
        omitted_operator_indices=tuple(sorted(skipped)),maximum_affine_support=max_terms,
        all_eliminated_helper_bounds_retained=True,point_output_defining_constraints_preserved=True,
        original_variables=len(bounds),variables=len(new_bounds),rows=len(rows),raw_rows=raw,
        exact_rows_binding=dual.digest(rows),reduced_bounds_binding=dual.digest(new_bounds),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),primitive_sources=primitive.sources(),
        seconds=time.perf_counter()-start,global_recovery_proved=False)
    return rows,new_bounds,proof


def verify(operators,bounds,rows,reduced_bounds,proof):
    try:
        rebuilt,b,expected=construct(operators,bounds,proof['maximum_affine_support'])
        return (dual.digest(rows)==dual.digest(rebuilt) and dual.digest(reduced_bounds)==dual.digest(b) and
                dual.digest({k:v for k,v in proof.items() if k!='seconds'})==dual.digest({k:v for k,v in expected.items() if k!='seconds'}))
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False
