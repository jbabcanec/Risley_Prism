"""Exact three-coordinate comparison certificates for prefix clipping.

Inputs are proved nonnegative difference bounds, not optical records.
Every returned verdict carries a rational witness checked by this module.
The obstruction concerns this absolute comparison envelope, not the actual
optical map, whose signs/correlations may yield a stronger result.

All numbers pass through Fraction. Integers, Fractions and rational/decimal
strings preserve their exact declared values; a float preserves its exact
binary value, not the intended decimal nor an outward enclosure. Callers
must supply independently justified upper bounds and consistent coordinates.
"""
from fractions import Fraction as F
from itertools import combinations, product


def _inputs(matrix, couplings):
    M=tuple(tuple(F(x) for x in row) for row in matrix)
    L=tuple(F(x) for x in couplings)
    if len(M)!=3 or any(len(row)!=3 for row in M) or len(L)!=3:
        raise ValueError('Expected a 3x3 matrix and (L21,L31,L32)')
    if any(x<0 for row in M for x in row) or min(L)<0:
        raise ValueError('Comparison data must be nonnegative')
    return M,L


def dot(row,x):return sum((a*b for a,b in zip(row,x)),F(0))
def _scale(a,row):return tuple(a*x for x in row)
def _add(x,y):return tuple(a+b for a,b in zip(x,y))


def policy_rows(matrix,couplings):
    M,(a,b,c)=_inputs(matrix,couplings)
    raw=((M[0],),(M[1],_scale(a,M[0])),
         (M[2],_add(_scale(b,M[0]),_scale(c,M[1])),
          _scale(b+c*a,M[0])))
    return tuple(tuple(dict.fromkeys(rows)) for rows in raw)


def comparison(matrix,couplings,x):
    xx=tuple(F(z) for z in x)
    if len(xx)!=3 or min(xx)<0:raise ValueError('Expected three nonnegative differences')
    return tuple(max(dot(row,xx) for row in rows) for rows in policy_rows(matrix,couplings))


def _det(A):
    a,b,c=A
    return (a[0]*(b[1]*c[2]-b[2]*c[1])
            -a[1]*(b[0]*c[2]-b[2]*c[0])
            +a[2]*(b[0]*c[1]-b[1]*c[0]))


def _solve(A,b):
    det=_det(A)
    if not det:return None
    return tuple(_det(tuple(tuple(b[i] if j==k else A[i][j]
                                  for j in range(3)) for i in range(3)))/det
                 for k in range(3))


def _unit(i):return tuple(F(int(i==j)) for j in range(3))


def _verify_witness(matrix,couplings,witness):
    rows=policy_rows(matrix,couplings)
    threshold=F(witness['threshold'])
    if not 0<threshold<=1:return False
    if witness.get('status')=='STRICT_WEIGHTED_CONTRACTION':
        w=tuple(F(x) for x in witness['weights'])
        if len(w)!=3 or min(w)<=0:return False
        H=tuple(max(dot(row,w) for row in rr) for rr in rows)
        rate=max(H[i]/w[i] for i in range(3))
        return rate==F(witness['certified_rate']) and rate<threshold
    if witness.get('status')=='NO_STRICT_WEIGHTED_ENVELOPE':
        indices=tuple(witness['policy_indices'])
        if len(indices)!=3 or any(type(k) is not int or k<0 or k>=len(rows[i])
                                  for i,k in enumerate(indices)):return False
        v=tuple(F(x) for x in witness['nonnegative_vector'])
        if len(v)!=3 or min(v)<0 or sum(v)!=1:return False
        A=tuple(rows[i][indices[i]] for i in range(3))
        return all(dot(A[i],v)>=threshold*v[i] for i in range(3))
    return False


def verify_witness(matrix,couplings,witness):
    """Return False for malformed or incorrect untrusted witness data."""
    try:
        return _verify_witness(matrix,couplings,witness)
    except (KeyError,TypeError,ValueError,ZeroDivisionError,OverflowError):
        return False


def certify(matrix,couplings=(0,0,0),*,threshold=F(1)):
    """Decide existence of w>0 with H(w)<threshold*w, in exact rationals.

    At most 84 three-by-three vertex systems are used for the weight LP,
    then at most six policies times 15 systems for an obstruction. Duplicate
    rows can lower those counts. No eigenvalue tolerance or LP solver status
    is trusted. Thresholds in (0,1], reducible matrices and equality cases
    are included. The theorem supplies completeness for these finite row sets.
    """
    rows=policy_rows(matrix,couplings)
    q=F(threshold)
    if not 0<q<=1:raise ValueError('Expected a comparison threshold in (0,1]')
    # Scale any strict feasible weight so each coordinate and every slack
    # is >=1. The resulting pointed polyhedron has a vertex if nonempty.
    inequalities=[]
    for i,rr in enumerate(rows):
        for row in rr:
            inequalities.append(tuple(q*_unit(i)[j]-row[j] for j in range(3)))
    inequalities.extend(_unit(i) for i in range(3))
    inequalities=tuple(dict.fromkeys(inequalities))
    for active in combinations(inequalities,3):
        w=_solve(active,(F(1),)*3)
        if w is not None and all(dot(row,w)>=1 for row in inequalities):
            rate=max(max(dot(row,w) for row in rows[i])/w[i] for i in range(3))
            answer=dict(status='STRICT_WEIGHTED_CONTRACTION',threshold=q,
                        weights=w,certified_rate=rate,
                        comparison_policy_count=len(tuple(product(*rows))))
            assert verify_witness(matrix,couplings,answer)
            return answer
    # Failure has a single policy A and v>=0,sum(v)=1 with Av>=qv.
    # On this compact polytope a vertex has two independent active
    # inequalities in addition to sum(v)=1.
    for indices in product(*(range(len(rr)) for rr in rows)):
        A=tuple(rows[i][indices[i]] for i in range(3))
        constraints=tuple(_unit(i) for i in range(3))+tuple(
            tuple(A[i][j]-q*_unit(i)[j] for j in range(3)) for i in range(3))
        for active in combinations(constraints,2):
            v=_solve(((F(1),)*3,)+active,(F(1),F(0),F(0)))
            if v is not None and all(dot(row,v)>=0 for row in constraints):
                answer=dict(status='NO_STRICT_WEIGHTED_ENVELOPE',threshold=q,
                            policy_indices=indices,nonnegative_vector=v,
                            obstruction_scope='absolute comparison envelope only')
                assert verify_witness(matrix,couplings,answer)
                return answer
    raise ArithmeticError('The exact certificate alternatives failed; implementation defect')


def rate_bracket(matrix,couplings=(0,0,0),*,steps=12):
    """Bracket the optimum when it lies below one, with exact witnesses."""
    if not isinstance(steps,int) or steps<0:raise ValueError('Expected nonnegative steps')
    upper=certify(matrix,couplings)
    if upper['status']!='STRICT_WEIGHTED_CONTRACTION':return dict(upper=upper)
    lo,hi=F(0),F(1)
    lower=None
    for _ in range(steps):
        middle=(lo+hi)/2
        answer=certify(matrix,couplings,threshold=middle)
        if answer['status']=='STRICT_WEIGHTED_CONTRACTION':hi,upper=middle,answer
        else:lo,lower=middle,answer
    return dict(lower_endpoint=lo,upper_endpoint=hi,lower=lower,upper=upper)
