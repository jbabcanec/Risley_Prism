"""Exact clock-free rate elimination at a supplied static Snell phase anchor.

The independent-coordinate derivative is fixed to one by normalization.
A tangent gives two linear equations. The residual nullspace has dimension
at most two. In dimension one the exact answer is one rational polynomial
and a Sturm real-root count. In dimension two an exact residual formula is
returned for real algebraic elimination. No sampled positions are required.
"""
from fractions import Fraction as Q
from .jets import PARAMETERS, _chart, _power_columns, _expr


class _Poly:
    """Polynomials in up to two nullspace coordinates with rational coefficients."""
    def __init__(self,a):
        if isinstance(a,_Poly):
            self.coeff = a.coeff
        elif isinstance(a,dict):
            self.coeff = {i:Q(x) for i,x in a.items() if x}
        else:
            self.coeff = {(0,0):Q(a)} if a else {}

    def __add__(self,other):
        d = dict(self.coeff)
        for key,v in _Poly(other).coeff.items():
            d[key] = d.get(key,0)+v
        return _Poly(d)

    def __neg__(self):
        return _Poly({i:-v for i,v in self.coeff.items()})

    def __sub__(self,other):
        return self+(-other)

    def __rsub__(self,other):
        return (-self)+other

    def __mul__(self,other):
        d = {}
        other = _Poly(other)
        for (i,j),x in self.coeff.items():
            for (k,l),y in other.coeff.items():
                loc = i+k,j+l
                d[loc] = d.get(loc,0)+x*y
        return _Poly(d)

    def __truediv__(self,other):
        return self*(Q(1)/other)

    __rmul__ = __mul__
    __radd__ = __add__


def _strip(p):
    q = list(p)
    while q and q[-1]==0:
        q.pop()
    return tuple(q)


def _rem(p,q):
    while len(p)>=len(q):
        lead = p[-1]/q[-1]
        p = _strip(p[:-len(q)]+tuple(x-lead*y for x,y in zip(p[-len(q):],q)))
    return p


def _gcd(p,q):
    while q:
        p,q = q,_rem(p,q)
    return tuple(x/p[-1] for x in p)


def _real_count(p):
    # Count distinct real roots of the nonzero polynomial p, including
    # repeated roots just once. Sturm signs at infinities use leading terms.
    a,b = p,tuple(i*x for i,x in enumerate(p) if i)
    signs = []
    while a:
        s = 1 if a[-1]>0 else -1
        signs.append((s if len(a)%2 else -s,s))
        a,b = b,tuple(-x for x in _rem(a,b)) if b else ()
    left,right = zip(*signs)
    def changes(z):
        return sum(v!=w for v,w in zip(z,z[1:]))
    return changes(left)-changes(right)


def _solve_linear(rows):
    mat = [list(r) for r in rows]
    k = len(mat[0])-1
    pivots = []
    for j in range(k):
        r = len(pivots)
        i = next((i for i in range(r,len(mat)) if mat[i][j]),None)
        if i is None:
            continue
        mat[r],mat[i] = mat[i],mat[r]
        mat[r] = [x/mat[r][j] for x in mat[r]]
        for i in range(len(mat)):
            if i!=r:
                mat[i] = [x-mat[i][j]*y for x,y in zip(mat[i],mat[r])]
        pivots.append(j)
    if any(r[-1] for r in mat[len(pivots):]):
        return None
    origin = [Q(0)]*k
    for j,row in zip(pivots,mat):
        origin[j] = row[-1]
    basis = []
    for j in range(k):
        if j not in pivots:
            b = [Q(0)]*k
            b[j] = Q(1)
            for i,row in zip(pivots,mat):
                b[i] = -row[j]
            basis.append(tuple(b))
    return tuple(origin),tuple(basis)


def _slots(p):
    """Enforce exact December prior on rational static settings."""
    if not (20<=p["d"]<=200 and Q(1,2)<=p["g"]<=15
            and max(abs(p["bx"]),abs(p["by"]))<=5):
        raise ValueError("geometry outside prior")
    for t in (p["tx"],p["ty"]):
        if abs(t)>Q(1,25):
            raise ValueError("beam outside prior")
        a,b = Q(1),Q(1)
        for _ in range(2,46):
            a,b = b,2*b-(1+t*t)*a
        if b<0:
            raise ValueError("beam outside prior")
    slots = []
    for tag in ("1","2","3"):
        s = p["a"+tag]**2+p["b"+tag]**2
        n = p["n"+tag]
        if not (s<1 and 5*(1-s)**2>=4 and 1<=n<=Q(31,20)):
            raise ValueError("optics outside prior")
        if s:
            if n==1:
                raise ValueError("flatten inactive index-one face")
            slots.append("w"+tag)
    if not slots:
        raise ValueError("need an active face")
    return tuple(slots)


def rates(settings,coefficients,axis=0):
    """Parameterize all projective rate vectors matching the geometric jet.

    Input uses the rational chart of jets.graph with rational anchor radicals.
    Any supplied w entries are discarded. Output gives active variable names
    in physical order and the normalized speeds origin + sum(parameter*basis).
    A polynomial tuple runs from degree zero upwards. In dimension two,
    each residual is a dictionary of (power of s, power of t) to coefficient.
    EMPTY, POINT, AFFINE, ROOTS are decided. BIVARIATE is a reduction.
    """
    c = tuple(map(Q,coefficients))
    if not c:
        raise ValueError("at least one slope required")
    p = {key:Q(0) if key.startswith("w") else Q(settings.get(key,0)) for key in PARAMETERS}
    slots = _slots(p)
    columns = []
    for key in slots:
        p[key] = Q(1)
        u,v = _chart(p,1,axis)
        columns.append((u.c[1],v.c[1]))
        p[key] = Q(0)
    a,b = zip(*columns)
    linear = _solve_linear([a+(Q(1),),b+(c[0],)])
    if linear is None:
        return dict(status="EMPTY",slots=slots)
    origin,basis = linear
    answer = dict(slots=slots,origin=origin,basis=basis)
    for i,key in enumerate(slots):
        w = _Poly(origin[i])
        for row,exp in zip(basis,((1,0),(0,1))):
            w += _Poly({exp:row[i]})
        p[key] = w
    m = len(c)
    x,y = _chart(p,m,axis)
    powers = list(_power_columns(x,m))
    residuals = []
    for j in range(1,m+1):
        rhs = sum(col[j]*coef for col,coef in zip(powers[:j],c[:j]))
        residual = _Poly(y.c[j]-rhs).coeff
        if residual:
            if set(residual)=={(0,0)}:
                return dict(status="EMPTY",slots=slots)
            residuals.append(residual)
    if not residuals:
        return dict(answer,status="AFFINE" if basis else "POINT")
    if len(basis)==2:
        return dict(answer,status="BIVARIATE",residuals=tuple(residuals))
    if len(basis)!=1:
        raise ArithmeticError("unexpected nullspace")
    g = ()
    for residual in residuals:
        g = _gcd(g,tuple(residual.get((i,0),Q(0)) for i in range(1+max(a for a,b in residual))))
    count = _real_count(g)
    if not count:
        return dict(status="EMPTY",slots=slots)
    if len(g)==2:
        result = tuple(v-g[0]*b for v,b in zip(origin,basis[0]))
        return dict(status="POINT",slots=slots,origin=result,basis=())
    return dict(answer,status="ROOTS",real_count=count,polynomial=g)


def decide_bivariate(result):
    """Pick one exact vector on the residual variety, or return None if empty.

    Optional SymPy 1.14 backend. Input is the BIVARIATE result from rates().
    Entries in a successful tuple are real algebraic SymPy expressions.
    """
    if result.get("status")!="BIVARIATE":
        raise ValueError("expected a bivariate remainder")
    import sympy as sp
    x,y = sp.symbols("u v")
    total = sum(sum(sp.Rational(c)*x**i*y**j for (i,j),c in row.items())**2
                for row in result["residuals"])
    h = sp.Poly(total,x,y,domain="QQ").sqf_part()
    if h.total_degree()<1:
        raise ArithmeticError("empty residual constraints")
    # Make the leading coefficient in y a nonzero constant. At most
    # degree(h) integer shear values can kill the leading homogeneous part.
    for shear in range(h.total_degree()+1):
        g = sp.Poly(h.as_expr().subs(x,x+shear*y),x,y,domain="QQ")
        if g.degree(y)==h.total_degree():
            break
    else:
        raise ArithmeticError("failed to make the equation monic")
    f = g.as_expr()

    def witness(a):
        poly = sp.Poly(f.subs(x,a),y,extension=True if a.is_Rational else a)
        roots = poly.real_roots(radicals=False)
        if roots:
            t = roots[0]
            s = a+shear*t
            return tuple(sp.Rational(c)+s*sp.Rational(u)+t*sp.Rational(v)
                         for c,u,v in zip(result["origin"],*result["basis"]))

    point = witness(sp.S.Zero)
    if point is not None:
        return point
    # If a nonempty projection misses zero it has a finite nearest boundary.
    # There g_y vanishes, since a simple root would continue to both sides.
    res = sp.Poly(sp.resultant(f,f.diff(y),y),x,domain="QQ")
    if res.is_zero:
        raise ArithmeticError("unexpected zero resultant")
    for a in res.sqf_part().real_roots(radicals=False):
        point = witness(a)
        if point is not None:
            return point
    return None


def residual_smt(result):
    """Encode only the remaining bivariate equations for an external RCF solver."""
    if result.get("status")!="BIVARIATE":
        raise ValueError("expected a bivariate remainder")
    lines = ["(set-logic QF_NRA)","(declare-const s Real)","(declare-const t Real)"]
    for row in result["residuals"]:
        terms = []
        for (i,j),coef in sorted(row.items()):
            term = _expr(coef)
            for x in ["s"]*i+["t"]*j:
                term = f"(* {term} {x})"
            terms.append(term)
        total = terms[0] if len(terms)==1 else "(+ "+" ".join(terms)+")"
        lines.append(f"(assert (= {total} 0))")
    return "\n".join(lines+["(check-sat)",""])
