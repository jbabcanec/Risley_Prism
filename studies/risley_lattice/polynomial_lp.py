"""Exact-coefficient bounded quadratic LP outer relaxation.

Coordinates are normalized to [-1,1]. Bilinear products receive McCormick
envelopes; squares receive endpoint/midpoint tangents and the secant. This is
an outer relaxation, not a convex reformulation of the original inverse.
HiGHS only proposes multipliers. poly_dual verifies bounds using exact input
fractions and a residual correction over every lifted variable's finite box.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np

from .algebraic_graph import Polynomial


def rational(x):
    from .poly_dual import exact_rational
    return exact_rational(x)


@dataclass
class PolynomialLP:
    names: list
    bounds: list
    eq_rows: list
    eq_rhs: list
    ub_rows: list
    ub_rhs: list
    centers: list
    scales: list
    products: dict
    original_variable_count: int
    relaxed_strict_guards: list
    omitted_nonzero_guards: list

    def statistics(self):
        return dict(original_variables=self.original_variable_count,
                    lifted_variables=len(self.names), products=len(self.products),
                    equalities=len(self.eq_rows), inequalities=len(self.ub_rows),
                    nonzeros=sum(len(r) for r in self.eq_rows+self.ub_rows),
                    relaxed_strict_guards=len(self.relaxed_strict_guards),
                    omitted_nonzero_guards=len(self.omitted_nonzero_guards),
                    coefficients='exact rational', scope='bounded quadratic outer LP')

    def numerical_arrays(self):
        from scipy.sparse import coo_matrix
        def matrix(rows):
            rr, cc, vv = [], [], []
            for i, row in enumerate(rows):
                for j, v in row.items():
                    rr.append(i); cc.append(j); vv.append(float(v))
            return coo_matrix((vv, (rr, cc)), shape=(len(rows), len(self.names))).tocsr()
        return matrix(self.eq_rows), np.asarray(self.eq_rhs, float), matrix(self.ub_rows), np.asarray(self.ub_rhs, float)

    def normalized_witness(self, values):
        """Exact lifted witness for rational inputs; useful for checking the LP."""
        if len(values) != self.original_variable_count:
            raise ValueError('Wrong graph witness dimension')
        z = [(rational(x)-c)/s for x,c,s in zip(values,self.centers,self.scales)]
        return z+[z[i]*z[j] for i,j in self.products]

    def propose_bound(self, index, *, sense='lower', time_limit=3., include_witness=True):
        """Propose and exactly check a bound on a normalized graph coordinate."""
        from scipy.optimize import linprog
        from .poly_dual import verify_bound
        if not 0 <= index < self.original_variable_count or sense not in ('lower','upper'):
            raise ValueError('Invalid coordinate or sense')
        E,e,U,u=self.numerical_arrays()
        c=np.zeros(len(self.names)); c[index]=1 if sense=='lower' else -1
        fit=linprog(c,A_ub=U,b_ub=u,A_eq=E,b_eq=e,
                    bounds=[(float(a),float(b)) for a,b in self.bounds],
                    method='highs',options={'time_limit':float(time_limit)})
        info=dict(success=bool(fit.success), status=int(fit.status),message=str(fit.message))
        if not fit.success:
            return dict(proposal=info,certificate=None)
        if sense=='lower':
            eq_mult=fit.eqlin.marginals
        else:
            eq_mult=-fit.eqlin.marginals
        ub_mult=np.maximum(0.,-fit.ineqlin.marginals)
        proof=verify_bound({index:1},self.eq_rows,self.eq_rhs,self.ub_rows,self.ub_rhs,
                           self.bounds,eq_mult,ub_mult,sense=sense,include_witness=include_witness)
        info['numerical_objective']=float(fit.fun)*(1 if sense=='lower' else -1)
        return dict(proposal=info,certificate=proof,solution=fit.x.tolist(),
                    multipliers=dict(equalities=eq_mult.tolist(),inequalities=ub_mult.tolist()))

    def propose_exclusion(self, *, time_limit=3., include_witness=True):
        """Elastic LP proposes a Farkas inequality; exact upper bound on zero<0 excludes."""
        from scipy.optimize import linprog
        from scipy.sparse import hstack,vstack,csr_matrix
        from .poly_dual import verify_bound
        E,e,U,u=self.numerical_arrays()
        rows=vstack((E,-E,U),format='csr')
        A=hstack((rows,csr_matrix(-np.ones((rows.shape[0],1)))),format='csr')
        rhs=np.concatenate((e,-e,u)); objective=np.zeros(len(self.names)+1);objective[-1]=1
        fit=linprog(objective,A_ub=A,b_ub=rhs,
                    bounds=[(float(a),float(b)) for a,b in self.bounds]+[(0,None)],
                    method='highs',options={'time_limit':float(time_limit)})
        info=dict(success=bool(fit.success),status=int(fit.status),message=str(fit.message))
        if not fit.success:
            return dict(proposal=info,certificate=None)
        mu=np.maximum(0.,-fit.ineqlin.marginals); n=len(self.eq_rows)
        proof=verify_bound({},self.eq_rows,self.eq_rhs,self.ub_rows,self.ub_rhs,
                           self.bounds,mu[:n]-mu[n:2*n],mu[2*n:],sense='upper',
                           include_witness=include_witness)
        info['numerical_minimum_slack']=float(fit.fun)
        return dict(proposal=info,certificate=proof,solution=fit.x[:-1].tolist(),
                    multipliers=dict(equalities=(mu[:n]-mu[n:2*n]).tolist(),
                                     inequalities=mu[2*n:].tolist()))


def build_relaxation(graph, variable_bounds, extra_constraints=()):
    """Build an exact outer LP from a graph and independently justified bounds.

    A nonzero guard is dropped, and a strict positive guard becomes nonnegative.
    Therefore infeasibility/coordinate outer bounds apply to the original graph;
    an LP witness is never asserted to be a physical solution.
    """
    n=len(graph.variable_names)
    if isinstance(variable_bounds,dict):
        pairs=[variable_bounds[i] if i in variable_bounds else variable_bounds[name]
               for i,name in enumerate(graph.variable_names)]
    else:
        pairs=list(variable_bounds)
    if len(pairs)!=n:
        raise ValueError('One proven finite bound pair is required per graph variable')
    centers,scales=[],[]
    for lo,hi in pairs:
        lo,hi=rational(lo),rational(hi)
        if lo>=hi:
            raise ValueError('Bounds must have strictly positive width')
        centers.append((lo+hi)/2);scales.append((hi-lo)/2)
    zs=[Polynomial.constant(c)+s*Polynomial.variable(i) for i,(c,s) in enumerate(zip(centers,scales))]
    constraints=list(graph.equalities)+list(graph.inequalities)+list(extra_constraints)
    transformed=[]; products=set(); relaxed=[];omitted=[]
    for constraint in constraints:
        if constraint.relation=='ne':
            omitted.append(constraint.label);continue
        if constraint.relation not in ('eq','ge','gt'):
            raise ValueError('Unknown graph constraint relation')
        if constraint.relation=='gt':relaxed.append(constraint.label)
        p=Polynomial.constant(0)
        for term,coefficient in constraint.polynomial.terms.items():
            if len(term)>2:
                raise ValueError('This relaxation requires a quadratic graph')
            item=Polynomial.constant(coefficient)
            for index in term:item=item*zs[index]
            p=p+item
        products.update(term for term in p.terms if len(term)==2)
        transformed.append((constraint,p))
    product_map={ij:n+k for k,ij in enumerate(sorted(products))}
    names=list(graph.variable_names)+[f'product:{i}:{j}' for i,j in product_map]
    bounds=[(Fraction(-1),Fraction(1)) for _ in range(n)]
    bounds.extend((Fraction(0 if i==j else -1),Fraction(1)) for i,j in product_map)
    lp=PolynomialLP(names,bounds,[],[],[],[],centers,scales,product_map,n,relaxed,omitted)
    def add(row,rhs,equality=False):
        row={i:rational(v) for i,v in row.items() if v};rhs=rational(rhs)
        scale=max([abs(rhs)]+[abs(v) for v in row.values()]+[Fraction(1)])
        row={i:v/scale for i,v in row.items()};rhs/=scale
        if equality:lp.eq_rows.append(row);lp.eq_rhs.append(rhs)
        else:lp.ub_rows.append(row);lp.ub_rhs.append(rhs)
    for constraint,p in transformed:
        row={}
        for term,coefficient in p.terms.items():
            if not term:continue
            index=term[0] if len(term)==1 else product_map[term]
            row[index]=row.get(index,Fraction(0))+coefficient
        rhs=-p.terms.get((),Fraction(0))
        if constraint.relation=='eq':add(row,rhs,True)
        else:add({i:-v for i,v in row.items()},-rhs)
    for (i,j),w in product_map.items():
        if i==j:
            # z^2 >= 2*t*z-t^2 for t=-1,0,1; z^2<=1.
            for t in (-1,0,1):add({i:2*t,w:-1},t*t)
            add({w:1},1)
        else:
            add({i:-1,j:-1,w:-1},1)
            add({i:1,j:1,w:-1},1)
            add({i:1,j:-1,w:1},1)
            add({i:-1,j:1,w:1},1)
    return lp
