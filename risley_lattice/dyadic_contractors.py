"""Outward-dyadic shared polynomial propagation without fraction-growth stops.

This is the same term-isolation outer contractor as polynomial_contractors,
with rational floor/ceiling rounding after arithmetic. It loses precision,
never compatible points. Nonempty boxes and resource limits remain unresolved.
The original exact-fraction implementation and its recorded evidence are kept.
"""
from collections import deque
from fractions import Fraction as F

from .polynomial_contractors import (PolynomialContractorNetwork, _Ops,
                                    _Empty, _intersection)
from .validated_arithmetic import DyadicContext


class OutwardDyadicOps(_Ops):
    def __init__(self, bits=80):
        if type(bits) is not int or not 8 <= bits <= 512:
            raise ValueError('dyadic_bits must be an integer between 8 and 512')
        self.bits, self.scale, self.roundings = bits, 1 << bits, 0

    def check(self, interval):
        lo, hi = interval
        # Integer floor/ceiling of exact rational products: no floating point.
        lo_scaled, hi_scaled = lo*self.scale, hi*self.scale
        lower = F(lo_scaled.numerator//lo_scaled.denominator, self.scale)
        upper = F(-((-hi_scaled.numerator)//hi_scaled.denominator), self.scale)
        if lower != lo or upper != hi:
            self.roundings += 1
        return lower, upper


class DyadicPolynomialContractorNetwork(PolynomialContractorNetwork):
    def contract(self, bounds, *, max_steps=10000, dyadic_bits=80,
                 sqrt_bits=96, include_events=False):
        """Intersect necessary constraints; round only enclosing arithmetic.

        Initial and retained bounds remain exact rational endpoints. Branch
        exclusions require a strict exact sign contradiction of the computed
        outward range. Products with a zero-containing divisor are skipped.
        """
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError('Nonnegative integer step budget required')
        if type(sqrt_bits) is not int or sqrt_bits < 32:
            raise ValueError('At least 32 square-root fractional bits required')
        ops, roots = OutwardDyadicOps(dyadic_bits), DyadicContext(sqrt_bits)
        box = self._box(bounds)
        original = tuple(box)
        queue = deque(range(len(self.constraints)))
        queued = set(queue)
        visits, zero_divisions, changes, events = 0, 0, 0, []
        termination, excluded = 'fixed_point', None

        def update(v, candidate, ci, method):
            nonlocal changes
            clipped = _intersection(box[v], ops.check(candidate))
            if clipped is None:
                raise _Empty('empty_coordinate_intersection', dict(variable=v,current=box[v],candidate=candidate))
            if clipped != box[v]:
                if include_events:
                    events.append(dict(constraint=ci,variable=v,before=box[v],after=clipped,method=method))
                box[v] = clipped
                changes += 1
                for dependency in sorted(self.dependencies[v]):
                    if dependency not in queued:
                        queue.append(dependency)
                        queued.add(dependency)

        ci = None
        try:
            while queue:
                if visits >= max_steps:
                    termination = 'step_limit'
                    break
                ci = queue.popleft()
                queued.remove(ci)
                visits += 1
                c = self.constraints[ci]
                self._check_relation(c,self._range(c,box,ops))
                if c.relation == 'ne':
                    continue
                for j,(monomial,coefficient) in enumerate(c.terms):
                    if not monomial:
                        continue
                    other = (F(0),F(0))
                    for k,(m,a) in enumerate(c.terms):
                        if k != j:
                            other = ops.add(other,self._term(m,a,box,ops))
                    current = self._term(monomial,coefficient,box,ops)
                    target = ((-other[1],-other[0]) if c.relation == 'eq'
                              else (-other[1],current[1]))
                    target = _intersection(current,target)
                    if target is None:
                        raise _Empty('empty_term_intersection',dict(term=monomial,current=current,other=other))
                    target = ops.div(target,(coefficient,coefficient))
                    assert target is not None
                    if len(monomial) == 1:
                        update(monomial[0],target,ci,'linear_term')
                    elif monomial[0] == monomial[1]:
                        v = monomial[0]
                        positive = _intersection(target,(F(0),max(F(0),target[1])))
                        if positive is None:
                            raise _Empty('negative_square',dict(variable=v,target=target))
                        ri = roots.interval(*positive).sqrt()
                        lo,hi = ri.lower,ri.upper
                        pieces=[part for branch in ((-hi,-lo),(lo,hi))
                                if (part:=_intersection(box[v],branch)) is not None]
                        if not pieces:
                            raise _Empty('empty_square_preimage',dict(variable=v,target=target))
                        update(v,(min(p[0] for p in pieces),max(p[1] for p in pieces)),ci,'square_preimage_hull')
                    else:
                        i,jvar = monomial
                        for v,denominator in ((i,jvar),(jvar,i)):
                            candidate = ops.div(target,box[denominator])
                            if candidate is None:
                                zero_divisions += 1
                            else:
                                update(v,candidate,ci,'product_division')
                self._check_relation(c,self._range(c,box,ops))
        except _Empty as error:
            termination='proved_exclusion'
            excluded=dict(constraint=ci,label=None if ci is None else self.constraints[ci].label,
                          reason=error.reason,detail=error.detail)
        changed=[i for i,pair in enumerate(box) if pair != original[i]]
        result=dict(status='excluded' if excluded else 'unresolved',termination=termination,
            box=None if excluded else tuple(box),compatible_points_preserved=True,
            physical_existence_claimed=False,constraint_visits=visits,bound_updates=changes,
            changed_indices=changed,changed_shared_indices=[i for i in changed if i in self.shared_indices],
            skipped_zero_containing_divisions=zero_divisions,pending_constraint_count=len(queue),
            exclusion=excluded,retained_coordinate_count=len(box),shared_indices=self.shared_indices,
            dyadic_bits=dyadic_bits,outward_rounding_operations=ops.roundings)
        if include_events:
            result['events']=events
        return result

    def cid(self,bounds,coordinate,*,slices=2,max_steps=10000,max_total_steps=50000,
            dyadic_bits=80,sqrt_bits=96):
        """Closed slices cover the parent; unprocessed slices stay unresolved."""
        if type(coordinate) is not int or coordinate not in self.shared_indices:
            raise ValueError('CID coordinate must be a declared shared coordinate')
        if type(slices) is not int or slices<1 or type(max_total_steps) is not int or max_total_steps<0:
            raise ValueError('Positive slice count and nonnegative visit budget required')
        box=self._box(bounds)
        lo,hi=box[coordinate]
        cuts=[lo+(hi-lo)*F(i,slices) for i in range(slices+1)]
        branches,survivors,used=[],[],0
        for i in range(slices):
            child=list(box)
            child[coordinate]=(cuts[i],cuts[i+1])
            result=self.contract(child,max_steps=min(max_steps,max(0,max_total_steps-used)),
                dyadic_bits=dyadic_bits,sqrt_bits=sqrt_bits)
            used+=result['constraint_visits']
            branches.append(result)
            if result['status']!='excluded':survivors.append(result['box'])
        hull=None if not survivors else tuple((min(b[j][0] for b in survivors),
            max(b[j][1] for b in survivors)) for j in range(len(box)))
        limited=any(b['termination']=='step_limit' for b in branches)
        return dict(status='excluded' if hull is None else 'unresolved',box=hull,
            termination='proved_exclusion' if hull is None else 'resource_limit' if limited else 'survivor_hull',
            compatible_points_preserved=True,physical_existence_claimed=False,
            coordinate=coordinate,slices=slices,surviving_slices=len(survivors),
            constraint_visits=used,branches=branches,
            changed_indices=[] if hull is None else [j for j in range(len(box)) if hull[j]!=box[j]],
            retained_coordinate_count=len(box),shared_indices=self.shared_indices)
