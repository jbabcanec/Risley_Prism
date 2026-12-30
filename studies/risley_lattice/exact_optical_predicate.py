"""Construct an exact, branch-preserving instantaneous optical predicate.

This is symbolic algebra, not an inverse optimizer. Arithmetic is represented
by immutable hash-consed circuits. Positive square roots are eliminated into
ternary sign circuits whose leaves are root-free polynomial circuits. The
optical domain guards remain explicit even if their values cancel elsewhere.
"""
from collections import Counter
from fractions import Fraction as F
import time


class ConstructionLimit(RuntimeError):
    pass


class Circuit:
    def __init__(self, max_nodes=500000, seconds=45):
        self.nodes = []; self.masks = []; self.index = {}; self.roots = []
        self.max_nodes = max_nodes; self.deadline = time.monotonic()+seconds
        self.zero = self.const(0); self.one = self.const(1)

    def put(self, key, mask):
        found = self.index.get(key)
        if found is not None: return found
        if len(self.nodes) >= self.max_nodes:
            raise ConstructionLimit('Arithmetic circuit node limit')
        if len(self.nodes) % 1024 == 0 and time.monotonic() > self.deadline:
            raise ConstructionLimit('Symbolic construction time limit')
        idx = len(self.nodes); self.nodes.append(key); self.masks.append(mask)
        self.index[key] = idx
        return idx

    def const(self, value):
        if not isinstance(value, (int,F)) or isinstance(value, bool):
            raise TypeError('Exact integer or Fraction constants only')
        return self.put(('const',F(value)),0)

    def var(self, name):
        if not isinstance(name,str) or not name: raise ValueError('Variable name')
        return self.put(('var',name),0)

    def add(self, *values):
        constant = F(0); terms = {}
        for node in values:
            data = self.nodes[node]
            if data[0] == 'const': constant += data[1]; continue
            if data[0] == 'sum':
                constant += data[1]
                incoming = data[2]
            elif data[0] == 'product':
                factor = data[1]
                base = self.product(F(1),data[2])
                incoming = ((base,factor),)
            else: incoming = ((node,F(1)),)
            for child,coefficient in incoming:
                terms[child] = terms.get(child,F(0))+coefficient
        terms = tuple(sorted((child,c) for child,c in terms.items() if c))
        if not terms: return self.const(constant)
        if constant == 0 and len(terms) == 1:
            child,c = terms[0]
            return self.product(c,((child,1),))
        mask = 0
        for child,_ in terms: mask |= self.masks[child]
        return self.put(('sum',constant,terms),mask)

    def product(self, coefficient, factors):
        coefficient = F(coefficient)
        if coefficient == 0: return self.zero
        powers = Counter(); pending = list(factors)
        while pending:
            child,power = pending.pop()
            if power == 0: continue
            if not isinstance(power,int) or power < 0: raise ValueError('Nonnegative integer powers only')
            data = self.nodes[child]
            if data[0] == 'const': coefficient *= data[1]**power
            elif data[0] == 'product':
                coefficient *= data[1]**power
                pending.extend((i,p*power) for i,p in data[2])
            else: powers[child] += power
        if coefficient == 0: return self.zero
        # r_j^2=R_j is valid on the separately retained real-root domain.
        reductions = []
        for child,power in list(powers.items()):
            data = self.nodes[child]
            if data[0] == 'root' and power >= 2:
                powers[child] = power % 2
                reductions.append((data[2],power//2))
        if reductions:
            return self.product(coefficient,list((i,p) for i,p in powers.items() if p)+reductions)
        powers = tuple(sorted((i,p) for i,p in powers.items() if p))
        if not powers: return self.const(coefficient)
        if coefficient == 1 and len(powers) == 1 and powers[0][1] == 1: return powers[0][0]
        mask = 0
        for child,_ in powers: mask |= self.masks[child]
        return self.put(('product',coefficient,powers),mask)

    def mul(self,*nodes): return self.product(F(1),[(n,1) for n in nodes])
    def neg(self,node): return self.product(F(-1),[(node,1)])
    def sub(self,a,b): return self.add(a,self.neg(b))
    def sq(self,node): return self.product(F(1),[(node,2)])
    def power(self,node,n): return self.product(F(1),[(node,n)])

    def root(self,radicand,name):
        j = len(self.roots)
        node = self.put(('root',j,radicand),self.masks[radicand] | (1 << j))
        self.roots.append((name,node,radicand))
        return node


class SignCompiler:
    """Exact sign elimination assuming all declared radicands are positive.

    The final predicate MUST conjoin every radicand guard. Export refuses a
    polynomial leaf containing any unresolved radical, including lazy ones.
    """
    def __init__(self,circuit):
        self.c = circuit; self.nodes = []; self.index = {}; self.cache = {}; self.splits = {}
        self.constants = {s:self.put(('constant',s)) for s in (-1,0,1)}

    def put(self,key):
        if key in self.index: return self.index[key]
        if len(self.nodes) >= self.c.max_nodes: raise ConstructionLimit('Sign circuit node limit')
        idx = len(self.nodes); self.nodes.append(key); self.index[key] = idx
        return idx

    def value(self,idx):
        data = self.nodes[idx]
        return data[1] if data[0] == 'constant' else None

    def times(self,ids):
        coefficient = 1; powers = Counter()
        for idx in ids:
            val = self.value(idx)
            if val == 0: return self.constants[0]
            if val is not None: coefficient *= val
            else: powers[idx] += 1
        factors = []
        for idx,power in sorted(powers.items()):
            factors.append(idx if power%2 else self.put(('nonzero',idx)))
        if not factors: return self.constants[coefficient]
        if coefficient == 1 and len(factors) == 1: return factors[0]
        return self.put(('product',coefficient,tuple(factors)))

    def pair_multiply(self,left,right,radicand):
        c = self.c; A,B = left; D,E = right
        return (c.add(c.mul(A,D),c.mul(B,E,radicand)),c.add(c.mul(A,E),c.mul(B,D)))

    def split(self,node,j):
        key = (node,j)
        if key in self.splits: return self.splits[key]
        c = self.c
        if not (c.masks[node] & (1 << j)): answer = (node,c.zero)
        else:
            data = c.nodes[node]; radicand = c.roots[j][2]
            if data[0] == 'root':
                if data[1] != j: raise AssertionError('Split must start at the highest root')
                answer = (c.zero,c.one)
            elif data[0] == 'sum':
                left = [c.const(data[1])]; right = []
                for child,coefficient in data[2]:
                    A,B = self.split(child,j)
                    left.append(c.product(coefficient,[(A,1)]))
                    right.append(c.product(coefficient,[(B,1)]))
                answer = (c.add(*left),c.add(*right))
            elif data[0] == 'product':
                answer = (c.const(data[1]),c.zero)
                for child,power in data[2]:
                    factor = self.split(child,j)
                    while power:
                        if power&1: answer = self.pair_multiply(answer,factor,radicand)
                        power >>= 1
                        if power: factor = self.pair_multiply(factor,factor,radicand)
            else: raise AssertionError(data[0])
        self.splits[key] = answer
        return answer

    def sign(self,node):
        if node in self.cache: return self.cache[node]
        c = self.c; data = c.nodes[node]
        if data[0] == 'const':
            val = data[1]; answer = self.constants[(val>0)-(val<0)]
        elif data[0] == 'root': answer = self.constants[1]
        elif c.masks[node] == 0: answer = self.put(('polynomial',node))
        elif data[0] == 'product':
            factors = [self.constants[1 if data[1]>0 else -1]]
            for child,power in data[2]:
                s = self.sign(child)
                factors.append(s if power%2 else self.put(('nonzero',s)))
            answer = self.times(factors)
        else:
            j = c.masks[node].bit_length()-1
            A,B = self.split(node,j)
            sa,sb = self.sign(A),self.sign(B)
            va,vb = self.value(sa),self.value(sb)
            if va == 0: answer = sb
            elif vb == 0 or (va is not None and va == vb): answer = sa
            else:
                norm = c.sub(c.sq(A),c.mul(c.sq(B),c.roots[j][2]))
                sc = self.sign(norm)
                if va is not None and vb is not None: answer = self.times((sa,sc))
                else: answer = self.put(('quadratic_sign',sa,sb,sc))
        self.cache[node] = answer
        return answer

    def export(self,guards):
        """A fully lowered QF sign circuit; no auxiliary real variables."""
        c = self.c
        predicates = [(name,self.sign(expression),tuple(allowed)) for name,expression,allowed in guards]
        sign_live = set(); poly_live = set()
        def arith_visit(n):
            if n in poly_live: return
            poly_live.add(n); data = c.nodes[n]
            if c.masks[n] or data[0] == 'root': raise AssertionError('Uneliminated radical in polynomial output')
            if data[0] in ('sum','product'):
                for child,_ in data[2]: arith_visit(child)
        def sign_visit(n):
            if n in sign_live: return
            sign_live.add(n); data = self.nodes[n]
            if data[0] == 'polynomial': arith_visit(data[1])
            elif data[0] == 'nonzero': sign_visit(data[1])
            elif data[0] == 'product':
                for child in data[2]: sign_visit(child)
            elif data[0] == 'quadratic_sign':
                for child in data[1:]: sign_visit(child)
        for _,idx,_ in predicates: sign_visit(idx)
        degrees = {}
        for n in sorted(poly_live):
            data = c.nodes[n]
            if data[0] == 'const': degrees[n] = 0
            elif data[0] == 'var': degrees[n] = 1
            elif data[0] == 'sum': degrees[n] = max([0]+[degrees[i] for i,_ in data[2]])
            else: degrees[n] = sum(degrees[i]*p for i,p in data[2])
        atoms = [self.nodes[n][1] for n in sign_live if self.nodes[n][0] == 'polynomial']
        return dict(format='quantifier-free-polynomial-sign-circuit-v1',
            arithmetic={str(i):c.nodes[i] for i in sorted(poly_live)},
            signs={str(i):self.nodes[i] for i in sorted(sign_live)},
            conjunction=predicates,
            semantics={'nonzero':'0 if child=0, otherwise +1',
                       'quadratic_sign':'b if a=0; a if b=0 or a=b; otherwise a*c',
                       'polynomial':'exact sign of a root-free polynomial circuit'},
            stats=dict(arithmetic_nodes=len(poly_live),sign_nodes=len(sign_live),
                       polynomial_atoms=len(atoms),guards=len(predicates),
                       max_polynomial_degree_upper=max([0]+[degrees[i] for i in atoms]),
                       all_polynomial_leaves_root_free=True),
            field_divisions=0,quantified_internal_variables=0,
            expanded_CAD_polynomials=False)


def optical_relation(c, prisms=3):
    """Explicit instantaneous two-axis equations and strict domain guards.

    Variables U/W are replaced by the exact rational rotor functions to obtain
    the full18 sampled inverse. No physical parameters are fixed by this step.
    """
    if prisms not in (1,2,3): raise ValueError('One through three symbolic prisms')
    v = {name:c.var(name) for name in
         [f'{kind}{i+1}' for i in range(prisms) for kind in ('U','W','ng')]+
         ['d_W','gap','b_x','b_y','p_x','p_y','y_x','y_y','eta']}
    guards = [('eta',v['eta'],(0,1))]+[(f'ng{i+1}',v[f'ng{i+1}'],(1,)) for i in range(prisms)]
    outputs = []
    for axis in ('x','y'):
        beam = v[f'b_{axis}']; X = beam
        H = c.add(c.one,c.sq(beam))
        Pnum = c.add(v[f'p_{axis}'],c.mul(c.const(6),beam)); Pden = c.one
        for i in range(prisms):
            prefix = f'{axis}{i+1}'
            V,W = (v[f'U{i+1}'],v[f'W{i+1}']) if axis == 'x' else (v[f'W{i+1}'],v[f'U{i+1}'])
            ng = v[f'ng{i+1}']; r = c.add(c.one,c.sq(V),c.sq(W))
            Qrad = c.add(c.one,c.sq(W)); Q = c.root(Qrad,prefix+'_Q')
            Brad = c.sub(c.mul(c.sq(ng),H),c.sq(X)); B = c.root(Brad,prefix+'_B')
            A = c.add(c.mul(Q,X),c.mul(V,B))
            Erad = c.sub(c.mul(r,H),c.sq(A)); E = c.root(Erad,prefix+'_E')
            Xnew = c.sub(c.mul(Q,A),c.mul(V,E))
            Znew = c.add(c.mul(V,A),c.mul(Q,E))
            D = c.sub(c.mul(Q,B),c.mul(V,X))
            guards += [(prefix+'_Q_rad',Qrad,(1,)),(prefix+'_B_rad',Brad,(1,)),
                       (prefix+'_E_rad',Erad,(1,)),(prefix+'_forward',Znew,(1,)),
                       (prefix+'_intersection',D,(-1,1))]
            G = v['d_W'] if i == prisms-1 else v['gap']
            shift = c.add(c.mul(c.const(3),r,X,E),c.mul(G,Xnew,D))
            Pnum = c.add(c.mul(r,B,E,Pnum),c.mul(shift,Pden))
            Pden = c.mul(Znew,D,Pden)
            X,H = Xnew,c.mul(c.sq(r),H)
        residual = c.sub(Pnum,c.mul(v[f'y_{axis}'],Pden))
        band = c.sub(c.mul(c.sq(v['eta']),c.sq(Pden)),c.sq(residual))
        guards += [(axis+'_output_denominator',Pden,(-1,1)),(axis+'_observation_band',band,(0,1))]
        outputs.append(dict(axis=axis,numerator=Pnum,denominator=Pden))
    return dict(variables=v,guards=guards,outputs=outputs,prisms=prisms,
                radical_count=len(c.roots),sample_time_assumed=False,
                native_prior_required=True)


def exact_json(value):
    if isinstance(value,F): return [value.numerator,value.denominator]
    raise TypeError(type(value).__name__)
