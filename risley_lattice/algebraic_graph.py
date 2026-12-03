"""Sparse rational polynomial graph of the sampled reduced Risley model.

Graph construction does not use observations or a true parameter vector. The
18 transformed physical coordinates remain unknown. Polynomial coefficients
are exact Fractions; trigonometric prior endpoints are algebraic descriptors,
not binary64 coefficients. ``witness_from_theta`` and ``evaluate`` are floating
point diagnostics ONLY, not exact root finding or validated certificates.

The time contract is t_k=k*dt with rational dt. The canonical model's np.arange
timestamps need not be those exact rational times. No solver is implemented.

The graph's glass prior is EXACTLY 13/10 <= n_i <= 9/5. model.LO/model.HI
instead store the neighboring binary64 rationals spelled 1.3 and 1.8; their
endpoints are not identical to this exact decimal prior. The floating witness
input screen and numeric prior diagnostic do not certify endpoint membership.
"""
from dataclasses import dataclass
from fractions import Fraction
from collections import Counter
import math
import numpy as np


class Polynomial:
    """Sparse polynomial: sorted repeated variable indices -> Fraction."""
    def __init__(self, terms=None):
        self.terms = {tuple(k): Fraction(v) for k, v in (terms or {}).items() if v}

    @staticmethod
    def constant(value):
        return Polynomial({(): Fraction(value)})

    @staticmethod
    def variable(index):
        return Polynomial({(index,): Fraction(1)})

    @staticmethod
    def cast(value):
        return value if isinstance(value, Polynomial) else Polynomial.constant(value)

    def __add__(self, other):
        terms = self.terms.copy()
        for monomial, coefficient in self.cast(other).terms.items():
            terms[monomial] = terms.get(monomial, Fraction(0)) + coefficient
        return Polynomial(terms)

    __radd__ = __add__

    def __neg__(self):
        return Polynomial({m: -c for m, c in self.terms.items()})

    def __sub__(self, other):
        return self + -self.cast(other)

    def __rsub__(self, other):
        return self.cast(other) + -self

    def __mul__(self, other):
        terms = {}
        for m, c in self.terms.items():
            for n, d in self.cast(other).terms.items():
                key = tuple(sorted(m + n))
                terms[key] = terms.get(key, Fraction(0)) + c*d
        return Polynomial(terms)

    __rmul__ = __mul__

    @property
    def degree(self):
        return max(map(len, self.terms), default=0)

    @property
    def support(self):
        return tuple(sorted({i for monomial in self.terms for i in monomial}))

    def evaluate(self, values):
        return math.fsum(float(c)*math.prod(float(values[i]) for i in m)
                         for m, c in self.terms.items())

    def absolute_sum(self, values):
        return math.fsum(abs(float(c))*math.prod(abs(float(values[i])) for i in m)
                         for m, c in self.terms.items())

    def export(self):
        return [{"monomial": list(m), "numerator": c.numerator,
                 "denominator": c.denominator} for m, c in sorted(self.terms.items())]


@dataclass(frozen=True)
class Constraint:
    label: str
    polynomial: Polynomial
    relation: str  # eq, gt or ne, always compared with zero


@dataclass(frozen=True)
class BoundValue:
    """Exact rational or tan(pi*rational), optionally multiplied by -1."""
    kind: str
    value: Fraction
    sign: int = 1

    def numeric(self):
        value = float(self.value)
        return self.sign*(math.tan(math.pi*value) if self.kind == 'tan_pi' else value)

    def export(self):
        return dict(kind=self.kind, rational=[self.value.numerator, self.value.denominator],
                    sign=self.sign, exact_descriptor=True,
                    root_isolating_representation_implemented=False if self.kind == 'tan_pi' else None)


@dataclass(frozen=True)
class Prior:
    variable: int
    lower: BoundValue
    upper: BoundValue


@dataclass(frozen=True)
class Operation:
    variable: int
    kind: str
    numerator: Polynomial
    denominator: Polynomial | None = None


class AlgebraicGraph:
    def __init__(self, n_samples, dt, quadratic_rotors=False):
        self.n_samples, self.dt = n_samples, dt
        self.quadratic_rotors = quadratic_rotors
        self.variable_names = []
        self.equalities, self.inequalities, self.priors, self.operations = [], [], [], []
        self.output_indices = []
        self.physical_names = []

    def _variable(self, name):
        index = len(self.variable_names)
        self.variable_names.append(name)
        return Polynomial.variable(index)

    @staticmethod
    def _index(variable):
        return next(iter(variable.terms))[0]

    def _equality(self, label, polynomial):
        self.equalities.append(Constraint(label, Polynomial.cast(polynomial), 'eq'))

    def _guard(self, label, polynomial, relation='gt'):
        self.inequalities.append(Constraint(label, Polynomial.cast(polynomial), relation))

    def _assign(self, name, numerator, denominator=None, root=False):
        value = self._variable(name)
        numerator = Polynomial.cast(numerator)
        if root:
            self._equality(name + ':root', value*value-numerator)
            self._guard(name + ':positive', value)
            kind = 'sqrt'
        elif denominator is not None:
            denominator = Polynomial.cast(denominator)
            self._equality(name + ':ratio', value*denominator-numerator)
            kind = 'ratio'
        else:
            self._equality(name + ':value', value-numerator)
            kind = 'value'
        self.operations.append(Operation(self._index(value), kind, numerator, denominator))
        return value

    def witness_from_theta(self, theta):
        """Numerically evaluate this graph; accepts no observations/initial guess."""
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (18,) or not np.isfinite(theta).all():
            raise ValueError('Expected a finite native 18-vector')
        lower = np.array([-3.5]*3+[-18.]*6+[1.3]*3+[50.,2.,-25.,-25.,-5.,-5.])
        upper = np.array([3.5]*3+[18.]*6+[1.8]*3+[200.,15.,25.,25.,5.,5.])
        if np.any(theta < lower) or np.any(theta > upper):
            raise ValueError('Native parameters outside the declared prior')
        values = np.zeros(len(self.variable_names), dtype=float)
        values[:18] = theta
        values[:3] = np.tan(math.pi*float(self.dt)*theta[:3])
        values[3:6] = np.tan(np.deg2rad(theta[3:6]))
        values[6:9] = np.tan(np.deg2rad(theta[6:9])/2)
        values[14:16] = np.tan(np.deg2rad(theta[14:16]))
        for operation in self.operations:
            value = operation.numerator.evaluate(values)
            if operation.kind == 'sqrt':
                if not value > 0:
                    raise ValueError('Nonpositive root branch: '+self.variable_names[operation.variable])
                value = math.sqrt(value)
            elif operation.kind == 'ratio':
                denominator = operation.denominator.evaluate(values)
                if denominator == 0:
                    raise ValueError('Zero denominator: '+self.variable_names[operation.variable])
                value /= denominator
            values[operation.variable] = value
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite graph witness')
        if any((c.polynomial.evaluate(values) <= 0 if c.relation == 'gt'
                else c.polynomial.evaluate(values) == 0) for c in self.inequalities):
            raise ValueError('Witness violates the selected physical branch')
        return values

    def output(self, witness):
        return np.asarray(witness)[np.asarray(self.output_indices, dtype=int)]

    def evaluate(self, witness):
        """Floating diagnostics; neither interval arithmetic nor a proof object."""
        witness = np.asarray(witness, dtype=float)
        if witness.shape != (len(self.variable_names),) or not np.isfinite(witness).all():
            raise ValueError('Wrong/nonfinite witness')
        residuals = [abs(c.polynomial.evaluate(witness)) for c in self.equalities]
        normalized = [r/max(1., c.polynomial.absolute_sum(witness))
                      for r,c in zip(residuals,self.equalities)]
        branch = [(c.label,c.relation,c.polynomial.evaluate(witness)) for c in self.inequalities]
        failed = [label for label, relation, value in branch
                  if (value <= 0 if relation == 'gt' else value == 0)]
        prior_violation = max([0.] + [max(p.lower.numeric()-witness[p.variable],
                                              witness[p.variable]-p.upper.numeric()) for p in self.priors])
        worst = int(np.argmax(normalized))
        return dict(max_absolute_equality_residual=max(residuals),
                    max_scaled_equality_residual=max(normalized),
                    worst_scaled_equation=self.equalities[worst].label,
                    positive_branch_min=min(v for _,r,v in branch if r=='gt'),
                    nongrazing_absolute_min=min(abs(v) for _,r,v in branch if r=='ne'),
                    failed_branches=failed, numeric_prior_violation=prior_violation,
                    floating_diagnostics_only=True, accuracy_certified=False)

    def statistics(self):
        constraints = self.equalities+self.inequalities
        degrees = Counter(c.polynomial.degree for c in constraints)
        return dict(samples=self.n_samples, dt=[self.dt.numerator,self.dt.denominator],
                    quadratic_rotors=self.quadratic_rotors,
                    variables=len(self.variable_names), physical_variables=18,
                    auxiliary_variables=len(self.variable_names)-18,
                    equalities=len(self.equalities), branch_inequalities=len(self.inequalities),
                    prior_intervals=len(self.priors), observations=2*self.n_samples,
                    maximum_degree=max(degrees), degree_histogram=dict(degrees),
                    monomials=sum(len(c.polynomial.terms) for c in constraints),
                    largest_constraint_variable_support=max(len(c.polynomial.support) for c in constraints),
                    polynomial_coefficients='exact rational',
                    prior_endpoint_representation='exact rational/tan(pi*rational) descriptors',
                    observation_constraints_included=False)

    def export_structure(self):
        def export_constraint(constraint):
            return dict(label=constraint.label,relation=constraint.relation,
                        terms=constraint.polynomial.export())
        return dict(statistics=self.statistics(), variables=self.variable_names,
                    physical_names=self.physical_names, output_indices=self.output_indices,
                    equalities=[export_constraint(c) for c in self.equalities],
                    inequalities=[export_constraint(c) for c in self.inequalities],
                    priors=[dict(variable=p.variable,lower=p.lower.export(),upper=p.upper.export())
                            for p in self.priors],
                    grid_contract='Exact rational t_k=k*dt; not silently np.arange timestamps',
                    exact_structure_not_an_evaluated_certificate=True)

    def observation_constraints(self, observations, eta):
        """Exact rational inequalities P-y+eta>=0 and y+eta-P>=0.

        Binary floating inputs are taken as their EXACT stored rational values,
        not asserted noiseless observations of the mathematical model.
        """
        observed = np.asarray(observations)
        if observed.shape != (self.n_samples,2):
            raise ValueError('Observation grid mismatch')
        eta = Fraction(eta)
        if eta < 0:
            raise ValueError('Negative observation allowance')
        constraints = []
        for k,pair in enumerate(self.output_indices):
            for axis,index in enumerate(pair):
                item = observed[k,axis]
                y = Fraction(item.item() if hasattr(item,'item') else item)
                p = Polynomial.variable(index)
                constraints.extend([Constraint(f'data_{k}_{axis}:lower',p-y+eta,'ge'),
                                    Constraint(f'data_{k}_{axis}:upper',y+eta-p,'ge')])
        return constraints


def build_graph(n_samples, dt=Fraction(1,20), *, quadratic_rotors=False):
    """Build a truth-independent sparse graph with an explicit rational grid.

    A supplied float dt is interpreted through its decimal spelling, so .05 is
    1/20. Fraction.from_float(.05) differs from Fraction(1,20); supply the former
    explicitly to select the stored binary-rational step instead. Glass bounds
    are exactly Fraction(13,10) and Fraction(9,5), not binary64 model.LO/HI.
    """
    if not isinstance(n_samples,(int,np.integer)) or isinstance(n_samples,bool) or n_samples < 1:
        raise ValueError('n_samples must be a positive integer')
    dt = Fraction(str(dt)) if isinstance(dt,float) else Fraction(dt)
    if not 0 < dt < Fraction(1,7):
        raise ValueError('Require 0<dt<1/7 for the speed half-angle prior to avoid tangent poles')
    graph = AlgebraicGraph(int(n_samples),dt,quadratic_rotors)
    names = ['h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
             'd_W','gap','b_x','b_y','source_x','source_y']
    physical = [graph._variable(name) for name in names]
    graph.physical_names = names.copy()
    angular = {**{i:Fraction(7,2)*dt for i in range(3)},
               **{i:Fraction(1,10) for i in range(3,6)},
               **{i:Fraction(1,20) for i in range(6,9)},
               **{i:Fraction(5,36) for i in (14,15)}}
    rational = {9:(Fraction(13,10),Fraction(9,5)),10:(Fraction(13,10),Fraction(9,5)),
                11:(Fraction(13,10),Fraction(9,5)),12:(50,200),13:(2,15),16:(-5,5),17:(-5,5)}
    for index in range(18):
        if index in angular:
            radius = angular[index]
            graph.priors.append(Prior(index,BoundValue('tan_pi',radius,-1),BoundValue('tan_pi',radius)))
        else:
            lo,hi = rational[index]
            graph.priors.append(Prior(index,BoundValue('rational',Fraction(lo)),BoundValue('rational',Fraction(hi))))
    h,a,p,glass = physical[:3],physical[3:6],physical[6:9],physical[9:12]
    dW,gap = physical[12:14]
    phase_squares,step_cos,step_sin = [],[],[]
    if quadratic_rotors:
        for i in range(3):
            h2 = graph._assign(f'H2_{i}',h[i]*h[i])
            p2 = graph._assign(f'P2_{i}',p[i]*p[i])
            cosine = graph._assign(f'cstep_{i}',1-h2,1+h2)
            sine = graph._assign(f'sstep_{i}',2*h[i],1+h2)
            phase_squares.append(p2)
            step_cos.append(cosine)
            step_sin.append(sine)
    radii = [graph._assign(f'R_{i}',1+a[i]*a[i],root=True) for i in range(3)]
    invglass = [graph._assign(f'invn_{i}',1,glass[i]) for i in range(3)]
    rotors = []
    for i in range(3):
        states = []
        p2 = phase_squares[i] if quadratic_rotors else p[i]*p[i]
        U = graph._assign(f'U_{i}_0',a[i]*(1-p2),1+p2)
        W = graph._assign(f'W_{i}_0',2*a[i]*p[i],1+p2)
        states.append((U,W))
        for k in range(1,n_samples):
            if quadratic_rotors:
                Unew = graph._assign(f'U_{i}_{k}',step_cos[i]*U-step_sin[i]*W)
                Wnew = graph._assign(f'W_{i}_{k}',step_sin[i]*U+step_cos[i]*W)
            else:
                Unew = graph._assign(f'U_{i}_{k}',(1-h[i]*h[i])*U-2*h[i]*W,1+h[i]*h[i])
                Wnew = graph._assign(f'W_{i}_{k}',2*h[i]*U+(1-h[i]*h[i])*W,1+h[i]*h[i])
            U,W = Unew,Wnew
            states.append((U,W))
        for k,(U,W) in enumerate(states):
            graph._equality(f'rotor_norm_{i}_{k}',U*U+W*W-a[i]*a[i])
        rotors.append(states)
    zero,one = Polynomial.constant(0),Polynomial.constant(1)
    base_heights = [Polynomial.constant(6),Polynomial.constant(9),9+gap,
                    12+gap,12+2*gap,15+2*gap,15+2*gap+dW]
    output = [[None,None] for _ in range(n_samples)]
    for axis in range(2):
        beam = physical[14+axis]
        norm = graph._assign(f'beam_norm_{axis}',1+beam*beam,root=True)
        X0 = graph._assign(f'beam_X_{axis}',beam,norm)
        Z0 = graph._assign(f'beam_Z_{axis}',1,norm)
        graph._guard(f'beam_Z_{axis}:forward',Z0)
        P0 = graph._assign(f'entry_P_{axis}',physical[16+axis]+6*beam)
        H0 = Polynomial.constant(6)
        for k in range(n_samples):
            faces = []
            for i in range(3):
                U,W = rotors[i][k]
                V,secondary = (U,W) if axis==0 else (W,U)
                Q = graph._assign(f'Q_{axis}_{i}_{k}',1+secondary*secondary,root=True)
                sine = graph._assign(f'sin_{axis}_{i}_{k}',V,radii[i])
                cosine = graph._assign(f'cos_{axis}_{i}_{k}',Q,radii[i])
                faces.append((sine,cosine,V,Q))
            flat = (zero,one,zero,one)
            interfaces = [flat,faces[0],flat,faces[1],flat,faces[2],flat]
            X,Z,P,H = X0,Z0,P0,H0
            for j in range(6):
                prefix = f'ray_{axis}_{k}_{j}'
                sine,cosine,_,_ = interfaces[j]
                nr = invglass[j//2] if j%2==0 else glass[j//2]
                w = graph._assign(prefix+'_w',-cosine*X-sine*Z)
                v = graph._assign(prefix+'_v',nr*w)
                chi = graph._assign(prefix+'_chi',1-v*v,root=True)
                Xout = graph._assign(prefix+'_X',-cosine*v-sine*chi)
                Zout = graph._assign(prefix+'_Z',-sine*v+cosine*chi)
                graph._guard(prefix+':forward',Zout)
                graph._equality(prefix+':unit',Xout*Xout+Zout*Zout-1)
                _,_,Vnext,Qnext = interfaces[j+1]
                denominator = graph._assign(prefix+'_den',Qnext*Zout-Vnext*Xout)
                graph._guard(prefix+':nongrazing',denominator,'ne')
                path = graph._assign(prefix+'_lambda',Qnext*(base_heights[j+1]-H)+Vnext*P,denominator)
                Pnext = graph._assign(prefix+'_P',P+path*Xout)
                Hnext = graph._assign(prefix+'_H',H+path*Zout)
                graph._equality(prefix+':surface',Qnext*(Hnext-base_heights[j+1])-Vnext*Pnext)
                X,Z,P,H = Xout,Zout,Pnext,Hnext
            output[k][axis] = graph._index(P)
    graph.output_indices = output
    return graph
