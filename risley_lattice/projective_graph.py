"""Compact quadratic OUTER graph of the reduced sampled Risley inverse.

All eighteen physical coordinates remain unknown. Projective ray points replace
unbounded positions/path lengths; strict TIR/forward/nongrazing guards are closed
or dropped only to enlarge the feasible set. Feasibility is NOT a physical
existence certificate. Exact rational bounds include the original binary64
glass-prior endpoints. The implemented time contract is exactly t_k=k/20.

Rational bounds are mathematically proved outer bounds, not fitted from data.
Witness evaluation is an ordinary floating-point diagnostic of the finite
physical branch. See paper/PROJECTIVE_LIFT.md for the scope and proofs.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import math
import numpy as np

from .algebraic_graph import AlgebraicGraph, Polynomial, Constraint, Prior, BoundValue
from .model import LO, HI


@dataclass(frozen=True)
class ProjectiveIntersection:
    variables: tuple
    line: tuple
    plane: tuple


def _rational(value):
    if isinstance(value,np.generic):
        value = value.item()
    return F(value)


class ProjectiveGraph(AlgebraicGraph):
    def __init__(self,n_samples,dt,length_scale):
        super().__init__(n_samples,dt,quadratic_rotors=True)
        self.length_scale = F(length_scale)
        self.rational_bounds = {}
        self.output_scale_indices = []
        self.output_height_indices = []

    def _bound(self,variable,lo,hi):
        self.rational_bounds[self._index(variable)] = (F(lo),F(hi))
        return variable

    def _assign_bounded(self,name,numerator,bounds,denominator=None,root=False):
        return self._bound(self._assign(name,numerator,denominator,root),*bounds)

    def _guard(self,label,polynomial,relation='gt'):
        # Positive-root and forward guards are closed only as an OUTER model.
        super()._guard(label,polynomial,'ge' if relation=='gt' else relation)

    def _intersection(self,prefix,line,plane):
        point = tuple(self._bound(self._variable(prefix+suffix),*bounds)
                      for suffix,bounds in zip(('_p','_h','_s'),((-1,1),(-1,1),(0,1))))
        self._equality(prefix+':line',sum((a*b for a,b in zip(line,point)),0))
        self._equality(prefix+':plane',sum((a*b for a,b in zip(plane,point)),0))
        self._equality(prefix+':sphere',sum((a*a for a in point),0)-1)
        self._guard(prefix+':nonnegative_scale',point[2])
        self.operations.append(ProjectiveIntersection(tuple(map(self._index,point)),line,plane))
        return point

    def witness_from_theta(self,theta):
        """Numerical physical-branch witness, not a validated feasibility proof."""
        theta = np.asarray(theta,dtype=float)
        if (theta.shape!=(18,) or not np.isfinite(theta).all() or
                np.any(theta<LO) or np.any(theta>HI)):
            raise ValueError('Expected a native vector in the original binary64 prior')
        values = np.zeros(len(self.variable_names))
        values[:18] = theta
        values[:3] = np.tan(math.pi*float(self.dt)*theta[:3])
        values[3:6] = np.tan(np.deg2rad(theta[3:6]))
        values[6:9] = np.tan(np.deg2rad(theta[6:9])/2)
        values[14:16] = np.tan(np.deg2rad(theta[14:16]))
        for operation in self.operations:
            if isinstance(operation,ProjectiveIntersection):
                line = [p.evaluate(values) for p in operation.line]
                plane = [p.evaluate(values) for p in operation.plane]
                cross = [line[1]*plane[2]-line[2]*plane[1],
                         line[2]*plane[0]-line[0]*plane[2],
                         line[0]*plane[1]-line[1]*plane[0]]
                norm = math.hypot(*cross)
                if norm==0 or cross[2]==0:
                    raise ValueError('Degenerate/infinite projective physical-branch witness')
                sign = 1. if cross[2]>0 else -1.
                for index,value in zip(operation.variables,cross):
                    values[index] = sign*value/norm
                continue
            value = operation.numerator.evaluate(values)
            if operation.kind=='sqrt':
                if value<=0:
                    raise ValueError('Nonpositive physical root in numerical witness')
                value = math.sqrt(value)
            elif operation.kind=='ratio':
                denominator = operation.denominator.evaluate(values)
                if denominator==0:
                    raise ValueError('Zero numerical witness denominator')
                value /= denominator
            values[operation.variable] = value
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite numerical witness')
        # This evaluator supplies only the original strictly transmitted branch.
        for constraint in self.inequalities:
            if (constraint.label.endswith(':forward') and
                    constraint.polynomial.evaluate(values)<=0):
                raise ValueError('Nonforward numerical physical witness')
        return values

    def output(self,witness):
        witness = np.asarray(witness,dtype=float)
        scales = witness[np.asarray(self.output_scale_indices)]
        if np.any(scales<=0):
            raise ValueError('Cannot decode an infinite or negative-scale endpoint')
        return float(self.length_scale)*witness[np.asarray(self.output_indices)]/scales

    def evaluate(self,witness):
        witness = np.asarray(witness,dtype=float)
        if witness.shape!=(len(self.variable_names),) or not np.isfinite(witness).all():
            raise ValueError('Wrong/nonfinite witness')
        residuals = [abs(c.polynomial.evaluate(witness)) for c in self.equalities]
        scaled = [r/max(1.,c.polynomial.absolute_sum(witness))
                  for r,c in zip(residuals,self.equalities)]
        failed = [c.label for c in self.inequalities if c.polynomial.evaluate(witness)<0]
        violations = [max(float(lo)-witness[i],witness[i]-float(hi),0.)
                      for i,(lo,hi) in self.rational_bounds.items()]
        return dict(max_absolute_equality_residual=max(residuals),
                    max_scaled_equality_residual=max(scaled),
                    worst_scaled_equation=self.equalities[int(np.argmax(scaled))].label,
                    failed_closed_guards=failed,max_numeric_bound_violation=max(violations),
                    floating_diagnostics_only=True,physical_existence_certified=False)

    def statistics(self):
        result = super().statistics()
        result.update(projective_outer_graph=True,rationally_bounded_variables=len(self.rational_bounds),
                      length_scale=[self.length_scale.numerator,self.length_scale.denominator],
                      no_physical_position_or_path_auxiliaries=True,
                      physical_equivalence_of_closed_graph=False,
                      auxiliary_values_unique_at_degenerate_boundary=False)
        return result

    def export_structure(self):
        result = super().export_structure()
        result.update(rational_bounds={str(i):[[lo.numerator,lo.denominator],[hi.numerator,hi.denominator]]
                                       for i,(lo,hi) in self.rational_bounds.items()},
                      output_scale_indices=self.output_scale_indices,
                      output_height_indices=self.output_height_indices,
                      scope='Compact closed OUTER graph; boundary components may be spurious',
                      glass_prior='Exact stored binary64 LO/HI endpoints, not silently 13/10..9/5')
        return result

    def observation_constraints(self,observations,eta):
        y = np.asarray(observations)
        eta = _rational(eta)
        if y.shape!=(self.n_samples,2) or eta<0:
            raise ValueError('Observation grid/allowance mismatch')
        constraints = []
        for k in range(self.n_samples):
            for axis in range(2):
                p = Polynomial.variable(self.output_indices[k][axis])
                s = Polynomial.variable(self.output_scale_indices[k][axis])
                value = _rational(y[k,axis])
                constraints.extend([Constraint(f'data_{k}_{axis}:lower',self.length_scale*p-(value-eta)*s,'ge'),
                                    Constraint(f'data_{k}_{axis}:upper',(value+eta)*s-self.length_scale*p,'ge')])
        return constraints

    def tightened_bounds(self,observations,eta):
        """Exact data-derived endpoint bounds; no imposed nongrazing margin.

        The workpiece plane + finite observation bands + unit sphere exclude
        endpoint s=0. For v=1+(Y/L)^2+(245/L)^2, s>=1/sqrt(v)>=1/v.
        """
        y = np.asarray(observations)
        eta = _rational(eta)
        if y.shape!=(self.n_samples,2) or eta<0:
            raise ValueError('Observation grid/allowance mismatch')
        bounds = self.rational_bounds.copy()
        for k in range(self.n_samples):
            for axis in range(2):
                value = _rational(y[k,axis])
                Y = abs(value)+eta
                v = 1+(Y/self.length_scale)**2+(F(245)/self.length_scale)**2
                smin = 1/v
                bounds[self.output_scale_indices[k][axis]] = (smin,F(1))
                lower,upper = (value-eta)/self.length_scale,(value+eta)/self.length_scale
                products = (lower*smin,lower,upper*smin,upper)
                bounds[self.output_indices[k][axis]] = (max(F(-1),min(products)),min(F(1),max(products)))
                bounds[self.output_height_indices[k][axis]] = (F(69)*smin/self.length_scale,F(245)/self.length_scale)
        return bounds


def build_projective_graph(n_samples,dt=F(1,20),*,length_scale=256):
    """Build a bounded quadratic outer graph, presently for t_k=k/20 only."""
    if not isinstance(n_samples,(int,np.integer)) or isinstance(n_samples,bool) or n_samples<1:
        raise ValueError('Positive integer sample count required')
    dt = F(str(dt)) if isinstance(dt,float) else F(dt)
    if dt!=F(1,20) or F(length_scale)!=256:
        raise ValueError('Current proved rational bounds require dt=1/20 and length_scale=256')
    g = ProjectiveGraph(int(n_samples),dt,length_scale)
    B = g._assign_bounded
    names = ['h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
             'd_W','gap','b_x','b_y','source_x','source_y']
    native = [g._variable(name) for name in names]
    g.physical_names = names.copy()
    angular = {**{i:(F(7,40),F(2,3)) for i in range(3)},
               **{i:(F(1,10),F(1,3)) for i in range(3,6)},
               **{i:(F(1,20),F(1,6)) for i in range(6,9)},
               **{i:(F(5,36),F(1,2)) for i in (14,15)}}
    for index,variable in enumerate(native):
        if index in angular:
            angle,bound = angular[index]
            g.priors.append(Prior(index,BoundValue('tan_pi',angle,-1),BoundValue('tan_pi',angle)))
            g._bound(variable,-bound,bound)
        else:
            lo,hi = F.from_float(float(LO[index])),F.from_float(float(HI[index]))
            g.priors.append(Prior(index,BoundValue('rational',lo),BoundValue('rational',hi)))
            g._bound(variable,lo,hi)
    h,a,p,glass = native[:3],native[3:6],native[6:9],native[9:12]
    dW,gap = native[12:14]
    phase_squares,step_cos,step_sin = [],[],[]
    for i in range(3):
        h2 = B(f'H2_{i}',h[i]*h[i],(0,F(4,9)))
        p2 = B(f'P2_{i}',p[i]*p[i],(0,F(1,36)))
        cosine = B(f'cstep_{i}',1-h2,(F(5,13),1),1+h2)
        sine = B(f'sstep_{i}',2*h[i],(-F(12,13),F(12,13)),1+h2)
        phase_squares.append(p2);step_cos.append(cosine);step_sin.append(sine)
    R = [B(f'R_{i}',1+a[i]*a[i],(1,F(17,16)),root=True) for i in range(3)]
    reciprocal = [B(f'invn_{i}',1,(1/g.rational_bounds[9+i][1],1/g.rational_bounds[9+i][0]),glass[i])
                  for i in range(3)]
    rotors = []
    for i in range(3):
        p2 = phase_squares[i]
        U = B(f'U_{i}_0',a[i]*(1-p2),(-F(1,3),F(1,3)),1+p2)
        W = B(f'W_{i}_0',2*a[i]*p[i],(-F(1,3),F(1,3)),1+p2)
        states = [(U,W)]
        for k in range(1,n_samples):
            Un = B(f'U_{i}_{k}',step_cos[i]*U-step_sin[i]*W,(-F(1,3),F(1,3)))
            Wn = B(f'W_{i}_{k}',step_sin[i]*U+step_cos[i]*W,(-F(1,3),F(1,3)))
            U,W = Un,Wn;states.append((U,W))
        for k,(U,W) in enumerate(states):
            g._equality(f'rotor_norm_{i}_{k}',U*U+W*W-a[i]*a[i])
        rotors.append(states)
    zero,one = Polynomial.constant(0),Polynomial.constant(1)
    base_heights = [Polynomial.constant(6),Polynomial.constant(9),9+gap,12+gap,
                    12+2*gap,15+2*gap,15+2*gap+dW]
    out = [[None,None] for _ in range(n_samples)]
    outH = [[None,None] for _ in range(n_samples)]
    outS = [[None,None] for _ in range(n_samples)]
    for axis in range(2):
        beam = native[14+axis]
        norm = B(f'beam_norm_{axis}',1+beam*beam,(1,F(9,8)),root=True)
        X0 = B(f'beam_X_{axis}',beam,(-F(1,2),F(1,2)),norm)
        Z0 = B(f'beam_Z_{axis}',1,(F(8,9),1),norm)
        g._guard(f'beam_Z_{axis}:forward',Z0)
        entry = (native[16+axis]+6*beam)*F(1,256)
        v0 = 1+F(8,256)**2+F(6,256)**2
        normP = B(f'entry_norm_{axis}',1+entry*entry+F(6,256)**2,(1,v0),root=True)
        P0 = B(f'entry_p_{axis}',entry,(-F(1,32),F(1,32)),normP)
        H0 = B(f'entry_h_{axis}',F(6,256),(F(6,256)/v0,F(6,256)),normP)
        S0 = B(f'entry_s_{axis}',1,(1/v0,1),normP)
        for k in range(n_samples):
            faces = []
            for i in range(3):
                U,W = rotors[i][k]
                V,secondary = (U,W) if axis==0 else (W,U)
                Q = B(f'Q_{axis}_{i}_{k}',1+secondary*secondary,(1,F(17,16)),root=True)
                sine = B(f'sin_{axis}_{i}_{k}',V,(-F(1,3),F(1,3)),R[i])
                cosine = B(f'cos_{axis}_{i}_{k}',Q,(F(16,17),1),R[i])
                faces.append((sine,cosine,V,Q))
            flat = (zero,one,zero,one)
            interfaces = [flat,faces[0],flat,faces[1],flat,faces[2],flat]
            X,Z,P,H,S = X0,Z0,P0,H0,S0
            for j in range(6):
                prefix = f'ray_{axis}_{k}_{j}'
                sine,cosine,_,_ = interfaces[j]
                nr = reciprocal[j//2] if j%2==0 else glass[j//2]
                w = B(prefix+'_w',-cosine*X-sine*Z,(-1,1))
                v = B(prefix+'_v',nr*w,(-1,1))
                chi = B(prefix+'_chi',1-v*v,(0,1),root=True)
                Xout = B(prefix+'_X',-cosine*v-sine*chi,(-1,1))
                Zout = B(prefix+'_Z',-sine*v+cosine*chi,(0,1))
                g._guard(prefix+':forward',Zout)
                g._equality(prefix+':unit',Xout*Xout+Zout*Zout-1)
                _,_,Vnext,Qnext = interfaces[j+1]
                l1 = B(prefix+'_line1',S*Zout,(0,1))
                l2 = B(prefix+'_line2',-S*Xout,(-1,1))
                l3 = B(prefix+'_line3',Xout*H-Zout*P,(-1,1))
                planeA = B(prefix+'_planeA',Qnext*base_heights[j+1]*F(1,256),(0,2))
                P,H,S = g._intersection(prefix,(l1,l2,l3),(-Vnext,Qnext,-planeA))
                X,Z = Xout,Zout
            out[k][axis],outH[k][axis],outS[k][axis] = map(g._index,(P,H,S))
    g.output_indices,g.output_height_indices,g.output_scale_indices = out,outH,outS
    if len(g.rational_bounds)!=len(g.variable_names):
        raise AssertionError('Unbounded graph variable')
    if any(c.polynomial.degree>2 for c in g.equalities+g.inequalities):
        raise AssertionError('Nonquadratic constraint')
    return g
