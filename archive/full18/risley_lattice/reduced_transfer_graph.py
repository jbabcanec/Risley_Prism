"""Quadratic full-18 outer graph with exact prism/position elimination.

No internal ray positions, heights, glass directions or path lengths occur.
All four affine geometry/source coordinates remain unknown. The numerical
witness evaluator is a parity diagnostic, not a physical-existence certificate.
See paper/PRISM_ELIMINATION.md and paper/RAY_TRANSFER_ELIMINATION.md.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import math
import numpy as np

from .algebraic_graph import AlgebraicGraph, Polynomial, Constraint, Prior, BoundValue
from .model import LO, HI


def _rational(value):
    return F(value.item() if isinstance(value, np.generic) else value)


@dataclass(frozen=True)
class PrismExit:
    xout: int
    zout: int
    xin: Polynomial
    glass_vertical_scaled: Polynomial
    primary: Polynomial
    normal_q: Polynomial


class ReducedTransferGraph(AlgebraicGraph):
    def __init__(self, samples):
        super().__init__(samples, F(1, 20), quadratic_rotors=True)
        self.rational_bounds = {}

    def _bound(self, variable, lo, hi):
        self.rational_bounds[self._index(variable)] = (F(lo), F(hi))
        return variable

    def _assign_bounded(self, name, numerator, bounds, denominator=None, root=False):
        return self._bound(self._assign(name, numerator, denominator, root), *bounds)

    def _guard(self, label, polynomial, relation='gt'):
        super()._guard(label, polynomial, 'ge' if relation == 'gt' else relation)

    def witness_from_theta(self, theta):
        theta = np.asarray(theta, dtype=float)
        if (theta.shape != (18,) or not np.isfinite(theta).all() or
                np.any(theta < LO) or np.any(theta > HI)):
            raise ValueError('Expected a native vector in the original prior')
        values = np.zeros(len(self.variable_names))
        values[:18] = theta
        values[:3] = np.tan(math.pi * float(self.dt) * theta[:3])
        values[3:6] = np.tan(np.deg2rad(theta[3:6]))
        values[6:9] = np.tan(np.deg2rad(theta[6:9])/2)
        values[14:16] = np.tan(np.deg2rad(theta[14:16]))
        for op in self.operations:
            if isinstance(op, PrismExit):
                x, B, V, Q = [p.evaluate(values) for p in
                              (op.xin, op.glass_vertical_scaled, op.primary, op.normal_q)]
                R2 = Q*Q + V*V
                tangent = Q*x + V*B
                discriminant = R2 - tangent*tangent
                if discriminant <= 0:
                    raise ValueError('Nonpositive transmitted root')
                normal = math.sqrt(discriminant)
                values[op.xout] = (Q*tangent - V*normal)/R2
                values[op.zout] = (V*tangent + Q*normal)/R2
                if values[op.zout] <= 0:
                    raise ValueError('Nonforward exit direction')
                continue
            value = op.numerator.evaluate(values)
            if op.kind == 'sqrt':
                if value <= 0:
                    raise ValueError('Nonpositive physical square root')
                value = math.sqrt(value)
            elif op.kind == 'ratio':
                den = op.denominator.evaluate(values)
                if den == 0:
                    raise ValueError('Zero witness denominator')
                value /= den
            values[op.variable] = value
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite witness')
        return values

    def evaluate(self, witness):
        values = np.asarray(witness, dtype=float)
        if values.shape != (len(self.variable_names),) or not np.isfinite(values).all():
            raise ValueError('Wrong/nonfinite witness')
        residuals = [abs(c.polynomial.evaluate(values)) /
                     max(1., c.polynomial.absolute_sum(values)) for c in self.equalities]
        return dict(max_scaled_equality_residual=max(residuals),
                    worst_scaled_equation=self.equalities[int(np.argmax(residuals))].label,
                    failed_closed_guards=[c.label for c in self.inequalities
                                          if c.polynomial.evaluate(values) < 0],
                    max_numeric_bound_violation=max(max(float(lo)-values[i], values[i]-float(hi), 0.)
                        for i, (lo, hi) in self.rational_bounds.items()),
                    floating_diagnostics_only=True, physical_existence_certified=False)

    def observation_constraints(self, observations, eta):
        observations = np.asarray(observations)
        eta = _rational(eta)
        if observations.shape != (self.n_samples, 2) or eta < 0:
            raise ValueError('Observation shape or allowance')
        result = []
        for k in range(self.n_samples):
            for axis in range(2):
                y = _rational(observations[k, axis])
                p = Polynomial.variable(self.output_indices[k][axis])
                result.extend([Constraint(f'data_{k}_{axis}:lower', p-y+eta, 'ge'),
                               Constraint(f'data_{k}_{axis}:upper', y+eta-p, 'ge')])
        return result

    def tightened_bounds(self, observations, eta):
        self.observation_constraints(observations, eta)
        eta = _rational(eta)
        bounds = dict(self.rational_bounds)
        for k in range(self.n_samples):
            for axis in range(2):
                i = self.output_indices[k][axis]
                y = _rational(observations[k, axis])
                lo, hi = bounds[i]
                bounds[i] = (max(lo, y-eta), min(hi, y+eta))
                if bounds[i][0] > bounds[i][1]:
                    raise ValueError('Observations outside derived output enclosure')
        return bounds

    def statistics(self):
        result = super().statistics()
        result.update(rationally_bounded_variables=len(self.rational_bounds),
                      internal_position_variables=0, internal_glass_direction_variables=0,
                      physical_parameters_fixed=0, closed_outer_graph=True,
                      full_model_equivalence_formalized=False)
        return result


def build_reduced_transfer_graph(n_samples):
    if not isinstance(n_samples, (int, np.integer)) or isinstance(n_samples, bool) or n_samples < 1:
        raise ValueError('Positive integer sample count required')
    g = ReducedTransferGraph(int(n_samples))
    Bnd = g._assign_bounded
    names = ['h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
             'd_W','gap','b_x','b_y','source_x','source_y']
    native = [g._variable(name) for name in names]
    g.physical_names = names.copy()
    angular = {**{i:F(2,3) for i in range(3)}, **{i:F(1,3) for i in range(3,6)},
               **{i:F(1,6) for i in range(6,9)}, 14:F(1,2), 15:F(1,2)}
    for i, variable in enumerate(native):
        lo, hi = (-angular[i], angular[i]) if i in angular else (F(float(LO[i])), F(float(HI[i])))
        g._bound(variable, lo, hi)
        g.priors.append(Prior(i, BoundValue('rational',lo), BoundValue('rational',hi)))
    nu = F(181,100)
    a2, rho, rotors = [], [], []
    for i in range(3):
        h, a, p, n = native[i], native[3+i], native[6+i], native[9+i]
        h2 = Bnd(f'h2_{i}',h*h,(0,F(4,9)))
        p2 = Bnd(f'p2_{i}',p*p,(0,F(1,36)))
        aa = Bnd(f'a2_{i}',a*a,(0,F(1,9))); a2.append(aa)
        kappa = Bnd(f'kappa_{i}',n*n-1,(F(69,100),nu*nu-1))
        rr = Bnd(f'rho_{i}',(1+aa)*kappa,(F(69,100),F(10,9)*(nu*nu-1))); rho.append(rr)
        cs = Bnd(f'cstep_{i}',1-h2,(F(5,13),1),1+h2)
        sn = Bnd(f'sstep_{i}',2*h,(-F(12,13),F(12,13)),1+h2)
        g._equality(f'step_unit_{i}',cs*cs+sn*sn-1)
        U = Bnd(f'U_{i}_0',a*(1-p2),(-F(1,3),F(1,3)),1+p2)
        W = Bnd(f'W_{i}_0',2*a*p,(-F(1,3),F(1,3)),1+p2)
        states = [(U,W)]
        for k in range(1,n_samples):
            Un = Bnd(f'U_{i}_{k}',cs*U-sn*W,(-F(1,3),F(1,3)))
            Wn = Bnd(f'W_{i}_{k}',sn*U+cs*W,(-F(1,3),F(1,3)))
            g._equality(f'rotor_dot_{i}_{k}',Un*U+Wn*W-aa*cs)
            g._equality(f'rotor_cross_{i}_{k}',Wn*U-Un*W-aa*sn)
            U,W = Un,Wn; states.append((U,W))
        for k,(U,W) in enumerate(states):
            g._equality(f'rotor_norm_{i}_{k}',U*U+W*W-aa)
        rotors.append(states)
    delta = [F(8,9)]
    for _ in range(3): delta.append(F(50,181)*delta[-1]**2)
    # Snell sign consistency strengthens the caps using the INCOMING margin.
    Acap = [min(F(2),1+1/(3*delta[i])) for i in range(3)]
    Bcap = [F(5,4)*cap for cap in Acap]
    Tcap = [1/delta[i+1] for i in range(3)]
    # Conservative Cartesian bound from the independent prior-wide proof.
    Pcap = F(8)
    for i, G in enumerate((15,15,200)):
        Ecap = (12*Pcap+45)/7
        Pcap = Ecap+(G+Ecap/3)/delta[i+1]
    out = [[None,None] for _ in range(n_samples)]
    for axis in range(2):
        beam = native[14+axis]
        norm = Bnd(f'beam_norm_{axis}',1+beam*beam,(1,F(9,8)),root=True)
        x0 = Bnd(f'beam_X_{axis}',beam,(-F(1,2),F(1,2)),norm)
        for k in range(n_samples):
            x = x0
            gains, offsets, slopes = [], [], []
            for i in range(3):
                name = f'prism_{axis}_{k}_{i}'
                U,W = rotors[i][k]
                V,secondary = (U,W) if axis == 0 else (W,U)
                Q = Bnd(name+'_Q',1+secondary*secondary,(1,F(17,16)),root=True)
                B = Bnd(name+'_B',native[9+i]*native[9+i]-x*x,(F(4,5),nu),root=True)
                u = g._bound(g._variable(name+'_u'),-1,1)
                t = g._bound(g._variable(name+'_t'),delta[i+1],1)
                g.operations.append(PrismExit(g._index(u),g._index(t),x,B,V,Q))
                C = Bnd(name+'_C',B-t,(F(24,85),F(151,100)))
                g._equality(name+':tangential',Q*(u-x)-V*C)
                g._equality(name+':unit',u*u+t*t-1)
                D = Bnd(name+'_D',Q*B-V*x,(F(7,15),F(3077,1600)))
                E = Bnd(name+'_E',Q*t-V*u,(0,F(17,16)))
                g._guard(name+':transmitted',E)
                g._equality(name+':shared_invariant',D*D-E*E-rho[i])
                g._equality(name+':gain_invariant',Q*(D-E)-(1+a2[i])*C)
                g._guard(name+':normal_gap',D-E-F(24,85))
                den = Bnd(name+'_den',t*D,(delta[i+1]*F(7,15),F(3077,1600)))
                A = Bnd(name+'_A',B*E,(0,Acap[i]),den)
                Bg = Bnd(name+'_Bg',E*x,(-Bcap[i],Bcap[i]),den)
                T = Bnd(name+'_T',u,(-Tcap[i],Tcap[i]),t)
                g._equality(name+':transfer_consistency',A*x-Bg*B)
                gains.append(A); offsets.append(Bg); slopes.append(T)
                x = u
            A1,A2,A3 = gains; B1,B2,B3 = offsets; T1,T2,T3 = slopes
            prefix = f'output_{axis}_{k}'
            K2cap = Acap[1]*Acap[0]; Kcap = Acap[2]*K2cap
            H2cap = Acap[1]*Bcap[0]+Bcap[1]; Hcap = Acap[2]*H2cap+Bcap[2]
            J2cap = Acap[1]*Tcap[0]+Tcap[1]; Jcap = Acap[2]*J2cap
            K2 = Bnd(prefix+'_K2',A2*A1,(0,K2cap))
            K = Bnd(prefix+'_K',A3*K2,(0,Kcap))
            H2 = Bnd(prefix+'_H2',A2*B1+B2,(-H2cap,H2cap))
            H = Bnd(prefix+'_H',A3*H2+B3,(-Hcap,Hcap))
            J2 = Bnd(prefix+'_J2',A2*T1+T2,(-J2cap,J2cap))
            J = Bnd(prefix+'_J',A3*J2,(-Jcap,Jcap))
            y = Bnd(prefix+'_y',K*(native[16+axis]+6*beam)+3*H+native[13]*J+native[12]*T3,
                    (-Pcap,Pcap))
            out[k][axis] = g._index(y)
    g.output_indices = out
    if len(g.rational_bounds) != len(g.variable_names):
        raise AssertionError('Unbounded variable')
    if any(c.polynomial.degree > 2 for c in g.equalities+g.inequalities):
        raise AssertionError('Nonquadratic relation')
    return g
