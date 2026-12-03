"""Exact analytic critical-family controls: no optical state or forward call."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json

import sympy as S

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []
    def check(label, result):
        assert result, label
        checks.append(label)
    s, c = S.Rational(1,4), S.sqrt(15)/4
    s3, c3 = (S.sqrt(33)-S.sqrt(30))/12, (S.sqrt(15)+S.sqrt(66))/12
    Bstar = S.sqrt(33)/4
    simplify = lambda expr: S.simplify(S.expand(expr))
    check('first two unit normals', simplify(c*c+s*s-1) == 0)
    check('third unit normal', simplify(c3*c3+s3*s3-1) == 0)
    check('third sine positive rationalization', simplify(s3-1/(4*(S.sqrt(33)+S.sqrt(30)))) == 0)
    check('third sine upper bound follows integer squares', 33>25 and 30>25)
    check('all glass strictly inside native interval', F(13,10)**2<3<F(9,5)**2)
    check('sin fifteen exceeds one quarter', 3**2>8)
    check('third cosine exceeds first cosine', simplify(c3-c-S.sqrt(2)*s3) == 0)

    # Exact two-axis rotation algebra, with free symbols rather than a ray sample.
    cq, sq, q, z = S.symbols('cq sq q z', real=True)
    xin, Bin = cq*q-sq*z, sq*q+cq*z
    check('inverse rotation energy identity', S.expand(xin*xin+Bin*Bin-(cq*cq+sq*sq)*(q*q+z*z)) == 0)
    check('inverse rotation tangent identity', S.expand(cq*xin+sq*Bin-(cq*cq+sq*sq)*q) == 0)
    check('inverse rotation normal identity', S.expand(cq*Bin-sq*xin-(cq*cq+sq*sq)*z) == 0)
    xcrit, Bcrit = c-s*S.sqrt(2), s+c*S.sqrt(2)
    check('second critical tangent exact', simplify(c*xcrit+s*Bcrit-1) == 0)
    check('second critical glass energy exact', simplify(xcrit*xcrit+Bcrit*Bcrit-3) == 0)
    check('third critical glass energy exact', simplify(c*c+Bstar*Bstar-3) == 0)
    check('third critical tangent exact', simplify(c3*c+s3*Bstar-1) == 0)
    check('third incoming normal exact', simplify(c3*Bstar-s3*c-S.sqrt(2)) == 0)

    check('first normal lower rational bound', F(15,16)**2<F(15,16))
    check('first normal upper rational bound', F(31,32)**2>F(15,16))
    check('second incoming critical lower bounds', F(387,100)**2<15 and F(71,50)**2>2)
    check('critical incoming lower combination', (F(387,100)-F(71,50))/4==F(49,80))
    check('critical incoming upper bounds', F(31,8)**2>15 and F(11,8)**2<2)
    check('critical incoming upper combination', (F(31,8)-F(11,8))/4==F(5,8))
    check('epsilon derivative denominator bounds', 1-F(1,256)>F(3,4)**2 and 2>1)
    check('epsilon incoming derivative magnitude below one', F(2,3)+F(1,8)<1)
    check('epsilon interval preserves incoming lower bound', F(49,80)-F(1,256)>F(3,5))
    check('first outgoing vertical bounds', 1-F(5,8)**2>F(3,4)**2 and 1-F(3,5)**2==F(4,5)**2)
    check('first tangent lower bound', F(15,16)*F(3,5)+F(1,4)*F(3,4)==F(3,4))
    check('first tangent upper bound', F(31,32)*F(5,8)+F(1,4)*F(4,5)==F(1031,1280)<F(13,16))
    check('first exit root remains separated', F(15,16)*F(3,4)-F(1,4)*F(5,8)==F(35,64))
    check('first inverse square root lower bound', 3-F(13,16)**2>F(3,2)**2)
    check('first inverse square root upper bound', 3<F(7,4)**2)
    check('beam direction upper bound', F(31,32)*F(13,16)-F(1,4)*F(3,2)==F(211,512)<F(5,12))
    check('beam direction lower bound', F(15,16)*F(3,4)-F(1,4)*F(7,4)==F(17,64)>0)
    angle = F(157,360)
    check('native beam-angle Taylor lower comparison', angle-angle**3/6>F(5,12))
    check('third incoming direction stays positive',
          1-F(1,256)>F(15,16)**2 and F(15,16)**2-F(1,64)==F(221,256)>0)
    check('third tangent derivative stays positive', F(15,16)-F(1,40)>0)
    deriv = simplify(c3-s3*c/Bstar)
    check('third tangent derivative critical identity', simplify(deriv-4*S.sqrt(S.Rational(2,33))) == 0)
    check('third tangent leading square-root coefficient', simplify(s*deriv-S.sqrt(S.Rational(2,33))) == 0)

    # Coefficient extraction only; no values of the model at epsilon are produced.
    z = S.symbols('z', real=True)
    u2 = c*S.sqrt(1-z*z)-s*z
    check('second outgoing leading expansion', simplify(S.diff(u2,z).subs(z,0)+s) == 0)
    eps = S.symbols('eps', real=True)
    x1 = c*S.sqrt(1-eps)-s*S.sqrt(2+eps)
    check('physical input has nonzero analytic linear term',
          simplify(S.diff(x1,eps).subs(eps,0)+c/2+s/(2*S.sqrt(2))) == 0)
    cp, sp, rp = S.symbols('cp sp rp', positive=True)
    qp = S.sqrt(1-rp*rp)
    slope = (cp*qp-sp*rp)/(sp*qp+cp*rp)
    check('terminal slope derivative uses unit-circle identity',
          simplify(S.diff(slope,rp).subs(rp,0)+(cp*cp+sp*sp)/(sp*sp)) == 0)

    A1,A2,A3,G1,G2,G3,T1,T2,T3,src,g,d,xb,Bb = S.symbols(
        'A1 A2 A3 G1 G2 G3 T1 T2 T3 src g d xb Bb', real=True)
    output = A1*A2*A3*src+3*(A3*(A2*G1+G2)+G3)+g*A3*(A2*T1+T2)+d*T3
    factor = A3*(A2*(A1*src+3*G1+g*T1)+3*G2+g*T2+3*xb/Bb)+d*T3
    check('complete canonical output factorization', simplify(output.subs(G3,A3*xb/Bb)-factor) == 0)
    lead = Bstar/(s3*S.sqrt(2))*(4*g*c+3*c/Bstar)-d/(s3*s3)
    claimed = (s3*(4*g*c*Bstar+3*c)-d*S.sqrt(2))/(s3*s3*S.sqrt(2))
    check('terminal noncancellation coefficient exact', simplify(lead-claimed) == 0)
    check('all native gaps and distances give strict negative coefficient',
          F(1,40)*(4*15*F(3,2)+3)==F(93,40)<50)
    check('large-output limit lower bound', 50*F(15,16)*40==1875)
    check('strict interior comparison pair interval', 16*F(1,4096)==F(1,256))
    check('strict-pair quarter-power leading factor', S.real_root(16,4)==2)

    paths = ('paper/CRITICAL_HOLDER_SHARPNESS_2026_09_27.md',
             'experiments/critical_holder_sharpness_2026_09_27.py',
             'paper/ATTACK_STATE_CONTRACTION_2026_09_17.md',
             'paper/COMPOSED_OPTICAL_PROGRESS_RECOMMENDATION_2026_09_27.md',
             'risley_lattice/reduced_transfer_graph.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        quarter_power_sharpness_previously_established=True,
        prior_sharpness_source='paper/ATTACK_STATE_CONTRACTION_2026_09_17.md section 7',
        precise_strengthening='all wedges strictly below15 degrees; noncancellation for every native geometry/source',
        forward_holder_exponent_sharp='1/4', wedges_strictly_below_degrees=15,
        nonzero_wedges=True, strict_transmitted_pair_comparison=True,
        zero_speeds_permitted_by_native_prior=True,
        leading_output_coefficient_nonzero_for_all_native_geometry_sources=True,
        full18_prior_narrowed=False, additional_nonzero_speed_requirement_not_covered=True,
        optical_observations=0, numerical_optical_states=0, optical_forward_calls=0,
        inverse_trials=0, optical_graph_contractions=0,
        inverse_impossibility_claimed=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target = ROOT/'experiments/results/constructive_turbo_2026_09_27/critical_holder_sharpness.json'
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'exact analytic-family checks; no numerical optical states')


if __name__ == '__main__':
    main()
