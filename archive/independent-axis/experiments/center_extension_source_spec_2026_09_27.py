"""Free-symbol and source-only extension audit. No optical evaluation."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,PrismExit,build_reduced_transfer_graph
from risley_lattice.model import LO,HI


def main():
    checks=[]
    def check(label,value):
        assert value,label
        checks.append(label)

    h,p,a=S.symbols('h p a',real=True)
    cs=(1-h*h)/(1+h*h);sn=2*h/(1+h*h)
    U=a*(1-p*p)/(1+p*p);W=2*a*p/(1+p*p)
    check('positive Cayley step is unit',S.cancel(cs*cs+sn*sn-1)==0)
    check('initial half-angle rotor is on the amplitude circle',S.cancel(U*U+W*W-a*a)==0)
    check('initial complex rotor has positive phase',
          S.cancel(U+S.I*W-a*(1+S.I*p)**2/(1+p*p))==0)
    check('step complex rotor has positive time rotation',
          S.cancel(cs+S.I*sn-(1+S.I*h)/(1-S.I*h))==0)
    X,Y=S.symbols('X Y',real=True)
    check('rotation preserves the free rotor norm',
          S.cancel((cs*X-sn*Y)**2+(sn*X+cs*Y)**2-X*X-Y*Y)==0)
    check('determinant has the declared positive sine orientation',
          S.cancel((sn*X+cs*Y)*X-(cs*X-sn*Y)*Y-sn*(X*X+Y*Y))==0)

    Q,V,R,w,r,x,B,t,u=S.symbols('Q V R w r x B t u',real=True)
    un=Q*w-V*r;tn=V*w+Q*r
    check('raw rotation preserves tangent/root norm',
          S.expand(un*un+tn*tn-(Q*Q+V*V)*(w*w+r*r))==0)
    check('raw normal numerator equals the nonnegative root factor',
          S.expand(Q*tn-V*un-(Q*Q+V*V)*r)==0)
    check('raw tangential numerator preserves the clipped tangent',
          S.expand(Q*un+V*tn-(Q*Q+V*V)*w)==0)
    check('physical tangential equation is recovered when clipping is inactive',
          S.expand(Q*(un-R*x)-V*(R*B-tn)-((Q*Q+V*V)*w-R*(Q*x+V*B)))==0)
    td=S.symbols('td',real=True)
    check('denominator t substitution would change the physical normal numerator',
          S.expand((Q*td-V*u)-(Q*t-V*u)-Q*(td-t))==0 and Q*(td-t)!=0)

    A1,A2,A3,Bg1,Bg2,Bg3,T1,T2,T3,beam,source,gap,d=S.symbols(
        'A1 A2 A3 Bg1 Bg2 Bg3 T1 T2 T3 beam source gap d',real=True)
    first=A1*(source+6*beam)+3*Bg1+gap*T1
    second=A2*first+3*Bg2+gap*T2
    third=A3*second+3*Bg3+d*T3
    K=A3*A2*A1;H=A3*(A2*Bg1+Bg2)+Bg3;J=A3*(A2*T1+T2)
    check('three exact transfer compositions give the affine source formula',
          S.expand(third-(K*(source+6*beam)+3*H+gap*J+d*T3))==0)
    check('source and beam constant split is exact',
          S.expand(third-(6*beam*K+3*H+d*T3+gap*J+source*K))==0)
    check('all four affine variables remain affine even at zero gain',
          all(S.diff(third,v1,v2)==0 for v1 in (source,gap,d) for v2 in (source,gap,d)))

    g0=F(11,8);G=(F(33,64),F(99,80),F(33,20))
    slopes=(F(17,10),F(166,15),F(10000,27))
    tau=(F(51,100),F(9,100),F(27,10000))
    H2cap=g0*G[0]+G[1];Hcap=g0*H2cap+G[2]
    J2cap=g0*slopes[0]+slopes[1];Jcap=g0*J2cap
    check('all-stage gain cap is no larger than legacy stage caps',
          all(g0<=v for v in (F(11,8),F(2),F(2))))
    check('data-mode shift caps agree with gain times incoming glass slopes',
          G==tuple(g0*x for x in (F(3,8),F(9,10),F(6,5))))
    check('new composition caps preserve all universal magnitude estimates',
          g0**3<=F(11,2) and H2cap<=F(453,160) and Hcap<=F(129,16)
          and J2cap<=F(217,15) and Jcap<=F(434,15))
    check('all quotient denominator floors are positive',
          all(F(83,100)*v>0 for v in tau) and min(tau)*F(83,100)==F(2241,1000000))
    check('rational normal upper clips are redundant by squared bounds',
          F(10,9)<F(211,200)**2)
    check('glass-root floor is redundant over every raw unit incoming ray',
          F(13,10)**2-1==F(69,100)>F(4,5)**2)
    check('first raw tangent bound gives the inherited root floor',
          1-F(977,1000)**2>F(213,1000)**2)
    check('coefficient error weights are the exact full affine box magnitudes',
          tuple(max(abs(a),abs(b)) for a,b in ((50,200),(2,15),(-5,5),(-5,5)))==(200,15,5,5))

    # No graph witness, polynomial numeric evaluation or data is permitted.
    forbidden=AssertionError('Optical evaluation forbidden in symbolic source audit')
    with patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(P,'evaluate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2)
        index={name:j for j,name in enumerate(graph.variable_names)}
        eq={c.label:c.polynomial for c in graph.equalities}
        var=lambda name:P.variable(index[name])
        same=lambda label,expression:eq[label].terms==expression.terms
        names=('h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
               'd_W','gap','b_x','b_y','source_x','source_y')
        nonlinear=tuple(range(12))+(14,15);affine=(12,13,16,17)
        check('native source order and all eighteen coordinates retained',
              tuple(graph.physical_names)==names and tuple(graph.variable_names[:18])==names
              and set(nonlinear).isdisjoint(affine) and set(nonlinear+affine)==set(range(18)))
        check('exact graph clock is one twentieth',graph.dt==F(1,20))
        caps={**{i:F(2,3) for i in range(3)},**{i:F(1,3) for i in range(3,6)},
              **{i:F(1,6) for i in range(6,9)},14:F(1,2),15:F(1,2)}
        check('rational angular outer bounds match the extension domain',
              all(graph.rational_bounds[j]==(-v,v) for j,v in caps.items()))
        check('three glass intervals preserve the actual native binary rationals',
              all(graph.rational_bounds[j]==(F(float(LO[j])),F(float(HI[j]))) for j in range(9,12)))
        check('full native affine box is unchanged',
              tuple(graph.rational_bounds[j] for j in affine)==((50,200),(2,15),(-5,5),(-5,5)))
        check('safe decimal outer glass inequalities do not replace endpoint identity',
              all(F(13,10)<=graph.rational_bounds[j][0]<=graph.rational_bounds[j][1]<F(1801,1000)
                  for j in range(9,12)))
        for prism in range(3):
            h,a,p=[var(f'{n}{prism+1}') for n in ('h','a','p')]
            h2,p2=[var(f'{n}_{prism}') for n in ('h2','p2')]
            cs,sn=[var(f'{n}_{prism}') for n in ('cstep','sstep')]
            U,W=[var(f'{n}_{prism}_0') for n in ('U','W')]
            Un,Wn=[var(f'{n}_{prism}_1') for n in ('U','W')]
            check(f'prism {prism}: exact initial and positive step source equations',
                  same(f'cstep_{prism}:ratio',cs*(1+h2)-(1-h2))
                  and same(f'sstep_{prism}:ratio',sn*(1+h2)-2*h)
                  and same(f'U_{prism}_0:ratio',U*(1+p2)-a*(1-p2))
                  and same(f'W_{prism}_0:ratio',W*(1+p2)-2*a*p)
                  and same(f'U_{prism}_1:value',Un-(cs*U-sn*W))
                  and same(f'W_{prism}_1:value',Wn-(sn*U+cs*W)))
        for axis in range(2):
            beam=var(('b_x','b_y')[axis]);norm=var(f'beam_norm_{axis}')
            beamx=var(f'beam_X_{axis}')
            check(f'axis {axis}: beam normalization uses tangent',
                  same(f'beam_norm_{axis}:root',norm*norm-(1+beam*beam))
                  and same(f'beam_X_{axis}:ratio',beamx*norm-beam))
            for k in range(2):
                incoming=beamx
                for prism in range(3):
                    prefix=f'prism_{axis}_{k}_{prism}'
                    Q,B,u,t,D,E,A,Bg,T=[var(prefix+'_'+n) for n in ('Q','B','u','t','D','E','A','Bg','T')]
                    U,W=[var(f'{n}_{prism}_{k}') for n in ('U','W')]
                    V,secondary=(U,W) if axis==0 else (W,U)
                    n=var(f'n{prism+1}');den=var(prefix+'_den')
                    check(f'axis {axis} sample {k} prism {prism}: exact face and raw direction source',
                          same(prefix+'_Q:root',Q*Q-(1+secondary*secondary))
                          and same(prefix+'_B:root',B*B-(n*n-incoming*incoming))
                          and same(prefix+':tangential',Q*(u-incoming)-V*var(prefix+'_C'))
                          and same(prefix+':unit',u*u+t*t-1)
                          and same(prefix+'_D:value',D-(Q*B-V*incoming))
                          and same(prefix+'_E:value',E-(Q*t-V*u)))
                    check(f'axis {axis} sample {k} prism {prism}: transfer ratios use incoming horizontal',
                          same(prefix+'_den:value',den-t*D)
                          and same(prefix+'_A:ratio',A*den-B*E)
                          and same(prefix+'_Bg:ratio',Bg*den-E*incoming)
                          and same(prefix+'_T:ratio',T*t-u)
                          and same(prefix+':transfer_consistency',A*incoming-Bg*B))
                    incoming=u
                prefix=f'output_{axis}_{k}'
                K,H,J=[var(prefix+'_'+n) for n in ('K','H','J')]
                T3=var(f'prism_{axis}_{k}_2_T');y=var(prefix+'_y')
                source=var(('source_x','source_y')[axis])
                check(f'axis {axis} sample {k}: affine output row identity and mapping',
                      same(prefix+'_y:value',y-(K*(source+6*beam)+3*H+var('gap')*J+var('d_W')*T3))
                      and graph.output_indices[k][axis]==index[prefix+'_y'])

        # Source-operation dependencies are inspected, not executed.
        dependency={j:{j} for j in range(18)}
        for op in graph.operations:
            if isinstance(op,PrismExit):
                deps=set().union(*(dependency[j] for p in (op.xin,op.glass_vertical_scaled,op.primary,op.normal_q)
                                   for j in p.support))
                dependency[op.xout]=deps;dependency[op.zout]=deps
            else:
                support=op.numerator.support+(op.denominator.support if op.denominator is not None else ())
                dependency[op.variable]=set().union(*(dependency[j] for j in support))
        check('every center coefficient depends only on the fourteen nonlinear coordinates',
              all(dependency[index[f'output_{axis}_{k}_{suffix}']]<=set(nonlinear)
                  for axis in range(2) for k in range(2) for suffix in ('K','H','J'))
              and all(dependency[index[f'prism_{axis}_{k}_2_T']]<=set(nonlinear)
                      for axis in range(2) for k in range(2)))

    paths=('risley_lattice/reduced_transfer_graph.py','risley_lattice/model.py',
           'reverse_problem_v2/core.py','paper/RAY_TRANSFER_ELIMINATION.md',
           'paper/COMPOSED_OPTICAL_PROGRESS_RECOMMENDATION_2026_09_27.md',
           'paper/COMPOSED_OPTICAL_MODULUS_INDEPENDENT_REVIEW_2026_09_27.md',
           'paper/PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md',
           'paper/PROFILED_DATA_MARGIN_PROGRESS_2026_09_27.md',
           'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
           'paper/CENTER_EXTENSION_SOURCE_SPEC_2026_09_27.md',
           'experiments/center_extension_source_spec_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_source_specification=True,
                symbolic_graph_samples=2,nonlinear_physical_coordinates=14,affine_unknown_coordinates=4,
                source_constraints_evaluated=0,optical_states=0,optical_observations=0,
                optical_forward_calls=0,clipped_extension_evaluations=0,optical_graph_contractions=0,
                center_oracle_implemented=False,physical_existence_claimed=False,
                source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/center_extension_source_spec.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'symbolic center-extension source checks; no optical values')


if __name__=='__main__':main()
