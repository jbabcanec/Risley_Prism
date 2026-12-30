"""Independent all-prior margin audit; no optical evaluations or contractions."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P,Constraint,Prior,BoundValue
from risley_lattice.model import LO,HI
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_margin_sharpening_2026_09_27 import (
    NUP,OUTER_T_LOWER,OUTER_U_ABS,OUTER_GLASS_SLOPE,OUTER_SHIFT_CAP,
    OUTER_SLOPE_CAP,OUTER_OUTPUT_CAP,build_outer_margin_overlay,native_margin_descriptor)


def main():
    checks=[]
    def check(name,condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    def zero(name,expression):
        check(name,S.cancel(expression)==0)
    x,s,c,B,q,R,T,n,u,t,Q,V,C,X,w=S.symbols('x s c B q R T n u t Q V C X w',real=True)
    tout=q*s+R*c
    zero('first-stage q_x chain',(c-x*s/B)-(B*c-x*s)/B)
    zero('first-stage q_s chain',B-x*s/c-(B*c-x*s)/c)
    zero('first-stage u_x derivative',(c+s*q/R)*T/B-tout*T/(B*R))
    zero('first-stage u_s derivative',(c+s*q/R)*T/c-q*s/c-R-tout*(T-R)/(c*R))
    zero('first-stage u_n derivative',(c+s*q/R)*n*s/B-tout*n*s/(B*R))
    zero('normal and tangential orthogonal decomposition',
         (B*c-x*s)**2+(x*c+B*s)**2-(B*B+x*x)*(c*c+s*s))
    zero('whole-rectangle normal positivity reduction',
         (n*n-x*x)*(1-s*s)-x*x*s*s-(n*n*(1-s*s)-x*x))
    zero('negative qs forward positivity', (1-q*q)*(1-s*s)-q*q*s*s-(1-q*q-s*s))
    residual=(Q*t-V*u)*(B-t)-Q*(B*t+u*x-1)
    zero('support identity on tangential and unit equations',
         residual+u*(V*(B-t)-Q*(u-x))-Q*(1-u*u-t*t))
    zero('root-forward correlation',2*B*t-t*t+x*x-1-
         (2*(B*t+u*x-1)+(u-x)**2-(u*u+t*t-1)))
    zero('index-forward correlation',2*n*t-t*t+x*x-1-(2*B*t-t*t+x*x-1)-2*t*(n-B))
    zero('critical unit numerator',(B-X*w)**2+(X+B*w)**2-(B*B+X*X)*(1+w*w))
    zero('critical support numerator',B*(B-X*w)+X*(X+B*w)-(B*B+X*X))
    zero('critical increasing-root numerator',B*(X+B*w)-X*(B-X*w)-w*(B*B+X*X))
    zero('critical rationalization',(B-X*w)*(B+X*w)-((n*n-X*X)-X*X*(n*n-1))-
         (B*B-(n*n-X*X))+X*X*(w*w-(n*n-1)))
    zero('critical denominator global factorization',(3-S.Rational(3,2)*X)**2-
         (S.Rational(13,4)-X*X)-(1-X)*(23-13*X)/4)
    check('stored-binary material interval fits proved constants',all(
        F(float(LO[j]))>=F(13,10) and F(float(HI[j]))<NUP for j in range(9,12)) and NUP*NUP<F(13,4))
    # Independent native-angle proof: pi<22/7, monotonic sin on [0,1/2],
    # and alternating Taylor upper x-x^3/6+x^5/120. No trig library used.
    for name,theta,cap in (('25degree beam',F(55,126),F(423,1000)),
                           ('18degree wedge',F(11,35),F(31,100))):
        check(name+' rational Taylor sine bound',0<theta<F(1,2) and theta-theta**3/6+theta**5/120<cap)
    check('outer correlated beam sine',F(4473,10000)**2>F(1,5))
    check('outer correlated face sine',F(3163,10000)**2>F(1,10))
    rectangles=(('outer',F(4473,10000),F(3163,10000),F(9487,10000),F(349,200),F(977,1000),F(213,1000),F(43,50),F(51,100)),
                ('native',F(423,1000),F(31,100),F(951,1000),F(1751,1000),F(473,500),F(81,250),F(4,5),F(3,5)))
    for label,Xc,Hc,cc,Bc,qc,Rc,uc,tc in rectangles:
        check(label+' monotonic rectangle hypotheses',F(13,10)**2*(1-Hc*Hc)>Xc*Xc and Xc*Xc+Hc*Hc<1)
        check(label+' endpoint cosine and glass upper bounds',cc*cc>1-Hc*Hc and Bc*Bc>NUP*NUP-Xc*Xc)
        check(label+' complete rectangle is transmitted',Xc*cc+Bc*Hc<qc<1 and 1-qc*qc>Rc*Rc)
        check(label+' outgoing horizontal bound',qc*cc-Rc*Hc<uc)
        check(label+' outgoing vertical bound',1-uc*uc>=tc*tc)
    check('critical support rises on entire tested half-interval',F(3,4)*NUP*NUP-1>0)
    for label,Xc,r,Bc,cc in (('outer',F(43,50),F(9,100),F(1583,1000),F(249,250)),
                            ('native',F(4,5),F(16,125),F(16137,10000),F(4959,5000))):
        check(label+' second-stage rigorous critical test',0<r<F(1,2) and Bc*Bc>NUP*NUP-Xc*Xc and
              cc*cc>1-r*r and Bc*r+Xc*cc<1)
    native=native_margin_descriptor()
    check('outer third-stage recurrence',OUTER_T_LOWER[2]==OUTER_T_LOWER[1]**2/3)
    check('native third-stage recurrence',native['air_vertical_lower'][2]==native['air_vertical_lower'][1]**2/3)
    check('later outgoing horizontal caps outward',all(U*U>=1-T*T for U,T in zip(OUTER_U_ABS[1:],OUTER_T_LOWER[1:])))
    incoming=(F(1,5),F(43,50)**2,1-F(9,100)**2)
    for j,(sq,cap,Blower) in enumerate(zip(incoming,OUTER_GLASS_SLOPE,(F(61,50),F(97,100),F(167,200)))):
        check(f'stage{j} glass root lower',F(13,10)**2-sq>Blower*Blower)
        check(f'stage{j} glass slope upper',sq<cap*cap*(F(13,10)**2-sq))
    for j,(sq,cap) in enumerate(zip((F(423,1000)**2,F(4,5)**2,1-F(16,125)**2),native['glass_slope_abs'])):
        check(f'native stage{j} glass slope upper',sq<cap*cap*(F(13,10)**2-sq))
    check('outer first slope uses unit correlation',OUTER_SLOPE_CAP[0]**2*(1-OUTER_U_ABS[0]**2)>OUTER_U_ABS[0]**2)
    check('outer second slope majorant',1-OUTER_T_LOWER[1]**2<F(249,250)**2 and OUTER_SLOPE_CAP[1]==F(249,250)/OUTER_T_LOWER[1])
    check('outer third slope majorant',OUTER_SLOPE_CAP[2]==1/OUTER_T_LOWER[2])
    check('native slopes are outward',native['air_slope_abs'][0]==F(4,3) and
          1-F(16,125)**2<F(124,125)**2 and native['air_slope_abs'][1]==F(124,125)/F(16,125) and
          native['air_slope_abs'][2]==1/native['air_vertical_lower'][2])
    check('Q and E universal cap',F(211,200)**2>F(10,9))
    check('D universal lower and upper',F(83,100)**2<F(69,100) and F(10,9)*NUP*NUP<F(19,10)**2)
    check('C universal lower and upper',F(237,250)**2<F(9,10) and F(237,250)*F(3,10)==F(711,2500) and NUP*NUP-1<F(3,2)**2)
    check('beam normalization cap',F(28,25)**2>F(5,4))
    check('outer shift and composition constants',OUTER_SHIFT_CAP==(F(33,64),F(9,5),F(12,5)) and
          2*OUTER_SHIFT_CAP[0]+OUTER_SHIFT_CAP[1]==F(453,160) and
          2*F(453,160)+OUTER_SHIFT_CAP[2]==F(129,16) and
          2*OUTER_SLOPE_CAP[0]+OUTER_SLOPE_CAP[1]==F(217,15))
    check('outer exact output bound',8*F(11,2)+3*F(129,16)+15*F(434,15)+200*F(10000,27)==OUTER_OUTPUT_CAP)
    check('native exact output bound',8*F(11,2)+3*F(301,40)+15*F(125,6)+200*F(46875,256)==native['output_abs'])

    graph=build_reduced_transfer_graph(2)
    answer=build_outer_margin_overlay(graph)
    check('full symbolic source accepted without contraction',answer['status']=='ready' and len(answer['extra_constraints'])==48)
    check('all18 physical coordinates unchanged',answer['retained_physical_indices']==tuple(range(18)) and
          all(answer['bounds'][j]==graph.rational_bounds[j] for j in range(18)))
    check('native stronger constants kept separate',not answer['native18_25_improvements_applied'] and
          not native['applies_to_rational_angular_outer_graph'] and
          answer['bounds'][graph.variable_names.index('prism_1_1_2_t')][0]==F(27,10000))
    labels=['h2_0:value','a2_1:value','kappa_2:value','rho_2:value','rotor_norm_2_1','beam_norm_1:root',
            'beam_X_1:ratio','prism_1_1_0_Q:root','prism_0_1_1_B:root','prism_1_0_2_C:value',
            'prism_1_1_2_D:value','prism_1_1_2_E:value','prism_0_1_2:unit','prism_0_0_2:tangential',
            'prism_1_1_2:shared_invariant','prism_1_1_2:gain_invariant','prism_0_1_2_A:ratio',
            'prism_0_1_2:transfer_consistency','output_1_1_y:value']
    for label in labels:
        broken=deepcopy(graph);j=next(j for j,c in enumerate(broken.equalities) if c.label==label)
        c=broken.equalities[j];broken.equalities[j]=Constraint(c.label,c.polynomial+1,c.relation)
        check('source binding rejects altered '+label,build_outer_margin_overlay(broken)['status']=='unresolved')
    for which in ('guard','prior','bound','clock','order'):
        broken=deepcopy(graph)
        if which=='guard':broken.inequalities.pop()
        if which=='prior':broken.priors[9]=Prior(9,BoundValue('rational',F(13,10)),BoundValue('rational',F(9,5)))
        if which=='bound':broken.rational_bounds[9]=(F(13,10),F(9,5))
        if which=='clock':broken.dt=F(1,21)
        if which=='order':broken.variable_names[0],broken.variable_names[1]=broken.variable_names[1],broken.variable_names[0]
        check('source binding rejects changed '+which,build_outer_margin_overlay(broken)['status']=='unresolved')
    strengthened=deepcopy(graph);strengthened.inequalities.append(Constraint('additional',P.constant(1),'ge'))
    check('additional constraints retained as obligations',build_outer_margin_overlay(strengthened)['status']=='ready')
    bad=dict(graph.rational_bounds);j=graph.variable_names.index('prism_0_1_2_t');bad[j]=(bad[j][0],F(1,1000))
    check('impossible auxiliary interval excluded by prior theorem',build_outer_margin_overlay(graph,bad)['status']=='excluded')
    # No primitive is run on any optical record or optical value assignment.
    sources=['risley_lattice/optical_margin_sharpening_2026_09_27.py',
             'paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md','risley_lattice/reduced_transfer_graph.py',
             'paper/OPTICAL_MARGIN_SHARPENING_INDEPENDENT_AUDIT_2026_09_27.md',
             'experiments/optical_margin_sharpening_independent_audit_2026_09_27.py']
    report=dict(status='PASS',check_count=len(checks),checks=checks,optical_records_instantiated=0,
        optical_states_evaluated=0,optical_forward_calls=0,optical_graph_contractor_visits=0,
        native_angle_scope_separate=True,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    path=ROOT/'experiments/results/constructive_turbo_2026_09_27/optical_margin_sharpening_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent algebra, outward-constant and source-binding checks')


if __name__=='__main__':
    main()
