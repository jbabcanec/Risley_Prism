"""Free identities, scalar envelopes and unrelated exact piecewise-linear paths.

No optical model, rotor, observation, state, DAG or derivative API is imported.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as sp
ROOT=Path(__file__).resolve().parents[1]


# A separate piecewise-linear toy, not an optical surrogate evaluated at
# physical parameters. Segments are (left,right,intercept,slope).
def line(b,m=0):return [(F(0),F(1),F(b),F(m))]
def cell(p,t):return next(z for z in p if z[0]<=t<=z[1])
def value(p,t):
    z=cell(p,t);return z[2]+z[3]*t
def combine(p,q,operation):
    cuts=sorted({z for t in (p,q) for v in t for z in v[:2]})
    result=[]
    for lo,hi in zip(cuts,cuts[1:]):
        pp=cell(p,(lo+hi)/2);qq=cell(q,(lo+hi)/2)
        if operation=='add':result.append((lo,hi,pp[2]+qq[2],pp[3]+qq[3]));continue
        knots=[lo,hi]
        if pp[3]!=qq[3]:
            root=(qq[2]-pp[2])/(pp[3]-qq[3])
            if lo<root<hi:knots.insert(1,root)
        for aa,bb in zip(knots,knots[1:]):
            tt=(aa+bb)/2;pv=pp[2]+pp[3]*tt;qv=qq[2]+qq[3]*tt
            chosen=pp if ((pv>=qv) if operation=='max' else (pv<=qv)) else qq
            result.append((aa,bb,chosen[2],chosen[3]))
    return result
def scale(p,c):return [(lo,hi,b*c,m*c) for lo,hi,b,m in p]
def add(p,q):return combine(p,q,'add')
def absolute(p):return combine(p,scale(p,-1),'max')
def clip(raw,incoming,cap=F(2)):
    lower=combine(line(-cap),add(line(-1),scale(incoming,-1)),'max')
    upper=combine(line(cap),add(line(1),scale(incoming,-1)),'min')
    return combine(combine(raw,lower,'max'),upper,'min')
def toy_map(incoming,face):
    # q=a+s, b=(a+q)/2+(|q|-|a|)/4. This is a convex combination
    # of a,q with weight in[1/4,3/4]. Its active-q derivative is
    # 1/2-sign(a)/4, versus separate b_a<=3/2,b_s<=3/4.
    qq=add(incoming,face)
    return add(add(incoming,scale(face,F(1,2))),scale(add(absolute(qq),scale(absolute(incoming),-1)),F(1,4)))
def variation(p):return sum((abs(m)*(hi-lo) for lo,hi,b,m in p),F(0))
def maxslope(p):return max(abs(z[3]) for z in p)
def maximum_abs(p):return max(abs(b+m*t) for lo,hi,b,m in p for t in (lo,hi))
def endpoint_ok(face):
    aa=F(0)
    for ss in face:
        qq=aa+ss
        if abs(ss)>2 or abs(qq)>1:return False
        aa=aa+ss/2+(abs(qq)-abs(aa))/4
    return True


def main():
    checks=[]
    def check(name,condition):
        assert condition,name;checks.append(name)
    def zero(name,expr):check(name,sp.cancel(expr)==0)
    a,B,n,Q,K=sp.symbols('a B n Q K',positive=True)
    for sign in (-1,1):
        ss=(sign*Q*B-a*K)/n**2;cc=(K*B+sign*Q*a)/n**2
        zero('formal endpoint q identity '+str(sign),
             ((a*cc+B*ss)-sign*Q).subs(B*B,n*n-a*a))
        zero('formal endpoint longitudinal identity '+str(sign),
             (B*cc-a*ss-K).subs(B*B,n*n-a*a))
        derivative=(-sign*Q*a/B-K)/n**2
        zero('endpoint derivative is minus cosine over root '+str(sign),derivative+cc/B)
    zero('positive endpoint cosine difference of squares',
         (K*K*B*B-Q*Q*a*a-n*n*(n*n-Q*Q-a*a)).subs({K*K:n*n-Q*Q,B*B:n*n-a*a}))
    c,R,T,v,delta=sp.symbols('c R T v Delta',positive=True)
    zero('moving-margin outgoing cancellation',v*T/(B*R)-v*(T-R)/(c*R)*c/B-v/B)
    aa,qq,ss=sp.symbols('incoming face_q face')
    # Clamp follows a margin boundary with q fixed; differentiate the free
    # rotated output q*c-R*s before substituting ds/da=-c/B.
    zero('fixed-q direct output derivative gives same cancellation',
         (-qq*ss/c-R)*(-c/B)-(qq*ss+R*c)/B)

    check('binary64 native glass lies inside proof range',F(1.3)>=F(13,10) and F(1.8)<F(29,16))
    check('half-region glass root floor',F(13,10)**2-F(1,2)>F(109,100)**2)
    check('native face cosine floor',1-F(13,50)**2>F(24,25)**2)
    check('positive incoming longitudinal rational envelope',F(4,5)*F(24,25)-F(13,50)==F(127,250)>0)
    check('endpoint cosines have positive determinant reserve',F(13,10)**2-1>0)
    check('correlated incoming glass ratio',F(1,2)/(F(13,10)**2-F(1,2))<F(13,20)**2)
    check('half-region Delta bound',2*F(7,10)+1>F(585,256))
    check('reciprocal gain upper bound',F(1169,1000)*F(63,50)<F(3,2))
    L,f,u=F(100,109),F(61,48),F(3,2)
    k=L*f
    check('face derivative bound',1+F(13,50)/F(24,25)==f)
    check('active-boundary propagation beats ordinary input derivative',L<u)
    check('exact clipping multiplier',k==F(1525,1308))
    first=18+9*k;second=11+6*k
    check('first exact global linear coefficient',first==F(12423,436))
    check('second exact global linear coefficient',second==F(3923,218))
    check('first rounded coefficient strict reserve',F(57,2)-first==F(3,436)>0)
    check('second rounded coefficient strict reserve',18-second==F(1,218)>0)

    # Exact generic max-cost homogeneity and coordinate zeros, not sampled
    # optical states or a model-dependent parameter search.
    cases=((0,0,0),(1,0,0),(0,1,0),(0,0,1),(F(1,7),F(2,9),F(3,11)),(2,3,4))
    for index,ds in enumerate(cases):
        d1,d2,d3=map(F,ds)
        exact=18*d1+11*d2+6*max(d3,k*(u*d1+d2))
        check('max to linear cost '+str(index),exact<=F(57,2)*d1+18*d2+6*d3)
        check('max cost positive homogeneity '+str(index),
              18*3*d1+11*3*d2+6*max(3*d3,k*(u*3*d1+3*d2))==3*exact)

    # Three deliberately non-optical piecewise-linear path fixtures. The
    # first activates the middle clip, the second the final clip, and the
    # third gives a nonmonotone final coordinate with identical endpoints.
    pairs=[((-1,F(-3,4),F(-9,16)),(1,F(-7,4),F(-15,16))),
           ((-1,0,F(-3,4)),(1,0,F(-7,4))),
           ((-1,F(1,2),-1),(1,F(-3,2),-1))]
    pairs=[(tuple(map(F,x)),tuple(map(F,y))) for x,y in pairs]
    pairs+= [(y,x) for x,y in tuple(pairs)]
    pairs+= [(x,x) for x,y in tuple(pairs[:3])]
    middle_clip=final_clip=nonmonotone_final=0
    for index,(x,y) in enumerate(pairs):
        check('generic endpoints are admitted '+str(index),endpoint_ok(x) and endpoint_ok(y))
        raw=[line(x[j],y[j]-x[j]) for j in range(3)]
        s1=raw[0];a1=toy_map(line(0),s1)
        s2=clip(raw[1],a1);a2=toy_map(a1,s2)
        s3=clip(raw[2],a2)
        delta=tuple(abs(yy-xx) for xx,yy in zip(x,y))
        d1,d2,d3=delta
        check('generic complete path margin '+str(index),all(maximum_abs(q)<=1 for q in (s1,add(a1,s2),add(a2,s3))))
        check('generic clipping fixes both endpoints '+str(index),all(value(path,F(0))==xx and value(path,F(1))==yy for path,xx,yy in zip((s1,s2,s3),x,y)))
        check('generic middle coordinate is monotone with exact variation '+str(index),variation(s2)==d2)
        check('generic active-margin cancellation controls next direction '+str(index),maxslope(a2)<=F(3,4)*(F(3,2)*d1+d2))
        check('generic last variation has global max bound '+str(index),variation(s3)<=max(d3,F(3,4)*(F(3,2)*d1+d2)))
        if maximum_abs(add(s2,scale(raw[1],-1)))>0:middle_clip+=1
        if maximum_abs(add(s3,scale(raw[2],-1)))>0:final_clip+=1
        if variation(s3)>d3:nonmonotone_final+=1
    check('generic fixtures exercise moving middle boundary',middle_clip>0)
    check('generic fixtures exercise moving final boundary',final_clip>0)
    check('generic fixtures forbid an assumed monotone final coordinate',nonmonotone_final>0)
    zero_face=clip(line(0),line(0,F(1,2)),cap=F(0))
    check('singleton zero face needs no amplitude division',maximum_abs(zero_face)==0 and variation(zero_face)==0)

    paths=[
      'paper/GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27.md',
      'experiments/global_half_margin_path_v22_2026_09_27.py',
      'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md',
      'paper/WIDE_ANGLE_OPERATOR_ATTACK_2026_09_27.md',
      'paper/QUANTITATIVE_ADMISSIBILITY_CHART_2026_09_23.md',
      'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
      'paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
      'paper/OUTPUT_CONDITIONED_RESPONSE_V21_2026_09_27.md',
    ]
    report=dict(status='PASS',checks=len(checks),check_names=checks,generic_path_pairs=len(pairs),
      middle_clipping_fixtures=middle_clip,final_clipping_fixtures=final_clip,nonmonotone_final_fixtures=nonmonotone_final,
      path_multiplier=str(k),global_linear_caps=['57/2','18','6'],both_half_margin_endpoints_required=True,
      small_tube_required=False,raw_segment_convexity_proved=False,physical_rotor_path_claimed=False,
      all18_native_unknowns_retained=True,actual_optical_exclusion_proved=False,physical_existence_proved=False,
      full18_recovery_proved=False,optical_states=0,optical_records=0,optical_expression_evaluations=0,
      optical_derivative_boxes=0,optical_forward_calls=0,optical_observations_instantiated=0,
      physical_rotor_numerical_evaluations=0,
      sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/global_half_margin_path_v22.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report_sha256=hashlib.sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':main()
