"""Independent free-algebra/path audit; no optical model imports or evaluations."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
BASE='experiments/results/universal_attack_2026_09_27/'


def affine_nodes(knots,values):
    return [(a,b,va-(vb-va)*a/(b-a),(vb-va)/(b-a))
            for a,b,va,vb in zip(knots,knots[1:],values,values[1:])]


def generic_clamp(knots,low,high,x,y):
    pieces=[]
    for ll,hh in zip(affine_nodes(knots,low),affine_nodes(knots,high)):
        a,b,lb,lm=ll;_,_,hb,hm=hh
        cuts={a,b}
        for intercept,slope in ((lb,lm),(hb,hm)):
            if y-x!=slope:
                cross=(intercept-x)/(y-x-slope)
                if a<cross<b:cuts.add(cross)
        cuts=sorted(cuts)
        for t0,t1 in zip(cuts,cuts[1:]):
            t=(t0+t1)/2;raw=x+(y-x)*t
            bb,mm=(lb,lm) if raw<lb+lm*t else ((hb,hm) if raw>hb+hm*t else (x,y-x))
            pieces.append((t0,t1,bb,mm,lb,lm,hb,hm))
    return pieces


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    def zero(name,value):check(name,S.cancel(value)==0)
    s,c,q,T,R=S.symbols('s c q T R')
    B=q*s+T*c;v=q*s+R*c
    da=-q*s/c-T;db=-q*s/c-R
    zero('inverse rotation fixed-margin incoming derivative',da+B/c)
    zero('inverse rotation fixed-margin outgoing derivative',db+v/c)
    zero('ratio yields cancellation without separate partial bounds',db/da-v/B)
    n,a,Q=S.symbols('n a Q')
    zero('positive cosine branch polynomial factorization',
         (n*n-Q*Q)*(n*n-a*a)-Q*Q*a*a-n*n*(n*n-Q*Q-a*a))
    zero('inverse rotation preserves energy',
         S.expand((q*c-T*s)**2+(q*s+T*c)**2-(q*q+T*T)*(c*c+s*s)))
    check('native input is strictly below half horizontal bound',F(7,16)**2<F(1,2))
    check('native index ensures positive cosine determinant',F(13,10)**2-1>0)
    check('half glass root has strict floor',F(13,10)**2-F(1,2)>F(109,100)**2)
    check('native face bound yields positive cosine',1-F(13,50)**2>F(24,25)**2)
    check('native face longitudinal floor precedes transmission',F(4,5)*F(24,25)-F(13,50)==F(127,250)>0)
    L,f,u=F(100,109),F(61,48),F(3,2)
    check('active margin outgoing derivative bound below ordinary one',L<u)
    check('correlated ordinary inverse derivative is below bound',F(1169,1000)*F(63,50)<u)
    k=L*f
    check('clipping coupling exact',k==F(1525,1308))
    check('first global response coefficient has strict reserve',F(57,2)-(18+9*k)==F(3,436)>0)
    check('second global response coefficient has strict reserve',18-(11+6*k)==F(1,218)>0)

    knots=tuple(map(F,(0,F(1,4),F(3,4),1)))
    low=tuple(map(F,(F(-1,4),F(-1,2),F(-7,4),-2)))
    high=tuple(map(F,(2,F(7,4),F(1,2),F(1,4))))
    variants=[(knots,low,high)]
    # Fixed caps are split at their exact crossings before clamping raw lines.
    cap=F(1,2)
    capcuts=set(knots)
    for a0,b0,z,m in affine_nodes(knots,low)+affine_nodes(knots,high):
        for bound in (-cap,cap):
            if m:
                t=(bound-z)/m
                if a0<t<b0:capcuts.add(t)
    cappedknots=tuple(sorted(capcuts))
    def at(values,t):
        aa,bb,z,m=next(p for p in affine_nodes(knots,values) if p[0]<=t<=p[1])
        return z+m*t
    variants.append((cappedknots,tuple(max(-cap,at(low,t)) for t in cappedknots),
                     tuple(min(cap,at(high,t)) for t in cappedknots)))
    variants.append((knots,(F(0),)*4,(F(0),)*4))
    counts=[];active=0;opposed=0
    for index,(tt,ll,hh) in enumerate(variants):
        xs=[F(j,4) for j in range(-8,9) if ll[0]<=F(j,4)<=hh[0]]
        ys=[F(j,4) for j in range(-8,9) if ll[-1]<=F(j,4)<=hh[-1]]
        held=contained=monotone=variation=True;count=0
        for reverse in (False,True):
            kk=tuple(1-t for t in reversed(tt)) if reverse else tt
            lower=tuple(reversed(ll)) if reverse else ll
            upper=tuple(reversed(hh)) if reverse else hh
            for xx in xs:
                for yy in ys:
                    x,y=(yy,xx) if reverse else (xx,yy)
                    pieces=generic_clamp(kk,lower,upper,x,y)
                    count+=1
                    held &= pieces[0][2]==x and pieces[-1][2]+pieces[-1][3]==y
                    variation &= sum(abs(p[3])*(p[1]-p[0]) for p in pieces)==abs(y-x)
                    for aa,bb,z,m,lb,lm,hb,hm in pieces:
                        contained &= all(lb+lm*t<=z+m*t<=hb+hm*t for t in (aa,bb))
                        monotone &= m*(y-x)>=0 and (y!=x or m==0)
                        if (z,m)!=(x,y-x):active+=1
                    if (y-x)*(upper[-1]-upper[0])<0:
                        opposed+=1
                        assert all((p[2],p[3])==(x,y-x) for p in pieces)
        counts.append(count)
        check('generic endpoints retained variant '+str(index),held)
        check('generic complete segments contained variant '+str(index),contained)
        check('generic all piece slopes have endpoint sign variant '+str(index),monotone)
        check('generic exact variation equals displacement variant '+str(index),variation)
    check('distinct independent moving interval family covers234 pairs',counts==[200,32,2])
    check('generic family exercises actual moving clamps',active>0)
    check('opposed raw and interval directions need no clamp',opposed>0)
    returning=generic_clamp((F(0),F(1,2),F(1)),(F(0),)*3,(F(1),F(0),F(1)),F(1,2),F(1,2))
    check('generic third-coordinate backtracking forbids zero displacement bound',
          sum(abs(p[3])*(p[1]-p[0]) for p in returning)==1)

    author_path=BASE+'global_half_margin_path_v22.json'
    author=json.loads((ROOT/author_path).read_text())
    check('author inventory is final unique94',author['status']=='PASS' and author['checks']==94
          and len(author['check_names'])==len(set(author['check_names']))==94)
    check('author source bindings replay',all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in author['sources'].items()))
    check('author global premise and interpretation exact',author['both_half_margin_endpoints_required'] is True
          and author['small_tube_required'] is False and author['raw_segment_convexity_proved'] is False
          and author['physical_rotor_path_claimed'] is False and author['global_linear_caps']==['57/2','18','6'])
    response_path=BASE+'global_half_row_transport_v22.json'
    audit_path=BASE+'global_half_row_transport_independent_audit_v22.json'
    for label,path in (('response',response_path),('independent response',audit_path)):
        report=json.loads((ROOT/path).read_text())
        sources=report.get('source_sha256',report.get('sources'))
        check(label+' report passes and source hashes replay',report['status']=='PASS'
              and all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in sources.items()))
    check('separate half response caps are the expected constants',
          json.loads((ROOT/response_path).read_text())['half_response_upper']==['18','11','6'])
    paths=('paper/GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27.md',
           'experiments/global_half_margin_path_v22_2026_09_27.py',author_path,
           'paper/GLOBAL_HALF_MARGIN_PATH_INDEPENDENT_AUDIT_V22_2026_09_27.md',
           'experiments/global_half_margin_path_independent_audit_v22_2026_09_27.py',
           'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md',response_path,audit_path)
    report=dict(status='PASS',check_count=len(checks),checks=checks,generic_pair_count=sum(counts),
                independent_inverse_rotation_derivation=True,all_generic_crossings_exact=True,
                both_half_margin_endpoints_required=True,small_tube_required=False,
                global_pair_upper=['57/2','18','6'],defects_found=0,
                actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
                optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
                optical_forward_calls=0,observations_instantiated=0,physical_rotor_numerical_evaluations=0,
                source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    destination=ROOT/BASE/'global_half_margin_path_independent_audit_v22.json'
    destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),generic_pairs=sum(counts),sha256=sha256(destination.read_bytes()).hexdigest())))


if __name__=='__main__':main()
