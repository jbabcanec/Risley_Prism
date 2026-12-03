"""Independent algebra, interval-AD, geometry-retention and gate controls."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,random,time
import sympy as sp
import later_partial_lower_v2 as kernel
import later_partial_lower_certificate_v2 as gate
from risley_lattice.validated_arithmetic import DyadicContext
from native_direction_caps import ROOT,HERE,plain


class Dual:
    def __init__(self,x,d=0):self.x=x;self.d=x.context.interval(d) if isinstance(d,(int,F)) else d
    def coerce(self,y):return y if isinstance(y,Dual) else Dual(y if hasattr(y,'context') else self.x.context.interval(y))
    def __add__(self,y):y=self.coerce(y);return Dual(self.x+y.x,self.d+y.d)
    __radd__=__add__
    def __neg__(self):return Dual(-self.x,-self.d)
    def __sub__(self,y):return self+-self.coerce(y)
    def __rsub__(self,y):return self.coerce(y)+-self
    def __mul__(self,y):y=self.coerce(y);return Dual(self.x*y.x,self.d*y.x+self.x*y.d)
    __rmul__=__mul__
    def __truediv__(self,y):y=self.coerce(y);return Dual(self.x/y.x,(self.d*y.x-self.x*y.d)/(y.x*y.x))
    def __rtruediv__(self,y):return self.coerce(y)/self
    def sqrt(self):root=self.x.sqrt();return Dual(root,self.d/(2*root))


def differentiated_forward(initial,faces,indices,geometry,selected):
    I=initial.context.interval;x=Dual(initial);source,gap,distance=(Dual(I(v)) for v in geometry)
    P=source+6*x/(1-x*x).sqrt()
    for j,(face,n) in enumerate(zip(faces,indices)):
        n=Dual(n)
        s=Dual(face,1 if j==selected else 0);c=(1-s*s).sqrt();B=(n*n-x*x).sqrt()
        q=c*x+s*B;E=(1-q*q).sqrt();u=c*q-s*E;v=s*q+c*E
        m=s/c;tg=x/B;T=u/v;A=(1-m*T)/(1-m*tg)
        P=A*(P+3*tg)+(distance if j==2 else gap)*T;x=u
    return P


def identity():
    A2,A3,C2,T1,T2,T3,K,KK,KJ,KR,G2,G3,Q,g,d=sp.symbols('A2 A3 C2 T1 T2 T3 K KK KJ KR G2 G3 Q g d', nonzero=True)
    CQ=A2*KJ-KK*C2
    W=CQ*Q+(KK+CQ*T1+KJ*T2)*g+K*d+3*CQ*G2+3*KJ*G3+KR
    Y=A3*A2*Q+A3*(A2*T1+T2)*g+T3*d+3*A3*(A2*G2+G3)
    rho=(KJ-KK*C2/A2)/A3
    reduced=KK*(1+C2*T2/A2)*g+(K-rho*T3)*d+3*KK*C2/A2*G3+KR+rho*Y
    assert sp.cancel(W-reduced)==0
    B,c,s,q,E,D,u,v,d,Y=sp.symbols('B c s q E D u v d Y')
    A=B*E/(v*D);C=B*(s*D+q*E*v)/D**2;K=(D-E)/(c*E*v**2)
    W=K*(d-C*(Y-d*u/v)/A);H=(D-E)/(c*E**2*v*D)
    residual=sp.factor(sp.together(W-H*(d*(c*D+q*E*u)-Y*(s*D+q*E*v))))
    expected=d*(D-E)*(E-c*v+s*u)/(E**2*c*v**2)
    assert sp.cancel(residual-expected)==0
    numerator=sp.together(residual.subs({u:c*q-s*E,v:s*q+c*E})).as_numer_denom()[0]
    remainder=sp.rem(sp.Poly(numerator,c),sp.Poly(c*c+s*s-1,c))
    assert remainder.is_zero
    return dict(residual_before_face_circle=str(residual),polynomial_remainder=str(remainder),
        contrast_substitution='D-E=(n^2-1)/(D+E)',all_divided_factors_positive_on_qualified_chart=True)


if __name__=='__main__':
    started=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());foundation=gate.basis(record,2,96,F(1));R=foundation['output_strip_abs_upper']
    algebra=identity();I=DyadicContext(192).interval;controls=[];attempts=0
    domains={face:gate.basis(record,face,96,F(1))['auxiliary_domain'] for face in (1,2)}
    fixtures=json.loads((HERE/'later_partial_upper_v2_controls.json').read_text())['rows']
    for fixture in fixtures:
        attempts+=1
        z=list(map(F,fixture['air_point']));geometry=tuple(map(F,fixture['geometry']))
        try:
            stages=[kernel.air.stage(I(z[j]),I(z[j+1]),I(z[j+4]),floor,gain,vertical) for j,(floor,gain,vertical) in enumerate(zip(
                (F(3,10),F(1,6),F(2,5)),(F(41,40),F(16,15),F(6,5)),(F(3,5),F(7,25),F(7,20))))]
            faces=[r['s'] for r in stages];indices=[I(v) for v in z[4:]]
            direct=[differentiated_forward(I(z[0]),faces,indices,geometry,j) for j in (1,2)]
            if any(d.x.lower<=-R or d.x.upper>=R for d in direct):continue
            source,gap,screen=map(I,geometry);T0=I(z[0])/(1-I(z[0])*I(z[0])).sqrt()
            Q1=stages[0]['A']*(source+6*T0+3*stages[0]['glass'])
            P1=Q1+gap*stages[0]['T'];Q2=stages[1]['A']*(P1+3*stages[1]['glass'])
            rows=[]
            for face,point,ray,Q in ((1,(z[1],z[2],z[3],z[5],z[6]),direct[0],Q1),(2,(z[2],z[3],z[6]),direct[1],Q2)):
                domain=domains[face];delta=F(1,100000)
                box=tuple((max(a,v-delta),min(b,v+delta)) for v,(a,b) in zip(point,domain))
                result=kernel.enclosure(box,face,R,bits=96)
                assert result['kind']=='bounded' and result['partial_lower']<=ray.d.lower
                actual_geometry=(Q,gap,screen)
                for actual,(lo,hi) in zip(actual_geometry,result['contracted_geometry']):assert lo<=actual.lower<=actual.upper<=hi
                rows.append(dict(face_index=face,box=box,independent_derivative_interval=(ray.d.lower,ray.d.upper),
                    lower=result['partial_lower'],bound_route=result['bound_route'],actual_geometry_retained=True))
            controls.append(dict(air_point=z,geometry=geometry,output_interval=(direct[0].x.lower,direct[0].x.upper),rows=rows))
        except kernel.air.base.Nonphysical:raise AssertionError('Previously physical fixture excluded')
        print('exact_controls',len(controls),flush=True)
    assert len(controls)==24
    partial=gate.derive(record,2,F(1),bits=80,nodes=7,seconds=1)
    assert partial['pending_cells']>0 and not gate.verify(record,partial)
    fake=deepcopy(partial);fake.update(complete=True,pending_cells=0,pending=[],status='COMPLETE_POINTWISE_PARTIAL_LOWER',uniform_partial_bound_proved=True,every_terminal_leaf_arithmetic_replayed=True)
    assert not gate.verify(record,fake)
    altered=deepcopy(partial);altered['gain_closed_lowers']=['1','1','1'];assert not gate.verify(record,altered)
    report=dict(status='PASS_LATER_PARTIAL_LOWER_CONTROLS',exact_terminal_elimination_identity=algebra,
        independent_interval_AD_points=len(controls),independent_partial_box_checks=2*len(controls),
        all_point_geometry_retained_by_two_pass_contractor=True,initial_random_attempts=attempts,
        rows=controls,partial_checkpoint_rejected=True,dropped_pending_cover_rejected=True,changed_gain_scope_rejected=True,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(kernel.__file__),Path(gate.__file__))},
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),seconds=time.perf_counter()-started,
        complete_new_global_recovery_claimed_here=False,global_recovery_proved=False)
    out=HERE/'later_partial_lower_v2_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(report),indent=2)+'\n');print(json.dumps({k:plain(v) for k,v in report.items() if k!='rows'}),flush=True)
