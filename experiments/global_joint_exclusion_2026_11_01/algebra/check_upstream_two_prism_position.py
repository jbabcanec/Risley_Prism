"""Exact inverse-AD/retention controls and the saved384 obstruction diagnostic."""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
from itertools import product
import hashlib,json,time
import numpy as np
import upstream_two_prism_position as correlation
import later_partial_upper_v4 as old
from check_upstream_position_correlation_v2 import inverse
from native_direction_caps import ROOT,HERE,plain
from risley_lattice.validated_arithmetic import DyadicContext

def correlated_support(cell,R,bits=96):
    I=DyadicContext(bits).interval;air=old.air;sq=air.square;meet=air.intersect
    x,u,n=[I(*p) for p in cell];b=air.stage(x,u,n,F(2,5),F(6,5),F(7,20))
    b['A']=meet(b['A'],I(F(17,25),F(6,5)))
    t=x/(1-sq(x)).sqrt();K=(sq(n)-1)/(b['c']*b['E']*(b['D']+b['E'])*sq(b['v']))
    boxes=[correlation.enclosure(x),I(2,15),I(50,200)];yc=(b['A'],b['A']*t,b['T']);y0=3*b['A']*b['glass']
    observed=I(-R,R)
    for _ in range(2):
        for j,c in enumerate(yc):
            if c.lower<=0<=c.upper:continue
            other=y0+sum((yc[k]*boxes[k] for k in range(3) if k!=j),I(0))
            necessary=(observed-other)/c
            if max(boxes[j].lower,necessary.lower)>min(boxes[j].upper,necessary.upper):
                return None,b,K,t,boxes,dict(kind='output_strip_impossible',geometry_coordinate=j,
                    current_interval=(boxes[j].lower,boxes[j].upper),required_interval=(necessary.lower,necessary.upper))
            boxes[j]=meet(boxes[j],necessary)
    wc=(-K*b['C'],-K*b['C']*t,K);lambdas={F(0)}
    for w,y in zip(wc,yc):
        if y.midpoint:lambdas.add(F(round(16*w.midpoint/y.midpoint),16))
    results=[]
    for lam in lambdas:
        cq=-K*b['C']-lam*b['A'];cd=K-lam*b['T']
        value=abs(lam)*R+(cq*boxes[0]+cq*t*boxes[1]+cd*boxes[2]+3*cq*b['glass']).upper
        results.append(value)
    return min(results),b,K,t,boxes,None

def outer_geometry_lp(b,K,t,R):
    # Diagnostic proposal only. Exact correlation/support above supplies proof.
    A,T,g,C,k,tt=map(float,(b['A'].midpoint,b['T'].midpoint,b['glass'].midpoint,b['C'].midpoint,K.midpoint,t.midpoint))
    yc=np.array([A,A*tt,T]);y0=3*A*g;wc=np.array([-k*C,-k*C*tt,k]);w0=-3*k*C*g
    bounds=[(-33.5,33.5),(2.,15.),(50.,200.)];vertices=[]
    for ends in product((0,1),repeat=3):vertices.append(np.array([bounds[j][ends[j]] for j in range(3)]))
    for free in range(3):
        if yc[free]==0:continue
        other=[j for j in range(3) if j!=free]
        for ends in product((0,1),repeat=2):
            for output in (-float(R),float(R)):
                v=np.zeros(3)
                for j,e in zip(other,ends):v[j]=bounds[j][e]
                v[free]=(output-y0-sum(yc[j]*v[j] for j in other))/yc[free]
                if bounds[free][0]-1e-9<=v[free]<=bounds[free][1]+1e-9:vertices.append(v)
    feasible=[v for v in vertices if abs(float(yc@v+y0))<=float(R)+1e-8]
    best=max(feasible,key=lambda v:float(wc@v+w0))
    return dict(Qbar2_gap_screen=best.tolist(),partial_value=float(wc@best+w0),output=float(yc@best+y0),numerical_auxiliary_only=True)

def main():
    started=time.perf_counter();record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    cp=HERE/'upstream_two_prism_position_certificate.json';cert=json.loads(cp.read_text());assert correlation.verify(record,cert)
    precise=correlation.derive(record,bits=192);ctx=DyadicContext(192);I=ctx.interval;prior=correlation.first.native_prior();nlo,nhi=prior[10]
    identities=negative_E=retention=0
    for u,angle,n in product((F(-24,25),F(-191,200),F(-9,10),F(0),F(359,1000),F(9,10),F(191,200),F(24,25)),(-18,-9,0,9,18),(nlo,(nlo+nhi)/2,nhi)):
        s,c=ctx.sincos_turns(F(angle,360));v=I(1-u*u).sqrt();E=c*v-s*u;actual=None
        for coordinate in ('u','phi','n'):
            actual,derivative=inverse(I(u),s,c,I(n),coordinate)
            if coordinate=='phi':assert derivative.upper<0
            elif coordinate=='u':
                if E.lower>0:assert derivative.lower>0
                elif E.upper<0:assert derivative.upper<0
            elif angle>0:assert derivative.upper<0
            elif angle<0:assert derivative.lower>0
            identities+=1
        if E.upper<0:negative_E+=1
        lo=max(-correlation.U2CAP,u-F(1,10**6));hi=min(correlation.U2CAP,u+F(1,10**6));cs=correlation.constants(128,nlo,nhi);J=DyadicContext(128).interval
        # Compare a fresh192-bit point enclosure with the independently rounded
        #128-bit bound, avoiding meaningless nesting demands on two differently
        # evaluated enclosures of the same exact boundary point at equal precision.
        low=min(correlation.endpoint(a,1,J,cs).lower for a in (lo,hi));high=max(correlation.endpoint(a,-1,J,cs).upper for a in (lo,hi))
        if not low<=actual.lower<=actual.upper<=high:
            raise AssertionError(dict(u=str(u),angle=angle,n=str(n),lower_gap=float(actual.lower-low),upper_gap=float(high-actual.upper)))
        retention+=1
    # Original first/two-prism native points and their exact reflection.
    saved=HERE/'later_partial_upper_v2_controls.json';rows=json.loads(saved.read_text())['rows'];native=0
    for row in rows:
        z=list(map(F,row['air_point']));source,gap,_=map(F,row['geometry'])
        for sign in (-1,1):
            x,u,y=map(lambda a:sign*a,z[:3]);n,N=z[4:6]
            r1=old.air.stage(I(x),I(u),I(n),F(3,10),F(41,40),F(3,5))
            r2=old.air.stage(I(u),I(y),I(N),F(1,6),F(16,15),F(7,25))
            Q1=r1['A']*(sign*source+6*I(x)/I(1-x*x).sqrt()+3*r1['glass'])
            Q2=r2['A']*(Q1+gap*I(u)/I(1-u*u).sqrt()+3*r2['glass'])
            bound=correlation.details(I(y-F(1,10**6),y+F(1,10**6)))
            assert bound['incoming_first_ray'].lower<=u<=bound['incoming_first_ray'].upper
            assert bound['Qbar2'].lower<=Q2.lower<=Q2.upper<=bound['Qbar2'].upper;native+=1
    checkpoint=HERE/'third_partial_upper_384_checkpoint_01.json';raw=json.loads(checkpoint.read_text());pending=max(raw['pending'],key=lambda r:len(r['path']))
    saved_cell=tuple(tuple(map(F,p)) for p in pending['cell']);R=F(cert['output_strip_abs_upper'])
    saved96=old.enclosure(saved_cell,2,R,bits=96)
    # The deepest80-bit checkpoint lies at an optical-face rounding boundary.
    # Record its fresh96-bit classification. Separately move the last outgoing
    # ray inward by1e-4 and enclose a1e-7 physical ray box for the Q comparison.
    center=[F(float((a+b)/2)) for a,b in saved_cell];center[1]-=F(1,10000)
    cell=tuple((v-F(1,10**7),v+F(1,10**7)) for v in center)
    previous=old.enclosure(cell,2,R,bits=96);upper,b,K,t,geometry,contradiction=correlated_support(cell,R)
    correlation_box=correlation.details(I(*cell[0]));aux=outer_geometry_lp(b,K,t,R)
    assert previous['kind']=='bounded' and (contradiction is not None or upper<384)
    assert F(aux['Qbar2_gap_screen'][0])<correlation_box['Qbar2'].lower
    tamper=[]
    for name in ('second_gain_interval','incoming_first_abs_cap','extension','source','scope','promotion'):
        bad=deepcopy(cert)
        if name=='second_gain_interval':bad[name][0]='1'
        elif name=='incoming_first_abs_cap':bad[name]='1/10'
        elif name=='extension':bad['extension_allows_negative_E_and_non_native_incoming_x']=False
        elif name=='source':bad['source_hashes']['fake']='0'*64
        elif name=='scope':bad[name]='candidate local prior'
        else:bad['complete_partial_upper_proved_here']=True
        assert not correlation.verify(record,bad);tamper.append(name)
    result=plain(dict(status='PASS_TWO_PRISM_CORRELATION_WITH_SAVED_OBSTRUCTION_REPLAY',certificate_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(correlation.__file__).read_bytes()).hexdigest(),controls_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        independent_inverse_AD_identities=identities,negative_E_extension_points=negative_E,inverse_endpoint_enclosures=retention,
        original_native_two_prism_retention_checks=native,precisions=[128,192],tampering_rejected=tamper,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),saved_cell_depth=len(pending['path']),
        saved_cell_float=[[float(a),float(b)] for a,b in saved_cell],saved_cell_fresh_96bit_classification=saved96,
        nearby_physical_auxiliary_box=cell,old_Qbar2_interval=(-F(67,2),F(67,2)),
        new_first_ray_interval=(correlation_box['incoming_first_ray'].lower,correlation_box['incoming_first_ray'].upper),
        new_Qbar2_interval=(correlation_box['Qbar2'].lower,correlation_box['Qbar2'].upper),
        old_exact_partial_upper=previous['partial_upper'],new_exact_partial_upper_on_nearby_physical_box=upper,
        new_exact_output_geometry_contradiction=contradiction,
        old_auxiliary_geometry_maximizer=aux,old_maximizer_excluded_by_new_exact_upstream_correlation=True,
        only_saved_or_nearby_auxiliary_regions_checked=True,complete_cap384_certificate_proved=False,global_recovery_proved=False,seconds=time.perf_counter()-started))
    out=HERE/'upstream_two_prism_position_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],old_upper=float(previous['partial_upper']),new_upper=None if upper is None else float(upper),new_output_impossible=contradiction is not None,Qbar2=[float(correlation_box['Qbar2'].lower),float(correlation_box['Qbar2'].upper)],
        numerical_outer_maximizer=aux,AD_identities=identities,native_retention=native,seconds=result['seconds'],global_recovery_proved=False)),flush=True)

if __name__=='__main__':main()
