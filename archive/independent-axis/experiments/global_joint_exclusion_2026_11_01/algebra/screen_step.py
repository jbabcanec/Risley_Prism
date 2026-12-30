"""Record-implied terminal propagation positivity; no travel assumption.

Every source equation and branch is retained. The new inequalities are
necessary on the original rational angular outer prior, hence on the native
prior. Only last-screen nodes are constrained, not earlier propagation legs.
"""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import hashlib,json,sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'experiments/global_exclusion_continue_2026_11_01/dreal'))
from native_smt import build_query
from risley_lattice.exact_prior import export_prior

RECORD_SHA='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
FILES=(Path(__file__),ROOT/'experiments/global_exclusion_continue_2026_11_01/dreal/native_smt.py',
    ROOT/'risley_lattice/exact_prior.py',ROOT/'risley_lattice/optical_margin_sharpening_2026_09_27.py',
    ROOT/'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
    ROOT/'paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md')

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def source_hashes():return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}

def gain_controls():
    # 32U^3-32U^2+3U+3 >= 0 on[0,1], exact Bernstein cover.
    out=[];p=(F(3),F(3),F(-32),F(32))
    for a,b in ((F(0),F(1,2)),(F(1,2),F(3,4)),(F(3,4),F(1))):
        power=[sum(p[j]*comb(j,k)*a**(j-k)*(b-a)**k for j in range(k,4)) for k in range(4)]
        bern=[sum(power[k]*F(comb(i,k),comb(3,k)) for k in range(i+1)) for i in range(4)]
        assert min(bern)>=0
        out.append(dict(interval=list(map(str,(a,b))),bernstein=list(map(str,bern))))
    assert F(25,184)<F(9,64)
    return dict(bernstein_cover=out,squared_slack=str(F(9,64)-F(25,184)),gain_upper='11/8')

def derive(record):
    if record['model']!='independent_axis' or record['clock']!='ideal_k_over_20':raise ValueError('Wrong model or clock')
    if record['n_samples']!=len(record['positions']):raise ValueError('Record length')
    prior=export_prior()['coordinates']
    for row,lo,hi in zip(prior,record['prior_lower'],record['prior_upper']):
        if F(lo)!=F(*row['native_interval'][0]) or F(hi)!=F(*row['native_interval'][1]):raise ValueError('Prior mismatch')
    if len(record['prior_lower'])!=18 or len(record['prior_upper'])!=18:raise ValueError('Prior length')
    eta=F(record['eta'])
    if eta<0:raise ValueError('Negative allowance')
    ports=[]
    for k,row in enumerate(record['positions']):
        if len(row)!=2:raise ValueError('Two axes required')
        for axis,observed in enumerate(row):
            y=F(observed);radius=abs(y)+eta
            if radius>=150:raise ValueError('This positive-step specialization requires all radii below150')
            numerator=50-radius/3
            ports.append(dict(sample=k,axis=axis,observed=str(y),radius=str(radius),
                screen_height_lower=str(numerator),screen_height_upper=str(200+radius/3),
                positive_step_lower=str(numerator/F(77,40))))
    return dict(format='record_terminal_positive_step_v1',model=record['model'],clock=record['clock'],
        canonical_record_sha256=digest(record),eta=str(eta),source_hashes=source_hashes(),
        gain_certificate=gain_controls(),face_slope_abs='1/3',third_glass_slope_abs='6/5',
        denominator_upper='77/40',ports=ports,
        minimum_last_step_lower=min((p['positive_step_lower'] for p in ports),key=F),
        all18_original_prior=True,also_valid_coarse_angular_outer_prior=True,
        added_travel_direction_assumption=False,earlier_propagation_signs_constrained=False,
        candidate_used=False,truth_used=False,global_recovery_proved=False)

def replay(record,certificate):return derive(record)==certificate

def attach(query,record,certificate):
    """Fail-closed exact source reconstruction, then append native DAG cuts."""
    if not replay(record,certificate):raise ValueError('Changed record or certificate')
    ib=query['input_binding']
    if ib['model']!=record['model'] or ib['clock']!=record['clock']:raise ValueError('Query model/clock')
    if F(*ib['eta'])!=F(record['eta']):raise ValueError('Query allowance')
    # Canonical rebuild binds every optical row, guard, prior and output band.
    # Candidate only reproduces exterior bookkeeping; it does not set any cut.
    rebuilt=build_query(record,[F(*v) for v in ib['candidate_native']],indices=tuple(query['outputs']),
        side=ib['selected_side'],encoding=ib['dag_encoding'],margin_bounds=True)
    for key in ('definitions','guards','node_enclosures','outputs','source_hashes'):
        if query[key]!=rebuilt[key]:raise ValueError('Changed source graph: '+key)
    if ib['observations']!=rebuilt['input_binding']['observations']:raise ValueError('Observation binding')
    for name,value in query['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:raise ValueError('Changed source file')
    rows=query['definitions'];by={r['name']:r for r in rows}
    bounds={r['name']:r for r in query['node_enclosures']}
    cache={(r['op'],tuple(r['children'])):r['name'] for r in rows}
    guards={r['label']:r for r in query['guards'] if r['label']}
    original_count=len(rows)
    def limit(name,lo,hi):
        row=bounds[name];lo=max(F(lo),F(*row['lower']));hi=min(F(hi),F(*row['upper']))
        if lo>hi:raise ValueError('Contradictory necessary screen bound')
        row['lower']=[lo.numerator,lo.denominator];row['upper']=[hi.numerator,hi.denominator]
        return name
    def node(op,children,lo,hi):
        children=tuple(children);key=(op,children)
        if key in cache:return limit(cache[key],lo,hi)
        name='e'+str(len(rows));r=dict(name=name,op=op,children=children)
        rows.append(r);by[name]=r;cache[key]=name
        lo,hi=F(lo),F(hi)
        bounds[name]=dict(name=name,lower=[lo.numerator,lo.denominator],upper=[hi.numerator,hi.denominator],
            additional_theorem='record_terminal_positive_step_v1')
        query['node_enclosures'].append(bounds[name]);return name
    def shape(name,op,count):
        r=by[name]
        if r['op']!=op or len(r['children'])!=count:raise ValueError('Optical DAG shape')
        return r['children']
    selected=[]
    for port in certificate['ports']:
        k,axis=port['sample'],port['axis']
        if k not in query['outputs']:continue
        Y=query['outputs'][k][axis]
        exitpos,product=shape(Y,'+',2);step,T=shape(product,'*',2)
        distance,mexit=shape(step,'-',2);m,exitpos2=shape(mexit,'*',2)
        if distance!='d_W' or exitpos2!=exitpos:raise ValueError('Not terminal propagation')
        u,Q=shape(m,'/',2);outx,t=shape(T,'/',2)
        label=f'axis{axis}:sample{k}:prism2'
        D=guards[label+':intersection']['left'];E=guards[label+':exit:positive_root']['left']
        QB,ux=shape(D,'-',2);Q2,B=shape(QB,'*',2);u2,x=shape(ux,'*',2)
        if Q2!=Q or u2!=u:raise ValueError('Intersection/face linkage')
        er=shape(E,'sqrt',1)[0];one,Asq=shape(er,'-',2);A1,A2=shape(Asq,'*',2)
        if one!='1' or A1!=A2:raise ValueError('Exit normalization')
        _,norm=shape(A1,'/',2)
        lo=F(port['positive_step_lower']);Klo=F(port['screen_height_lower']);Khi=F(port['screen_height_upper'])
        before=[str(F(*bounds[step][side])) for side in ('lower','upper')]
        limit(step,lo,F(*bounds[step]['upper']))
        step_hi=F(*bounds[step]['upper'])
        Hlo=Klo/step_hi;Hhi=F(77,40)
        mT=node('*',(m,T),-F(37,40),1-Hlo)
        H=node('-',('1',mT),Hlo,Hhi)
        mY=node('*',(m,Y),-F(port['radius'])/3,F(port['radius'])/3)
        K=node('-',(distance,mY),Klo,Khi)
        LH=node('*',(step,H),Klo,Khi)
        balance=node('-',(LH,K),0,0)
        numerator=node('*',(B,norm,E),0,F(4))
        denominator=node('*',(t,D),F(*bounds[t]['lower'])*F(*bounds[D]['lower']),2)
        gain=node('/',(numerator,denominator),0,F(11,8))
        glass_slope=node('/',(x,B),-F(6,5),F(6,5))
        mq=node('*',(m,glass_slope),-F(2,5),F(2,5))
        one_mq=node('-',('1',mq),F(3,5),F(7,5))
        gain_product=node('*',(gain,one_mq),Hlo,Hhi)
        gain_balance=node('-',(H,gain_product),0,0)
        selected.append(dict(port,step_node=step,step_bound_before=before,H_node=H,K_node=K,
            balance_node=balance,gain_node=gain,gain_balance_node=gain_balance,
            H_lower=str(Hlo),step_bound_after=[str(F(*bounds[step][s])) for s in ('lower','upper')]))
    return dict(certificate_sha256=digest(certificate),original_definition_count=original_count,
        added_definition_count=len(rows)-original_count,ports=selected,
        all_original_optical_definitions_retained=True,all18_native_unknowns=True,
        no_local_prior=True,global_recovery_proved=False)
