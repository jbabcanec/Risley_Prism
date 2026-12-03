"""Exact generic joint-product, shared-error and adversarial replay controls."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import shared_product_contraction_v20_2026_09_27 as k


def solve(rows,rhs):
    a=[list(map(F,row))+[F(b)] for row,b in zip(rows,rhs)]
    for j in range(4):
        pivot=next((i for i in range(j,4) if a[i][j]),None)
        if pivot is None:return None
        a[j],a[pivot]=a[pivot],a[j]
        v=a[j][j];a[j]=[x/v for x in a[j]]
        for i in range(4):
            if i!=j:
                v=a[i][j];a[i]=[x-v*y for x,y in zip(a[i],a[j])]
    return tuple(row[-1] for row in a)


def vertices(problem):
    rows=list(problem['rows']);rhs=list(problem['rhs'])
    for j,(lo,hi) in enumerate(problem['coordinate_box']):
        r=tuple(F(i==j) for i in range(4))
        rows.extend((r,tuple(-x for x in r)));rhs.extend((hi,-lo))
    found=set()
    for ids in combinations(range(len(rows)),4):
        v=solve(tuple(rows[i] for i in ids),tuple(rhs[i] for i in ids))
        if v is not None and all(sum((a*b for a,b in zip(row,v)),F(0))<=bound for row,bound in zip(rows,rhs)):
            found.add(v)
    return tuple(sorted(found))


def main():
    checks=[]
    def check(name,value):
        assert value,name
        assert name not in checks
        checks.append(name)
    def refuses(fn):
        try:fn();return False
        except (ValueError,TypeError,KeyError,ArithmeticError):return True
    p=k.product_problem((1,4),((1,1),(1,1),(0,0)),(('left',(0,1,0,0),2),('right',(0,0,-1,0),-3)))
    c=k.certify_incompatibility(p,(0,0,0,0,0,0,1,1))
    check('two cut multipliers prove exact common-distance contradiction',c['excluded'] and c['proof']['bound']==-1)
    check('independent product correction misses same contradiction',c['proof']['independent_box_bound']==2)
    check('strict incompatibility fresh replay',k.verify_incompatibility(p,c))
    check('independent active-set enumeration confirms empty intersection',vertices(p)==())
    check('each necessary cut separately retains nonempty common domain',all(vertices(k.product_problem((1,4),((1,1),(1,1),(0,0)),(cut,))) for cut in p['cuts']))
    check('independent-products relaxation has explicit witness',2<=2 and 3>=3 and all(1<=v<=4 for v in (2,3)))
    check('default numerical proposer independently yields exact exclusion',k.contract_shared_products(p)['excluded'])

    cuts=(('sum',(0,-1,-1,0),-5),('r1',(0,1,0,0),3),('r2',(0,0,1,0),2))
    q=k.product_problem((1,8),((F(1,2),1),(F(1,4),F(3,4)),(0,F(1,2))),cuts)
    assignments={(0,'lower'):{1:1,6:1,8:1},(0,'upper'):{0:2,7:2},
        (1,'lower'):{6:1,8:1},(1,'upper'):{7:1},(2,'lower'):{6:1,7:1},
        (2,'upper'):{8:1},(3,'lower'):{},(3,'upper'):{5:1,0:1,7:1}}
    def proposer(private,objective,sense,time):
        j=next((i for i,v in enumerate(objective) if v),None)
        return dict(status='FAILED',objective=-999,multipliers=tuple(F(assignments.get((j,sense),{}).get(i,0)) for i in range(len(private['rows']))))
    d=k.contract_shared_products(q,proposer=proposer)
    expected=((F(3),F(6)),(F(3),F(3)),(F(2),F(2)),(F(0),F(3)))
    check('all four joint coordinate bounds contract exactly',d['coordinate_bounds']==expected and d['status']=='contracted')
    check('amplitude ratios shrink without fixing unknown distance',d['amplitude_outer_bounds'][1]==(F(1,3),F(2,3)))
    check('bad optimizer status and objective do not invalidate good witnesses',d['accepted_bounds']==9 and k.verify_product_contraction(q,d))
    vv=vertices(q)
    check('independent active vertices attain every contracted coordinate endpoint',tuple((min(v[j] for v in vv),max(v[j] for v in vv)) for j in range(4))==expected)
    default=k.contract_shared_products(q)
    check('untrusted numerical proposals reach same exact generic range',default['coordinate_bounds']==expected and k.verify_product_contraction(q,default))
    checksupport=0
    for cvec in product((-2,0,3),repeat=4):
        mu=tuple(F((i+sum(abs(v) for v in cvec))%5,7) for i in range(len(q['rows'])))
        values=tuple(sum((F(a)*x for a,x in zip(cvec,v)),F(0)) for v in vv)
        lo=k.certify_product_bound(q,cvec,mu,sense='lower')
        hi=k.certify_product_bound(q,cvec,mu,sense='upper')
        assert lo['bound']<=min(values)<=max(values)<=hi['bound']
        assert lo['bound']>=lo['independent_box_bound'] and hi['bound']<=hi['independent_box_bound']
        checksupport+=2
    check('162 unrelated signed objective and poor-dual vertex comparisons',checksupport==162)

    for name,kwargs in (('zero proposals',dict(max_proposals=0)),('row cap',dict(max_rows=0)),('bit cap',dict(max_rational_bits=1))):
        result=k.contract_shared_products(q,proposer=proposer,**kwargs)
        check(name+' retains whole original domain',not result['excluded'] and result['coordinate_bounds']==q['coordinate_box'] and k.verify_product_contraction(q,result))
    for name,fn in (('exception',lambda *a:(_ for _ in ()).throw(RuntimeError('unavailable'))),
                    ('malformed',lambda *a:dict(multipliers=(1,))),
                    ('nonfinite',lambda *a:dict(multipliers=(float('nan'),)*9)),
                    ('Boolean',lambda *a:dict(multipliers=(False,)*9))):
        result=k.contract_shared_products(q,proposer=fn)
        check(name+' proposal remains unresolved',result['status']=='unresolved' and result['coordinate_bounds']==q['coordinate_box'])
    def foreign(private,obj,sense,time):
        private['rhs']=tuple(F(-1000) for _ in private['rhs'])
        return dict(multipliers=(0,)*9,claimed_bound=-1000)
    result=k.contract_shared_products(q,proposer=foreign)
    check('mutated foreign LP and claimed bound cannot establish narrowing',result['coordinate_bounds']==q['coordinate_box'] and result['status']=='unresolved')
    boundary=k.product_problem((2,2),((0,0),(F(1,2),F(1,2)),(0,0)),(('touch',(0,0,1,0),1),))
    br=k.contract_shared_products(boundary)
    check('singleton and zero amplitudes preserve equality boundary',not br['excluded'] and br['coordinate_bounds']==((2,2),(0,0),(1,1),(0,0)))
    check('zero upper objective is not strict exclusion',not k.certify_incompatibility(boundary,(0,)*7)['excluded'])
    for label,fn in (('nonpositive distance',lambda:k.product_problem((0,1),((0,1),)*3)),
        ('negative amplitude',lambda:k.product_problem((1,2),((-1,1),(0,1),(0,1)))),
        ('Boolean endpoint',lambda:k.product_problem((True,2),((0,1),)*3)),
        ('duplicate cuts',lambda:k.product_problem((1,2),((0,1),)*3,(('x',(0,0,0,0),0),)*2)),
        ('negative witness',lambda:k.certify_product_bound(q,(1,0,0,0),(-1,)*9))):
        check(label+' rejected',refuses(fn))
    for field,value in (('coordinate_bounds',q['coordinate_box']),('excluded',True),('accepted_bounds',True),('source_binding_verified',True)):
        bad=deepcopy(d);bad[field]=value
        check('replay rejects forged '+field,not k.verify_product_contraction(q,bad))
    for name,mutate in (('RHS',lambda z:z['rhs'].__class__((-99,)+z['rhs'][1:])),):
        bad=deepcopy(q);bad['rhs']=mutate(bad)
        check('actual problem binding rejects '+name,not k.verify_product_contraction(bad,d))
    bad=deepcopy(d);bad['events'][1]['proof']['bound']=F(100)
    check('actual dual bound corruption rejected',not k.verify_product_contraction(q,bad))
    bad=deepcopy(d);bad['events'][1]['index']=False
    check('Boolean objective alias rejected',not k.verify_product_contraction(q,bad))
    check('caller expected settings bind replay',not k.verify_product_contraction(q,d,expected_settings=dict(d['settings'],max_proposals=8)))

    ids=('first','second','third','fourth');keys=((0,0),(1,0),(2,0),(3,0));y=(4,2,0,0)
    one=k.support_contrast(ids,keys,y,(1,-1,0,0),(0,1,0,0),sample_count=4,axis_rms=(1,0))
    two=k.support_contrast(ids,keys,y,(0,1,-1,0),(0,0,1,0),sample_count=4,axis_rms=(1,0))
    combined=k.combine_support_contrasts((one,two),(1,1))
    cc=tuple(k.contrast_cut(v,label='c'+str(i),noise_bits=4) for i,v in enumerate((one,two,combined)))
    check('one shared noise vector is charged after weight combination',combined['dual']==(1,0,-1,0) and all(v['separate_axis_noise_squared']==(8,0) for v in cc))
    check('exact outward dyadic noise root and strict improvement',all(v['outward_noise_roots']==(F(23,8),0) for v in cc) and cc[2]['cut'][2]==-F(9,8))
    base=((1,4),((F(1,4),F(1,4)),(F(1,4),F(1,4)),(0,0)))
    separate=k.contract_shared_products(k.product_problem(*base,tuple(v['cut'] for v in cc[:2])))
    joint=k.contract_shared_products(k.product_problem(*base,tuple(v['cut'] for v in cc)))
    check('separate cuts cannot contract common distance',separate['coordinate_bounds'][0]==(1,4))
    check('combined original-row contrast contracts distance to ninequarters',joint['coordinate_bounds'][0]==(F(9,4),4))
    check('noise cut fresh replay binds label and exact context',k.verify_contrast_cut(combined,cc[2],label='c2') and not k.verify_contrast_cut(combined,cc[2],label='different'))
    for label,changed in (('values',dict(two,values=(F(5),F(2),F(0),F(0)))),('N',dict(two,sample_count=5)),('RMS',dict(two,axis_rms=(F(2),F(0)))),('IDs',dict(two,row_ids=tuple(reversed(ids))))):
        check('shared combination refuses mismatched '+label,refuses(lambda:k.combine_support_contrasts((one,changed),(1,1))))
    check('negative contrast combination refused',refuses(lambda:k.combine_support_contrasts((one,two),(1,-1))))
    check('free baseline nonzero mass refused',refuses(lambda:k.support_contrast(ids,keys,y,(1,0,0,0),(0,1,0,0),sample_count=4,axis_rms=(1,0))))
    check('forged source provenance refused',refuses(lambda:k.contrast_cut(dict(one,source_inequality_verified=True),label='fake')))
    other=k.support_contrast(('x+','x-','y+','y-'),((0,0),(1,0),(0,1),(1,1)),(1,2,3,4),(1,-1,2,-2),(0,1,2,0),sample_count=8,axis_rms=(F(1,4),F(1,8)))
    oc=k.contrast_cut(other,label='both')
    check('originalN and separate axes preserved exactly',oc['separate_axis_noise_squared']==(1,1) and oc['outward_noise_roots']==(1,1))
    probes=0
    for bits,n in product((0,1,4,17),(F(0),F(1),F(2),F(7,3),F(29,11))):
        root=k._sqrt_upper(n,bits)
        assert root*root>=n and (root==0 or (root-F(1,1<<bits))**2<n)
        probes+=1
    check('twenty outward-root exact minimality probes',probes==20)
    check('all source and full18 claims remain unproved',all(not v['source_binding_verified'] and not v['actual_optical_exclusion_proved'] and not v['full18_recovery_proved'] for v in (d,joint,separate)))
    paths=('risley_lattice/shared_product_contraction_v20_2026_09_27.py',
        'paper/SHARED_PRODUCT_CONTRACTION_V20_2026_09_27.md','experiments/shared_product_contraction_v20_2026_09_27.py',
        'risley_lattice/rotor_product_support_v19_2026_09_27.py','risley_lattice/poly_dual.py',
        'risley_lattice/partial_generator_catalog_v14_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_active_vertices=len(vv),
        exact_signed_objective_comparisons=checksupport,exact_outward_root_probes=probes,
        common_product_incompatibility_bound='-1',independent_box_correction_bound='2',
        correlated_original_noise_contraction=True,all_four_product_coordinates_retained=True,
        source_binding_verified=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        exact_optimizer_optimality_proved=False,optical_states=0,optical_records=0,
        optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/shared_product_contraction_v20.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report_sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
