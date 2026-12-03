"""Independent generic corner algebra and source review evidence; no optics."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import affine_corner_minorant_v14_2026_09_27 as corners
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import partial_inner_minorant_v13_2026_09_27 as partial


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    b=arithmetic.ExpressionBuilder()
    x,y,z,h=(b.input(name) for name in ('x','y','z','h'))
    d,g,p,q=(b.input(name) for name in ('d','g','p','q'))
    f=7+(d-g)*h+p*(1+x+2*y).square()+q*(x-1).square()+g*z.square()
    dag=b.freeze({'f':f})
    box=dict(x=(-F(1,4),F(1,4)),y=(-F(1,8),F(1,8)),z=(-F(1,4),F(1,4)),
             h=(-F(1,4),F(1,4)),d=(1,2),g=(3,4),p=(-2,1),q=(-1,2))
    anchor=dict(x=0,y=0,z=0)
    ws=dict(x=F(1,8),y=-F(1,4),z=0);ss=dict(p=1,q=1)
    kwargs=dict(output_name='f',affine_names=('d','g','p','q'),retained_affine_names=('p','q'),
                inner_names=('x','y','z'),anchor=anchor,wedge_slopes=ws,source_slopes=ss)
    proof=corners.certify_affine_corner_minorant(dag,box,**kwargs)
    check('independent mixed quadratic corner certificate ready',proof['status']=='ready')
    check('complete original prefix remains byte-equivalent',
          proof['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('all16 raw enclosures present',len(proof['records'])==16)
    for i,(sides,rec) in enumerate(zip(product((0,1),repeat=4),proof['records'])):
        D,G,P,Q=(F(box[name][side]) for name,side in zip(('d','g','p','q'),sides))
        lo=7+P+Q-abs(D-G)/4
        hi=7+P+Q+abs(D-G)/4
        qlo=min(F(0),P/4)+min(F(0),Q/16)
        qhi=max(F(0),P/4)+max(F(0),Q/16)+G/16
        check('independent corner V/G/Q formulas '+str(i),
            rec['base_value_interval']==(lo,hi)
            and rec['base_gradient_intervals']==dict(x=(2*P-2*Q,)*2,y=(4*P,)*2,z=(F(0),)*2)
            and rec['half_second_remainder_interval']==(qlo,qhi))
    check('independent common intercept exact',proof['combination']['constant']==F(11,4))
    check('fresh full generic replay',corners.verify_affine_corner_minorant(dag,box,proof,**kwargs))
    old=partial.certify_partial_minorant(dag,box,output_name='f',inner_names=('x','y','z','p','q'),
        anchor=dict(anchor,p=0,q=0),coefficients=dict(ws,**ss))
    check('corner reduction strictly sharpens full five-inner remainder',
          old['status']=='ready' and proof['combination']['constant']>old['minorant']['constant'])
    comparisons=0
    for sx,sy,sz,sh,D,G,P,Q in product((-1,1),(-1,1),(-1,1),(-1,1),(1,2),(3,4),(-2,1),(-1,2)):
        X,Y,Z,H=F(sx,4),F(sy,8),F(sz,4),F(sh,4)
        value=7+(D-G)*H+P*(1+X+2*Y)**2+Q*(X-1)**2+G*Z*Z
        lower=proof['combination']['constant']+F(1,8)*X-F(1,4)*Y+P+Q
        assert lower<=value
        comparisons+=1
    check('256 exact independently evaluated product corners',comparisons==256)
    # Interior affine interpolation is checked independently, including
    # non-midpoint barycentric weights and every one of16 contributing terms.
    affine_names=('d','g','p','q')
    interior=(F(4,3),F(15,4),F(2,5),-F(1,7))
    coordinate_weights=tuple((value-F(box[name][0]))/(F(box[name][1])-F(box[name][0]))
                             for name,value in zip(affine_names,interior))
    X,Y,Z,H=F(1,7),-F(1,11),F(1,9),-F(1,8)
    total=F(0);weight_sum=F(0)
    for sides in product((0,1),repeat=4):
        values=tuple(F(box[name][side]) for name,side in zip(affine_names,sides))
        weight=F(1)
        for bit,t in zip(sides,coordinate_weights):weight*=t if bit else 1-t
        D,G,P,Q=values
        total+=weight*(7+(D-G)*H+P*(1+X+2*Y)**2+Q*(X-1)**2+G*Z*Z)
        weight_sum+=weight
    D,G,P,Q=interior
    check('exact non-midpoint sixteen-corner interpolation identity',weight_sum==1 and
          total==7+(D-G)*H+P*(1+X+2*Y)**2+Q*(X-1)**2+G*Z*Z)
    ckwargs={key:kwargs[key] for key in ('output_name','affine_names','retained_affine_names')}
    ckwargs['affine_box']={name:box[name] for name in affine_names}
    nonlinear=b.freeze({'f':f+d*g})
    check('genuine nonaffine output refused',
          corners.compile_affine_corner_program(nonlinear,**ckwargs)['status']=='unresolved')
    badbuilder=arithmetic.ExpressionBuilder()
    zz={name:badbuilder.input(name) for name in ('x','y','z','d','g','p','q')}
    badbuilder.constant(-1).sqrt()
    bad=badbuilder.freeze({'f':zz['x']+zz['p']})
    badbox={name:box[name] for name in zz}
    guard=corners.certify_affine_corner_minorant(bad,badbox,**kwargs)
    check('inactive original root-domain failure cannot be canceled',
          guard['status']=='unresolved' and guard['combination'] is None)
    wrong=deepcopy(proof);wrong['combination']['constant']+=1
    check('altered common intercept rejected',not corners.verify_affine_corner_minorant(dag,box,wrong,**kwargs))
    check('changed original affine domain rejected',not corners.verify_affine_corner_minorant(dag,dict(box,p=(-1,1)),proof,**kwargs))
    check('changed common source slope rejected',not corners.verify_affine_corner_minorant(dag,box,proof,**dict(kwargs,source_slopes=dict(p=0,q=1))))
    check('generic provenance distinction retained',proof['enclosure_provenance_verified'] is True
          and proof['source_binding_verified'] is False
          and proof['combination']['enclosure_provenance_verified'] is False)
    paths=('risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/seven_degree_affine_corners_v14_2026_09_27.py',
        'paper/SEVEN_DEGREE_AFFINE_CORNERS_V14_2026_09_27.md',
        'experiments/seven_degree_affine_corners_v14_control_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/seven_degree_affine_corners_v14_control.json',
        'experiments/affine_corner_minorant_independent_audit_2026_09_27.py',
        'paper/AFFINE_CORNER_MINORANT_INDEPENDENT_AUDIT_V14_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        exact_generic_product_comparisons=comparisons,
        old_generic_constant=str(old['minorant']['constant']),new_generic_constant='11/4',
        optical_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusions_proved=0,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/affine_corner_minorant_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),old_generic_constant=str(old['minorant']['constant']),new_generic_constant='11/4')))


if __name__=='__main__':main()
