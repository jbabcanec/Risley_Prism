"""Exact polynomial controls for rotor-norm simplification; no point evaluation."""
from fractions import Fraction as F
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'risley_lattice/exact_rotor_simplify.py'
spec=importlib.util.spec_from_file_location('standalone_rotor_simplify',SOURCE)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)


def add(a,b):
    result=dict(a)
    for key,value in b.items():
        result[key]=result.get(key,F(0))+value
        if not result[key]:del result[key]
    return result


def scale(a,c):return {key:value*c for key,value in a.items() if value*c}


def multiply(a,b):
    result={}
    for left,c in a.items():
        for right,d in b.items():
            key=tuple(x+y for x,y in zip(left,right));result[key]=result.get(key,F(0))+c*d
    return {key:value for key,value in result.items() if value}


def power(a,n,width):
    result={(0,)*width:F(1)}
    while n:
        if n&1:result=multiply(result,a)
        n>>=1
        if n:a=multiply(a,a)
    return result


def variable(index,width):return {tuple(int(i==index) for i in range(width)):F(1)}


def expand(c,names):
    values=[];width=len(names)
    for data in c.nodes:
        if data[0]=='var':value=variable(names.index(data[1]),width)
        elif data[0]=='const':value={(0,)*width:data[1]} if data[1] else {}
        elif data[0]=='sum':
            value={(0,)*width:data[1]} if data[1] else {}
            for child,coefficient in data[2]:value=add(value,scale(values[child],coefficient))
        elif data[0]=='product':
            value={(0,)*width:data[1]}
            for child,exponent in data[2]:value=multiply(value,power(values[child],exponent,width))
        else:raise AssertionError('Nonpolynomial DAG')
        values.append(value)
    return values


def synthetic_template():
    arithmetic={};radial=[];node=0
    for prism in range(1,4):
        v,w,v2,w2,r=range(node,node+5);node+=5
        arithmetic[str(v)]=['var',f'V{prism}'];arithmetic[str(w)]=['var',f'W{prism}']
        arithmetic[str(v2)]=['product',[1,1],[[v,2]]]
        arithmetic[str(w2)]=['product',[1,1],[[w,2]]]
        arithmetic[str(r)]=['sum',[1,1],[[v2,[1,1]],[w2,[1,1]]]];radial.append(r)
    arithmetic[str(node)]=['var','threshold']
    signs={'0':['constant',1],'1':['polynomial',node]}
    conjunction=[[f'guard{i}',0,[1]] for i in range(19)]+[['threshold-comparison',1,[-1,0,1]]]
    return dict(arithmetic=arithmetic,radial_nodes=radial,signs=signs,conjunction=conjunction,
                comparison_sign_node=1,semantics={},prior_specialized=True,
                required_domain=dict(glass_lower=[13,10],glass_upper=[181,100],
                                     abs_primary_rotor_upper=[1,3],abs_beam_upper=[1,2]))


def main():
    started=time.monotonic();checks=[]
    def check(ok,name):checks.append(dict(check=name,passed=bool(ok)))
    def reject(callback,name):
        try:callback()
        except ValueError:check(True,name)
        else:check(False,name)
    x,y,u,v=[variable(i,4) for i in range(4)]
    real=add(multiply(x,u),scale(multiply(y,v),F(-1)))
    imag=add(multiply(x,v),multiply(y,u))
    norm=add(multiply(real,real),multiply(imag,imag))
    expected=multiply(add(multiply(x,x),multiply(y,y)),add(multiply(u,u),multiply(v,v)))
    check(not add(norm,scale(expected,F(-1))),'free_complex_product_norm_identity')
    for k in range(4):
        c=module.PolynomialDAG(seconds=5);a,p,h=[c.var(name) for name in ('a','p','h')]
        un,wn,d=module.rotor(c,a,p,h,k);values=expand(c,('a','p','h'))
        residual=add(add(multiply(values[un],values[un]),multiply(values[wn],values[wn])),
                     scale(multiply(multiply(values[a],values[a]),multiply(values[d],values[d])),F(-1)))
        check(not residual,f'rotor_norm_free_polynomial_k{k}')
    template=synthetic_template();verified=module.verified_radial_nodes(template)
    check(verified=={node:i+1 for i,node in enumerate(template['radial_nodes'])},'all3_patterns_verified')
    bad=copy.deepcopy(template);bad['arithmetic'][str(bad['radial_nodes'][0])][1]=[2,1]
    reject(lambda:module.verified_radial_nodes(bad),'reject_wrong_radial_constant')
    bad=copy.deepcopy(template);bad['radial_nodes'][0],bad['radial_nodes'][1]=bad['radial_nodes'][1],bad['radial_nodes'][0]
    reject(lambda:module.verified_radial_nodes(bad),'reject_wrong_prism_annotation')
    missing=copy.deepcopy(template);del missing['arithmetic'][str(missing['radial_nodes'][2])]
    check(len(module.verified_radial_nodes(missing))==2,'allow_previously_removed_radial_node')
    c=module.PolynomialDAG(seconds=5);bindings={};overrides={};denominators=[]
    for prism in range(1,4):
        a,p,h=[c.var(f'{name}{prism}') for name in ('a','p','h')]
        un,wn,d=module.rotor(c,a,p,h,1);denominators.append(d)
        exponents=tuple(int(j==prism-1) for j in range(3))
        bindings[f'V{prism}']=(un,exponents);bindings[f'W{prism}']=(wn,exponents)
        overrides[template['radial_nodes'][prism-1]]=c.add(c.one,c.power(a,2))
    bindings['threshold']=(c.var('threshold'),module.ZERO_EXP)
    mapped=module.substitute_polynomials(c,template['arithmetic'],bindings,tuple(denominators),overrides)
    check(all(mapped[node]==(value,module.ZERO_EXP) for node,value in overrides.items()),
          'override_applied_before_any_denominator_clearing')
    prior=module._load_sibling('exact_prior').export_prior()
    module.verify_domain(template,prior);check(True,'original_prior_implies_required_domain')
    bad=copy.deepcopy(prior);bad['coordinates'][9]['lower']['value']=[1,1]
    reject(lambda:module.verify_domain(template,bad),'reject_changed_native_prior')
    result=module.bind_records(template,prior,[1],seconds=5)
    check(result['physical_unknowns']==list(module.PHYSICAL_NAMES) and len(result['physical_unknowns'])==18,
          'synthetic_binding_retains_all18_unknowns_and_prior')
    check(result['coordinate_prior']==prior and result['required_domain']==template['required_domain'],
          'synthetic_binding_embeds_prior_and_domain')
    check(len(result['conjunction'])==5 and result['stats']['removed_constant_guard_count']==38,
          'drop_only_accepted_constant_guards')
    rejected=copy.deepcopy(template);rejected['conjunction'][0][2]=[-1]
    contradiction=module.bind_records(rejected,prior,[1],seconds=5)
    check(len(contradiction['conjunction'])==7 and contradiction['stats']['removed_constant_guard_count']==36,
          'retain_constant_false_guards')
    paths=['risley_lattice/exact_rotor_simplify.py','risley_lattice/exact_rotor_binding.py',
           'risley_lattice/exact_prior.py','experiments/exact_rotor_simplify_check.py']
    hashes={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths}
    check(hashes['risley_lattice/exact_rotor_binding.py']=='5943a1af0c45d9aec7c392f3799cccc855ed26404813593a654946cfd52e6bb0',
          'frozen_binding_source_unchanged')
    check(not any(name in sys.modules for name in ('risley_lattice','risley_lattice.model','core')),
          'no_optical_package_or_model_import')
    report=dict(passed=all(row['passed'] for row in checks),checks=checks,source_hashes=hashes,
                seconds=time.monotonic()-started,optical_model_evaluations=0,inverse_solver_calls=0,
                archive_records_read=0,polynomial_point_evaluations=0,
                scope='Free polynomial identities and synthetic interface controls only; no optical fixture or inverse decision')
    folder=ROOT/'experiments/results/simplification_2026_09_16';folder.mkdir(parents=True,exist_ok=True)
    (folder/'rotor_simplify_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('passed','seconds','optical_model_evaluations','inverse_solver_calls')}))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
