"""Exact compiled adjugate/source checks, including the zero-rank branch."""
from check_anchored import inputs,HERE,write,anchored,optical,backend,arithmetic
from fractions import Fraction as F
import random
import re
import json


def parse(text):
    tokens=iter(re.findall(r'\(|\)|[^\s()]+',text))
    def one(token):
        if token!='(':return token
        result=[]
        while True:
            nxt=next(tokens)
            if nxt==')':return result
            result.append(one(nxt))
    result=one(next(tokens));assert list(tokens)==[]
    return result


def evaluate(tree,values):
    if isinstance(tree,str):return values[tree] if tree in values else F(tree)
    op,*children=tree
    args=[evaluate(child,values) for child in children]
    if op in ('+','*'):return arithmetic(op,args)
    if op=='-':return -args[0] if len(args)==1 else args[0]-args[1]
    if op=='/':return args[0]/args[1]
    if op=='=':return args[0]==args[1]
    if op=='>=':return args[0]>=args[1]
    if op=='<=':return args[0]<=args[1]
    if op=='>':return args[0]>args[1]
    if op=='<':return args[0]<args[1]
    if op=='not':return not args[0]
    raise ValueError(op)


y,x,eta,tau,digest=inputs()
indices=[0,1,2,50,100,199]
meta=optical.export_graph(indices,prefix='anchored_',observations={k:y[k] for k in indices},eta=eta)['metadata']
parts=anchored._transfer_parts(meta)
queries=anchored.build_geometry_split_exterior_queries(y,eta=eta,candidate=x,tolerance=tau,
    exterior_sample_indices=indices,geometry_rows=[('x',50),('y',100)],side=(16,'lower'))
for query in queries.values():backend._commands(query['smt2'],'QF_NRA')
assert queries['nonsingular']['explicitly_retained_physical_coordinates']==14
assert queries['singular']['explicitly_retained_physical_coordinates']==16
rng=random.Random(812026)
signs=set();assertions_checked=0;nonzero_cases=0
for trial in range(21):
    singular=trial==20
    values={}
    for stages in parts.values():
        for p in stages:
            for name in ('r','E','B'):
                values[p[name]]=F(2) if singular else F(rng.randrange(1,10),rng.randrange(1,10))
            for name in ('X','Xnext'):
                values[p[name]]=F(1,7) if singular else F(rng.randrange(-10,11),rng.randrange(1,10))
            for name in ('Z','D'):
                values[p[name]]=F(3,5) if singular else F(rng.choice([-1,1])*rng.randrange(1,10),rng.randrange(1,10))
    values['anchored_d_W']=F(125);values['anchored_gap']=F(8)
    values['anchored_b_x']=F(1,7);values['anchored_b_y']=F(1,7)
    for (axis,k),stages in parts.items():
        position=F(-2 if axis=='x' else 1)+6*values['anchored_b_'+axis]
        for p in stages:
            L=values[p['Z']]*values[p['D']]
            M=values[p['r']]*values[p['E']]*values[p['B']]
            O=3*values[p['r']]*values[p['E']]*values[p['X']]+values[p['geometry']]*values[p['Xnext']]*values[p['D']]
            position=(M*position+O)/L
        values[stages[-1]['position']]=position
    for mode,query in queries.items():
        current=dict(values)
        clauses=[]
        for line in query['smt2'].splitlines():
            if not line.startswith('(assert ') or 'anchored_expression_' not in line:continue
            relation=parse(line)[1]
            if (relation[0]=='=' and isinstance(relation[1],str)
                    and relation[1].startswith('anchored_expression_') and relation[1] not in current):
                current[relation[1]]=evaluate(relation[2],current)
            else:clauses.append(relation)
        geometry=query['geometry_reconstruction']
        det=current[geometry['determinant']]
        assert (det==0)==singular,(trial,mode,str(det))
        if not singular:signs.add(1 if det>0 else -1)
        branch=mode==('singular' if singular else 'nonsingular')
        failed=[relation for relation in clauses if not evaluate(relation,current)]
        if branch:
            assert not failed,failed
            assertions_checked+=len(clauses)
            if mode=='nonsingular':
                nonzero_cases+=1
                assert current[geometry['distance_numerator']]/det==125
                assert current[geometry['gap_numerator']]/det==8
                for axis,target in (('x',-2),('y',1)):
                    rec=query['source_reconstruction'][axis]
                    num=current[rec['comparison_numerator']]
                    den=current[rec['positive_comparison_denominator']]
                    assert den>0 and num/den==target
        else:
            # The explicit determinant guard rejects the other branch.
            # At zero determinant, cleared strict inequalities can also fail.
            guard=['=',geometry['determinant'],'0']
            if mode=='nonsingular':guard=['not',guard]
            assert guard in failed,failed
assert signs=={-1,1}
result=dict(exact_compiled_nonsingular_cases=nonzero_cases,determinant_signs_tested=sorted(signs),
    exact_zero_determinant_case_preserved=True,compiled_assertions_checked=assertions_checked,
    recovered_geometry_exactly=[125,8],recovered_sources_exactly=[-2,1],
    both_branch_parses_passed=True,each_branch_requires_complement_for_global_exclusion=True,
    source_hashes=queries['nonsingular']['source_hashes'],truth_files_read=False,
    record_sha256=digest,global_recovery_proved=False)
write('geometry_controls.json',result)
print(json.dumps(result))
