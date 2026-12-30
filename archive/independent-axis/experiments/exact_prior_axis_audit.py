"""Independent structural audit of the saved prior-specialized axis template.

Builds only the small original and specialized radical-expression DAGs to
compare their recurrences. Does not run either sign compiler, evaluate an
optical point, read archive cases or invoke an inverse optimizer.
"""
from fractions import Fraction
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'experiments/results/simplification_2026_09_16'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    spec=importlib.util.spec_from_file_location(name, ROOT/'risley_lattice'/f'{name}.py')
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def fingerprints(c):
    answer=[]
    for data in c.nodes:
        kind=data[0]
        if kind in ('const','var'):
            payload=(kind,str(data[1]))
        elif kind in ('sum','product'):
            payload=(kind,str(data[1]),tuple((answer[child],str(coefficient)) for child,coefficient in data[2]))
        else:
            assert kind=='root'; payload=(kind,data[1],answer[data[2]])
        answer.append(hashlib.sha256(repr(payload).encode()).hexdigest())
    return answer


def main():
    started=time.perf_counter()
    base=load('exact_optical_predicate')
    old_axis=load('exact_optical_axis'); new_axis=load('exact_optical_prior_axis')
    co=base.Circuit(max_nodes=20000,seconds=5); cn=base.Circuit(max_nodes=20000,seconds=5)
    original=old_axis.axis_relation(co); simplified=new_axis.axis_relation(cn)
    old_difference=co.sub(original['numerator'],co.mul(original['variables']['threshold'],original['denominator']))
    assert co.mul(old_difference,original['denominator'])==original['comparison']
    ho,hn=fingerprints(co),fingerprints(cn)
    for name in ('numerator','denominator'):
        assert ho[original[name]]==hn[simplified[name]], name
    assert ho[old_difference]==hn[simplified['comparison']]
    assert original['radical_count']==simplified['radical_count']==9
    assert [(name,ho[rad]) for name,node,rad in co.roots]==[(name,hn[rad]) for name,node,rad in cn.roots]
    assert list(original['variables'])==list(simplified['variables'])
    assert [(name,allowed) for name,node,allowed in original['guards']]==[(name,allowed) for name,node,allowed in simplified['guards']]
    original_guards={name:node for name,node,allowed in original['guards']}
    retained=[]; constant_guards=[]
    for name,node,allowed in simplified['guards']:
        if name in ('2:E_rad','3:E_rad'):
            assert hn[node]==ho[original_guards[name]]; retained.append(name)
        else:
            assert cn.nodes[node]==('const',Fraction(1)); assert 1 in allowed
            constant_guards.append(name)
    assert len(constant_guards)==17 and len(retained)==2

    report_path=FOLDER/'prior_structural.json'
    report=json.loads(report_path.read_text()); artifact_path=FOLDER/report['output_file']
    raw=artifact_path.read_bytes(); document=json.loads(gzip.decompress(raw))
    assert report['complete'] and len(raw)==report['compressed_bytes']
    assert hashlib.sha256(raw).hexdigest()==report['output_sha256']
    for path,sha in report['source_hashes'].items(): assert digest(ROOT/path)==sha
    assert document['source_hashes']==report['source_hashes']
    assert document['prior_specialized'] and document['full18_prior_required']
    assert document['nontrivial_physical_guards']==retained
    assert document['required_domain']==simplified['required_domain']
    assert document['guard_reduction_proof']=='paper/EXACT_SIMPLIFICATION_LEMMAS.md'
    a={int(k):v for k,v in document['arithmetic'].items()}
    s={int(k):v for k,v in document['signs'].items()}
    degrees={}; exact_coefficients=0

    def rational(value):
        assert isinstance(value,list) and len(value)==2
        assert all(isinstance(i,int) for i in value) and value[1]>0

    for node,data in sorted(a.items()):
        kind=data[0]; assert kind in ('const','var','sum','product')
        if kind=='const': rational(data[1]); exact_coefficients+=1; degrees[node]=0
        elif kind=='var': assert data[1] in simplified['variables']; degrees[node]=1
        else:
            rational(data[1]); exact_coefficients+=1
            for child,coefficient in data[2]:
                assert child in a and child<node
                if kind=='sum': rational(coefficient); exact_coefficients+=1
                else: assert isinstance(coefficient,int) and coefficient>0
            degrees[node]=(max([0]+[degrees[child] for child,_ in data[2]]) if kind=='sum'
                           else sum(degrees[child]*power for child,power in data[2]))
    atoms=[]
    for node,data in sorted(s.items()):
        kind=data[0]
        if kind=='constant': assert data[1] in (-1,0,1)
        elif kind=='polynomial': assert data[1] in a; atoms.append(data[1])
        else:
            assert kind in ('nonzero','product','quadratic_sign')
            refs=data[1:2] if kind=='nonzero' else data[2] if kind=='product' else data[1:]
            if kind=='product': assert data[1] in (-1,1)
            assert all(child in s and child<node for child in refs)
    conjunction=document['conjunction']; assert len(conjunction)==20
    for (name,node,allowed),(expected,_,accepted) in zip(conjunction[:-1],simplified['guards']):
        assert name==expected and allowed==list(accepted)
        if name in constant_guards: assert s[node]==['constant',1]
        else: assert name in retained and s[node][0]!='constant'
    assert conjunction[-1]==['threshold-comparison',document['comparison_sign_node'],[-1,0,1]]
    assert document['comparison_sign_node'] in s
    assert document['template_contract']==old_axis.full_record_template_contract()
    assert len(a)==report['arithmetic_nodes'] and len(s)==report['sign_nodes']
    assert len(atoms)==report['polynomial_atoms']
    assert max(degrees[node] for node in atoms)==report['max_polynomial_degree_upper']
    assert document['radical_count']==9
    assert document['field_divisions']==document['quantified_internal_variables']==0
    radial_nodes=document['radial_nodes']
    assert radial_nodes==simplified['radial_nodes']
    assert all(node in a for node in radial_nodes)
    # Check metadata points to the precise original polynomials 1+V_i^2+W_i^2.
    for node in radial_nodes:
        assert a[node][0]=='sum' and a[node][1]==[1,1]
        assert len(a[node][2])==2
        variable_names=[]
        for child,coefficient in a[node][2]:
            assert coefficient==[1,1]
            term=a[child]; assert term[0]=='product' and term[1]==[1,1]
            assert len(term[2])==1 and term[2][0][1]==2
            var=a[term[2][0][0]]; assert var[0]=='var'; variable_names.append(var[1])
        i=radial_nodes.index(node)+1
        assert set(variable_names)=={f'V{i}',f'W{i}'}
    result=dict(passed=True,seconds=time.perf_counter()-started,
        source_hashes=report['source_hashes'],artifact_sha256=hashlib.sha256(raw).hexdigest(),
        report_sha256=digest(report_path),audit_source_sha256=digest(Path(__file__)),
        proof_note_sha256=digest(ROOT/'paper/EXACT_SIMPLIFICATION_LEMMAS.md'),
        structural_equivalence=dict(same_numerator=True,same_denominator=True,same_nine_root_radicands=True,
            original_comparison='difference*denominator',new_comparison='difference',
            equivalence_requires_original_prior_and_retained_exit_guards=True),
        constant_true_guard_slots=constant_guards,retained_strict_exit_guards=retained,
        verified_stats=document['stats'],exact_rational_coefficients_checked=exact_coefficients,
        radial_metadata_identifies_exact_rotor_norm_polynomials=True,
        scope='Structural expression equality plus saved-DAG audit; prior implications are the accompanying mathematical proof',
        radical_recurrence_constructions=2,sign_compiler_invocations=0,
        optical_forward_evaluations=0,inverse_optimizer_calls=0,archive_records_read=0,
        polynomial_point_evaluations=0)
    destination=FOLDER/'exact_prior_axis_audit.json'
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,seconds=result['seconds'],stats=document['stats'],result=str(destination))))


if __name__=='__main__': main()
