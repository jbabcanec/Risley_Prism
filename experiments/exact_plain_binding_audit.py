"""Read-only independent audit of the selected plain-binder simplification.

No compiler, binder, optical model, numerical solver or archive is called.
"""
import gzip
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'experiments/results/simplification_2026_09_16'
ORIGINAL=ROOT/'experiments/results/universal_symbolic_2026_09_16'
NAMES=('h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
       'd_W','gap','b_x','b_y','source_x','source_y')


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started=time.perf_counter(); report_path=FOLDER/'prior_structural_plain_full18_1.json'
    report=json.loads(report_path.read_text()); path=FOLDER/report['output_file']
    raw=path.read_bytes(); document=json.loads(gzip.decompress(raw))
    assert report['complete'] and len(raw)==report['compressed_bytes']
    assert hashlib.sha256(raw).hexdigest()==report['output_sha256']
    for kind in ('source_hashes','input_hashes'):
        assert document[kind]==report[kind]
        for rel,sha in report[kind].items(): assert digest(ROOT/rel)==sha,rel
    template=json.loads(gzip.decompress((FOLDER/'prior_structural.polynomial.json.gz').read_bytes()))
    prior=json.loads((ORIGINAL/'transformed_prior.json').read_text())
    assert document['coordinate_prior']==prior and prior['profile']=='original_binary64'
    assert prior['physical_variables']==18 and prior['dt']==[1,20]
    assert tuple(row['transformed_name'] for row in prior['coordinates'])==NAMES
    assert all(row['endpoints_included'] for row in prior['coordinates'])
    assert document['coordinate_prior_semantics']==(
        'For each coordinate conjoin lower <= transformed_name <= upper; endpoints are exact constants.')
    assert document['required_domain']==template['required_domain']
    assert document['guard_reduction_proof']==template['guard_reduction_proof']=='paper/EXACT_SIMPLIFICATION_LEMMAS.md'
    assert document['prior_specialized'] and document['unchanged_original_binder']
    assert document['rotor_norm_shortcut_used'] is False
    assert document['physical_unknowns']==list(NAMES) and document['sample_indices']==[1]
    assert document['exact_uniform_dt']==[1,20] and document['allowance_variable']=='eta'
    assert document['inverse_decision_performed'] is False
    assert document['format']=='full18-polynomial-compatibility-v1'

    # Verify exactly which guards were dropped against the audited input template.
    constants=[]
    for label,node,allowed in template['conjunction']:
        data=template['signs'][str(node)]
        if label!='threshold-comparison' and data[0]=='constant' and data[1] in allowed:
            constants.append(label)
    assert len(constants)==17
    removed=document['removed_constant_guards']
    assert len(removed)==len(set(removed))==34
    assert set(removed)=={f'1:{axis}:{label}' for axis in ('x','y') for label in constants}
    expected={'eta':[0,1]}
    for axis in ('x','y'):
        expected.update({f'1:{axis}:2:E_rad':[1],f'1:{axis}:3:E_rad':[1],
                         f'1:{axis}:lower':[0,1],f'1:{axis}:upper':[-1,0]})
    conjunction=document['conjunction']; assert len(conjunction)==9
    assert {label:allowed for label,node,allowed in conjunction}==expected

    a={int(k):v for k,v in document['arithmetic'].items()}
    s={int(k):v for k,v in document['signs'].items()}
    degree={}; masks={}; variables={}; coefficient_count=0
    expected_vars=set(NAMES)|{'eta','y_x_1','y_y_1'}
    def rational(value):
        assert isinstance(value,list) and len(value)==2
        assert all(isinstance(x,int) for x in value) and value[1]>0
    for node,data in sorted(a.items()):
        kind=data[0]; assert kind in ('const','var','sum','product')
        if kind=='const': rational(data[1]); coefficient_count+=1; degree[node]=0; masks[node]=0
        elif kind=='var':
            assert data[1] in expected_vars
            if data[1] not in variables: variables[data[1]]=len(variables)
            degree[node]=1; masks[node]=1 << variables[data[1]]
        else:
            rational(data[1]); coefficient_count+=1; mask=0
            for child,value in data[2]:
                assert child in a and child<node; mask |= masks[child]
                if kind=='sum': rational(value); coefficient_count+=1
                else: assert isinstance(value,int) and value>0
            masks[node]=mask
            degree[node]=(max([0]+[degree[child] for child,_ in data[2]]) if kind=='sum'
                          else sum(degree[child]*power for child,power in data[2]))
        if time.perf_counter()-started>35: raise TimeoutError('Read-only audit budget exceeded')
    assert set(variables)==expected_vars
    smasks={}; atoms=[]
    for node,data in sorted(s.items()):
        kind=data[0]
        if kind=='constant': assert data[1] in (-1,0,1); smasks[node]=0
        elif kind=='polynomial': assert data[1] in a; atoms.append(data[1]); smasks[node]=masks[data[1]]
        else:
            assert kind in ('nonzero','product','quadratic_sign')
            refs=data[1:2] if kind=='nonzero' else data[2] if kind=='product' else data[1:]
            if kind=='product': assert data[1] in (-1,1)
            mask=0
            for child in refs: assert child in s and child<node; mask |= smasks[child]
            smasks[node]=mask
    input_mask=sum(1 << variables[name] for name in ('eta','y_x_1','y_y_1'))
    for label,node,allowed in conjunction:
        assert node in s
        if label=='eta': assert s[node][0]=='polynomial' and a[s[node][1]]==['var','eta']
        elif label.endswith(':E_rad'): assert s[node][0]!='constant' and smasks[node]&input_mask==0
        else:
            axis=label.split(':')[1]; other='y' if axis=='x' else 'x'
            forbidden=sum(1 << variables[var] for var in (f'y_{other}_1',f'b_{other}',f'source_{other}'))
            required=(1 << variables['eta'])|(1 << variables[f'y_{axis}_1'])
            assert smasks[node]&forbidden==0 and smasks[node]&required==required

    # Independent reachability check: cleanup preserved every dependency and
    # retained exactly the conjunction roots and denominator metadata closure.
    live_s=set(); pending=[node for label,node,allowed in conjunction]; roots=set()
    while pending:
        node=pending.pop()
        if node in live_s: continue
        live_s.add(node); data=s[node]
        if data[0]=='polynomial': roots.add(data[1])
        elif data[0]=='nonzero': pending.append(data[1])
        elif data[0]=='product': pending.extend(data[2])
        elif data[0]=='quadratic_sign': pending.extend(data[1:])
    records=document['records']; assert len(records)==1 and records[0]['index']==1
    assert records[0]['observation_variables']==['y_x_1','y_y_1']
    assert records[0]['threshold_constraints']==['1:x:lower','1:x:upper','1:y:lower','1:y:upper']
    pending=list(roots)+records[0]['rotor_denominators']; live_a=set()
    while pending:
        node=pending.pop()
        if node in live_a: continue
        live_a.add(node); data=a[node]
        if data[0] in ('sum','product'): pending.extend(child for child,value in data[2])
    assert live_a==set(a) and live_s==set(s)

    stats=document['stats']
    assert stats['arithmetic_nodes']==len(a) and stats['sign_nodes']==len(s)
    assert stats['polynomial_atoms']==len(atoms) and stats['conjunction_entries']==9
    assert stats['max_degree_upper']==max(degree[node] for node in atoms)
    assert stats['physical_unknowns']==18 and stats['removed_constant_guard_count']==34
    assert all(stats[k]==0 for k in ('internal_ray_variables','radical_nodes','field_divisions'))
    for key,value in stats.items(): assert report[key]==value
    assert report['before_cleanup_stats']['conjunction_entries']==43
    for key in ('arithmetic_nodes','sign_nodes','polynomial_atoms','max_degree_upper'):
        assert report['before_cleanup_stats'][key]==stats[key]
    original=json.loads((ORIGINAL/'full18_binding.json').read_text())
    norm=json.loads((FOLDER/'prior_structural_full18_1.json').read_text())
    result=dict(passed=True,seconds=time.perf_counter()-started,
        source_hashes=report['source_hashes'],input_hashes=report['input_hashes'],
        output_sha256=hashlib.sha256(raw).hexdigest(),report_sha256=digest(report_path),
        audit_source_sha256=digest(Path(__file__)),verified_stats=stats,
        exact_rational_coefficients_checked=coefficient_count,
        exact_original_prior_and_all18_live_variables=True,nine_required_constraints_preserved=True,
        removed_guards_each_verified_accepted_constant=True,root_free_exact_polynomial_arithmetic=True,
        axis_mapping_verified=True,complete_dependency_reachability_verified=True,
        no_rotor_norm_override=True,
        comparisons={key:dict(original=original[key],selected=report[key],norm_override=norm[key])
            for key in ('arithmetic_nodes','sign_nodes','polynomial_atoms','max_degree_upper','compressed_bytes')},
        scope='Independent saved-DAG and source audit; no full substitution replay, inverse decision or optical point evaluation',
        compiler_invocations=0,binder_invocations=0,optical_forward_evaluations=0,
        inverse_optimizer_calls=0,archive_records_read=0,polynomial_point_evaluations=0)
    destination=FOLDER/'exact_plain_binding_audit.json'
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,seconds=result['seconds'],stats=stats,result=str(destination))))


if __name__=='__main__': main()
