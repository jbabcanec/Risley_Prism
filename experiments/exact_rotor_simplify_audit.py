"""Read-only audit of the saved rotor-norm simplified full18 predicate.

Checks its serialized structure, prior, guards, substitutions' annotations and
provenance. Does not rerun the binder or compiler, evaluate any polynomial at
an optical point, or load archived observations.
"""
from fractions import Fraction as F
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
    started=time.perf_counter()
    report_path=FOLDER/'prior_structural_full18_1.json'
    report=json.loads(report_path.read_text()); path=FOLDER/report['output_file']
    raw=path.read_bytes(); document=json.loads(gzip.decompress(raw))
    assert report['complete'] and len(raw)==report['compressed_bytes']
    assert hashlib.sha256(raw).hexdigest()==report['output_sha256']
    for kind in ('source_hashes','input_hashes'):
        assert document[kind]==report[kind]
        for rel,sha in report[kind].items(): assert digest(ROOT/rel)==sha, rel
    template=json.loads(gzip.decompress((FOLDER/'prior_structural.polynomial.json.gz').read_bytes()))
    prior=json.loads((ORIGINAL/'transformed_prior.json').read_text())
    assert document['coordinate_prior']==prior
    assert prior['profile']=='original_binary64' and prior['dt']==[1,20]
    assert tuple(row['transformed_name'] for row in prior['coordinates'])==NAMES
    assert all(row['endpoints_included'] for row in prior['coordinates'])
    assert document['coordinate_prior_semantics']==(
        'For each coordinate conjoin lower <= transformed_name <= upper; endpoints are exact constants.')
    assert document['required_domain']==template['required_domain']==dict(
        glass_lower=[13,10],glass_upper=[181,100],abs_primary_rotor_upper=[1,3],abs_beam_upper=[1,2])
    assert document['prior_specialized'] and document['rotor_norm_identity_applied']
    assert document['physical_unknowns']==list(NAMES)
    assert document['sample_indices']==[1] and document['exact_uniform_dt']==[1,20]
    assert document['allowance_variable']=='eta' and not document['inverse_decision_performed']
    assert document['format']=='full18-prior-rotor-simplified-compatibility-v1'

    # Verify all three source expressions subject to radial replacement.
    overrides=document['verified_radial_nodes']; assert len(overrides)==3
    assert overrides=={str(node):i for i,node in enumerate(template['radial_nodes'],1)}
    ta=template['arithmetic']; ts=template['signs']
    for text,prism in overrides.items():
        data=ta[text]; assert data[0]=='sum' and F(*data[1])==1 and len(data[2])==2
        actual=[]
        for child,coef in data[2]:
            square=ta[str(child)]
            assert F(*coef)==1 and square[0]=='product' and F(*square[1])==1
            assert len(square[2])==1 and square[2][0][1]==2
            var=ta[str(square[2][0][0])]; assert var[0]=='var'; actual.append(var[1])
        assert set(actual)=={f'V{prism}',f'W{prism}'}

    # Every omitted physical guard was already a constant accepted by its
    # original allowed-sign set; no false or nonconstant guard was omitted.
    constant_guards=[]
    for label,node,accepted in template['conjunction']:
        data=ts[str(node)]
        if label!='threshold-comparison' and data[0]=='constant' and data[1] in accepted:
            constant_guards.append(label)
    assert len(constant_guards)==17
    omitted=document['removed_constant_accepted_guards']
    assert len(omitted)==len(set(omitted))==34
    assert set(omitted)=={f'1:{axis}:{label}' for axis in ('x','y') for label in constant_guards}
    expected={'eta':[0,1]}
    for axis in ('x','y'):
        expected.update({f'1:{axis}:2:E_rad':[1],f'1:{axis}:3:E_rad':[1],
                         f'1:{axis}:lower':[0,1],f'1:{axis}:upper':[-1,0]})
    conjunction=document['conjunction']
    assert len(conjunction)==9 and {label:allowed for label,node,allowed in conjunction}==expected

    a={int(k):v for k,v in document['arithmetic'].items()}
    s={int(k):v for k,v in document['signs'].items()}
    degrees={}; masks={}; variables={}; coefficient_count=0
    expected_vars=set(NAMES)|{'eta','y_x_1','y_y_1'}
    def rational(value):
        assert isinstance(value,list) and len(value)==2
        assert all(isinstance(x,int) for x in value) and value[1]>0
    for node,data in sorted(a.items()):
        kind=data[0]; assert kind in ('const','var','sum','product')
        if kind=='const': rational(data[1]); coefficient_count+=1; degrees[node]=0; masks[node]=0
        elif kind=='var':
            assert data[1] in expected_vars
            if data[1] not in variables: variables[data[1]]=len(variables)
            degrees[node]=1; masks[node]=1 << variables[data[1]]
        else:
            rational(data[1]); coefficient_count+=1; mask=0
            for child,value in data[2]:
                assert child in a and child<node; mask |= masks[child]
                if kind=='sum': rational(value); coefficient_count+=1
                else: assert isinstance(value,int) and value>0
            masks[node]=mask
            degrees[node]=(max([0]+[degrees[child] for child,_ in data[2]]) if kind=='sum'
                           else sum(degrees[child]*power for child,power in data[2]))
        if time.perf_counter()-started>35: raise TimeoutError('Read-only artifact audit exceeded budget')
    assert set(variables)==expected_vars
    sign_masks={}; atoms=[]
    for node,data in sorted(s.items()):
        kind=data[0]
        if kind=='constant': assert data[1] in (-1,0,1); sign_masks[node]=0
        elif kind=='polynomial': assert data[1] in a; atoms.append(data[1]); sign_masks[node]=masks[data[1]]
        else:
            assert kind in ('nonzero','product','quadratic_sign')
            refs=data[1:2] if kind=='nonzero' else data[2] if kind=='product' else data[1:]
            if kind=='product': assert data[1] in (-1,1)
            mask=0
            for child in refs: assert child in s and child<node; mask |= sign_masks[child]
            sign_masks[node]=mask
    input_mask=sum(1 << variables[name] for name in ('eta','y_x_1','y_y_1'))
    for label,node,accepted in conjunction:
        assert node in s
        if label=='eta': assert s[node][0]=='polynomial' and a[s[node][1]]==['var','eta']
        elif label.endswith(':E_rad'):
            assert s[node][0]!='constant' and sign_masks[node]&input_mask==0
        else:
            axis=label.split(':')[1]; other='y' if axis=='x' else 'x'
            forbidden=sum(1 << variables[var] for var in (f'y_{other}_1',f'b_{other}',f'source_{other}'))
            required=(1 << variables['eta'])|(1 << variables[f'y_{axis}_1'])
            assert sign_masks[node]&forbidden==0 and sign_masks[node]&required==required

    # The replacement polynomials 1+a_i^2 are genuinely present in the saved
    # reachable arithmetic. No point evaluation or binder replay is needed.
    replacement_nodes={}
    for node,data in a.items():
        if data[0]!='sum' or data[1]!=[1,1] or len(data[2])!=1: continue
        child,coef=data[2][0]
        if coef!=[1,1]: continue
        square=a[child]
        if square[0]!='product' or square[1]!=[1,1] or len(square[2])!=1 or square[2][0][1]!=2: continue
        var=a[square[2][0][0]]
        if var[0]=='var' and var[1] in ('a1','a2','a3'): replacement_nodes[var[1]]=node
    assert set(replacement_nodes)=={'a1','a2','a3'}

    stats=document['stats']
    assert stats['arithmetic_nodes']==len(a) and stats['sign_nodes']==len(s)
    assert stats['polynomial_atoms']==len(atoms) and stats['conjunction_entries']==9
    assert stats['physical_unknowns']==18 and stats['max_degree_upper']==max(degrees[node] for node in atoms)
    assert stats['verified_radial_node_count']==3 and stats['removed_constant_guard_count']==34
    assert all(stats[k]==0 for k in ('internal_ray_variables','radical_nodes','field_divisions'))
    for key,value in stats.items(): assert report[key]==value
    old=json.loads((ORIGINAL/'full18_binding.json').read_text())
    result=dict(passed=True,seconds=time.perf_counter()-started,
        source_hashes=report['source_hashes'],input_hashes=report['input_hashes'],
        output_sha256=hashlib.sha256(raw).hexdigest(),report_sha256=digest(report_path),
        audit_source_sha256=digest(Path(__file__)),verified_stats=stats,
        exact_rational_coefficients_checked=coefficient_count,all18_live_variables=True,
        embedded_original_prior_identical=True,all_four_observation_bounds_retained=True,
        retained_later_exit_guards=4,removed_guards_verified_accepted_constants=34,
        verified_radial_source_nodes=overrides,reachable_radial_replacement_nodes=replacement_nodes,
        original_full18_comparison={key:dict(original=old[key],simplified=report[key])
            for key in ('arithmetic_nodes','sign_nodes','polynomial_atoms','max_degree_upper','compressed_bytes')},
        interpretation='Fewer sign atoms and nontrivial guards; more saved arithmetic nodes/bytes and unchanged degree upper bound in this materialization',
        scope='Source review and independent saved-DAG audit, not a replay of all substituted expressions or a machine proof of the complete compiler',
        compiler_invocations=0,optical_forward_evaluations=0,inverse_optimizer_calls=0,
        archive_records_read=0,polynomial_point_evaluations=0)
    destination=FOLDER/'exact_rotor_simplify_audit.json'
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,seconds=result['seconds'],stats=stats,result=str(destination))))


if __name__=='__main__': main()
