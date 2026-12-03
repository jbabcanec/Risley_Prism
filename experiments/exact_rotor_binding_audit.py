"""Read-only structural audit of an already saved full18 binding artifact.

No optical model, compiler, numerical optimizer, archive data, or polynomial
point evaluation is imported or called. The only polynomial expansion is the
small saved rotor denominator, to check its exact positive-factor identity.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/universal_symbolic_2026_09_16'
NAMES = ('h1','h2','h3','a1','a2','a3','p1','p2','p3',
         'n1','n2','n3','d_W','gap','b_x','b_y','source_x','source_y')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', default='full18_sample_1.polynomial.json.gz')
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    artifact_path, report_path = FOLDER/args.artifact, FOLDER/args.report
    artifact_bytes = artifact_path.read_bytes()
    document = json.loads(gzip.decompress(artifact_bytes))
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['complete'] is True
    assert report['output_file'] == artifact_path.name
    assert report['output_sha256'] == hashlib.sha256(artifact_bytes).hexdigest()
    assert report['compressed_bytes'] == len(artifact_bytes)
    assert document['format'] == 'full18-polynomial-compatibility-v1'
    assert document['physical_unknowns'] == list(NAMES)
    assert document['exact_uniform_dt'] == [1,20]
    assert document['allowance_variable'] == 'eta'
    assert document['inverse_decision_performed'] is False
    indices = document['sample_indices']
    assert indices == [1], 'This bounded audit is for the saved sample-one artifact only'

    prior_path = FOLDER/'transformed_prior.json'
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    assert document['coordinate_prior'] == prior
    assert prior['profile'] == 'original_binary64'
    assert prior['dt'] == [1,20] and prior['physical_variables'] == 18
    assert tuple(row['transformed_name'] for row in prior['coordinates']) == NAMES
    assert all(row['endpoints_included'] for row in prior['coordinates'])
    assert document['coordinate_prior_semantics'] == (
        'For each coordinate conjoin lower <= transformed_name <= upper; endpoints are exact constants.')
    for rel, source_hash in report['source_hashes'].items():
        assert digest(ROOT/rel) == source_hash, rel
    for rel, input_hash in report['input_hashes'].items():
        assert digest(ROOT/rel) == input_hash, rel
    assert document['source_hashes'] == report['source_hashes']
    assert document['input_hashes'] == report['input_hashes']

    arithmetic = {int(k):v for k,v in document['arithmetic'].items()}
    signs = {int(k):v for k,v in document['signs'].items()}
    degree, variable_masks, variables = {}, {}, {}
    expected_variables = set(NAMES)|{'eta','y_x_1','y_y_1'}
    coefficient_count = 0

    def rational(value):
        assert isinstance(value,list) and len(value)==2
        assert all(isinstance(x,int) for x in value) and value[1] > 0

    for node, data in sorted(arithmetic.items()):
        kind = data[0]
        assert kind in ('const','var','sum','product')
        if kind == 'const':
            rational(data[1]); coefficient_count += 1
            degree[node] = 0; variable_masks[node] = 0
        elif kind == 'var':
            assert data[1] in expected_variables
            if data[1] not in variables:
                variables[data[1]] = len(variables)
            degree[node] = 1; variable_masks[node] = 1 << variables[data[1]]
        else:
            rational(data[1]); coefficient_count += 1; mask = 0
            for child, value in data[2]:
                assert child in arithmetic and child < node
                mask |= variable_masks[child]
                if kind == 'sum':
                    rational(value); coefficient_count += 1
                else:
                    assert isinstance(value,int) and value > 0
            variable_masks[node] = mask
            degree[node] = (max([0]+[degree[child] for child,_ in data[2]]) if kind == 'sum'
                            else sum(degree[child]*power for child,power in data[2]))
        if time.perf_counter()-started > 40:
            raise TimeoutError('Saved binding audit exceeded 40-second arithmetic budget')
    assert set(variables) == expected_variables

    sign_masks, atoms = {}, []
    for node, data in sorted(signs.items()):
        kind = data[0]
        if kind == 'constant':
            assert data[1] in (-1,0,1); sign_masks[node] = 0
        elif kind == 'polynomial':
            assert data[1] in arithmetic
            atoms.append(data[1]); sign_masks[node] = variable_masks[data[1]]
        else:
            assert kind in ('nonzero','product','quadratic_sign')
            refs = data[1:2] if kind == 'nonzero' else data[2] if kind == 'product' else data[1:]
            if kind == 'product':
                assert data[1] in (-1,1)
            mask = 0
            for child in refs:
                assert child in signs and child < node
                mask |= sign_masks[child]
            sign_masks[node] = mask

    expected = {'eta':[0,1]}
    base = {f'ng{i}':[1] for i in (1,2,3)}
    for i in (1,2,3):
        base.update({f'{i}:Q_rad':[1], f'{i}:B_rad':[1], f'{i}:E_rad':[1],
                     f'{i}:forward':[1], f'{i}:intersection':[-1,1]})
    base['output-denominator'] = [-1,1]
    for axis in ('x','y'):
        expected.update({f'1:{axis}:{name}': allowed for name,allowed in base.items()})
        expected[f'1:{axis}:lower'] = [0,1]
        expected[f'1:{axis}:upper'] = [-1,0]
    conjunction = document['conjunction']
    assert len(conjunction) == len(expected) == 43
    assert {name:allowed for name,node,allowed in conjunction} == expected
    input_mask = sum(1 << variables[name] for name in ('eta','y_x_1','y_y_1'))
    for name,node,allowed in conjunction:
        assert node in signs
        if name != 'eta' and not name.endswith((':lower',':upper')):
            assert sign_masks[node] & input_mask == 0
        elif name.endswith((':lower',':upper')):
            axis = name.split(':')[1]; other = 'y' if axis == 'x' else 'x'
            forbidden = sum(1 << variables[var] for var in
                            (f'y_{other}_1', f'b_{other}', f'source_{other}'))
            required = (1 << variables['eta']) | (1 << variables[f'y_{axis}_1'])
            assert sign_masks[node] & forbidden == 0
            assert sign_masks[node] & required == required
    eta_entry = next(node for name,node,allowed in conjunction if name == 'eta')
    assert signs[eta_entry][0] == 'polynomial'
    assert arithmetic[signs[eta_entry][1]] == ['var','eta']

    # Tiny independent exact expansion of metadata denominator nodes only.
    expanded = {}
    def multiply(left,right):
        out = {}
        for m,c in left.items():
            for n,d in right.items():
                key = tuple(sorted(m+n)); out[key] = out.get(key,Fraction(0))+c*d
        return {m:c for m,c in out.items() if c}
    def power(poly,k):
        result = {():Fraction(1)}
        for _ in range(k):
            result = multiply(result,poly)
        return result
    def expand(node):
        if node in expanded:
            return expanded[node]
        data = arithmetic[node]; kind = data[0]
        if kind == 'const': result = {():Fraction(*data[1])} if data[1][0] else {}
        elif kind == 'var': result = {(data[1],):Fraction(1)}
        elif kind == 'sum':
            result = {():Fraction(*data[1])}
            for child,coefficient in data[2]:
                for m,c in expand(child).items():
                    result[m] = result.get(m,Fraction(0))+Fraction(*coefficient)*c
            result = {m:c for m,c in result.items() if c}
        else:
            result = {():Fraction(*data[1])}
            for child,k in data[2]: result = multiply(result,power(expand(child),k))
        assert len(result) <= 16, 'Unexpectedly large denominator expression'
        expanded[node] = result
        return result
    records = document['records']; assert len(records)==1
    record = records[0]; assert record['index']==1
    assert record['observation_variables']==['y_x_1','y_y_1']
    assert record['threshold_constraints']==['1:x:lower','1:x:upper','1:y:lower','1:y:upper']
    denominator_checks = []
    for i,node in enumerate(record['rotor_denominators'],start=1):
        expected_den = multiply({():Fraction(1),(f'p{i}',f'p{i}'):Fraction(1)},
                                {():Fraction(1),(f'h{i}',f'h{i}'):Fraction(1)})
        assert expand(node) == expected_den
        denominator_checks.append(dict(prism=i,node=node,
                                       identity=f'(1+p{i}^2)*(1+h{i}^2)',strictly_positive=True))

    stats = document['stats']
    assert stats['arithmetic_nodes']==len(arithmetic)
    assert stats['sign_nodes']==len(signs)
    assert stats['polynomial_atoms']==len(atoms)
    assert stats['conjunction_entries']==43
    assert stats['max_degree_upper']==max(degree[node] for node in atoms)
    assert stats['physical_unknowns']==18
    assert all(stats[key]==0 for key in ('internal_ray_variables','radical_nodes','field_divisions'))
    result = dict(passed=True,seconds=time.perf_counter()-started,
        artifact_sha256=hashlib.sha256(artifact_bytes).hexdigest(),
        report_sha256=digest(report_path),prior_sha256=digest(prior_path),
        audit_source_sha256=digest(Path(__file__)),source_hashes=report['source_hashes'],
        input_hashes=report['input_hashes'],
        verified_stats=stats,exact_rational_coefficients_checked=coefficient_count,
        variables=sorted(variables),denominator_checks=denominator_checks,
        physical_guards_independent_of_observation=True,
        embedded_original_prior_identical=True,actual_four_threshold_constraints=True,
        observation_and_beam_axes_mapped_correctly=True,
        root_free_arithmetic=True,topological_dependencies=True,
        method='Read-only DAG/source audit and exact expansion of three saved small denominator nodes',
        source_review='Triangular positive-denominator substitution preserves every polynomial sign; signed threshold constraints retain all18 physical unknowns',
        limitations=['No recompilation or end-to-end independent replay of every substituted expression',
                     'One symbolic sample is a compatibility relation, not a determined inverse',
                     'Coordinate-prior metadata is a required additional conjunction of exact algebraic comparisons',
                     'No inverse decision, observation-space classification or global uniqueness claim'],
        optical_forward_evaluations=0,inverse_optimizer_calls=0,archive_records_read=0,
        compiler_invocations=0,polynomial_point_evaluations=0)
    destination = FOLDER/'exact_rotor_binding_audit.json'
    destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,seconds=result['seconds'],stats=stats,result=str(destination))))


if __name__ == '__main__':
    main()
