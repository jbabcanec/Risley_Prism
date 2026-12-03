"""Separate native-query parsing cost from optical solving cost."""
from pathlib import Path
import json
from run_dreal import run

HERE = Path(__file__).resolve().parent/'dreal'
results = []
for version in ('v2', 'v3'):
    original = HERE/f'native_candidate_6_{version}.smt2'
    query = HERE/f'native_candidate_6_{version}_parse_only.smt2'
    text = original.read_text()
    assert text.count('(check-sat)') == 1
    query.write_text(text.replace('(check-sat)', ''))
    result = run(query, seconds=10)
    result['diagnostic'] = 'parse_only_no_decision_requested'
    (query.with_suffix('.result.json')).write_text(json.dumps(result, indent=2))
    results.append(result)
    print(version, 'parse', result['returncode'], result['elapsed_seconds'], flush=True)
    query = HERE/f'native_candidate_1_{version}.smt2'
    result = run(query, seconds=15)
    (query.with_suffix('.result.json')).write_text(json.dumps(result, indent=2))
    results.append(result)
    print(version, 'one_sample', result['status'], result['elapsed_seconds'], result['stderr'][-1000:], flush=True)
(HERE/'frontend_diagnosis.json').write_text(json.dumps(results, indent=2))
