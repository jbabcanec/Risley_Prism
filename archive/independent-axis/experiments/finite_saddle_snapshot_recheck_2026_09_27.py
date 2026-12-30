"""Recheck the current earlier note without overwriting its historical report."""
import hashlib
import json
from pathlib import Path
import runpy
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def main():
    prior = ROOT/'experiments/results/constructive_turbo_2026_09_27/finite_saddle_escape_independent_audit.json'
    output = ROOT/'experiments/results/universal_attack_2026_09_27/finite_saddle_snapshot_recheck.json'
    original_write = Path.write_text
    old_sha = hashlib.sha256(prior.read_bytes()).hexdigest()
    captured = []

    def redirect(path, data, *args, **kwargs):
        if path.resolve() != prior.resolve():
            raise RuntimeError('Unexpected output path in historical audit replay')
        report = json.loads(data)
        report['source_sha256'][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report['historical_report_preserved'] = str(prior.relative_to(ROOT))
        report['historical_report_sha256'] = old_sha
        report['scope'] = 'Unchanged independent scalar audit rerun with current note hash; no optical evaluation'
        captured.append(report)
        return original_write(output, json.dumps(report, indent=2)+'\n', encoding='utf-8')

    with patch.object(Path, 'write_text', redirect):
        runpy.run_path(str(ROOT/'experiments/finite_saddle_escape_independent_audit_2026_09_27.py'), run_name='__main__')
    assert len(captured) == 1 and captured[0]['status'] == 'PASS'
    assert hashlib.sha256(prior.read_bytes()).hexdigest() == old_sha
    print(json.dumps(dict(status='PASS', actual_new_report=str(output), old_report_unchanged=True)))


if __name__ == '__main__':
    main()
