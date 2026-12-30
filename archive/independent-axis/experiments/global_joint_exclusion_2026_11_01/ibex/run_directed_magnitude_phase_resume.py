"""Bounded integer proposals on the certified phase-half survivor masks.

This runner binds (but does not independently prove) the supplied optical
certificate. Only a separate exact witness/partition checker can promote a run.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import hashlib
import json
import resource
import shutil
import struct
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREDECESSOR_RECEIPT_SHA = '99afb2265a5462d873ae8c1f427e2d1c307c2ab8c2c5fa9704d735023211f34d'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def limit():
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--rows', type=int, default=22750)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--optical-certificate', type=Path, required=True)
    parser.add_argument('--binary', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 0 < args.seconds <= 300 or not 0 <= args.rows <= 22750:
        raise ValueError('Bounded run required')

    table_dir = HERE.parent / 'algebra/directed_magnitude_tables'
    predecessor = HERE / 'global_magnitude/phase_full.json'
    receipt_path = HERE / 'global_magnitude/phase_full.independent.json'
    survivors = HERE / 'global_magnitude/phase_full.remaining.bin'
    if sha(receipt_path) != PREDECESSOR_RECEIPT_SHA:
        raise ValueError('Unknown predecessor proof receipt')
    receipt = json.loads(receipt_path.read_text())
    if receipt['scan_summary_sha256'] != sha(predecessor):
        raise ValueError('Predecessor summary changed')
    for key in ('scan_input_hashes', 'scan_output_hashes'):
        for name, digest in receipt[key].items():
            if sha(ROOT / name) != digest:
                raise ValueError('Predecessor input/output changed: ' + name)

    sine = table_dir / 'sin4000_i64le.bin'
    rows = table_dir / 'rows_i64le.bin'
    table_certificate = table_dir / 'certificate.json'
    tables = json.loads(table_certificate.read_text())
    optical_path = args.optical_certificate.resolve()
    optical = json.loads(optical_path.read_text())
    if optical.get('necessary_directed_magnitude_proved') is not True:
        raise ValueError('Complete optical theorem certificate required')
    for field in ('record_binding', 'model', 'clock'):
        if optical[field] != tables[field]:
            raise ValueError('Optical/table contract mismatch: ' + field)
    caps = [Fraction(x) for x in optical['partial_caps']]
    if len(caps) != 3 or any(c.denominator != 1 or not 0 < c <= 4096 for c in caps):
        raise ValueError('Exactly three positive integer caps <=4096 required')
    caps = [int(c) for c in caps]
    qualified = {p['axis']: set(p['qualified_samples']) for p in optical['qualified_samples_by_axis']}
    for axis, k, ell, sign, threshold in struct.iter_unpack('<qqqqq', rows.read_bytes()):
        if k not in qualified.get(axis, set()) or ell not in qualified.get(axis, set()):
            raise ValueError('Optical theorem does not qualify every table row')
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in (
        survivors, predecessor, receipt_path, sine, rows, table_certificate, optical_path)}

    source = HERE / 'directed_magnitude_phase_resume.cpp'
    binary = args.binary or HERE / 'directed_magnitude_phase_resume'
    if args.binary is None:
        command = ['g++', '-std=c++17', '-O3', '-Wall', '-Wextra', str(source), '-o', str(binary)]
        built = subprocess.run(command, capture_output=True, text=True, timeout=45, preexec_fn=limit)
        if built.returncode:
            print(built.stderr)
            built.check_returncode()
        build = dict(source_sha256=sha(source), binary_sha256=sha(binary), command=command,
                     compiler=subprocess.run(['g++', '--version'], capture_output=True, text=True).stdout)
        archived = HERE / 'binaries' / sha(binary)
        if not archived.exists():
            shutil.copy2(binary, archived)
            shutil.copy2(source, archived.with_suffix('.cpp'))
            archived.with_suffix('.json').write_text(json.dumps(build, indent=2))
        binary = archived
    else:
        build = json.loads(binary.with_suffix('.json').read_text())
    if sha(binary) != build['binary_sha256'] or sha(binary.with_suffix('.cpp')) != build['source_sha256']:
        raise ValueError('Changed archived binary/source')
    if build['source_sha256'] != sha(source):
        raise ValueError('Binary does not match the current continuation source')

    args.output.parent.mkdir(exist_ok=True, parents=True)
    prefix = args.output.with_suffix('')
    command = [str(binary), str(survivors), str(sine), str(rows), str(prefix),
               str(args.seconds), str(args.rows), *map(str, caps)]
    start = time.perf_counter()
    process = subprocess.run(command, capture_output=True, text=True,
                             timeout=args.seconds + 25, preexec_fn=limit)
    if process.returncode:
        print(process.stderr)
        process.check_returncode()
    for name, digest in inputs.items():
        if sha(ROOT / name) != digest:
            raise ValueError('Input changed during run: ' + name)
    result = json.loads(process.stdout)
    outputs = [Path(str(prefix) + suffix) for suffix in ('.removed.bin', '.remaining.bin', '.progress.jsonl')]
    report = dict(result=result, command=command, build=build, input_hashes=inputs,
                  output_hashes={str(p.relative_to(ROOT)): sha(p) for p in outputs},
                  runner_source_sha256=sha(Path(__file__)), wall_seconds=time.perf_counter() - start,
                  optical_certificate_path=str(optical_path.relative_to(ROOT)),
                  optical_binding_not_replayed_here=True,
                  proof_status='PROPOSAL_PENDING_OPTICAL_AND_INDEPENDENT_PHASE_PARTITION_REPLAY',
                  actual_exclusions_proved=False, global_recovery_proved=False)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
