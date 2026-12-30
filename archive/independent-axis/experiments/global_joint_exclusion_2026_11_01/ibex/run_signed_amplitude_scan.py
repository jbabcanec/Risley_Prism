"""Bounded signed shared-amplitude proposals on certified .0025Hz phase-eighth labels.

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
TRUSTED_PARENT_RECEIPTS = {'66e20417e1428d7915a267d509f69eee07ea0089f26e6bb3334acfbaa0dc44d4'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workspace_path(name):
    return ROOT / str(name).replace('\\', '/')


def limit():
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--rows', type=int, default=22750)
    parser.add_argument('--passes',type=int,default=2)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--optical-certificate', type=Path, required=True)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--parent-summary', type=Path, required=True)
    parser.add_argument('--parent-proof', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 0 < args.seconds <= 300 or not 0 <= args.rows <= 22750 or not 1 <= args.passes <= 8:
        raise ValueError('Bounded run required')

    table_dir = HERE.parent / 'algebra/directed_magnitude_tables_16000'
    predecessor = args.parent_summary.resolve()
    receipt_path = args.parent_proof.resolve()
    survivors = Path(str(predecessor.with_suffix('')) + '.remaining.bin')
    if sha(receipt_path) not in TRUSTED_PARENT_RECEIPTS:
        raise ValueError('Unknown predecessor proof receipt')
    receipt = json.loads(receipt_path.read_text())
    if receipt['scan_summary_sha256'] != sha(predecessor):
        raise ValueError('Predecessor summary changed')
    for key in ('source_hashes', 'scan_input_hashes', 'scan_output_hashes'):
        for name, digest in receipt[key].items():
            if sha(workspace_path(name)) != digest:
                raise ValueError('Predecessor input/output changed: ' + name)

    sine = table_dir / 'sin16000_i64le.bin'
    rows = HERE.parent / 'algebra/directed_magnitude_tables/rows_i64le.bin'
    table_certificate = table_dir / 'certificate.json'
    tables = json.loads(table_certificate.read_text())
    if tables['sine_turn_period'] != 16000 or tables['fixed_scale'] != 2**30:
        raise ValueError('Incorrect refined sine table contract')
    if sha(sine) != tables['sine_layout']['sha256'] or sha(rows) != tables['row_layout']['sha256']:
        raise ValueError('Changed refined table/row bytes')
    for name, digest in tables['source_hashes'].items():
        if sha(workspace_path(name)) != digest:
            raise ValueError('Refined table source changed: ' + name)
    optical_path = args.optical_certificate.resolve()
    optical = json.loads(optical_path.read_text())
    if optical.get('necessary_signed_magnitude_proved') is not True:
        raise ValueError('Complete signed optical theorem certificate required')
    for field in ('record_binding', 'model', 'clock'):
        if optical[field] != tables[field]:
            raise ValueError('Optical/table contract mismatch: ' + field)
    caps = [Fraction(x) for x in optical['partial_caps']]
    if len(caps) != 3 or any(c.denominator != 1 or not 0 < c <= 4096 for c in caps):
        raise ValueError('Exactly three positive integer caps <=4096 required')
    caps = [int(c) for c in caps]
    lowers=[Fraction(x) for x in optical['partial_lowers']]
    if len(lowers)!=3 or any(v.denominator!=1 or not 0<=v<=c for v,c in zip(lowers,caps)):
        raise ValueError('Three valid integer lower partial bounds required')
    lowers=[int(v) for v in lowers]
    qualified = {p['axis']: set(p['qualified_samples']) for p in optical['qualified_samples_by_axis']}
    for axis, k, ell, sign, threshold in struct.iter_unpack('<qqqqq', rows.read_bytes()):
        if k not in qualified.get(axis, set()) or ell not in qualified.get(axis, set()):
            raise ValueError('Optical theorem does not qualify every table row')
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in (
        survivors, predecessor, receipt_path, sine, rows, table_certificate, optical_path)}

    source = HERE / 'signed_amplitude_scan.cpp'
    binary = args.binary or HERE / 'signed_amplitude_scan'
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
               str(args.seconds), str(args.rows), str(args.passes), *map(str, caps), *map(str, lowers)]
    start = time.perf_counter()
    process = subprocess.run(command, capture_output=True, text=True,
                             timeout=args.seconds + 25, preexec_fn=limit)
    if process.returncode:
        print(process.stderr)
        process.check_returncode()
    for name, digest in inputs.items():
        if sha(workspace_path(name)) != digest:
            raise ValueError('Input changed during run: ' + name)
    result = json.loads(process.stdout)
    outputs = [Path(str(prefix) + suffix) for suffix in ('.trace.bin', '.remaining.bin', '.progress.jsonl')]
    report = dict(result=result, command=command, build=build, input_hashes=inputs,
                  output_hashes={str(p.relative_to(ROOT)): sha(p) for p in outputs},
                  runner_source_sha256=sha(Path(__file__)), wall_seconds=time.perf_counter() - start,
                  optical_certificate_path=str(optical_path.relative_to(ROOT)),
                  optical_binding_not_replayed_here=True,
                  proof_status='PROPOSAL_PENDING_SIGNED_OPTICAL_AND_EXACT_AMPLITUDE_TRACE_REPLAY',
                  no_new_native_partition=True, native_speed_width_unchanged='1/400', phase_width_degrees='9/2',
                  survivor_wire_format='<QIqqqqqq: key,phase,(amplitude_lo,amplitude_hi)*3;60bytes',
                  trace_wire_format='<QIIIqq: key,phase,step,kind,amplitude_lo,amplitude_hi;36bytes',
                  actual_exclusions_proved=False, global_recovery_proved=False)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
