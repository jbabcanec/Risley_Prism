"""Tiny sparse-child and integer scanner controls; no global scan or promotion."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import resource
import shutil
import struct
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Q = 1 << 30


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))


def main():
    source = HERE / 'directed_magnitude_fine_scan.cpp'
    binary = HERE / 'directed_magnitude_fine_scan'
    command = ['g++', '-std=c++17', '-O3', '-Wall', '-Wextra', str(source), '-o', str(binary)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=45, preexec_fn=limits)
    if process.returncode:
        print(process.stderr)
        process.check_returncode()
    archived = HERE / 'binaries' / sha(binary)
    build = dict(source_sha256=sha(source), binary_sha256=sha(binary), command=command,
                 compiler=subprocess.run(['g++', '--version'], capture_output=True, text=True).stdout)
    if not archived.exists():
        shutil.copy2(binary, archived)
        shutil.copy2(source, archived.with_suffix('.cpp'))
        archived.with_suffix('.json').write_text(json.dumps(build, indent=2))
    table_path = HERE.parent / 'algebra/directed_magnitude_tables_8000/sin8000_i64le.bin'
    rows_path = HERE.parent / 'algebra/directed_magnitude_tables/rows_i64le.bin'
    table = list(struct.iter_unpack('<qq', table_path.read_bytes()))
    rows = list(struct.iter_unpack('<qqqqq', rows_path.read_bytes()))
    assert len(table) == 8000
    original = HERE / 'global_magnitude/phase_full.remaining.bin'
    all_states = list(struct.iter_unpack('<II', original.read_bytes()))
    selection = dict(all_states[j * (len(all_states) - 1) // 31] for j in range(32))
    zero_key = (350 * 1400 + 350) * 1400 + 350
    for key in (0, 1399, zero_key, 1400**3 - 1):
        selection[key] = 255
    selection[245626827] = 1 << 5  # Saved blind candidate only as a retention control.
    states = sorted(selection.items())
    folder = HERE / 'global_magnitude/fine_controls'
    folder.mkdir(exist_ok=True)
    requests = folder / 'parent_states.bin'
    requests.write_bytes(b''.join(struct.pack('<II', *v) for v in states))

    def run(name, count, caps=(1024, 512, 512)):
        prefix = folder / name
        args = [str(archived), str(requests), str(table_path), str(rows_path), str(prefix),
                '10', str(count), *map(str, caps)]
        process = subprocess.run(args, capture_output=True, text=True, timeout=20, preexec_fn=limits)
        process.check_returncode()
        return prefix, json.loads(process.stdout)

    expanded = [(key * 8 + child, mask) for key, mask in states for child in range(8)]
    prefix, zero = run('zero', 0)
    retained = list(struct.iter_unpack('<QI', Path(str(prefix) + '.remaining.bin').read_bytes()))
    assert retained == expanded
    assert Path(str(prefix) + '.removed.bin').stat().st_size == 0
    assert zero['input_phase_cells'] == 8 * sum(mask.bit_count() for _, mask in states)
    assert any(key > 2**32 for key, _ in retained)
    # Every exact original closed speed interval is the union of its two children.
    for n in range(-350, 350):
        left = (F(2*n, 200), F(2*n+1, 200))
        right = (F(2*n+1, 200), F(2*n+2, 200))
        assert left[0] == F(n, 100) and left[1] == right[0] and right[1] == F(n+1, 100)
    assert 245626827 * 8 + 2 == 1965014618

    def sine(lo, hi):
        if hi - lo >= 8000:
            return -Q, Q
        low = min(table[lo % 8000][0], table[hi % 8000][0])
        high = max(table[lo % 8000][1], table[hi % 8000][1])
        if -(-(lo - 2000) // 8000) <= (hi - 2000) // 8000:
            high = Q
        if -(-(lo - 6000) // 8000) <= (hi - 6000) // 8000:
            low = -Q
        return low, high

    def cost(category, speed_bit, phase_bit, row):
        axis, k, ell, sign, _ = row
        n = 2 * (category % 700 - 350) + speed_bit
        lo, hi = ((-400, 0), (0, 400))[phase_bit]
        shift = 2000 if axis else 0
        aa = sine((k+ell)*n + lo + shift, (k+ell)*(n+1) + hi + shift)
        bb = sine((k-ell)*n, (k-ell)*(n+1))
        factor = 2 if axis else -2
        products = [factor*a*b for a in aa for b in bb]
        lower, upper = min(products)//Q, -(-max(products)//Q)
        signed = sign * (-1 if category < 700 else 1)
        bound = max(0, upper if signed == 1 else -lower)
        return -(-(table[400][1]*bound)//Q)

    expected = dict(expanded)
    removed = []
    for row_id, row in enumerate(rows[:16]):
        for finekey, mask in list(expected.items()):
            parent, child = divmod(finekey, 8)
            i, rem = divmod(parent, 1400**2)
            j, k = divmod(rem, 1400)
            for phase in range(8):
                if mask & (1 << phase):
                    bound = sum(cap * cost(cat, (child >> axis) & 1, (phase >> axis) & 1, row)
                                for axis, cat, cap in zip(range(3), (i,j,k), (1024,512,512)))
                    if bound < row[4]:
                        removed.append((finekey, phase, row_id))
                        mask &= ~(1 << phase)
            if mask:
                expected[finekey] = mask
            else:
                del expected[finekey]
    prefix, result = run('conditional_parity', 16)
    actual_removed = list(struct.iter_unpack('<QII', Path(str(prefix)+'.removed.bin').read_bytes()))
    actual_kept = list(struct.iter_unpack('<QI', Path(str(prefix)+'.remaining.bin').read_bytes()))
    assert actual_removed == removed
    assert actual_kept == list(expected.items())
    assert dict(actual_kept).get(1965014618, 0) & (1 << 5)
    labels = [key*8+phase for key, phase, _ in removed]
    labels += [key*8+phase for key, mask in actual_kept for phase in range(8) if mask & (1 << phase)]
    assert len(labels) == len(set(labels)) == zero['input_phase_cells']
    report = dict(status='PASS', full_refinement_scan_run=False, actual_exclusions_proved=False,
                  global_recovery_proved=False, parent_control_count=len(states),
                  exact_speed_child_closed_union_all700_bins=True,
                  all8_speed_children_preserve_each_phase_mask=True,
                  zero_row_wire_format_and_uint64_roundtrip=True,
                  independent_scalar_integer_parity_rows=16,
                  conditional_parity_removed_labels=len(removed),
                  complete_disjoint_control_label_partition=True,
                  blind_candidate_control_finekey=1965014618,
                  blind_candidate_control_phase=5, blind_candidate_control_retained=True,
                  binary_sha256=sha(archived), cpp_source_sha256=sha(source),
                  control_source_sha256=sha(Path(__file__)),
                  inputs={str(p.relative_to(ROOT)):sha(p) for p in (table_path,rows_path,requests,original)})
    (folder / 'controls.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
