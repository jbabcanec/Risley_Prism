"""Small exact integer continuation controls, with no optical promotion."""
from pathlib import Path
import hashlib
import json
import struct
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Q = 1 << 30


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original = HERE / 'global_magnitude/phase_full.remaining.bin'
    zero = HERE / 'global_magnitude/phase_resume_zero_control.json'
    z = json.loads(zero.read_text())
    binary = HERE / 'binaries' / z['build']['binary_sha256']
    if sha(binary) != z['build']['binary_sha256']:
        raise ValueError('Binary changed')
    zero_remaining = HERE / 'global_magnitude/phase_resume_zero_control.remaining.bin'
    assert original.read_bytes() == zero_remaining.read_bytes()
    table_path = HERE.parent / 'algebra/directed_magnitude_tables/sin4000_i64le.bin'
    rows_path = HERE.parent / 'algebra/directed_magnitude_tables/rows_i64le.bin'
    table = list(struct.iter_unpack('<qq', table_path.read_bytes()))
    rows = list(struct.iter_unpack('<qqqqq', rows_path.read_bytes()))
    all_states = list(struct.iter_unpack('<II', original.read_bytes()))
    states = [all_states[j * (len(all_states) - 1) // 127] for j in range(128)]
    folder = HERE / 'global_magnitude/resume_controls'
    folder.mkdir(exist_ok=True)
    requests = folder / '128_states.bin'
    requests.write_bytes(b''.join(struct.pack('<II', *state) for state in states))

    def run(path, name, caps=(2048, 512, 512), row_count=24):
        prefix = folder / name
        command = [str(binary), str(path), str(table_path), str(rows_path), str(prefix),
                   '5', str(row_count), *map(str, caps)]
        return subprocess.run(command, capture_output=True, text=True, timeout=15), prefix

    def sine(lo, hi):
        if hi - lo >= 4000:
            return -Q, Q
        lower = min(table[lo % 4000][0], table[hi % 4000][0])
        upper = max(table[lo % 4000][1], table[hi % 4000][1])
        for offset, value in ((1000, Q), (3000, -Q)):
            if -(-(lo - offset) // 4000) <= (hi - offset) // 4000:
                if value > 0:
                    upper = Q
                else:
                    lower = -Q
        return lower, upper

    def cost(category, half, row):
        axis, k, ell, sign, _ = row
        n = category % 700 - 350
        offset_lo, offset_hi = ((-200, 0), (0, 200))[half]
        shift = 1000 if axis else 0
        aa = sine((k + ell) * n + offset_lo + shift,
                  (k + ell) * (n + 1) + offset_hi + shift)
        bb = sine((k - ell) * n, (k - ell) * (n + 1))
        products = [a * b for a in aa for b in bb]
        factor = 2 if axis else -2
        lo, hi = min(factor * p for p in products), max(factor * p for p in products)
        lo, hi = lo // Q, -(-hi // Q)
        signed = sign * (-1 if category < 700 else 1)
        upper = max(0, hi if signed == 1 else -lo)
        return -(-(table[200][1] * upper) // Q)

    expected_states = dict(states)
    expected_removed = []
    for row_id, row in enumerate(rows[:24]):
        for key, mask in list(expected_states.items()):
            i, rem = divmod(key, 1400 * 1400)
            j, k = divmod(rem, 1400)
            for phase in range(8):
                if mask & (1 << phase):
                    upper = sum(cap * cost(category, (phase >> axis) & 1, row)
                                for axis, category, cap in zip(range(3), (i, j, k), (2048, 512, 512)))
                    if upper < row[4]:
                        expected_removed.append((key, phase, row_id))
                        mask &= ~(1 << phase)
            if mask:
                expected_states[key] = mask
            else:
                del expected_states[key]
    process, prefix = run(requests, 'conditional_parity')
    process.check_returncode()
    actual_removed = list(struct.iter_unpack('<III', Path(str(prefix) + '.removed.bin').read_bytes()))
    actual_states = list(struct.iter_unpack('<II', Path(str(prefix) + '.remaining.bin').read_bytes()))
    assert actual_removed == expected_removed
    assert actual_states == list(expected_states.items())

    negative = []
    invalid = [('mask_zero', [(1, 0)]), ('mask_256', [(1, 256)]),
               ('duplicate', [(1, 1), (1, 2)]), ('unsorted', [(2, 1), (1, 2)]),
               ('key_outside', [(2**32 - 1, 1)])]
    for name, values in invalid:
        path = folder / (name + '.bin')
        path.write_bytes(b''.join(struct.pack('<II', *v) for v in values))
        process, _ = run(path, name)
        assert process.returncode != 0
        negative.append(name)
    for cap in (0, 4097):
        process, _ = run(requests, 'bad_cap_' + str(cap), (cap, 512, 512))
        assert process.returncode != 0
        negative.append('bad_cap_' + str(cap))
    report = dict(status='PASS', full_zero_row_byte_identity=True,
                  independent_scalar_integer_parity=dict(cells=128, rows=24,
                      removed_labels=len(expected_removed), retained_native_cells=len(expected_states)),
                  rejected_controls=negative, binary_sha256=sha(binary),
                  input_hashes={str(p.relative_to(ROOT)): sha(p) for p in (original, requests, table_path, rows_path, zero)},
                  source_sha256=sha(Path(__file__)), optical_caps_in_parity_test_are_conditional=True,
                  actual_exclusions_proved=False, global_recovery_proved=False)
    (folder / 'controls.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
