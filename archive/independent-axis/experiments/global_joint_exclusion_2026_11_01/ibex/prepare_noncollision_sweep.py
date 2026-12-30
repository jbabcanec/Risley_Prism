"""Bind the complete noncollision phase worklist to outward HC4 requests."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import math
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / 'algebra'), str(ROOT)]
import zero_time_beam_bound as beam


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outward(value, lower):
    result = float(value)
    if (lower and F(result) > value) or (not lower and F(result) < value):
        result = math.nextafter(result, -math.inf if lower else math.inf)
    return result


def main():
    inputs = HERE.parent / 'algebra/phase_full_noncollision_native_worklist.json'
    worklist = json.loads(inputs.read_text())
    record_path = ROOT / 'experiments/global_recovery_2026_11_01/discovery/record.json'
    record = json.loads(record_path.read_text())
    beam_path = HERE.parent / 'algebra/zero_time_beam_certificate.json'
    beam_certificate = json.loads(beam_path.read_text())['certificate']
    assert beam.verify(record, beam_certificate)
    assert F(beam_certificate['strict_native_lower']) == F(-5, 4)
    receipt_path = HERE / 'global_magnitude/phase_full.independent.json'
    assert sha(receipt_path) == '99afb2265a5462d873ae8c1f427e2d1c307c2ab8c2c5fa9704d735023211f34d'
    receipt = json.loads(receipt_path.read_text())
    summary = HERE / 'global_magnitude/phase_full.json'
    survivor_path = HERE / 'global_magnitude/phase_full.remaining.bin'
    assert sha(summary) == worklist['parent_summary_sha256'] == receipt['scan_summary_sha256']
    assert sha(survivor_path) == worklist['parent_survivor_sha256']
    for field in ('scan_input_hashes', 'scan_output_hashes'):
        for name, digest in receipt[field].items():
            assert sha(ROOT / name) == digest
    masks = dict(struct.iter_unpack('<II', survivor_path.read_bytes()))
    prior = [[F(x) for x in pair] for pair in worklist['original_prior']]
    assert len(prior) == 18
    graph_path = HERE / 'normalized/graph_12_v3.tsv'
    assert sha(graph_path) == 'c10aa08a67079caeac5b603708d31af0b549dfa4ab30aaf172d67492ae60df06'
    header = graph_path.read_text().splitlines()[2:20]
    for line, pair in zip(header, prior):
        fields = line.split()
        assert fields[0] == 'P'
        assert F(float.fromhex(fields[2])) <= pair[0] <= pair[1] <= F(float.fromhex(fields[3]))
    cells = worklist['cells']
    assert len(cells) == worklist['selected_native_phase_cells'] == 1160
    lines = [f'RISLEY_IBEX_FRONTIER_V1 {len(cells) + 1} {len(cells)}']
    metadata = []
    labels = set()
    for index, cell in enumerate(cells):
        key, phase = cell['parent_packed_key'], cell['parent_phase_label']
        assert 0 <= phase < 8 and masks[key] & (1 << phase)
        label = key * 8 + phase
        assert label == cell['unique_parent_label'] and label not in labels
        labels.add(label)
        i, rem = divmod(key, 1400**2)
        j, k = divmod(rem, 1400)
        expected = [pair[:] for pair in prior]
        for axis, category in enumerate((i, j, k)):
            n = category % 700 - 350
            expected[axis] = [F(n, 100), F(n + 1, 100)]
            expected[axis + 3] = [F(0), F(18)] if category >= 700 else [F(-18), F(0)]
            expected[axis + 6] = [F(0), F(18)] if phase & (1 << axis) else [F(-18), F(0)]
        native = [[F(x) for x in pair] for pair in cell['native_box']]
        assert native == expected
        effective = [pair[:] for pair in native]
        effective[15][0] = max(effective[15][0], F(-5, 4))
        request = [[outward(pair[0], True), outward(pair[1], False)] for pair in effective]
        lines.append(str(index + 1) + ' ' + ' '.join(x.hex() for pair in request for x in pair))
        metadata.append(dict(id=index + 1, parent_packed_key=key, parent_phase_label=phase,
                             exact_native_box=[[str(x) for x in pair] for pair in native],
                             effective_box=[[str(x) for x in pair] for pair in effective],
                             request_box=request))
    folder = HERE / 'normalized/noncollision_sweep'
    folder.mkdir(exist_ok=True)
    request_path = folder / 'requests.tsv'
    if request_path.exists():
        raise FileExistsError(request_path)
    request_path.write_text('\n'.join(lines) + '\n')
    report = dict(schema='exact_noncollision_hc4_requests.v1', cells=metadata,
                  input_hashes={str(p.relative_to(ROOT)): sha(p) for p in (
                      inputs, record_path, beam_path, receipt_path, summary, survivor_path, graph_path)},
                  request_sha256=sha(request_path), source_sha256=sha(Path(__file__)),
                  beam_lower_proof_replayed=True, native_scope_restores_excluded_beam_complement=True,
                  original_nonselected_labels_retained=True, global_recovery_proved=False)
    (folder / 'requests.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(cells=len(cells), request_sha256=sha(request_path), beam_proof=True)), flush=True)


if __name__ == '__main__':
    main()
