"""Matched full-beam versus one-sided requests; no arithmetic promotion."""
from fractions import Fraction as F
from pathlib import Path
import json
import analyze_signed_native_sweeps as old
from check_sampled_sign_cones import decode

HERE=Path(__file__).resolve().parent
D=HERE/'signed_native512_full_beam'


def main():
    old.D=D
    old.main()
    selected=decode(json.loads((D/'selection.json').read_text()))
    before=decode(json.loads((HERE/'signed_native512/selection.json').read_text()))
    if len(selected['cells'])!=len(before['cells']):raise ValueError('Changed matched label count')
    changed=[0,0]
    for a,b in zip(before['cells'],selected['cells']):
        for field in ('id','native_key','phase','full_original_native_cell','absolute_angle_degree_indices'):
            if a[field]!=b[field]:raise ValueError('Matched native label/order changed')
        for j in range(18):
            if j not in (14,15) and a['exact_native_cell'][j]!=b['exact_native_cell'][j]:
                raise ValueError('Full-beam extension silently changed another coordinate')
        for axis in (0,1):changed[axis]+=a['exact_native_cell'][14+axis]!=b['exact_native_cell'][14+axis]
    comparisons=[]
    for name in ('sparse512','full200_64'):
        first,_=old.load_prefix(HERE/'signed_native512'/f'{name}.cover.jsonl')
        second,_=old.load_prefix(D/f'{name}.cover.jsonl')
        a={e['id']:e for e in first};b={e['id']:e for e in second}
        shared=sorted(set(a)&set(b));oldv=F(0);newv=F(0);inputv=F(0)
        for i in shared:
            inputv+=old.volume(a[i]['input'])
            if not a[i]['empty']:oldv+=old.volume(a[i]['contracted'])
            if not b[i]['empty']:newv+=old.volume(b[i]['contracted'])
        comparisons.append(dict(name=name,matched_processed_cells=len(shared),
            old_excluded_ids=[i for i in shared if a[i]['empty']],new_excluded_ids=[i for i in shared if b[i]['empty']],
            additional_empty_ids=[i for i in shared if b[i]['empty'] and not a[i]['empty']],
            old_retained_volume_over_original_control=float(oldv/inputv),
            new_retained_volume_over_original_control=float(newv/inputv),
            new_over_old_retained_volume=None if not oldv else float(newv/oldv)))
    report=json.loads((D/'comparison.json').read_text())
    report.update(source_sha256=old.sha(__file__),one_sided_selection_sha256=old.sha(HERE/'signed_native512/selection.json'),
        beam_coordinate_cells_changed=changed,matched_labels_identical=True,one_sided_comparisons=comparisons)
    (D/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(beam_coordinate_cells_changed=changed,comparisons=comparisons,global_recovery_proved=False)),flush=True)


if __name__=='__main__':main()
