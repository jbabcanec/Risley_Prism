"""Read-only count/provenance/growth checks, without scientific proof replay."""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import hashlib,json,struct,time
import grow_magnitude_regions as growth

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def decode(value):
    if isinstance(value,dict):
        if set(value)=={'numerator','denominator'}:return F(value['numerator'],value['denominator'])
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    started=time.perf_counter();input_path=HERE/'directed_magnitude_batch_input.json'
    selection=decode(json.loads(input_path.read_text()))
    record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    cube=HERE.parent/'ibex/pair_order/cube_1_100_qualified/cube.bin'
    base_path=HERE.parent/'ibex/pair_order/proved_1_100_qualified/certificate.json'
    base=json.loads(base_path.read_text());cube_sha=sha(cube)
    assert cube_sha==selection['cube_sha256']==base['cube_sha256']
    assert sha(record)==selection['record_sha256']==base['record_sha256']
    keys=set();ids=set()
    with cube.open('rb') as stream:
        M,P=struct.unpack('<II',stream.read(8));assert (M,P)==(1400,22750);W=(M+63)//64
        for cell in selection['cells']:
            assert len(cell['speed_intervals'])==len(cell['wedge_signs'])==3
            key=[]
            for interval,sign in zip(cell['speed_intervals'],cell['wedge_signs']):
                lo,hi=interval;index=(lo+F(7,2))*100
                assert type(sign) is int and sign in (-1,1)
                assert index.denominator==1 and 0<=index<700 and hi-lo==F(1,100)
                key.append(int(index)+(700 if sign==1 else 0))
            key=tuple(key);assert key not in keys and cell['id'] not in ids
            keys.add(key);ids.add(cell['id']);i,j,k=key
            stream.seek(8+8*((i*M+j)*W+k//64));word=struct.unpack('<Q',stream.read(8))[0]
            assert not (word>>(k%64))&1
    mapping=selection['proposal_to_unique_cell']
    assert len(mapping)==selection['original_proposal_rows']==1200
    assert sorted(row['proposal_row'] for row in mapping)==list(range(1200))
    assert {row['unique_cell_id'] for row in mapping}==ids
    assert len(keys)==selection['distinct_native_cells']==1198
    schedule_path=HERE/'secant_magnitude_selected_cells.json';schedule=json.loads(schedule_path.read_text())
    grown_path=HERE/'directed_magnitude_grown_regions_conditional.json';grown=decode(json.loads(grown_path.read_text()))
    assert grown['schedule_sha256']==sha(schedule_path) and grown['record_sha256']==sha(record)
    attempts=0
    for region in grown['regions']:
        seed=schedule['cells'][region['original_schedule_id']]
        original=[[v,v+1] for v in seed['speed_bins']]
        assert original==region['original_grid_box']
        assert seed['wedge_signs']==region['wedge_signs'] and seed['phase_intervals']==[['-18','18']]*3
        accepted=original
        for row in region['attempt_trace']:
            box=row['grid_box'];attempts+=1
            assert len(box)==3 and all(type(v) is int for pair in box for v in pair)
            assert all(0<=a<b<=700 for a,b in box)
            assert all(a<=c<=d<=b for (a,b),(c,d) in zip(box,accepted))
            if row['accepted']:
                assert row['strict_gap']>0;accepted=box
        assert accepted==region['grown_grid_box']
        assert tuple(map(tuple,region['speed_intervals']))==growth.native(accepted)
        assert region['grid_cell_span']==prod(b-a for a,b in accepted)
        assert region['conditional_kernel_report']['native_phase_intervals']==[[-18,18]]*3
        assert region['conditional_kernel_report']['all_other_native_priors_full'] is True
        assert region['actual_exclusion_proved'] is False
    union=growth.union_count(grown['regions'])
    assert union==grown['exact_total_grid_union_span']==62274
    assert attempts==grown['exact_attempt_count']==728
    assert grown['retained_cube_intersection_not_yet_counted'] is True
    report=dict(schema='independent_directed_batch_growth_accounting.v1',status='PASS',
        source_hashes={str(path.relative_to(ROOT)):sha(path) for path in (Path(__file__),Path(growth.__file__),HERE.parent/'prove_directed_magnitude_batch.py')},
        input_sha256=sha(input_path),grown_proposal_sha256=sha(grown_path),record_sha256=sha(record),
        original_cube_sha256=cube_sha,original_grid_certificate_sha256=sha(base_path),
        original_cube_matches_selection_and_proved_base=True,
        original_proposal_rows=1200,distinct_ordered_native_grid_cells=1198,all_selected_cells_old_cube_zero=True,
        no_native_category_count_inflation=True,grown_regions=len(grown['regions']),accepted_growth_is_monotone=True,
        full_phase_and_other_hardware_priors_preserved=True,exact_total_grown_grid_union=union,
        retained_cube_intersection_computed_here=False,exact_attempt_trace_count=attempts,
        scientific_optical_or_trigonometric_replay_performed=False,
        batch_asserts_978_excluded_and_220_retained_after_authoritative_replay=True,
        actual_batch_completion_not_asserted_by_this_audit=True,seconds=time.perf_counter()-started,global_recovery_proved=False)
    path=HERE/'directed_batch_growth_independent_audit.json';path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',unique_cells=len(keys),grown_union=union,growth_attempts=attempts,seconds=report['seconds'])),flush=True)


if __name__=='__main__':main()
