"""256-bit refined table replay and exact closed-child coverage controls."""
from fractions import Fraction as F
from itertools import product
from copy import deepcopy
import json,random,time
import directed_magnitude_fixed_tables_8000 as refined
import directed_rotor_magnitude as exact


if __name__=='__main__':
    started=time.perf_counter();record=json.loads(refined.RECORD.read_text());certificate=json.loads((refined.OUT/'certificate.json').read_text())
    assert refined.verify(record,certificate)
    table=refined.unpack_rows((refined.OUT/'sin8000_i64le.bin').read_bytes(),2)
    old=refined.unpack_rows((refined.old.OUT/'sin4000_i64le.bin').read_bytes(),2)
    assert table[::2]==old
    assert all(-refined.Q<=lo<=hi<=refined.Q and hi-lo<=1 for lo,hi in table)
    assert all(table[(r+4000)%8000]==(-table[r][1],-table[r][0]) for r in range(8000))
    for endpoints,expected in (((-8000,0),(-refined.Q,refined.Q)),((2000,2000),(refined.Q,refined.Q)),
        ((-2000,-2000),(-refined.Q,-refined.Q)),((6000,9000),(-refined.Q,table[1000][1]))):
        assert refined.sine_range(table,*endpoints)==expected
    rng=random.Random(20261101);trig=exact.TrigRanges(256);checked=0
    for _ in range(512):
        n=rng.randrange(-700,700);k=rng.randrange(1,200);l=rng.randrange(k);axis=rng.randrange(2)
        for phase in ((-400,400),(-400,0),(0,400)):
            a=(F((k+l)*n+phase[0],8000),F((k+l)*(n+1)+phase[1],8000))
            b=(F((k-l)*n,8000),F((k-l)*(n+1),8000))
            left=trig.sine(*a) if axis==0 else trig.cosine(*a);right=trig.sine(*b)
            direct=exact.scale(exact.interval_product(left,right),-2 if axis==0 else 2)
            lo,hi=refined.rotor_difference(table,n,k,l,axis,phase)
            assert F(lo,refined.Q)<=direct[0]<=direct[1]<=F(hi,refined.Q)
            checked+=1
    # Every original coordinate bin is exactly a union of its two closed
    # children. Cartesian products therefore retain all8 children, including
    # shared boundary points, with no phase or other native variable fixed.
    for n in range(-350,350):
        parent=(F(n,100),F(n+1,100));children=[(F(2*n+b,200),F(2*n+b+1,200)) for b in (0,1)]
        assert children[0][0]==parent[0] and children[0][1]==children[1][0] and children[1][1]==parent[1]
    boundary_checks=0
    for parents in ((-350,0,349),(-225,97,-23),(0,0,0)):
        children=[tuple((F(2*n+b,200),F(2*n+b+1,200)) for n,b in zip(parents,bits)) for bits in product((0,1),repeat=3)]
        for point in product(*[(F(n,100),F(2*n+1,200),F(n+1,100)) for n in parents]):
            assert any(all(a<=v<=b for (a,b),v in zip(box,point)) for box in children);boundary_checks+=1
    # Blind candidate is read only to test closed-grid coverage, never to
    # construct a table, choose priors or run any exclusion predicate.
    candidate_path=refined.ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
    candidate=json.loads(candidate_path.read_text())['result']['parameters'];candidate_parent=[];candidate_children=[]
    for value in candidate[:3]:
        q=F(value);parent=(100*q).__floor__();child=(200*q).__floor__()
        assert child in (2*parent,2*parent+1)
        assert F(parent,100)<=q<=F(parent+1,100) and F(child,200)<=q<=F(child+1,200)
        candidate_parent.append(parent);candidate_children.append(child)
    rejected=[]
    for key in ('fixed_scale','sine_turn_period','source_hashes'):
        bad=deepcopy(certificate)
        if key=='source_hashes':bad[key]['invented']='0'*64
        else:bad[key]+=1
        assert not refined.verify(record,bad);rejected.append(key)
    changed=deepcopy(record);changed['eta']*=2;assert not refined.verify(changed,certificate);rejected.append('eta')
    result=dict(status='PASS_EXACT_8000_REFINEMENT_TABLES',all8000points_independently_revalidated=True,
        generation_bits=128,independent_bits=256,all4000even_entries_equal_frozen_parent=True,
        signed_rotor_interval_checks=checked,phase_offset_cases=[[-400,400],[-400,0],[0,400]],
        exact_parent_coordinate_covers=700,cartesian_boundary_point_checks=boundary_checks,
        all_eight_closed_speed_children_retained=True,candidate_used_only_for_coverage_control=True,
        candidate_file_sha256=refined.sha(candidate_path),candidate_parent_n=candidate_parent,candidate_child_n=candidate_children,
        candidate_closed_speed_coverage=True,tampering_rejected=rejected,
        certificate_sha256=refined.sha(refined.OUT/'certificate.json'),source_sha256=refined.sha(__file__),
        reused_row_binary_sha256=refined.sha(refined.ROWS),seconds=time.perf_counter()-started,
        refined_scan_run=False,actual_exclusions_proved=False,global_recovery_proved=False)
    out=refined.OUT/'controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
