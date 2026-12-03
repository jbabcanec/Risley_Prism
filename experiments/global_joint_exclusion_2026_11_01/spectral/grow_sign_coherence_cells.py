"""Bounded UNSAT-only growth and exact new-grid-volume accounting.

Every speed endpoint proposal keeps all phases and nuisance parameters free.
SAT/UNKNOWN proposals are discarded; their regions remain unresolved. Count
the union's0.01-grid cells still retained by the previous exact sign oracle,
so reported new volume does not double-count previous sign-grid exclusions.
"""
from fractions import Fraction as F
from itertools import combinations,product
import hashlib,json
from pathlib import Path
import sys,time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import sign_coherence_lra as sl
import sampled_sign_cones as sc
import fourier_cell as fc
from check_sampled_sign_cones import encode,decode


def grid_indices(engine,cell):
    box=engine.cell(cell)
    if box[6:9]!=engine.prior[6:9]:raise ValueError('Full original phase intervals required')
    result=[]
    for lo,hi in box[:3]:
        a,b=100*(lo+F(7,2)),100*(hi+F(7,2))
        if a.denominator!=1 or b.denominator!=1:raise ValueError('Original0.01 grid alignment required')
        result.append((int(a),int(b)))
    return tuple(result)


def count_old_retained(engine,cell,cache):
    box=engine.cell(cell);ranges=grid_indices(engine,box)
    wedges=tuple(sl._native_sign(box[3+j]) for j in range(3))
    beams=tuple(sl._native_sign(box[14+a]) for a in range(2))
    tables=[]
    for a,b in ranges:
        for i in range(a,b):
            if i not in cache:cache[i]=sc.factor_masks((F(-7,2)+F(i,100),F(-7,2)+F(i+1,100)),(F(-18),F(18)),engine.count)
        tables.append(tuple(cache[i] for i in range(a,b)))
    third={(axis,sign):[0]*engine.count for axis in (0,1) for sign in (-1,1)}
    for index,table in enumerate(tables[2]):
        for key,mask in table.items():
            while mask:
                bit=mask&-mask;third[key][bit.bit_length()-1]|=1<<index;mask-=bit
    n3=len(tables[2]);width=(n3+7)//8;mask_hash=hashlib.sha256();bad_count=0
    for first in tables[0]:
        for second in tables[1]:
            bad=0
            for axis in (0,1):
                b=beams[axis];common=engine.trigger[axis,b]&first[axis,b*wedges[0]]&second[axis,b*wedges[1]]
                while common:
                    bit=common&-common;bad|=third[axis,b*wedges[2]][bit.bit_length()-1];common-=bit
            bad_count+=bad.bit_count();mask_hash.update(bad.to_bytes(width,'little'))
    total=len(tables[0])*len(tables[1])*n3
    return dict(grid_index_ranges=ranges,total_grid_cells=total,already_excluded_by_old_grid=bad_count,
        newly_excluded_grid_cells=total-bad_count,old_grid_exclusion_masks_sha256=mask_hash.hexdigest(),
        serialization='ceil(third_count/8) little-endian bytes per lexicographic first/second bin pair')


def main():
    started=time.perf_counter();source=sl.sources()
    record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=sc.SignConeOracle(record)
    seeds_path=HERE/'sign_coherence_lra_checks.json';seeds=decode(json.loads(seeds_path.read_text()))
    selected=[row for row in seeds['cases'] if row['result']['status']=='excluded']
    results=[];cache={};query_dir=HERE/'lra_grown_queries';query_dir.mkdir(exist_ok=True)
    for row in selected:
        seed=engine.cell(row['result']['scope']['cell'])
        assert sl.replay_exclusion(engine,row['result'],expected_cell=seed)
        assert count_old_retained(engine,seed,cache)['newly_excluded_grid_cells']==1
        current=seed;last=row['result'];attempts=[]
        for coordinate in range(3):
            for endpoint in (0,1):
                increment=F(1,100)
                for _ in range(8):
                    proposed=list(current);lo,hi=proposed[coordinate]
                    bound=max(engine.prior[coordinate][0],lo-increment) if endpoint==0 else min(engine.prior[coordinate][1],hi+increment)
                    if bound==(lo if endpoint==0 else hi):break
                    proposed[coordinate]=(bound,hi) if endpoint==0 else (lo,bound)
                    candidate,query=sl.decide(engine,proposed,timeout_ms=250)
                    attempts.append(dict(coordinate=coordinate,endpoint=endpoint,increment=increment,
                        proposed_speed_box=tuple(proposed[:3]),status=candidate['status'],
                        query_sha256=candidate['scope']['query_sha256'],build_seconds=candidate['build_seconds'],solve_seconds=candidate['solve_seconds']))
                    if candidate['status']!='excluded':break
                    current=tuple(proposed);last=candidate;increment*=2
        # Fresh final replay, with the caller cell fixed independently.
        assert sl.replay_exclusion(engine,last,expected_cell=current,timeout_ms=1000)
        _,query,scope=sl.build(engine,current);assert fc.digest(scope)==fc.digest(last['scope'])
        path=query_dir/f"seed_{row['index']:03d}.smt2";path.write_text(query,encoding='utf-8',newline='\n')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==last['scope']['query_sha256']
        counts=count_old_retained(engine,current,cache)
        # Direct exact-oracle comparison on reasonably small grown boxes.
        direct=None
        if counts['total_grid_cells']<=256:
            direct=0
            for bins in product(*(range(a,b) for a,b in grid_indices(engine,current))):
                piece=list(current)
                for j,index in enumerate(bins):piece[j]=(F(-7,2)+F(index,100),F(-7,2)+F(index+1,100))
                direct+=engine.contract(piece)['status']=='retained'
            assert direct==counts['newly_excluded_grid_cells']
        results.append(dict(seed_case=row['index'],seed_cell=seed,final_cell=current,final_certificate=last,
            query_file=str(path.relative_to(HERE)),attempts=attempts,grid_accounting=counts,
            direct_grid_oracle_checks=counts['total_grid_cells'] if direct is not None else 0))
        print(json.dumps(dict(seed_case=row['index'],speed_box=[[str(a),str(b)] for a,b in current[:3]],
            queries=len(attempts),total_grid_cells=counts['total_grid_cells'],new_grid_cells=counts['newly_excluded_grid_cells'])),flush=True)
    # Exact inclusion-exclusion, only among the same native sign orthant.
    groups={}
    for i,row in enumerate(results):
        key=tuple(row['final_certificate']['scope']['wedge_signs'])+tuple(row['final_certificate']['scope']['beam_signs'])
        groups.setdefault(key,[]).append(i)
    union_new=0;union_all=0;intersections=[]
    for key,indices in groups.items():
        for count in range(1,len(indices)+1):
            sign=1 if count%2 else -1
            for subset in combinations(indices,count):
                cells=[results[i]['final_cell'] for i in subset]
                common=tuple((max(c[j][0] for c in cells),min(c[j][1] for c in cells)) for j in range(18))
                if any(lo>=hi for lo,hi in common):continue
                accounting=count_old_retained(engine,common,cache)
                union_new+=sign*accounting['newly_excluded_grid_cells'];union_all+=sign*accounting['total_grid_cells']
                intersections.append(dict(result_indices=subset,inclusion_exclusion_sign=sign,cell=common,accounting=accounting))
    denominator=32*700**3
    assert union_new>=len(selected) and source==sl.sources()
    report=dict(format='unsat_sign_cell_growth.v1',status='pass',source_hashes_at_execution=source,
        growth_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),seed_report_sha256=hashlib.sha256(seeds_path.read_bytes()).hexdigest(),
        policy='Six endpoint sweeps; initial0.01 increment doubles only after exactUNSAT; at most8 proposals perendpoint;250ms solver timeout; rejectSAT/UNKNOWN expansions',
        results=results,union_inclusion_exclusion=intersections,
        grown_union_grid_cells=union_all,new_union_grid_cells_beyond_old_sign_grid=union_new,
        new_full_native_prior_volume_fraction=F(union_new,denominator),
        all_rejected_and_unexamined_regions_retained=True,all_original_phases_retained=True,
        all18_unknown=True,candidate_or_generator_read=False,global_recovery_proved=False,
        runtime_seconds=time.perf_counter()-started,python=sys.version)
    path=HERE/'sign_coherence_growth.json';path.write_text(json.dumps(report,indent=2,default=encode)+'\n',encoding='utf-8')
    assert fc.digest(decode(json.loads(path.read_text())))==fc.digest(report)
    print(json.dumps(dict(status='pass',output=str(path),new_grid_cells=union_new,
        grown_grid_cells=union_all,new_prior_fraction=float(F(union_new,denominator)),
        runtime_seconds=report['runtime_seconds'],global_recovery_proved=False),indent=2),flush=True)


if __name__=='__main__':main()
