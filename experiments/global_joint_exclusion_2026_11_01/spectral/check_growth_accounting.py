"""Check growth bitset counts against direct exact cell-oracle evaluation."""
from fractions import Fraction as F
from itertools import product
import hashlib,json
from pathlib import Path
import sys,time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import grow_sign_coherence_cells as growth
import sampled_sign_cones as sc
import fourier_cell as fc
from check_sampled_sign_cones import encode,decode


def main():
    start=time.perf_counter();path=HERE/'sign_coherence_growth.json'
    report=decode(json.loads(path.read_text()))
    assert report['growth_script_sha256']==hashlib.sha256(Path(growth.__file__).read_bytes()).hexdigest()
    record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    assert report['record_file_sha256']==hashlib.sha256(record_path.read_bytes()).hexdigest()
    engine=sc.SignConeOracle(json.loads(record_path.read_text()));cache={};boxes=0;cells=0;retained=0;excluded=0
    for row in report['results']:
        final=engine.cell(row['final_cell']);ranges=growth.grid_indices(engine,final)
        for endpoints in product((0,1),repeat=3):
            tiny=list(final);indices=[]
            for j,(a,b) in enumerate(ranges):
                lo=a if endpoints[j]==0 else max(a,b-2);hi=min(b,lo+2)
                indices.append(range(lo,hi));tiny[j]=(F(-7,2)+F(lo,100),F(-7,2)+F(hi,100))
            counted=growth.count_old_retained(engine,tiny,cache);direct=0;local=0
            for bins in product(*indices):
                cell=list(tiny)
                for j,k in enumerate(bins):cell[j]=(F(-7,2)+F(k,100),F(-7,2)+F(k+1,100))
                status=engine.contract(cell)['status'];direct+=status=='retained';local+=1
            assert direct==counted['newly_excluded_grid_cells'] and local==counted['total_grid_cells']
            boxes+=1;cells+=local;retained+=direct;excluded+=local-direct
    assert retained>0 and excluded>0
    union_new=0;union_total=0
    for row in report['union_inclusion_exclusion']:
        fresh=growth.count_old_retained(engine,row['cell'],cache)
        assert fc.digest(fresh)==fc.digest(row['accounting'])
        union_new+=row['inclusion_exclusion_sign']*fresh['newly_excluded_grid_cells']
        union_total+=row['inclusion_exclusion_sign']*fresh['total_grid_cells']
    assert union_new==report['new_union_grid_cells_beyond_old_sign_grid']
    assert union_total==report['grown_union_grid_cells']
    assert F(union_new,32*700**3)==report['new_full_native_prior_volume_fraction']
    result=dict(status='pass',growth_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        growth_script_sha256=hashlib.sha256(Path(growth.__file__).read_bytes()).hexdigest(),
        check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_sign_oracle_sources=sc.sources(),small_subboxes_checked=boxes,direct_cell_oracle_checks=cells,
        direct_retained=retained,direct_already_excluded=excluded,
        new_union_grid_cells=union_new,grown_union_grid_cells=union_total,
        runtime_seconds=time.perf_counter()-start,global_recovery_proved=False)
    output=HERE/'growth_accounting_checks.json';output.write_text(json.dumps(result,indent=2,default=encode)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
