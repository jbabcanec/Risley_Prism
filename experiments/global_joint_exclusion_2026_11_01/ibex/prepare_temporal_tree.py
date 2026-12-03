"""Compose one original quarter cell with its verified HC4/LP outer cuts.

The seed is a proved retained enclosure, never an additional assumed prior.
No complementary cell is removed by this preparation.
"""
from pathlib import Path
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(HERE))
from verify_linear_probe_temporal import verify,decode,dual
from check_sampled_sign_cones import encode

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    base=HERE/'temporal_lp3'; directory=HERE/'normalized_temporal/tree_quarter3'
    graph=HERE/'normalized_temporal/graph_12_matched.tsv'
    paths=dict(graph=graph,snapshot=base/'snapshot.json',replayed=base/'snapshot_replayed.json',
        requests=base/'requests.tsv',selection=base/'selection.json',report_path=base/'objective3/lp_3.json')
    proof=verify(**paths)
    saved=decode(json.loads((base/'objective3/replayed.json').read_text()))
    if dual.digest(proof)!=dual.digest(saved):raise ValueError('Fresh exact LP replay differs from frozen receipt')
    if proof['cell_id']!=3 or proof['exact_linear_exclusion']:raise ValueError('Unexpected LP cell/status')
    retained=proof['after_exact_lp']
    if len(retained)!=18 or any(a>b for a,b in retained):raise ValueError('Expected nonempty native box')
    # These are exact Fractions of the certified outward binary endpoints.
    for pair in retained:
        for v in pair:
            if type(v)(float(v))!=v:raise ValueError('Endpoint would change in binary serialization')
    seed='RISLEY_IBEX_FRONTIER_V1 2 1\n1 '+' '.join(float(v).hex() for p in retained for v in p)+'\n'
    directory.mkdir(exist_ok=True)
    if (directory/'scope.json').exists():raise FileExistsError(directory/'scope.json')
    (directory/'seed.tsv').write_text(seed,encoding='utf8',newline='\n')
    paths['objective_receipt']=base/'objective3/replayed.json'
    paths['preparer_source']=Path(__file__)
    scope=dict(schema='risley.temporal_quarter_cell_tree_scope.v1',cell_id=3,
        original_full_native_cell=proof['original_full_native_cell'],
        original_exact_native_cell=proof['original_exact_native_cell'],
        original_outward_request=proof['original_outward_request'],hc4_native_box=proof['hc4_native_box'],
        retained_seed=retained,coordinate_proofs=proof['coordinate_proofs'],
        global_beam_complement_proved_incompatible=proof['global_beam_complement_proved_incompatible'],
        every_helper_freshly_replayed=True,every_LP_row_and_objective_rederived=True,
        seed_is_proved_outer_enclosure=True,unknown_native_parameters=18,
        full_physical_native_order_preserved=True,all_unselected_regions_retained=True,
        global_recovery_proved=False,seed_sha256=sha(directory/'seed.tsv'),
        bindings={str(p.relative_to(ROOT)):sha(p) for p in paths.values()})
    (directory/'scope.json').write_text(json.dumps(scope,default=encode,indent=2)+'\n')
    print(json.dumps(dict(directory=str(directory),cell=3,beam_y=list(map(float,retained[15])),
        fresh_exact_outercut_replay=True,global_recovery_proved=False)),flush=True)

if __name__=='__main__':prepare()
