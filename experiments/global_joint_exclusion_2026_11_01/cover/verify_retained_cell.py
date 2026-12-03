"""Full directed-interval replay of one previously retained native grid cell.

The complement is not enumerated or removed. Completion here means only
this cell is excluded; it never promotes a partial result to recovery.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,sys,struct,subprocess,os
from verify_chain import (IBEX,ROOT,DISCOVERY,local,check_binary,check_replay)
from verify_cover import (graph_contract,canonical_graph_replay,audit_events,
                         load_prefix,box,hexbox,sha,subset)
sys.path.insert(0,str(IBEX));import amplitude_phase
from check_sampled_sign_cones import decode
sys.path.insert(0,str(IBEX.parent/'algebra'))
import zero_time_beam_bound as beam
PINNED_BINARY='7305befcb749473988a3d7557efec817bebaf24a42b9dda45b1dee03f6139b8f'


def prepare(directory):
    run=json.loads((directory/'cover45.json').read_text())
    events,ignored=load_prefix(directory/'cover45.cover.jsonl')
    if ignored:raise ValueError('Truncated completed cover')
    text='RISLEY_IBEX_REPLAY_V1 '+str(len(events))+'\n'
    text+=''.join(str(e['id'])+' '+str(e['rounds'])+' '+' '.join(float(v).hex() for p in e['input'] for v in p)+'\n' for e in events)
    path=directory/'replay_inputs.tsv'
    if path.exists() and path.read_text()!=text:raise ValueError('Changed replay input')
    path.write_text(text,encoding='utf8',newline='\n')
    return len(events)


def derive(directory):
    scope=json.loads((directory/'scope.json').read_text());selection=IBEX/'linear_relaxation/selection.json'
    if scope['selection_sha256']!=sha(selection) or scope['global_recovery_proved'] is not False:raise ValueError('Changed cell selection scope')
    selected=decode(json.loads(selection.read_text()));matches=[c for c in selected['cells'] if c['id']==scope['selected_cell_id']]
    if len(matches)!=1:raise ValueError('Selected cell missing/duplicate')
    cell=matches[0];requested=box([[float(v) for v in p] for p in cell['box']]);exact=tuple(tuple(F(v) for v in p) for p in cell['exact_native_cell'])
    graph=IBEX/'normalized/graph_12_v3.tsv'
    prior,target,binding=graph_contract(graph,DISCOVERY/'record.json',DISCOVERY/'candidate.json')
    binding.update(canonical_graph_replay(graph))
    if not subset(requested,prior) or not subset(exact,requested):raise ValueError('Requested cell does not cover exact native cell')
    seed='RISLEY_IBEX_FRONTIER_V1 2 1\n1 '+' '.join(float(v).hex() for p in requested for v in p)+'\n'
    if (directory/'seed.tsv').read_text()!=seed or scope['seed_sha256']!=sha(directory/'seed.tsv'):raise ValueError('Changed seed')
    # Check that this cell is indeed in the frozen order-grid complement.
    i,j,k=cell['cube_categories'];cube=IBEX/'pair_order/cube_1_100_qualified/cube.bin'
    with cube.open('rb') as f:
        M,P=struct.unpack('<II',f.read(8));W=(M+63)//64
        if M!=1400 or P!=22750:raise ValueError('Wrong order-grid cube')
        f.seek(8+8*((i*M+j)*W+k//64));word=struct.unpack('<Q',f.read(8))[0]
    if (word>>(k%64))&1:raise ValueError('Cell was already order-excluded')
    # Exact category -> frequency/wedge rectangle, keeping physical order.
    for axis,index in enumerate((i,j,k)):
        category,index_bin=divmod(index,700)
        if exact[axis]!=(F(-7,2)+F(index_bin,100),F(-7,2)+F(index_bin+1,100)):raise ValueError('Frequency bin changed')
        expected=(F(-18),F(0)) if category==0 else (F(0),F(18))
        if exact[3+axis]!=expected:raise ValueError('Wedge orthant changed')
    record=json.loads((DISCOVERY/'record.json').read_text())
    beam_path=IBEX.parent/'algebra/zero_time_beam_certificate.json';bp=json.loads(beam_path.read_text())['certificate']
    if not beam.verify(record,bp):raise ValueError('Global beam-floor proof failed')
    # The globally excluded beam-y complement completes that coordinate.
    if exact[15]!=(F(-5,4),prior[15][1]):raise ValueError('Unexpected beam-y restriction')
    for d in range(6,18):
        if d!=15 and exact[d]!=prior[d]:raise ValueError('Another hardware/phase/source prior was narrowed')
    full_cell=list(exact);full_cell[15]=prior[15];full_cell=tuple(full_cell)
    run_path=directory/'cover45.json';run=json.loads(run_path.read_text());strategy,slices=check_binary(run)
    if run['binary_sha256']!=PINNED_BINARY:raise ValueError('Unaudited interval kernel')
    if run['status']!='completed' or run['result']['mode']!='cover':raise ValueError('Incomplete or wrong execution')
    if run['graph_sha256']!=sha(graph) or sha(local(run['command'][1]))!=sha(graph):raise ValueError('Executed graph changed')
    if run['resume_sha256']!=sha(directory/'seed.tsv') or local(run['command'][7]).read_text()!=seed:raise ValueError('Executed seed changed')
    events,ignored=load_prefix(directory/'cover45.cover.jsonl')
    if ignored:raise ValueError('Truncated tree')
    state=audit_events(prior,target,events,run['result'],{1:requested},2)
    if state['pending'] or state['covered']:raise ValueError('Selected cell is not wholly excluded')
    requests=(directory/'replay_inputs.tsv').read_bytes()
    expected='RISLEY_IBEX_REPLAY_V1 '+str(len(events))+'\n'+''.join(str(e['id'])+' '+str(e['rounds'])+' '+' '.join(float(v).hex() for p in e['input'] for v in p)+'\n' for e in events)
    if requests!=expected.encode():raise ValueError('Replay requests differ from tree')
    replay_path=directory/'replay.json';replay=json.loads(replay_path.read_text())
    check_replay(events,replay,run,graph,strategy,slices,requests)
    # Execute the archived kernel anew: matching two editable saved outputs
    # alone does not certify a coherently forged contraction history.
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
    manifest=json.loads((runtime/'dependency_manifest.json').read_text())
    def native_path(path):
        path=path.resolve()
        return '/mnt/'+path.drive[0].lower()+path.as_posix()[2:] if os.name=='nt' else str(path)
    command=[native_path(IBEX/'binaries'/PINNED_BINARY),native_path(graph),
             'replay','1','120',str(len(events)),'',native_path(directory/'replay_inputs.tsv'),strategy,slices]
    if os.name=='nt':
        command=['wsl','--distribution','Ubuntu','--','env','LD_LIBRARY_PATH='+manifest['ld_library_path'],*command]
        env=None
    else:env=dict(os.environ,LD_LIBRARY_PATH=manifest['ld_library_path'])
    process=subprocess.run(command,env=env,capture_output=True,text=True,timeout=150)
    if process.returncode!=0:raise ValueError('Fresh interval replay failed: '+process.stderr[-1000:])
    fresh=json.loads(process.stdout)
    if fresh.get('mode')!='replay' or fresh.get('events')!=replay['result']['events']:
        raise ValueError('Fresh interval execution contradicts saved tree/replay')
    sources=dict(bp['source_hashes']);sources.update(binding['canonical_source_hashes'])
    for name in ('verify_retained_cell.py','verify_cover.py','verify_chain.py'):
        path=Path(__file__).parent/name;sources[str(path.relative_to(ROOT))]=sha(path)
    return dict(schema='risley.complete_retained_native_cell_exclusion.v1',status='CERTIFIED_CELL_EXCLUSION',
        scope='Only the listed original native frequency/wedge cell; every complementary cell retained',
        cell_id=cell['id'],cube_categories=cell['cube_categories'],exact_native_full_cell=[[str(a),str(b)] for a,b in full_cell],
        broad_phase_glass_geometry_beam_source_priors_retained=True,unknown_native_parameters=18,
        original_record_and_eta_unchanged=True,source_hashes=sources,binding=binding,
        beam_floor_certificate_sha256=sha(beam_path),order_cube_sha256=sha(cube),
        selection_sha256=sha(selection),seed_sha256=sha(directory/'seed.tsv'),
        cover_sha256=sha(run_path),tree_sha256=sha(directory/'cover45.cover.jsonl'),replay_sha256=sha(replay_path),
        replay_inputs_sha256=sha(directory/'replay_inputs.tsv'),binary_sha256=run['binary_sha256'],
        nodes=len(events),excluded_leaves=len(state['excluded']),splits=state['splits'],frontier_count=0,
        every_contraction_same_binary_replayed=True,fresh_pinned_execution_required=True,exact_closed_partition_checked=True,
        global_recovery_proved=False,all_unselected_regions_retained=True,
        arithmetic_trust='Archived IBEX directed-interval primitive kernel and pinned compiler; exact rational coverage checks')


def verify(directory,certificate):
    try:return derive(directory)==certificate
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');a=ap.parse_args()
    directory=IBEX/'normalized/tree480'
    if a.prepare:print('Prepared '+str(prepare(directory))+' complete replay requests.')
    else:
        result=derive(directory);path=directory/'certificate_v3.json'
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','nodes','excluded_leaves','splits','frontier_count','global_recovery_proved')}))
