"""Complete independent exact replay of the first-face IBEX proposal tree.

IBEX proposes the partition; this module reconstructs every closed split
and proves every terminal box using the frozen rational/dyadic Python
kernel. No IBEX derivative number is used as an arithmetic justification.
verify() requires a fresh full replay once per process. The private cache
is keyed by all current source, record and artifact bindings, and returns
deep copies so callers cannot replace previously established evidence.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import hashlib,json,math,platform,time
import first_face_air_chart_probe as rays
import first_face_order_cover as cover
from native_direction_caps import digest,plain

HERE=Path(__file__).resolve().parent;ROOT=rays.ROOT
ART=HERE.parent/'ibex/first_face'
RECORD=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
_VERIFIED={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rational(value):
    if isinstance(value,dict) and set(value)=={'numerator','denominator'}:
        return F(value['numerator'],value['denominator'])
    return F(value)


def finite(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError('Finite binary64 value required')
    return F(value)


def outward(value,upper):
    value=F(value);v=float(value)
    if (F(v)<value if upper else F(v)>value):v=math.nextafter(v,math.inf if upper else -math.inf)
    return F(v)


def bindings(record):
    run_path=ART/'weighted_60s.json';log_path=ART/'weighted_60s.jsonl'
    input_path=ART/'input.tsv';meta_path=ART/'input.json'
    run=json.loads(run_path.read_text());meta=json.loads(meta_path.read_text())
    files={str(p.relative_to(ROOT)):sha(p) for p in (run_path,log_path,input_path,meta_path)}
    for key,path in (('input_sha256',input_path),('input_metadata_sha256',meta_path),('log_sha256',log_path)):
        if run[key]!=sha(path):raise ValueError('Changed run artifact: '+key)
    if meta['input_sha256']!=sha(input_path) or meta['original_record_sha256']!=sha(RECORD):
        raise ValueError('Changed input/record binding')
    if digest(record)!=digest(json.loads(RECORD.read_text())):raise ValueError('Different record')
    foundation=cover.foundations(record,'rays')
    if digest(foundation)!=digest(meta['foundations']):raise ValueError('Changed mathematical foundation')
    sources=dict(foundation['source_hashes']);sources.update(meta['source_sha256'])
    sources[str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    for path,value in sources.items():
        if sha(ROOT/path)!=value:raise ValueError('Changed source: '+path)
    if run['source_sha256']!=meta['source_sha256'][str((HERE.parent/'ibex/first_face_ibex.cpp').relative_to(ROOT))]:
        raise ValueError('C++ source binding changed')
    binary=HERE.parent/'ibex/binaries'/run['binary_sha256']
    if sha(binary)!=run['binary_sha256']:raise ValueError('Proposed-tree executable changed')
    domain=rays.domain(96)
    if tuple(tuple(rational(v) for v in p) for p in meta['exact_auxiliary_domain'])!=domain:
        raise ValueError('Exact auxiliary domain changed')
    root=tuple((outward(a,False),outward(b,True)) for a,b in domain)
    lines=input_path.read_text().splitlines()
    if len(lines)!=9 or lines[0]!='FIRST_FACE_RAYS_V1':raise ValueError('Malformed proposed root')
    parsed=tuple(tuple(F(float.fromhex(v)) for v in line.split()) for line in lines[1:8])
    if parsed!=root:raise ValueError('Input root is not the canonical outward domain')
    if tuple(tuple(finite(v) for v in p) for p in meta['outward_binary_root'])!=root:
        raise ValueError('Metadata root changed')
    S,C=rays.face_bounds(96);s,c=map(float.fromhex,lines[8].split())
    if (F(s),F(c))!=(outward(S,True),outward(C,False)) or (s,c)!=(meta['face_s_upper'],meta['face_c_lower']):
        raise ValueError('Native face constants changed')
    result=run['result']
    if (result['status']!='COMPLETE_FIRST_FACE_IBEX_COVER' or result['frontier']!=[] or
        result['only_first_partial_proved'] is not True or result['global_recovery_proved'] is not False):
        raise ValueError('The proposed tree is not a complete first-face-only cover')
    if tuple(tuple(finite(v) for v in p) for p in result['root'])!=root:raise ValueError('Run root changed')
    return dict(record_binding=digest(record),record_sha256=sha(RECORD),source_hashes=sources,
        artifact_hashes=files,foundation_binding=digest(foundation),original_exact_domain=domain,
        outward_binary_domain=root,proposer_binary_sha256=run['binary_sha256']),result


def leaf_batches(root,result,batch_size=1024):
    pending={'':root};counts=dict(split=0,positive_derivative=0,nonphysical=0)
    batch=[];leaves=0;visited=0
    with (ART/'weighted_60s.jsonl').open('r') as stream:
        for line in stream:
            if not line.endswith('\n'):raise ValueError('Truncated proposed tree')
            row=json.loads(line);path=row['path'];kind=row['kind'];visited+=1
            if not isinstance(path,str) or any(ch not in '01' for ch in path) or path not in pending:
                raise ValueError('Repeated, missing or malformed tree parent')
            cell=pending.pop(path)
            if kind=='split':
                if set(row)!={'path','kind','dimension','midpoint'}:raise ValueError('Malformed split')
                j=row['dimension'];mid=finite(row['midpoint'])
                if type(j) is not int or not 0<=j<7 or not cell[j][0]<mid<cell[j][1]:
                    raise ValueError('Split does not retain both closed children')
                a,b=list(cell),list(cell);a[j]=(cell[j][0],mid);b[j]=(mid,cell[j][1])
                pending[path+'0']=tuple(a);pending[path+'1']=tuple(b)
            elif kind in ('positive_derivative','nonphysical'):
                fields={'path','kind','scaled_derivative_lower'} if kind=='positive_derivative' else {'path','kind'}
                if set(row)!=fields:raise ValueError('Malformed terminal proposal')
                if kind=='positive_derivative' and finite(row['scaled_derivative_lower'])<=0:
                    raise ValueError('Proposed positive leaf has no positive bound')
                batch.append((leaves,path,kind,cell));leaves+=1
                if len(batch)==batch_size:yield batch;batch=[]
            else:raise ValueError('Unresolved or unknown terminal proposal')
            counts[kind]+=1
    if pending:raise ValueError('Proposed partition dropped unresolved cells')
    if (visited,counts['split'],counts['positive_derivative'],counts['nonphysical'])!=(
        result['visited'],result['split'],result['positive'],result['nonphysical']):
        raise ValueError('Proposed cover counters disagree')
    if leaves!=counts['split']+1:raise ValueError('Incomplete binary partition')
    if batch:yield batch


def replay_batch(batch):
    counts=dict(positive_derivative=0,nonphysical=0);precisions={96:0,128:0,192:0}
    transitions={};failures=[];minimum=None;hasher=hashlib.sha256()
    for index,path,claimed,cell in batch:
        for bits in (96,128,192):
            bound=rays.enclosure(cell,bits)
            if bound['kind']=='nonphysical' or (bound['kind']=='positive_derivative' and bound['scaled_derivative_lower']>0):break
        else:
            failures.append(dict(index=index,path=path,claimed=claimed,last_bound=plain(bound)))
        actual=bound['kind'];precisions[bits]+=1
        if actual in counts:counts[actual]+=1
        transition=claimed+'->'+actual;transitions[transition]=transitions.get(transition,0)+1
        lower=bound.get('scaled_derivative_lower')
        if actual=='positive_derivative':minimum=lower if minimum is None else min(minimum,lower)
        payload=[index,path,claimed,actual,bits,plain(bound)]
        hasher.update((json.dumps(payload,sort_keys=True,separators=(',',':'))+'\n').encode())
    return dict(first_leaf=batch[0][0],last_leaf=batch[-1][0],count=len(batch),exact_counts=counts,
        precision_counts={str(k):v for k,v in precisions.items()},classification_transitions=transitions,
        minimum_positive_lower=None if minimum is None else str(minimum),
        exact_result_stream_sha256=hasher.hexdigest(),failures=failures)


def derive(record,*,workers=2):
    basis,result=bindings(record);key=digest(basis)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    chunks=[];started=time.perf_counter();last=started;queued=deque()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in leaf_batches(basis['outward_binary_domain'],result):
            queued.append(pool.submit(replay_batch,batch))
            if len(queued)>=2*workers:
                chunks.append(queued.popleft().result())
                if time.perf_counter()-last>=20:
                    print(json.dumps(dict(exact_leaves_replayed=sum(c['count'] for c in chunks),
                        seconds=time.perf_counter()-started)),flush=True);last=time.perf_counter()
        while queued:chunks.append(queued.popleft().result())
    if digest(bindings(record)[0])!=key:raise ValueError('Input or source changed during full replay')
    expected=result['positive']+result['nonphysical'];offset=0
    for chunk in chunks:
        if chunk['first_leaf']!=offset or chunk['last_leaf']!=offset+chunk['count']-1:
            raise ValueError('Exact worker batches omit or duplicate terminal leaves')
        offset+=chunk['count']
    if offset!=expected or any(c['failures'] for c in chunks):
        failure=dict(status='EXACT_REPLAY_INCOMPLETE',basis=plain(basis),chunks=chunks)
        (HERE/'first_face_exact_replay_failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        raise ValueError('At least one proposed leaf did not close in exact arithmetic')
    totals={k:sum(c['exact_counts'][k] for c in chunks) for k in ('positive_derivative','nonphysical')}
    if sum(totals.values())!=offset:raise ValueError('Unclosed exact terminal classification')
    precision={k:sum(c['precision_counts'][k] for c in chunks) for k in ('96','128','192')}
    transitions={}
    for c in chunks:
        for k,v in c['classification_transitions'].items():transitions[k]=transitions.get(k,0)+v
    minima=[F(c['minimum_positive_lower']) for c in chunks if c['minimum_positive_lower'] is not None]
    proof=dict(schema='exact_first_face_actual_X_order_replay.v1',status='COMPLETE_EXACT_FIRST_FACE_PROOF',
        **basis,tree_rows=result['visited'],closed_splits=result['split'],terminal_leaves=offset,
        complete=True,pending_cells=0,face_index=0,leaf_count=offset,exact_counts=totals,precision_counts=precision,
        classification_transitions=transitions,minimum_positive_lower=str(min(minima)),chunks=chunks,
        exact_arithmetic_replayed=True,first_face_comparison_partial_proved=True,
        all_three_partials_proved=False,unrestricted_native_monotonicity_proved=False,
        scope='First face only, on comparable compatible actual X-record traces and their ordered physical paths',
        proposer_bounds_used_as_proofs=False,candidate_read=False,truth_read=False,global_recovery_proved=False)
    proof=plain(proof);_VERIFIED[key]=deepcopy(proof)
    return deepcopy(proof)


def verify(record,certificate,*,workers=2):
    try:return digest(derive(record,workers=workers))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def main():
    record=json.loads(RECORD.read_text());started=time.perf_counter();proof=derive(record)
    path=HERE/'first_face_exact_certificate.json';path.write_text(json.dumps(proof,indent=2)+'\n')
    if not verify(record,json.loads(path.read_text())):raise ValueError('Serialized exact proof failed')
    rejected=[]
    for kind in ('completion','drop_chunk','lower','scope','source'):
        bad=deepcopy(proof)
        if kind=='completion':bad['pending_cells']=1
        elif kind=='drop_chunk':bad['chunks'].pop()
        elif kind=='lower':bad['minimum_positive_lower']='1000'
        elif kind=='scope':bad['all_three_partials_proved']=True
        else:bad['source_hashes']['fake']='0'*64
        if verify(record,bad):raise ValueError('Tampered exact proof accepted')
        rejected.append(kind)
    # A caller-owned returned dictionary must not mutate the established cache.
    returned=derive(record);returned['chunks'].clear()
    if not verify(record,proof):raise ValueError('Returned data mutated exact replay cache')
    controls=dict(status='pass',certificate_sha256=sha(path),terminal_leaves=proof['terminal_leaves'],
        exact_counts=proof['exact_counts'],precision_counts=proof['precision_counts'],
        classification_transitions=proof['classification_transitions'],
        complete_tree_and_every_leaf_replayed=True,serialized_replay_passed=True,
        tampering_rejected=rejected,cache_mutation_control_passed=True,
        wall_seconds=time.perf_counter()-started,python=platform.python_version(),
        independent_arithmetic='Exact Fraction/directed dyadic Python,96 bits with128/192 fallback',
        first_face_only=True,global_recovery_proved=False)
    (HERE/'first_face_exact_controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps(controls),flush=True)


if __name__=='__main__':main()
