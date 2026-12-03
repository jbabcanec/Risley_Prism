"""Complete-only v6 inverse-ray-contracted replay of an output-strip first-face upper partition.

The binary interval search proposes a closed partition and scalar multipliers.
Every terminal cell is rechecked with exact Fraction/directed dyadic arithmetic.
The scope is every physical scalar native-prior state with |output|<=R.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import argparse,hashlib,json,math,sys,time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for path in (ROOT,HERE.parent/'spectral',HERE.parent/'algebra'):sys.path.insert(0,str(path))
import first_face_output_upper_v6 as kernel
from native_direction_caps import digest,plain
RECORD=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
_VERIFIED={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def q(value):
    if isinstance(value,dict) and set(value)=={'numerator','denominator'}:return F(value['numerator'],value['denominator'])
    return F(value)
def decode(value):
    if isinstance(value,dict):
        if set(value)=={'numerator','denominator'}:return F(value['numerator'],value['denominator'])
        return {key:decode(v) for key,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value
def finite(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('Finite stored binary number required')
    return F(value)
def outward(value,upper):
    value=F(value);v=float(value)
    if (F(v)<value if upper else F(v)>value):v=math.nextafter(v,math.inf if upper else -math.inf)
    return F(v)


def bindings(record,directory):
    directory=Path(directory).resolve()
    if directory.parent!=HERE or not directory.name.startswith('first_face_upper'):raise ValueError('Expected isolated first-face proposal directory')
    run_path=directory/'cover60.json';log_path=run_path.with_suffix('.jsonl')
    input_path=directory/'input.tsv';meta_path=directory/'input.json'
    run=json.loads(run_path.read_text());meta=decode(json.loads(meta_path.read_text()));foundation=kernel.foundations(record)
    if digest(record)!=digest(json.loads(RECORD.read_text())):raise ValueError('Different frozen record')
    if digest(foundation)!=digest(meta['foundations']):raise ValueError('Changed output-strip foundation')
    if meta['original_record_sha256']!=sha(RECORD) or meta['input_sha256']!=sha(input_path):raise ValueError('Changed record/input')
    for field,path in (('input_sha256',input_path),('input_metadata_sha256',meta_path),('log_sha256',log_path)):
        if run[field]!=sha(path):raise ValueError('Changed proposal artifact: '+field)
    sources=dict(foundation['source_hashes']);sources.update(meta['source_hashes']);sources[str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    for path,value in sources.items():
        if sha(ROOT/path)!=value:raise ValueError('Changed derivative source: '+path)
    binary=HERE/'binaries'/run['binary_sha256'];archive_source=binary.with_suffix('.cpp')
    if sha(binary)!=run['binary_sha256'] or sha(archive_source)!=run['source_sha256']:raise ValueError('Changed archived proposal executable/source')
    cpp=[value for path,value in meta['source_hashes'].items() if path.endswith('.cpp')]
    if cpp!=[run['source_sha256']]:raise ValueError('Input was bound to a different C++ source')
    cap=q(meta['derivative_cap'])
    if cap<=0 or meta['derivative_coordinate']!='first projected face sine':raise ValueError('Invalid target cap/coordinate')
    domain=kernel.rays.domain(96);root=tuple((outward(a,False),outward(b,True)) for a,b in domain)
    if tuple(tuple(q(v) for v in pair) for pair in meta['exact_auxiliary_domain'])!=domain:raise ValueError('Changed exact auxiliary domain')
    if tuple(tuple(finite(v) for v in pair) for pair in meta['outward_binary_root'])!=root:raise ValueError('Changed outward domain')
    lines=input_path.read_text().splitlines()
    if len(lines)!=9 or lines[0]!='FIRST_FACE_UPPER_V6':raise ValueError('Invalid root file')
    parsed=tuple(tuple(F(float.fromhex(v)) for v in line.split()) for line in lines[1:8])
    if parsed!=root:raise ValueError('Input does not cover the exact domain')
    S,C=kernel.rays.face_bounds(96);radius=foundation['output_radius']
    constants=tuple(F(float.fromhex(v)) for v in lines[8].split())
    if constants!=(outward(S,True),outward(C,False),outward(radius,True)):raise ValueError('Noncanonical optical constants')
    if constants!=tuple(finite(meta[key]) for key in ('face_s_upper','face_c_lower','output_radius_upper')):raise ValueError('Changed metadata constants')
    result=run['result']
    if result['status']!='COMPLETE_FIRST_FACE_UPPER_IBEX_COVER' or result['frontier']:
        raise ValueError('Pending first-face regions: no complete upper theorem')
    if tuple(tuple(finite(v) for v in pair) for pair in result['root'])!=root:raise ValueError('Changed proposed root')
    files={str(path.relative_to(ROOT)):sha(path) for path in (run_path,log_path,input_path,meta_path,binary,archive_source)}
    return dict(record_binding=digest(record),record_sha256=sha(RECORD),source_hashes=sources,
        artifact_hashes=files,proposal_directory=str(directory.relative_to(ROOT)),
        foundation_binding=digest(foundation),original_prior=foundation['original_prior'],
        original_exact_domain=domain,outward_binary_domain=root,uniform_partial_upper=cap,
        output_strip_abs_upper=radius,derivative_coordinate='projected_face_sine',
        proposer_binary_sha256=run['binary_sha256']),result,log_path


def batches(root,result,path,cap,size=512):
    pending={'':root};counts=dict(split=0,proved_upper=0,nonphysical=0,output_infeasible=0)
    batch=[];leaves=0;visited=0
    with path.open() as stream:
        for line in stream:
            if not line.endswith('\n'):raise ValueError('Truncated partition log')
            row=json.loads(line);key=row['path'];kind=row['kind'];visited+=1
            if not isinstance(key,str) or any(ch not in '01' for ch in key) or key not in pending:raise ValueError('Invalid/repeated/missing partition parent')
            box=pending.pop(key)
            if kind=='split':
                if set(row)!={'path','kind','dimension','midpoint'}:raise ValueError('Malformed split')
                j=row['dimension'];mid=finite(row['midpoint'])
                if type(j) is not int or not 0<=j<7 or not box[j][0]<mid<box[j][1]:raise ValueError('Invalid closed split')
                a,b=list(box),list(box);a[j]=(box[j][0],mid);b[j]=(mid,box[j][1]);pending[key+'0']=tuple(a);pending[key+'1']=tuple(b)
            elif kind in ('proved_upper','nonphysical','output_infeasible'):
                expected={'path','kind','derivative_upper','lambda'} if kind=='proved_upper' else {'path','kind'}
                if set(row)!=expected:raise ValueError('Malformed terminal proposal')
                proposal=finite(row['lambda']) if kind=='proved_upper' else F(0)
                if kind=='proved_upper' and finite(row['derivative_upper'])>cap:raise ValueError('Unclosed proposed upper leaf')
                batch.append((leaves,key,kind,box,proposal));leaves+=1
                if len(batch)==size:yield batch;batch=[]
            else:raise ValueError('Unresolved terminal leaf')
            counts[kind]+=1
    if pending:raise ValueError('Unresolved partition cells were omitted')
    if (visited,counts['split'],counts['proved_upper'],counts['nonphysical'],counts['output_infeasible'])!=(
        result['visited'],result['split'],result['bounded'],result['nonphysical'],result['output_infeasible']):raise ValueError('Changed partition counters')
    if leaves!=counts['split']+1:raise ValueError('Incomplete binary partition')
    if batch:yield batch


def replay_batch(batch,radius,cap):
    counts=dict(proved_upper=0,nonphysical=0,output_infeasible=0);precisions={96:0,128:0,192:0}
    transitions={};failed=[];maximum=None;hasher=hashlib.sha256()
    for index,path,claimed,box,proposal in batch:
        for bits in (96,128,192):
            bound=kernel.enclosure(box,radius,bits,cap,proposal_lambdas=(proposal,))
            if bound['kind'] in counts:break
        else:failed.append(dict(index=index,path=path,bound=plain(bound)))
        actual=bound['kind'];precisions[bits]+=1
        if actual in counts:counts[actual]+=1
        key=claimed+'->'+actual;transitions[key]=transitions.get(key,0)+1
        if actual=='proved_upper':maximum=bound['derivative_upper'] if maximum is None else max(maximum,bound['derivative_upper'])
        hasher.update((json.dumps(plain([index,path,claimed,actual,bits,bound]),sort_keys=True,separators=(',',':'))+'\n').encode())
    return dict(first_leaf=batch[0][0],last_leaf=batch[-1][0],count=len(batch),exact_counts=counts,
        precision_counts={str(k):v for k,v in precisions.items()},classification_transitions=transitions,
        maximum_proved_upper=None if maximum is None else str(maximum),failures=failed,
        exact_result_stream_sha256=hasher.hexdigest())


def derive(record,directory=None,*,workers=2):
    directory=HERE/'first_face_upper_v6' if directory is None else Path(directory)
    basis,result,path=bindings(record,directory);key=digest(basis)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    chunks=[];queue=deque();start=time.perf_counter();last=start
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in batches(basis['outward_binary_domain'],result,path,basis['uniform_partial_upper']):
            queue.append(pool.submit(replay_batch,batch,basis['output_strip_abs_upper'],basis['uniform_partial_upper']))
            if len(queue)>=2*workers:
                chunks.append(queue.popleft().result())
                if time.perf_counter()-last>=20:
                    print(json.dumps(dict(exact_upper_leaves=sum(c['count'] for c in chunks),seconds=time.perf_counter()-start)),flush=True);last=time.perf_counter()
        while queue:chunks.append(queue.popleft().result())
    if digest(bindings(record,directory)[0])!=key:raise ValueError('Changed source/artifact during exact replay')
    total=0
    for chunk in chunks:
        if chunk['first_leaf']!=total or chunk['last_leaf']!=total+chunk['count']-1:raise ValueError('Missing or duplicated exact leaves')
        total+=chunk['count']
    if total!=result['bounded']+result['nonphysical']+result['output_infeasible'] or any(c['failures'] for c in chunks):
        (directory/'exact_replay_failure.json').write_text(json.dumps(plain(dict(basis=basis,chunks=chunks)),indent=2)+'\n')
        raise ValueError('At least one terminal leaf remains unresolved in exact arithmetic')
    totals={k:sum(c['exact_counts'][k] for c in chunks) for k in ('proved_upper','nonphysical','output_infeasible')}
    if sum(totals.values())!=total:raise ValueError('Unclosed exact classifications')
    maxima=[F(c['maximum_proved_upper']) for c in chunks if c['maximum_proved_upper'] is not None]
    proof=dict(schema='exact_first_face_output_strip_upper.v5',status='COMPLETE_POINTWISE_PARTIAL_UPPER',**basis,
        face_index=0,complete=True,pending_cells=0,tree_rows=result['visited'],closed_splits=result['split'],
        terminal_leaves=total,exact_counts=totals,precision_counts={k:sum(c['precision_counts'][k] for c in chunks) for k in ('96','128','192')},
        largest_leaf_upper=max(maxima,default=None),chunks=chunks,uniform_partial_bound_proved=True,
        every_terminal_leaf_arithmetic_replayed=True,all_physical_scalar_states_in_output_strip=True,
        partial_nonnegativity_proved_here=False,only_actual_record_points_claimed=False,
        scope='Every physical scalar state on the original native prior with abs(output)<=R',
        proposer_bounds_used_as_proofs=False,candidate_read=False,truth_read=False,global_recovery_proved=False)
    proof=plain(proof);_VERIFIED[key]=deepcopy(proof);return deepcopy(proof)


def verify(record,certificate,*,workers=2):
    try:
        if certificate['complete'] is not True or certificate['pending_cells']!=0 or certificate['face_index']!=0:return False
        rebuilt=derive(record,ROOT/certificate['proposal_directory'],workers=workers)
        return digest(rebuilt)==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,default=HERE/'first_face_upper_v6');parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    record=json.loads(RECORD.read_text());started=time.perf_counter();proof=derive(record,args.directory,workers=args.workers)
    output=args.directory/'certificate.json'
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(proof,indent=2)+'\n');assert verify(record,json.loads(output.read_text()),workers=args.workers)
    rejected=[]
    for name in ('completion','cap','scope','source','drop_chunk','coordinate'):
        bad=deepcopy(proof)
        if name=='completion':bad['pending_cells']=1
        elif name=='cap':bad['uniform_partial_upper']='1'
        elif name=='scope':bad['all_physical_scalar_states_in_output_strip']=False
        elif name=='source':bad['source_hashes']['fake']='0'*64
        elif name=='drop_chunk':bad['chunks'].pop()
        else:bad['derivative_coordinate']='projected_face_angle'
        assert not verify(record,bad,workers=args.workers);rejected.append(name)
    changed=derive(record,args.directory,workers=args.workers);changed['chunks'].clear();assert verify(record,proof,workers=args.workers)
    controls=dict(status='PASS',certificate_sha256=sha(output),source_sha256=sha(__file__),terminal_leaves=proof['terminal_leaves'],
        exact_counts=proof['exact_counts'],precision_counts=proof['precision_counts'],tampering_rejected=rejected,
        serialized_replay=True,cache_mutation_rejected=True,seconds=time.perf_counter()-started,global_recovery_proved=False)
    (args.directory/'controls.json').write_text(json.dumps(controls,indent=2)+'\n');print(json.dumps(controls),flush=True)
