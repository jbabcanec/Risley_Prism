"""Label-scoped joint zero-face constraints, with eighteen native unknowns.

F0_axis=source+(6+2*gap+screen)*tan(beam)
        +3*sum_i sin(beam)/sqrt(n_i^2-sin(beam)^2).

Completed zero-face order witnesses imply L<=F0<=U on each ORIGINAL closed
speed/phase/wedge-sign label. These are joint constraints on unknown native
hardware, not separate beam bounds. A conditional graph may be used only for
the explicit labels in its metadata; its original native header is unchanged.
All unselected labels remain retained. This exporter never claims exclusion.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import argparse,hashlib,json,sys,time

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parents[2]),str(HERE),str(HERE.parent/'algebra')]
# Load the installed host numerical stack before historical exporters expose
# the separate Linux dependency directory used by their archived executables.
import risley_lattice.validated_arithmetic
import normalized_temporal_native_graph as optical
import probe_signed_later_native_lp as cohort
import zero_face_full_beam_bounds as beam
from check_sampled_sign_cones import encode,decode
from linear_dual import digest
import numpy as np

ROOT=optical.ROOT;OUT=HERE/'joint_current_native_v3'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def context():
    import completed_native17_closure as completed
    native_key,proof,selection,bindings=cohort.context()
    ctx=completed.current();bindings=dict(bindings)
    selected=cohort.build_selection()
    from linear_dual import digest
    if digest(decode(json.loads((cohort.D/'selection.json').read_text())))!=digest(selected):raise ValueError('Current LP selection changed')
    bindings[str((cohort.D/'selection.json').relative_to(ROOT))]=sha(cohort.D/'selection.json')
    for p in (Path(__file__),Path(optical.__file__),Path(beam.__file__),Path(cohort.__file__)):
        bindings[str(p.relative_to(ROOT))]=sha(p)
    ctx['bindings']=bindings;ctx['cohort']=selected
    return digest(bindings),ctx


def label_bounds(record,arrays,cells):
    keys=arrays['key'];phases=arrays['phase'];codes=keys*np.uint64(512)+phases
    if np.any(codes[1:]<=codes[:-1]):raise ValueError('Unordered completed zero-face labels')
    eta=F(record['eta']);result=[]
    for cell in cells:
        key,phase=cell['native_key'],cell['phase'];code=key*512+phase
        if type(key) is not int or type(phase) is not int or not 0<=phase<512:raise ValueError('Invalid exact native label')
        at=int(np.searchsorted(codes,np.uint64(code)))
        if at==len(codes) or int(codes[at])!=code:raise ValueError('Native label absent from completed zero-face cover')
        bounds=[];samples=[]
        for axis in (0,1):
            lo=int(arrays['lower_sample'][at,axis]);hi=int(arrays['upper_sample'][at,axis])
            if not -1<=lo<len(record['positions']) or not -1<=hi<len(record['positions']):raise ValueError('Invalid zero-face witness index')
            lower=None if lo<0 else F(record['positions'][lo][axis])-eta
            upper=None if hi<0 else F(record['positions'][hi][axis])+eta
            if lower is not None and upper is not None and lower>upper:raise ValueError('Inconsistent witnesses need separately certified exclusion')
            bounds.append((lower,upper));samples.append((lo,hi))
        result.append(dict(id=cell['id'],native_key=key,phase=phase,zero_face_bounds=tuple(bounds),witness_samples=tuple(samples)))
    return result

def append_zero_face(query,bounds):
    """Append exact F0 expressions. Bounds are externally certified label data."""
    if len(bounds)!=2 or any(len(v)!=2 for v in bounds):raise ValueError('Two output-axis intervals required')
    query=deepcopy(query);g=optical.original.DAG()
    g.rows=deepcopy(query['definitions'])
    g.cache={(r['op'],tuple(r['children'])):r['name'] for r in g.rows}
    g.known_bounds={r['name']:dict(lower=F(r['lower']),upper=F(r['upper']),label='retained_original_optical_enclosure') for r in query['node_enclosures']}
    native=optical.NATIVE_NAMES;bindings=[]
    for axis in (0,1):
        angle=g.mul(native[14+axis],'degree_aux')
        x=g.bound(g.op('sin',angle),-F(17,40),F(17,40),'original_native_beam_sine')
        v=g.bound(g.positive_root(g.sub('1',g.square(x)),'zero_reference_vertical'),F(9,10),1,'original_native_beam_forward')
        tangent=g.bound(g.div(x,v),-F(1,2),F(1,2),'original_native_beam_tangent')
        glasses=[]
        for j in range(3):
            # nlo^2-(17/40)^2>1 on the original binary64 index prior.
            nlo,nhi=query['foundations']['prior'][9+j]
            if nlo*nlo-F(17,40)**2<=1 or nhi>=F(1801,1000):raise ValueError('Changed zero-reference glass prior')
            B=g.bound(g.positive_root(g.sub(g.square(native[9+j]),g.square(x)),'zero_reference_glass'),1,F(1801,1000),'positive_zero_reference_entry')
            glasses.append(g.div(x,B))
        length=g.add('6',g.mul('2','gap'),'d_W')
        F0=g.add(native[16+axis],g.mul(length,tangent),g.mul('3',g.add(*glasses)))
        # |F0|<=5+236/2+9*(17/40)<128 over every original native point.
        lo,hi=bounds[axis]
        lo=F(-128) if lo is None else max(F(-128),F(lo))
        hi=F(128) if hi is None else min(F(128),F(hi))
        if lo>hi:raise ValueError('Empty F0 interval needs explicit exclusion handling')
        g.bound(F0,lo,hi,'completed_label_scoped_zero_face_order')
        bindings.append(dict(axis=axis,beam_sine=x,beam_vertical=v,beam_tangent=tangent,glass_slopes=tuple(glasses),
            total_air_length=length,zero_face_output=F0,necessary_bound=(lo,hi)))
    query['definitions']=g.rows
    query['node_enclosures']=optical.original.node_enclosures(g,query['foundations']['prior'],query['pi_enclosure'],query['degree_enclosure'])
    query['zero_face_bindings']=bindings
    return query

def grouped(cells,rows):
    groups={}
    for cell,row in zip(cells,rows):
        if (cell['id'],cell['native_key'],cell['phase'])!=(row['id'],row['native_key'],row['phase']):raise ValueError('Label order mismatch')
        groups.setdefault(row['zero_face_bounds'],[]).append((cell,row))
    return list(groups.items())

def build():
    key,ctx=context();cells=ctx['cohort']['cells'];rows=label_bounds(ctx['record'],ctx['arrays'],cells)
    candidate_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
    candidate=json.loads(candidate_path.read_text())['result']['parameters']
    metadata=json.loads(cohort.GRAPH.with_suffix('.json').read_text())
    base=optical.build(ctx['record'],candidate,metadata['indices'])
    if optical.render(base).encode()!=cohort.GRAPH.read_bytes():raise ValueError('Frozen full-record graph failed canonical reconstruction')
    artifacts=[]
    for number,(bounds,items) in enumerate(grouped(cells,rows),1):
        query=append_zero_face(base,bounds)
        if len(items)!=1:raise ValueError('Joint signed graph needs one full native label per graph')
        import signed_native_joint_rows_v2 as signed_rows
        cell=items[0][0];row_proof=signed_rows.build([(cell['native_key'],cell['phase'])],16)
        g=optical.original.DAG();g.rows=deepcopy(query['definitions'])
        g.cache={(r['op'],tuple(r['children'])):r['name'] for r in g.rows}
        g.known_bounds={r['name']:dict(lower=F(r['lower']),upper=F(r['upper']),label='retained_proved_enclosure') for r in query['node_enclosures']}
        signed_bindings=signed_rows.append_to_dag(g,row_proof['labels'][0])
        query['definitions']=g.rows
        query['node_enclosures']=optical.original.node_enclosures(g,query['foundations']['prior'],query['pi_enclosure'],query['degree_enclosure'])
        text=optical.render(query)
        subset=[c for c,r in items];witness=[r for c,r in items]
        request='RISLEY_IBEX_REPLAY_V1 '+str(len(items))+'\n'+''.join(str(c['id'])+' 1 '+' '.join(float(v).hex() for p in c['box'] for v in p)+'\n' for c in subset)
        info=dict(schema='label_scoped_joint_zero_and_signed_native_graph.v3',group=number,
            graph_sha256=hashlib.sha256(text.encode()).hexdigest(),base_graph_sha256=cohort.GRAPH_SHA,
            dependency_binding=key,source_and_artifact_hashes=ctx['bindings'],cohort_binding=digest(ctx['cohort']),
            labels=subset,zero_face_witnesses=witness,zero_face_bindings=query['zero_face_bindings'],
            signed_row_proof=signed_rows.plain(row_proof),signed_row_bindings=signed_bindings,
            indices=metadata['indices'],native_unknowns=18,native_headers_equal_original_graph=True,
            conditional_graph_valid_only_on_listed_original_labels=True,
            exact_pointwise_zero_face_hardware_identity=True,unselected_labels_retained=True,
            candidate_only_in_unchanged_target_header=True,generating_truth_read=False,global_recovery_proved=False)
        artifacts.append(dict(group=number,graph=text,metadata=info,requests=request))
    after,_=context()
    if after!=key:raise ValueError('Joint-zero prerequisites changed during graph construction')
    return artifacts,ctx['cohort']

def verify(directory):
    directory=Path(directory)
    try:
        rebuilt,selection=build()
        if digest(decode(json.loads((directory/'selection.json').read_text())))!=digest(selection):return False
        for item in rebuilt:
            stem=directory/f"group{item['group']}"
            if stem.with_suffix('.tsv').read_bytes()!=item['graph'].encode():return False
            if digest(decode(json.loads(stem.with_suffix('.json').read_text())))!=digest(item['metadata']):return False
            if (directory/f"group{item['group']}_requests.tsv").read_bytes()!=item['requests'].encode():return False
        return len(list(directory.glob('group*.json')))==len(rebuilt)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=OUT);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    started=time.perf_counter();artifacts,selected=build();a.output.mkdir(parents=True)
    (a.output/'selection.json').write_text(json.dumps(selected,default=encode,indent=2)+'\n')
    for item in artifacts:
        stem=a.output/f"group{item['group']}"
        stem.with_suffix('.tsv').write_text(item['graph'],encoding='utf8',newline='\n')
        stem.with_suffix('.json').write_text(json.dumps(item['metadata'],default=encode,indent=2)+'\n')
        (a.output/f"group{item['group']}_requests.tsv").write_text(item['requests'],encoding='utf8',newline='\n')
    print(json.dumps(dict(status='CONDITIONAL_JOINT_ZERO_GRAPHS_EXPORTED',groups=len(artifacts),labels=len(selected['cells']),
        ids=[c['id'] for c in selected['cells']],seconds=time.perf_counter()-started,global_recovery_proved=False)),flush=True)
