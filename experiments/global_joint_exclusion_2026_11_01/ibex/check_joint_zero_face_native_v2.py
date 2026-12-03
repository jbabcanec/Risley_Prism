"""Exact F0 topology, arithmetic, label-scope and canonical graph controls."""
from pathlib import Path
from fractions import Fraction as F
from math import factorial
import hashlib,json,time
import joint_zero_face_native_v2 as joint
from risley_lattice.validated_arithmetic import DyadicContext
from check_sampled_sign_cones import decode

def read_graph(path):
    lines=path.read_text().splitlines();at=2
    headers=lines[at:at+18];at+=18
    assert lines[at].startswith('CONSTANTS ');count=int(lines[at].split()[1]);at+=1
    constants={}
    for line in lines[at:at+count]:
        tag,i,lo,hi=line.split();assert tag=='C'
        constants[int(i)]=(F(float.fromhex(lo)),F(float.fromhex(hi)))
    at+=count;assert lines[at].startswith('NODES ');nodes=int(lines[at].split()[1]);at+=1
    ops={}
    for line in lines[at:at+nodes]:
        p=line.split();assert p[0]=='N';i,n=int(p[1]),int(p[3]);assert len(p)==6+n
        ops[i]=(p[2],tuple(map(int,p[4:4+n])))
    return headers,constants,ops,18+count

def evaluate_output(constants,ops,identity,native,bits=192):
    I=DyadicContext(bits).interval;memo={i:I(v) for i,v in enumerate(native)}
    memo.update({i:I(*p) for i,p in constants.items()})
    def value(i):
        if i in memo:return memo[i]
        op,children=ops[i];a=[value(j) for j in children]
        if op=='+':r=sum(a,I(0))
        elif op=='*':
            r=I(1)
            for v in a:r*=v
        elif op=='-':r=a[0]-a[1]
        elif op=='/':r=a[0]/a[1]
        elif op=='sqrt':r=a[0].sqrt()
        elif op=='sin':
            x=a[0];maximum=max(abs(x.lower),abs(x.upper))
            assert maximum<F(1,2)
            r=I(0);power=x;square=x*x
            for j in range(17):
                r+=power*F((-1)**j,factorial(2*j+1));power*=square
            error=maximum**35/F(factorial(35));r+=I(-error,error)
        else:raise ValueError('Unexpected F0 ancestor operation: '+op)
        memo[i]=r;return r
    return value(identity)

def main():
    started=time.perf_counter();directory=joint.OUT
    # A complete fresh reconstruction also checks every current ancestor.
    assert joint.verify(directory)
    key,ctx=joint.context();selected=decode(json.loads((directory/'selection.json').read_text()))
    rebuilt=joint.label_bounds(ctx['record'],ctx['arrays'],selected['cells'])
    by_id={r['id']:r for r in rebuilt}
    prior=tuple(tuple(map(F,p)) for p in ctx['zero']['bridge']['original_prior'])
    base_headers=read_graph(joint.cohort.GRAPH)[0]
    direct_context=DyadicContext(256);I=direct_context.interval
    checked=0;node_bounds_checked=0
    for metadata_path in sorted(directory.glob('group*.json')):
        metadata=decode(json.loads(metadata_path.read_text()));graph=metadata_path.with_suffix('.tsv')
        headers,constants,ops,first=read_graph(graph);assert headers==base_headers
        assert metadata['conditional_graph_valid_only_on_listed_original_labels'] is True
        assert metadata['native_unknowns']==18 and metadata['global_recovery_proved'] is False
        for row,cell in zip(metadata['zero_face_witnesses'],metadata['labels']):
            assert row==by_id[cell['id']]
            exact=tuple(tuple(map(F,p)) for p in cell['exact_native_cell'])
            full=tuple(tuple(map(F,p)) for p in cell['full_original_native_cell'])
            assert all(a<=c<=d<=b for (a,b),(c,d) in zip(full,exact))
            assert tuple(joint.cohort.native.selection.outward(p) for p in exact)==tuple(tuple(p) for p in cell['box'])
            node_bounds_checked+=1
        for point in range(24):
            native=[(a+b)/2 for a,b in prior]
            for j in (9,10,11,12,13,16,17):native[j]=prior[j][(point+j)%2]
            for axis in (0,1):native[14+axis]=F(-25)+F(50*((point*7+axis*5)%24),23)
            for binding in metadata['zero_face_bindings']:
                axis=binding['axis'];identity=first+int(binding['zero_face_output'][1:])
                actual=evaluate_output(constants,ops,identity,native)
                sine,cosine=direct_context.sincos_turns(native[14+axis]/360)
                exact=I(native[16+axis])+(6+2*native[13]+native[12])*sine/cosine
                for j in (9,10,11):exact+=3*sine/(I(native[j]**2)-sine*sine).sqrt()
                assert actual.lower<=exact.lower<=exact.upper<=actual.upper
                checked+=1
    report=dict(status='PASS',fresh_full_canonical_and_ancestry_replay=True,
        independent_192bit_DAG_vs_256bit_point_formula_checks=checked,exact_native_label_scope_checks=node_bounds_checked,
        native_headers_unchanged=True,graph_runtime_not_executed_by_controls=True,original_native_unknowns=18,
        source_sha256=joint.sha(joint.__file__),controls_source_sha256=joint.sha(__file__),dependency_binding=key,
        graph_and_metadata_hashes={str(p.relative_to(joint.ROOT)):joint.sha(p) for p in sorted(directory.glob('group*'))},
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    out=directory/'controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
