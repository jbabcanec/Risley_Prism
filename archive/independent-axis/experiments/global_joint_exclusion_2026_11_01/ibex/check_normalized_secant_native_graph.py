"""Exact cleared-denominator identity and bounded matched probe preparation."""
from pathlib import Path
from fractions import Fraction as F
import json,math
import normalized_secant_native_graph as graph
P=graph.base.P;HERE=graph.HERE;ROOT=graph.ROOT

def identity():
    variables=[P.variable(j) for j in range(23)]
    source,T0,g1,gap,d=variables[:5];parts=[]
    for at in (5,14):
        A1,A2,A3,g2,g3,T1,T2,T3,unused=variables[at:at+9]
        p0=source+6*T0;p1=A1*(p0+3*g1)+gap*T1
        p2=A2*(p1+3*g2)+gap*T2;out=A3*(p2+3*g3)+d*T3
        a=A1*A2*A3;h=3*A2*A3*g2+3*A3*g3;b=A2*A3*T1+A3*T2
        parts.append((out,a,h,b,T3))
    out,a,h,b,t=parts[0];out2,a2,h2,b2,t2=parts[1]
    residual=a2*out-a*out2-(a2*h-a*h2+gap*(a2*b-a*b2)+d*(a2*t-a*t2))
    if residual.terms:raise ArithmeticError('Source elimination polynomial failed')
    return dict(cleared_denominator_polynomial=residual.export(),common_source_beam_and_first_glass_cancel_exactly=True)

def volume(cell):return math.prod((F(b)-F(a) for a,b in cell['box']),start=F(1))

def main():
    path=HERE/'normalized_secant/graph_12_matched.tsv'
    if not graph.verify(path):raise ValueError('Canonical comparison graph failed')
    old=HERE/'normalized_temporal/graph_12_matched.tsv'
    if path.read_text().splitlines()[:20]!=old.read_text().splitlines()[:20]:raise ValueError('Native priors or target changed')
    meta=json.loads(path.with_suffix('.json').read_text())
    if len(meta['secant_pairs'])!=69:raise ValueError('Comparison row count changed')
    rows=sorted(json.loads((HERE/'normalized_temporal/tree_quarter3/cover55.json').read_text())['result']['frontier'],key=lambda c:(-volume(c),c['id']))[:256]
    next_id=max(c['id'] for c in rows)+1
    request='RISLEY_IBEX_FRONTIER_V1 '+str(next_id)+' '+str(len(rows))+'\n'+''.join(str(c['id'])+' '+' '.join(float(v).hex() for p in c['box'] for v in p)+'\n' for c in rows)
    directory=HERE/'normalized_secant';(directory/'matched_frontier.tsv').write_text(request,encoding='utf8',newline='\n')
    control=dict(status='EXACT_ALGEBRA_AND_CANONICAL_CONTROL_PASS',identity=identity(),source_sha256=graph.sha(Path(__file__)),
        graph_sha256=graph.sha(path),compiler_sha256=graph.sha(Path(graph.__file__)),original18_header_identical=True,
        comparison_rows=len(meta['secant_pairs']),pairs_only_on_positive_gain_ports=True,matched_frontier_cells=len(rows),
        selection_rule='largest exact geometric volume, then identifier; independent of candidate or truth',
        parent_tree_sha256=graph.sha(HERE/'normalized_temporal/tree_quarter3/cover55.json'),request_sha256=graph.sha(directory/'matched_frontier.tsv'),
        native_frontier_proof_status='structurally complete; same-binary arithmetic replay in progress',
        global_recovery_proved=False)
    (directory/'controls.json').write_text(json.dumps(control,indent=2)+'\n');print(json.dumps(control),flush=True)

if __name__=='__main__':main()
