"""Bind independently replayed actual-port optical caps to native DAG nodes."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'algebra'))
import terminal_exit_margin as terminal
import qualified_order_ports as qualified

def apply(query,record):
 binding=query['input_binding']
 if any(binding[k]!=record[k] for k in ('model','clock')) or F(*binding['eta'])!=F(record['eta']):raise ValueError('Actual-port record contract differs')
 expected=[[k,[[F(v).numerator,F(v).denominator] for v in record['positions'][k]]] for k in query['outputs']]
 if binding['observations']!=expected:raise ValueError('Actual-port observations differ')
 tp=HERE.parent/'algebra/terminal_exit_certificate.json';qp=HERE.parent/'algebra/qualified_order_ports_certificate.json'
 tc=json.loads(tp.read_text());qc=json.loads(qp.read_text())
 if not terminal.verify(record,tc) or not qualified.verify(record,qc):raise ValueError('Actual-port bound proof failed replay')
 rows={r['name']:r for r in query['definitions']};bounds={r['name']:r for r in query['node_enclosures']}
 guards={r['label']:r for r in query['guards'] if r['label']};by_expression={(r['op'],tuple(r['children'])):r['name'] for r in rows.values()}
 def limit(name,lo,hi):
  b=bounds[name];lo=max(F(*b['lower']),F(lo));hi=min(F(*b['upper']),F(hi))
  if lo>hi:raise ValueError('Actual-port cap contradicts graph bound')
  b['lower']=[lo.numerator,lo.denominator];b['upper']=[hi.numerator,hi.denominator]
 def optical(k,axis,j):
  label=f'axis{axis}:sample{k}:prism{j}';E=guards[label+':exit:positive_root']['left'];z=guards[label+':forward']['left']
  er=rows[E];rad=rows[er['children'][0]];square=rows[rad['children'][1]]
  if er['op']!='sqrt' or rad['op']!='-' or rad['children'][0]!='1' or square['op']!='*' or len(set(square['children']))!=1:
   raise ValueError('Normalized exit graph changed')
  A=square['children'][0];zr=rows[z]
  if zr['op']!='/':raise ValueError('Outgoing vertical normalization changed')
  numerator,norm=zr['children'];sumrow=rows[numerator]
  if sumrow['op']!='+' or len(sumrow['children'])!=2:raise ValueError('Outgoing vertical numerator changed')
  uA,qE=[rows[name] for name in sumrow['children']]
  if uA['op']!='*' or qE['op']!='*' or len(uA['children'])!=2 or len(qE['children'])!=2:
   raise ValueError('Outgoing projection products changed')
  u,A2=uA['children'];q,E2=qE['children']
  if A2!=A or E2!=E or norm!=guards[f'wedge{j}:normal:positive_root']['left'] or q!=guards[label+':effective_normal:positive_root']['left']:
   raise ValueError('Outgoing/root optical linkage changed')
  qA=by_expression[('*',(q,A))];uE=by_expression[('*',(u,E))]
  diff=by_expression[('-',(qA,uE))];x=by_expression[('/',(diff,norm))]
  return E,x,z
 terminal_bindings=[]
 for port in tc['ports']:
  k,axis=port['sample'],port['axis']
  if k not in query['outputs']:continue
  E,_,_=optical(k,axis,2);lower=F(port['normal_exit_root_lower']);limit(E,lower,1)
  terminal_bindings.append(dict(sample=k,axis=axis,third_normal_root=E,closed_lower=str(lower)))
 caps=tuple(map(F,qc['outgoing_abs_caps']));vertical=tuple(map(F,qc['outgoing_vertical_lowers']));roots=tuple(map(F,qc['normal_root_closed_lowers']))
 if (caps,vertical,roots)!=((F(4,5),F(24,25),F(15,16)),(F(3,5),F(7,25),F(7,20)),(F(0),F(1,6),F(2,5))):raise ValueError('Qualified port caps changed')
 qualified_bindings=[]
 for axis in qc['axis_qualifications']:
  for k in axis['qualified_samples']:
   if k not in query['outputs']:continue
   for j in range(3):
    E,x,z=optical(k,axis['axis'],j);limit(E,roots[j],1);limit(x,-caps[j],caps[j]);limit(z,vertical[j],1)
    qualified_bindings.append(dict(sample=k,axis=axis['axis'],prism=j,normal_root=E,horizontal=x,vertical=z,
     normal_floor=str(roots[j]),horizontal_cap=str(caps[j]),vertical_floor=str(vertical[j])))
 sources=dict(tc['source_hashes']);sources.update(qc['source_hashes']);sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 return dict(terminal_certificate_sha256=hashlib.sha256(tp.read_bytes()).hexdigest(),qualification_certificate_sha256=hashlib.sha256(qp.read_bytes()).hexdigest(),
  source_hashes=sources,actual_record_proofs_replayed=True,terminal_bindings=terminal_bindings,qualified_bindings=qualified_bindings,
  no_native_prior_header_changed=True,no_unqualified_comparison_cap_applied=True)
