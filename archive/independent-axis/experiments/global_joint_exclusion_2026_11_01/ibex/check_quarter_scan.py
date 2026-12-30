"""Small exact phase-quarter controls; no full frontier scan."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,resource,shutil,struct,subprocess,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
Q=1<<30
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
def parent_half(q):return (q&3)//2+2*(((q>>2)&3)//2)+4*(((q>>4)&3)//2)
def main():
 source=HERE/'directed_magnitude_quarter_scan.cpp';binary=HERE/'directed_magnitude_quarter_scan'
 command=['g++','-std=c++17','-O3','-Wall','-Wextra',str(source),'-o',str(binary)]
 p=subprocess.run(command,capture_output=True,text=True,timeout=45,preexec_fn=limits)
 if p.returncode:print(p.stderr);p.check_returncode()
 archived=HERE/'binaries'/sha(binary)
 build=dict(source_sha256=sha(source),binary_sha256=sha(binary),command=command,compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout)
 if not archived.exists():
  shutil.copy2(binary,archived);shutil.copy2(source,archived.with_suffix('.cpp'));archived.with_suffix('.json').write_text(json.dumps(build,indent=2))
 table_path=HERE.parent/'algebra/directed_magnitude_tables_8000/sin8000_i64le.bin'
 rows_path=HERE.parent/'algebra/directed_magnitude_tables/rows_i64le.bin'
 table=list(struct.iter_unpack('<qq',table_path.read_bytes()));rows=list(struct.iter_unpack('<qqqqq',rows_path.read_bytes()))
 parent_path=HERE/'global_magnitude/fine_tighter_full.remaining.bin'
 all_states=list(struct.iter_unpack('<QI',parent_path.read_bytes()))
 selection=dict(all_states[j*(len(all_states)-1)//31] for j in range(32))
 selection[0]=255;selection[8*1400**3-1]=128
 candidate_key=1965014618;selection[candidate_key]=dict(all_states)[candidate_key]
 states=sorted(selection.items());folder=HERE/'global_magnitude/quarter_controls';folder.mkdir(exist_ok=True)
 request=folder/'fine_states.bin';request.write_bytes(b''.join(struct.pack('<QI',*v) for v in states))
 def run(name,count):
  prefix=folder/name;cmd=[str(archived),str(request),str(table_path),str(rows_path),str(prefix),'10',str(count),'1024','512','512']
  result=subprocess.run(cmd,capture_output=True,text=True,timeout=20,preexec_fn=limits);result.check_returncode()
  return prefix,json.loads(result.stdout)
 expected={key:sum(1<<q for q in range(64) if mask&(1<<parent_half(q))) for key,mask in states}
 prefix,zero=run('zero',0);actual=list(struct.iter_unpack('<QQ',Path(str(prefix)+'.remaining.bin').read_bytes()))
 assert actual==list(expected.items()) and Path(str(prefix)+'.removed.bin').stat().st_size==0
 assert zero['input_phase_cells']==8*sum(mask.bit_count() for _,mask in states)
 assert any(mask&(1<<63) for _,mask in actual)
 for half in range(8):assert sum(parent_half(q)==half for q in range(64))==8
 for half in (0,1):
  a,b=(F(-18),F(0)) if half==0 else (F(0),F(18));m=(a+b)/2
  assert (a,m)[0]==a and (m,b)[1]==b and m-a==b-m==9
 def sine(lo,hi):
  if hi-lo>=8000:return -Q,Q
  low=min(table[lo%8000][0],table[hi%8000][0]);high=max(table[lo%8000][1],table[hi%8000][1])
  if -(-(lo-2000)//8000)<=(hi-2000)//8000:high=Q
  if -(-(lo-6000)//8000)<=(hi-6000)//8000:low=-Q
  return low,high
 def cost(category,speedbit,quarter,row):
  axis,k,l,sign,_=row;n=2*(category%700-350)+speedbit
  shift=2000 if axis else 0
  aa=sine((k+l)*n-400+200*quarter+shift,(k+l)*(n+1)-200+200*quarter+shift)
  bb=sine((k-l)*n,(k-l)*(n+1));factor=2 if axis else -2
  products=[factor*a*b for a in aa for b in bb];lo,hi=min(products)//Q,-(-max(products)//Q)
  upper=max(0,hi if sign*(-1 if category<700 else 1)==1 else -lo)
  return -(-(table[400][1]*upper)//Q)
 removed=[]
 for row_id,row in enumerate(rows[:16]):
  for key,mask in list(expected.items()):
   parent,child=divmod(key,8);i,rem=divmod(parent,1400**2);j,k=divmod(rem,1400)
   for q in range(64):
    if mask&(1<<q):
     bound=sum(cap*cost(cat,(child>>axis)&1,(q>>(2*axis))&3,row) for axis,cat,cap in zip(range(3),(i,j,k),(1024,512,512)))
     if bound<row[4]:removed.append((key,q,row_id));mask&=~(1<<q)
   if mask:expected[key]=mask
   else:del expected[key]
 prefix,result=run('parity',16)
 assert list(struct.iter_unpack('<QII',Path(str(prefix)+'.removed.bin').read_bytes()))==removed
 kept=list(struct.iter_unpack('<QQ',Path(str(prefix)+'.remaining.bin').read_bytes()));assert kept==list(expected.items())
 labels=[key*64+q for key,q,_ in removed]+[key*64+q for key,mask in kept for q in range(64) if mask&(1<<q)]
 assert len(labels)==len(set(labels))==zero['input_phase_cells']
 candidate=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json').read_text())['result']['parameters']
 quarters=[min(3,max(0,int((F(v)+18)//9))) for v in candidate[6:9]]
 q=quarters[0]+4*quarters[1]+16*quarters[2];assert dict(kept).get(candidate_key,0)&(1<<q)
 report=dict(status='PASS',full_frontier_scan_run=False,actual_exclusions_proved=False,global_recovery_proved=False,
  control_parent_count=len(states),exact8_closed_children_per_phase_half=True,mask_bit63_serialization=True,
  all_uint64_labels_unique_and_complete=True,independent_integer_parity_rows=16,control_removed_labels=len(removed),
  blind_candidate_key=candidate_key,blind_candidate_quarter=q,blind_candidate_retained=True,
  binary_sha256=sha(archived),source_sha256=sha(source),control_source_sha256=sha(Path(__file__)),
  scalar_reference_uses_python_unbounded_integers=True,inputs={str(p.relative_to(ROOT)):sha(p) for p in (table_path,rows_path,parent_path,request)})
 (folder/'controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
