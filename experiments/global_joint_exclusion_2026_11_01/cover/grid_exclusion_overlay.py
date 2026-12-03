"""Exact sparse accounting of ordered native exclusions over an immutable grid.

This module proves only union/count arithmetic. It NEVER promotes a supplied
geometric box to an optical exclusion. A caller must separately verify every
box's authoritative observation-bound proof and the original grid proof.
Unlisted cells and all zero bits outside the sparse overlay remain retained.
"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib,json,mmap,os,platform,struct,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(ROOT))
from risley_lattice.exact_prior import export_prior

MAGIC=b'RSLYOV1\0';HEADER=struct.Struct('<8sIIQ')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def q(v):
 if isinstance(v,bool):raise ValueError('Boolean is not a rational endpoint')
 if isinstance(v,dict) and set(v)=={'numerator','denominator'}:
  if type(v['numerator']) is not int or type(v['denominator']) is not int:raise ValueError('Integer fraction terms required')
  return F(v['numerator'],v['denominator'])
 if not isinstance(v,(str,int,F)):raise ValueError('Exact fraction or rational string required')
 return F(v)
def canonical(value):
 if isinstance(value,F):return str(value)
 if isinstance(value,(tuple,list)):return [canonical(v) for v in value]
 if isinstance(value,dict):return {str(k):canonical(v) for k,v in value.items()}
 return value
def digest(value):return hashlib.sha256(json.dumps(canonical(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sources():
 return {str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'risley_lattice/exact_prior.py')}

@lru_cache(maxsize=1)
def original_prior():
 return tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])

def normalize_box(value,index):
 prior=original_prior()
 speeds=tuple(tuple(q(v) for v in pair) for pair in value['speed_intervals']);signs=tuple(value['wedge_signs'])
 if len(speeds)!=3 or len(signs)!=3 or any(len(p)!=2 for p in speeds):raise ValueError('Three ordered native speed intervals/signs required')
 if any(type(s) is not int or s not in (-1,1) for s in signs):raise ValueError('Full wedge orthants require±1 signs')
 native=list(prior);ranges=[]
 for j,((lo,hi),sign) in enumerate(zip(speeds,signs)):
  if not prior[j][0]<=lo<=hi<=prior[j][1]:raise ValueError('Frequency interval leaves original prior')
  start=(lo+F(7,2))*100;end=(hi+F(7,2))*100
  if start.denominator!=1 or end.denominator!=1:raise ValueError('Frequency endpoints must align exactly to0.01 Hz')
  offset=0 if sign==-1 else 700
  ranges.append((int(start)+offset,int(end)+offset))
  native[j]=(lo,hi);native[3+j]=(F(-18),F(0)) if sign==-1 else (F(0),F(18))
 if 'native_intervals' in value:
  supplied=tuple(tuple(q(v) for v in p) for p in value['native_intervals'])
  if supplied!=tuple(native):raise ValueError('Another native prior or wedge magnitude was narrowed')
 return dict(input_index=index,label=str(value.get('label',index)),speed_intervals=speeds,
  wedge_signs=signs,native_intervals=tuple(native),category_index_ranges=tuple(ranges))

def union_masks(rectangles,size):
 """Exact rectangular OR; no permutations, sampling, or geometric heuristics."""
 rows={}
 for ranges in rectangles:
  if len(ranges)!=3 or any(type(a) is not int or type(b) is not int or not 0<=a<=b<=size for a,b in ranges):
   raise ValueError('Invalid closed-bin category range')
  (ia,ib),(ja,jb),(ka,kb)=ranges
  if ia==ib or ja==jb or ka==kb:continue
  mask=((1<<(kb-ka))-1)<<ka
  for i in range(ia,ib):
   for j in range(ja,jb):
    key=i*size+j;rows[key]=rows.get(key,0)|mask
 return rows

def account(base,size,rows):
 """Base includes its8-byte header; count only the actual size³ cells."""
 words=(size+63)//64;stride=8*words;valid=(1<<size)-1
 if len(base)!=8+size*size*stride:raise ValueError('Grid file length does not match complete cube')
 original_excluded=0;new={};union_count=0;old_overlap=0
 for key in range(size*size):
  offset=8+key*stride;old=int.from_bytes(base[offset:offset+stride],'little')&valid
  original_excluded+=old.bit_count()
  if key in rows:
   mask=rows[key]
   if mask<0 or mask&~valid:raise ValueError('Overlay mask leaves category domain')
   union_count+=mask.bit_count();old_overlap+=(mask&old).bit_count();addition=mask&~old
   if addition:new[key]=addition
 if any(type(key) is not int or not 0<=key<size*size for key in rows):raise ValueError('Overlay row outside cube')
 new_count=sum(mask.bit_count() for mask in new.values())
 if union_count!=old_overlap+new_count:raise AssertionError('Union accounting identity failed')
 return new,dict(base_excluded_cells=original_excluded,base_retained_cells=size**3-original_excluded,
  supplied_box_union_cells=union_count,union_already_base_excluded=old_overlap,
  unique_new_cells=new_count,combined_excluded_cells=original_excluded+new_count,
  combined_retained_cells=size**3-original_excluded-new_count)

def serialize_sparse(size,pairs,rows):
 stride=8*((size+63)//64);chunks=[HEADER.pack(MAGIC,size,pairs,len(rows))]
 for key,mask in sorted(rows.items()):chunks.append(struct.pack('<II',key//size,key%size)+mask.to_bytes(stride,'little'))
 return b''.join(chunks)

def build(cube,boxes,output=None):
 cube=Path(cube);normalized=[normalize_box(v,j) for j,v in enumerate(boxes)]
 rectangles=[v['category_index_ranges'] for v in normalized];rows=union_masks(rectangles,1400)
 before=sha(cube)
 with cube.open('rb') as file:
  with mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as base:
   size,pairs=struct.unpack('<II',base[:8])
   if size!=1400 or pairs!=22750:raise ValueError('Expected frozen1400-category qualified-order cube')
   additions,counts=account(base,size,rows)
 raw=serialize_sparse(size,pairs,additions)
 if sha(cube)!=before:raise ValueError('Base cube changed during overlay accounting')
 if output is not None:
  output=Path(output)
  if output.exists():raise FileExistsError(output)
  output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(raw)
 return dict(schema='ordered_native_grid_overlay_accounting.v1',status='CONDITIONAL_UNION_ACCOUNTING',
  cube_sha256=before,cube_bytes=cube.stat().st_size,categories_per_axis=size,frequency_bins_per_axis=700,
  base_pair_row_count=pairs,total_grid_cells=size**3,boxes=normalized,input_boxes_binding=digest(normalized),
  supplied_boxes=len(normalized),distinct_geometric_boxes=len(set(digest(b['native_intervals']) for b in normalized)),
  sparse_overlay_sha256=hashlib.sha256(raw).hexdigest(),sparse_overlay_bytes=len(raw),sparse_overlay_rows=len(additions),
  source_hashes=sources(),python_version=platform.python_version(),python_executable_sha256=sha(Path(sys.executable)),
  compiled_binary_used=False,base_cube_unchanged=True,physical_order_preserved=True,permutations_mirrored=False,
  closed_bin_boundaries_retained=True,zero_width_intervals_remove_no_grid_cell=True,
  native_volume_fraction_new=F(counts['unique_new_cells'],size**3),volume_is_not_probability=True,
  unlisted_zero_bits_retained=True,all_other_native_priors_full=True,
  individual_optical_proofs_checked=False,base_optical_proof_checked=False,
  actual_exclusions_proved=False,global_recovery_proved=False,**counts)

def verify(cube,boxes,report,overlay_path=None):
 try:
  fresh=build(cube,boxes)
  if digest(fresh)!=digest(report):return False
  if overlay_path is not None and sha(Path(overlay_path))!=fresh['sparse_overlay_sha256']:return False
  return True
 except (ValueError,TypeError,KeyError,ArithmeticError,OSError,struct.error):return False
