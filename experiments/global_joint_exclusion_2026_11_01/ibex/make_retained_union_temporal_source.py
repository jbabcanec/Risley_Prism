"""Add exact native union/hull contraction to the parent-helper engine.

For a native box B and a proved necessary union U, hull(B intersect U)
contains every compatible point of B. Closed bisections then cover this
necessary hull. All unions are explicit, source-bound inputs to live replay.
"""
from pathlib import Path
import hashlib
import make_retained_helper_source_v2 as previous
HERE=Path(__file__).resolve().parent

UNION=r'''
  if(argc<13)return 43;
  std::ifstream union_input(argv[12]);int union_count;union_input>>tag>>union_count;
  if(tag!="RISLEY_IBEX_UNION_V1"||union_count<1||union_count>10000)return 44;
  std::vector<IntervalVector> native_union;
  for(int k=0;k<union_count;k++){
    int id;union_input>>id;if(id!=k+1)return 45;IntervalVector member(18);
    for(int j=0;j<18;j++){double lo=number(union_input),hi=number(union_input);if(lo>hi)return 46;member[j]=Interval(lo,hi);}
    if(!union_input||!member.is_subset(prior))return 47;native_union.push_back(member);
  }
  auto union_contract=[&](IntervalVector& box){
    IntervalVector hull=IntervalVector::empty(18);
    for(const auto& member:native_union){IntervalVector part=box;part&=member;if(!part.is_empty())hull|=part;}
    box&=hull;return !box.is_empty();
  };
'''


def make():
    source=previous.make()
    source=source.replace('  auto propagate=[&]',UNION+'  auto propagate=[&]')
    source=source.replace('    for(int j=0;j<18;j++)values[j]&=box[j];',
        '    if(!union_contract(box))return false;\n    for(int j=0;j<18;j++)values[j]&=box[j];')
    source=source.replace('      if(box.is_empty())return false;',
        '      if(box.is_empty()||!union_contract(box))return false;\n      for(int j=0;j<18;j++)values[j]&=box[j];')
    source=source.replace('\\"helper_state_retained\\":true,','\\"helper_state_retained\\":true,\\"native_union_retained\\":true,')
    source=source.replace('{1,1,1,3,3,3,1,1,1,1,1,1,2,.3,4,4,.3,.3}', '{1400,1400,1400,3,3,3,4,4,4,1,1,1,2,.3,4,4,.3,.3}')
    return source


if __name__=='__main__':
    output=HERE/'retained_union_temporal_cover.cpp'
    if output.exists():raise FileExistsError(output)
    output.write_text(make(),encoding='utf8',newline='\n')
    print(hashlib.sha256(output.read_bytes()).hexdigest())
