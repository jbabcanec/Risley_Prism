"""Generate a parent-helper retaining cover from the archived HC4 primitives.

Every child inherits only necessary interval enclosures proved at its parent.
Native bisection covers the complete parent box. A separate tree replay starts
each root from canonical graph bounds and reconstructs every inherited state.
"""
from pathlib import Path
import hashlib
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'binaries/7305befcb749473988a3d7557efec817bebaf24a42b9dda45b1dee03f6139b8f.cpp'

TAIL=r'''
  using State=std::vector<Interval>;
  auto propagate=[&](IntervalVector& box,State& values,int calls){
    for(int j=0;j<18;j++)values[j]&=box[j];
    for(int r=0;r<calls;r++){
      if(!graph.contract_values(values,slices)){box.set_empty();return false;}
      for(int j=0;j<18;j++)box[j]&=values[j];
      if(box.is_empty())return false;
    }
    return true;
  };
  if(mode=="tree_replay"){
    struct Request {unsigned long long id,parent;int calls;IntervalVector box;};
    std::ifstream input(argv[7]);int count;input>>tag>>count;
    if(tag!="RISLEY_IBEX_TREE_REPLAY_V1"||count<0||count>20000)return 30;
    std::vector<Request> requests;std::map<unsigned long long,int> uses;
    for(int k=0;k<count;k++){
      unsigned long long id,parent;int calls;input>>id>>parent>>calls;IntervalVector b(18);
      if(id==0||calls<0||calls>200)return 31;
      for(int j=0;j<18;j++){double lo=number(input),hi=number(input);if(lo>hi)return 32;b[j]=Interval(lo,hi);}
      if(!input||!b.is_subset(prior))return 33;
      requests.push_back({id,parent,calls,b});if(parent)uses[parent]++;
    }
    std::map<unsigned long long,std::shared_ptr<const State>> retained;
    std::map<unsigned long long,bool> seen;
    std::cout<<"{\"mode\":\"tree_replay\",\"events\":[";
    for(size_t k=0;k<requests.size();k++){
      const auto& request=requests[k];if(seen.count(request.id))return 34;seen[request.id]=true;
      State values=graph.bounds;
      if(request.parent){
        if(!retained.count(request.parent))return 35;values=*retained.at(request.parent);
        for(int j=0;j<18;j++)if(!request.box[j].is_subset(values[j]))return 36;
        if(--uses[request.parent]==0)retained.erase(request.parent);
      }
      IntervalVector b=request.box;bool valid=propagate(b,values,request.calls);
      if(uses[request.id]>0){if(!valid)return 37;retained[request.id]=std::make_shared<const State>(std::move(values));}
      if(k)std::cout<<",";
      std::cout<<"{\"id\":"<<request.id<<",\"parent\":"<<request.parent<<",\"empty\":"<<(valid?"false":"true");
      if(valid){std::cout<<",\"contracted\":";box_json(std::cout,b);}std::cout<<"}";
    }
    std::cout<<"],\"seconds\":"<<elapsed(run)<<",\"interval_node_visits\":"<<graph.total_visits<<"}\n";return 0;
  }
  if(mode!="cover")return 38;
  auto volume_score=[&](const IntervalVector& b){long double score=1;for(int j=0;j<n;j++)score*=static_cast<long double>(b[j].diam())/widths[j];return score;};
  struct Cell {unsigned long long id,parent;IntervalVector box;long double score;std::shared_ptr<const State> seed;};
  std::vector<Cell> queue;unsigned long long next_id=2;
  queue.push_back({1,0,prior,volume_score(prior),nullptr});
  if(argc>7&&argv[7][0]!='\0'){
    std::ifstream input(argv[7]);int count;input>>tag>>next_id>>count;
    if(tag!="RISLEY_IBEX_FRONTIER_V1"||count<0)return 39;queue.clear();
    for(int k=0;k<count;k++){
      unsigned long long id;input>>id;IntervalVector b(18);if(id==0||id>=next_id)return 40;
      for(int j=0;j<18;j++){double lo=number(input),hi=number(input);if(lo>hi)return 41;b[j]=Interval(lo,hi);}
      if(!input||!b.is_subset(prior))return 42;queue.push_back({id,0,b,volume_score(b),nullptr});
    }
  }
  int visited=0,excluded=0,covered=0,splits=0;std::ofstream log(argv[6]);log<<std::setprecision(17);
  while(!queue.empty()&&visited<max_boxes&&elapsed(run)<seconds){
    size_t pick=queue.size()-1;
    if(queue_order=="volume")pick=std::max_element(queue.begin(),queue.end(),[](const Cell&a,const Cell&b){return a.score==b.score?a.id>b.id:a.score<b.score;})-queue.begin();
    Cell cell=std::move(queue[pick]);if(pick!=queue.size()-1)queue[pick]=std::move(queue.back());queue.pop_back();
    IntervalVector before=cell.box;State values=cell.seed?*cell.seed:graph.bounds;cell.seed.reset();visited++;
    bool valid=propagate(cell.box,values,rounds);
    log<<"{\"id\":"<<cell.id<<",\"parent\":"<<cell.parent<<",\"input\":";box_json(log,before);
    log<<",\"rounds\":"<<rounds<<",\"empty\":"<<(valid?"false":"true");
    if(!valid){excluded++;log<<",\"action\":\"excluded\"}\n";log.flush();continue;}
    log<<",\"contracted\":";box_json(log,cell.box);
    bool inside=cell.box.is_subset(target);
    if(inside){covered++;log<<",\"action\":\"accuracy_covered\"}\n";log.flush();continue;}
    int dimension=-1;double largest=-1;
    for(int j=0;j<n;j++){double width=cell.box[j].diam()/widths[j]*(split_rule=="physics"?split_weights[j]:1);if(width>largest&&cell.box[j].is_bisectable()){largest=width;dimension=j;}}
    if(dimension<0){queue.push_back(std::move(cell));log<<",\"action\":\"unsplittable_frontier\"}\n";break;}
    double mid=cell.box[dimension].mid();IntervalVector left=cell.box,right=cell.box;
    left[dimension]=Interval(cell.box[dimension].lb(),mid);right[dimension]=Interval(mid,cell.box[dimension].ub());
    auto seed=std::make_shared<const State>(std::move(values));auto lid=next_id++,rid=next_id++;
    queue.push_back({rid,cell.id,right,volume_score(right),seed});queue.push_back({lid,cell.id,left,volume_score(left),seed});splits++;
    log<<",\"action\":\"split\",\"dimension\":"<<dimension<<",\"midpoint\":"<<mid<<",\"children\":["<<lid<<","<<rid<<"]}\n";log.flush();
  }
  std::cout<<"{\"mode\":\"cover\",\"helper_state_retained\":true,\"seconds\":"<<elapsed(run)<<",\"visited\":"<<visited<<",\"excluded\":"<<excluded
    <<",\"accuracy_covered\":"<<covered<<",\"splits\":"<<splits<<",\"frontier_count\":"<<queue.size()<<",\"next_id\":"<<next_id
    <<",\"complete_cover\":"<<(queue.empty()?"true":"false")<<",\"interval_node_visits\":"<<graph.total_visits<<",\"visit_cap_hits\":"<<graph.cap_hits<<",\"frontier\":[";
  for(size_t k=0;k<queue.size();k++){if(k)std::cout<<",";std::cout<<"{\"id\":"<<queue[k].id<<",\"box\":";box_json(std::cout,queue[k].box);std::cout<<"}";}
  std::cout<<"]}\n";
}
'''


def make():
    text=SOURCE.read_text();text=text[:text.index('  if(mode=="replay"){')]
    text=text.replace('#include <vector>','#include <vector>\n#include <map>\n#include <memory>')
    text=text.replace('void contract(IntervalVector& box,int visit_multiplier)const{','bool contract_values(std::vector<Interval>& v,int visit_multiplier)const{')
    text=text.replace('contract_calls++;auto v=bounds;for(int j=0;j<18;j++)v[j]&=box[j];','contract_calls++;')
    text=text.replace('total_visits+=visits;box.set_empty();return;','total_visits+=visits;return false;')
    text=text.replace('for(int j=0;j<18;j++)box[j]&=v[j];','return true;')
    text=text.replace('  auto contract=[&](IntervalVector& box){graph.contract(box,slices);};\n','')
    text=text.replace('// Interval helpers are retained within this deterministic call, never across\n    // cells/calls. Constants remain shared necessary outer existential ranges.',
        '// All helpers are necessary enclosures inherited from the parent.\n    // Roots start from canonical bounds; child inputs intersect native coordinates.')
    if 'graph.contract(' in text or 'box.set_empty();return;' in text:raise ValueError('Incomplete source transformation')
    return text+TAIL


if __name__=='__main__':
    output=HERE/'retained_helper_cover.cpp'
    if output.exists():raise FileExistsError(output)
    output.write_text(make(),encoding='utf8',newline='\n')
    print(hashlib.sha256(output.read_bytes()).hexdigest())
