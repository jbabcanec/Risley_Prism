#include "ibex_Interval.h"
#include "ibex_IntervalVector.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace ibex;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
static double number(std::istream& s){std::string t;s>>t;return std::stod(t);}
static void box_json(std::ostream& out,const IntervalVector& b){
  out<<"[";for(int j=0;j<b.size();j++){if(j)out<<",";out<<"["<<b[j].lb()<<","<<b[j].ub()<<"]";}out<<"]";
}
struct Op {std::string kind;int out,a,b;};
class Graph {
public:
  std::vector<Interval> bounds;
  std::vector<Op> ops;
  std::vector<std::vector<int>> watch;
  std::vector<int> outputs;
  mutable unsigned long long contract_calls=0,total_visits=0,cap_hits=0;
  mutable std::vector<Interval> latest;
  int add(const Interval& bound){int id=bounds.size();bounds.push_back(bound);watch.emplace_back();return id;}
  int operation(std::string kind,int a,int b,const Interval& bound){
    int out=add(bound),id=ops.size();ops.push_back({kind,out,a,b});
    watch[out].push_back(id);watch[a].push_back(id);if(b>=0&&b!=a)watch[b].push_back(id);return out;
  }
  Interval image(const Op& op,const std::vector<Interval>& v)const{
    const auto& a=v[op.a];
    if(op.kind=="+")return a+v[op.b];
    if(op.kind=="-")return op.a==op.b?Interval(0):a-v[op.b];
    if(op.kind=="*")return op.a==op.b?sqr(a):a*v[op.b];
    if(op.kind=="/")return a/v[op.b];
    if(op.kind=="sqrt")return sqrt(a);
    if(op.kind=="sin")return sin(a);
    if(op.kind=="cos")return cos(a);
    if(op.kind=="tan")return tan(a);
    if(op.kind=="abs")return abs(a);
    if(op.kind=="copy")return a;
    throw std::runtime_error("Unknown graph primitive");
  }
  bool backward(const Op& op,std::vector<Interval>& v)const{
    const auto& y=v[op.out];auto& a=v[op.a];
    if(op.kind=="+")return bwd_add(y,a,v[op.b]);
    if(op.kind=="-")return op.a==op.b?y.contains(0):bwd_sub(y,a,v[op.b]);
    if(op.kind=="*")return op.a==op.b?bwd_sqr(y,a):bwd_mul(y,a,v[op.b]);
    if(op.kind=="/")return bwd_div(y,a,v[op.b]);
    if(op.kind=="sqrt")return bwd_sqrt(y,a);
    if(op.kind=="sin")return bwd_sin(y,a);
    if(op.kind=="cos")return bwd_cos(y,a);
    if(op.kind=="tan")return bwd_tan(y,a);
    if(op.kind=="abs")return bwd_abs(y,a);
    if(op.kind=="copy"){a&=y;return !a.is_empty();}
    throw std::runtime_error("Unknown backward primitive");
  }
  std::vector<Interval> evaluate(const IntervalVector& box)const{
    auto v=bounds;for(int j=0;j<18;j++)v[j]=box[j];
    for(const auto& op:ops)v[op.out]=image(op,v);
    return v;
  }
  void contract(IntervalVector& box,int visit_multiplier)const{
    // Interval helpers are retained within this deterministic call, never across
    // cells/calls. Constants remain shared necessary outer existential ranges.
    contract_calls++;auto v=bounds;for(int j=0;j<18;j++)v[j]&=box[j];
    std::deque<int> queue;std::vector<bool> queued(ops.size(),true);
    for(size_t j=0;j<ops.size();j++)queue.push_back(j);
    size_t visits=0,cap=ops.size()*static_cast<size_t>(visit_multiplier);
    while(!queue.empty()&&visits<cap){
      visits++;
      int k=queue.front();queue.pop_front();queued[k]=false;const auto& op=ops[k];
      Interval old_out=v[op.out],old_a=v[op.a],old_b=op.b>=0?v[op.b]:Interval(0);
      v[op.out]&=image(op,v);
      if(v[op.out].is_empty()||!backward(op,v)||v[op.a].is_empty()||(op.b>=0&&v[op.b].is_empty())){total_visits+=visits;box.set_empty();return;}
      auto schedule=[&](int id){for(int dep:watch[id])if(!queued[dep]){queue.push_back(dep);queued[dep]=true;}};
      if(v[op.out]!=old_out)schedule(op.out);
      if(v[op.a]!=old_a)schedule(op.a);
      if(op.b>=0&&v[op.b]!=old_b)schedule(op.b);
    }
    // Stopping at the fixed visit cap retains all compatible extensions.
    total_visits+=visits;if(!queue.empty())cap_hits++;
    for(int j=0;j<18;j++)box[j]&=v[j];
    latest=v;
  }
};
int main(int argc,char**argv){
  if(argc<5)return 2;auto total=Clock::now();std::ifstream in(argv[1]);std::string tag,mode=argv[2];int n;
  in>>tag>>n;if(tag!="RISLEY_IBEX_DAG_V1"||n!=18)return 3;
  IntervalVector prior(n),candidate(n),target(n);std::vector<double> widths;Graph graph;std::vector<int> mapping;
  for(int j=0;j<n;j++){
    std::string name;in>>tag>>name;double lo=number(in),hi=number(in),c=number(in),tl=number(in),th=number(in);
    if(tag!="P")return 4;prior[j]=Interval(lo,hi);candidate[j]=Interval(c);target[j]=Interval(tl,th);
    widths.push_back(hi-lo);mapping.push_back(graph.add(prior[j]));
  }
  int count;in>>tag>>count;if(tag!="CONSTANTS")return 5;
  for(int j=0;j<count;j++){
    int id;in>>tag>>id;double lo=number(in),hi=number(in);if(tag!="C"||id!=(int)mapping.size())return 6;
    mapping.push_back(graph.add(Interval(lo,hi)));
  }
  in>>tag>>count;if(tag!="NODES")return 7;
  for(int j=0;j<count;j++){
    int id,arity;std::string op;in>>tag>>id>>op>>arity;std::vector<int>a(arity);
    for(int& k:a){int original;in>>original;if(original<0||original>=(int)mapping.size())return 8;k=mapping[original];}
    double lo=number(in),hi=number(in);if(tag!="N"||id!=(int)mapping.size()||arity<1)return 8;
    int out;
    if(op=="+"||op=="*"){
      int previous=a[0];
      if(arity==1)out=graph.operation("copy",previous,-1,Interval(lo,hi));
      else{for(int k=1;k<arity;k++)previous=graph.operation(op,previous,a[k],k==arity-1?Interval(lo,hi):Interval::ALL_REALS);out=previous;}
    }else out=graph.operation(op,a[0],arity==2?a[1]:-1,Interval(lo,hi));
    mapping.push_back(out);
  }
  int m;in>>tag>>m;if(tag!="OUTPUTS")return 10;
  for(int j=0;j<m;j++){int id;in>>id;graph.outputs.push_back(mapping.at(id));}
  if(!in)return 10;
  // The optional t0 theorem trailer is not used in this benchmark. Its graph
  // constraints remain present; ignoring a necessary contractor is a relaxation.
  if(in>>tag){if(tag!="T0Y_V1")return 25;for(int j=0;j<15;j++)number(in);if(in>>tag)return 26;}
  int slices=argc>9?std::stoi(argv[9]):10;if(slices<2||slices>200)return 21;
  std::string queue_order=argc>10?argv[10]:"dfs";if(queue_order!="dfs"&&queue_order!="volume")return 22;
  std::string split_rule=argc>11?argv[11]:"width";if(split_rule!="dfs"&&split_rule!="width"&&split_rule!="physics")return 24;
  const double split_weights[18]={1,1,1,3,3,3,1,1,1,1,1,1,2,.3,4,4,.3,.3};
  std::string strategy=argc>8?argv[8]:"dag_hc4";if(strategy!="dag_hc4")return 20;
  auto contract=[&](IntervalVector& box){graph.contract(box,slices);};
  int total_nodes=graph.bounds.size();
  std::cerr<<"persistent_graph_ready "<<elapsed(total)<<" nodes="<<total_nodes<<" operations="<<graph.ops.size()<<" visit_multiplier="<<slices<<"\n";
// COVER_LOOP_FROM_STRONG
  const int rounds=std::stoi(argv[3]);const double seconds=std::stod(argv[4]);
  const int max_boxes=argc>5?std::stoi(argv[5]):1;
  std::cout<<std::setprecision(17);auto run=Clock::now();
  if(mode=="replay"||mode=="snapshot"){
    if(argc<8)return 11;std::ifstream replay(argv[7]);int events;replay>>tag>>events;
    if(tag!="RISLEY_IBEX_REPLAY_V1"||events<0)return 12;
    std::cout<<"{\"mode\":\""<<mode<<"\"";
    if(mode=="snapshot"){
      std::cout<<",\"operators\":[";
      for(size_t i=0;i<graph.ops.size();i++){if(i)std::cout<<",";auto& op=graph.ops[i];
        std::cout<<"[\""<<op.kind<<"\","<<op.out<<","<<op.a<<","<<op.b<<"]";}
      std::cout<<"],\"original_mapping\":[";
      for(size_t i=0;i<mapping.size();i++){if(i)std::cout<<",";std::cout<<mapping[i];}
      std::cout<<"]";
    }
    std::cout<<",\"events\":[";
    for(int k=0;k<events;k++){
      unsigned long long id;int calls;replay>>id>>calls;IntervalVector box(18);
      if(calls<0||(mode=="snapshot"&&calls!=1))return 13;
      for(int j=0;j<18;j++){double lo=number(replay),hi=number(replay);if(lo>hi)return 14;box[j]=Interval(lo,hi);}
      if(!replay)return 15;
      for(int j=0;j<calls&&!box.is_empty();j++)contract(box);
      if(k)std::cout<<",";std::cout<<"{\"id\":"<<id<<",\"empty\":"<<(box.is_empty()?"true":"false");
      if(!box.is_empty()){
        std::cout<<",\"contracted\":";box_json(std::cout,box);
        if(mode=="snapshot"){
          std::cout<<",\"node_bounds\":[";
          for(size_t j=0;j<graph.latest.size();j++){
            if(j)std::cout<<",";std::cout<<"["<<graph.latest[j].lb()<<","<<graph.latest[j].ub()<<"]";
          }
          std::cout<<"],\"node_bounds_hex\":[";
          for(size_t j=0;j<graph.latest.size();j++){
            if(j)std::cout<<",";std::cout<<"[\""<<std::hexfloat<<graph.latest[j].lb()<<"\",\""<<graph.latest[j].ub()<<"\"]"<<std::defaultfloat;
          }
          std::cout<<"]";
        }
      }std::cout<<"}";
    }
    std::cout<<"],\"seconds\":"<<elapsed(run)<<",\"interval_node_visits\":"<<graph.total_visits<<",\"visit_cap_hits\":"<<graph.cap_hits<<"}\n";return 0;
  }
  IntervalVector initial=mode=="point"?candidate:prior;
  if(mode=="point"){
    double max_rad=0;int nonoverlap=0;
    auto evaluation=graph.evaluate(initial);
    for(int id:graph.outputs){max_rad=std::max(max_rad,evaluation[id].rad());if((evaluation[id]&graph.bounds[id]).is_empty())nonoverlap++;}
    std::cerr<<"point_evaluated "<<elapsed(run)<<"\n";
    for(int k=0;k<rounds&&!initial.is_empty()&&elapsed(run)<seconds;k++)contract(initial);
    std::cout<<"{\"mode\":\"point\",\"setup_seconds\":"<<elapsed(total)-elapsed(run)<<",\"seconds\":"<<elapsed(run)
      <<",\"empty\":"<<(initial.is_empty()?"true":"false")<<",\"max_output_interval_radius\":"<<max_rad
      <<",\"output_band_nonoverlap\":"<<nonoverlap<<",\"variables\":18,\"nodes\":"<<total_nodes<<",\"chunks\":"<<1<<",\"interval_node_visits\":"<<graph.total_visits<<",\"visit_cap_hits\":"<<graph.cap_hits<<"}\n";
    return 0;
  }
  auto volume_score=[&](const IntervalVector& b){
    long double score=1;for(int j=0;j<n;j++)score*=static_cast<long double>(b[j].diam())/widths[j];return score;
  };
  struct Cell{unsigned long long id;IntervalVector box;long double score;};std::vector<Cell> queue,finished;queue.push_back({1,initial,volume_score(initial)});
  int visited=0,excluded=0,covered=0,split_count=0;unsigned long long next_id=2;
  if(argc>7&&argv[7][0]!='\0'){
    std::ifstream resume(argv[7]);int cells;resume>>tag>>next_id>>cells;
    if(tag!="RISLEY_IBEX_FRONTIER_V1"||cells<0)return 16;queue.clear();
    for(int k=0;k<cells;k++){
      unsigned long long id;resume>>id;if(id>=next_id)return 17;IntervalVector box(18);
      for(int j=0;j<18;j++){double lo=number(resume),hi=number(resume);if(lo>hi)return 18;box[j]=Interval(lo,hi);}
      if(!resume||!box.is_subset(prior))return 19;queue.push_back({id,box,volume_score(box)});
    }
  }
  std::ofstream log;if(argc>6)log.open(argv[6]);if(log)log<<std::setprecision(17);
  while(!queue.empty()&&visited<max_boxes&&elapsed(run)<seconds){
    size_t pick=queue.size()-1;
    if(queue_order=="volume")pick=std::max_element(queue.begin(),queue.end(),[](const Cell& a,const Cell& b){return a.score==b.score?a.id>b.id:a.score<b.score;})-queue.begin();
    Cell cell=queue[pick];queue[pick]=queue.back();queue.pop_back();IntervalVector before=cell.box;visited++;
    int used=0;for(;used<rounds&&!cell.box.is_empty()&&elapsed(run)<seconds;){
      IntervalVector prior_pass=cell.box;contract(cell.box);used++;if(cell.box==prior_pass)break;
    }
    if(log){log<<"{\"id\":"<<cell.id<<",\"input\":";box_json(log,before);log<<",\"rounds\":"<<used<<",\"empty\":"<<(cell.box.is_empty()?"true":"false");if(!cell.box.is_empty()){log<<",\"contracted\":";box_json(log,cell.box);}}
    if(cell.box.is_empty()){excluded++;if(log){log<<",\"action\":\"excluded\"}\n";log.flush();}continue;}
    cell.score=volume_score(cell.box);
    bool inside=true;for(int j=0;j<n;j++)if(!cell.box[j].is_subset(target[j]))inside=false;
    if(inside){covered++;if(log){log<<",\"action\":\"accuracy_covered\"}\n";log.flush();}continue;}
    if(mode=="sweep"){finished.push_back(cell);if(log){log<<",\"action\":\"frontier\"}\n";log.flush();}continue;}
    if(mode=="contract") {queue.push_back(cell);if(log)log<<",\"action\":\"frontier\"}\n";break;}
    int dimension=-1;double largest=-1;
    for(int j=0;j<n;j++){double w=cell.box[j].diam()/widths[j]*(split_rule=="physics"?split_weights[j]:1);if(w>largest&&cell.box[j].is_bisectable()){largest=w;dimension=j;}}
    if(dimension<0){queue.push_back(cell);if(log)log<<",\"action\":\"unsplittable_frontier\"}\n";break;}
    double mid=cell.box[dimension].mid();IntervalVector left=cell.box,right=cell.box;
    left[dimension]=Interval(cell.box[dimension].lb(),mid);right[dimension]=Interval(mid,cell.box[dimension].ub());
    auto lid=next_id++,rid=next_id++;queue.push_back({rid,right,volume_score(right)});queue.push_back({lid,left,volume_score(left)});split_count++;
    if(log){log<<",\"action\":\"split\",\"dimension\":"<<dimension<<",\"midpoint\":"<<mid<<",\"children\":["<<lid<<","<<rid<<"]}\n";log.flush();}
  }
  queue.insert(queue.end(),finished.begin(),finished.end());
  std::cout<<"{\"mode\":\""<<mode<<"\",\"queue_order\":\""<<queue_order<<"\",\"split_rule\":\""<<split_rule<<"\",\"priority_is_probability\":false,\"setup_seconds\":"<<elapsed(total)-elapsed(run)<<",\"seconds\":"<<elapsed(run)
    <<",\"visited\":"<<visited<<",\"excluded\":"<<excluded<<",\"accuracy_covered\":"<<covered<<",\"splits\":"<<split_count
    <<",\"frontier_count\":"<<queue.size()<<",\"next_id\":"<<next_id<<",\"complete_cover\":"<<(queue.empty()?"true":"false")<<",\"variables\":18,\"nodes\":"<<total_nodes<<",\"chunks\":"<<1<<",\"interval_node_visits\":"<<graph.total_visits<<",\"visit_cap_hits\":"<<graph.cap_hits<<",\"frontier\":[";
  for(size_t k=0;k<queue.size();k++){if(k)std::cout<<",";std::cout<<"{\"id\":"<<queue[k].id<<",\"box\":";box_json(std::cout,queue[k].box);std::cout<<"}";}std::cout<<"]}\n";
}
