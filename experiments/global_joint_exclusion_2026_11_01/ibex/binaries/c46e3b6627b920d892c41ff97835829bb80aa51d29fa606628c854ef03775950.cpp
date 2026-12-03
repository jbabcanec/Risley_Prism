#include "ibex_Interval.h"
#include "ibex_LPSolver.h"
#include <limits>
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
#include <map>
#include <memory>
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
  bool contract_values(std::vector<Interval>& v,int visit_multiplier)const{
    // All helpers are necessary enclosures inherited from the parent.
    // Roots start from canonical bounds; child inputs intersect native coordinates.
    contract_calls++;
    std::deque<int> queue;std::vector<bool> queued(ops.size(),true);
    for(size_t j=0;j<ops.size();j++)queue.push_back(j);
    size_t visits=0,cap=ops.size()*static_cast<size_t>(visit_multiplier);
    while(!queue.empty()&&visits<cap){
      visits++;
      int k=queue.front();queue.pop_front();queued[k]=false;const auto& op=ops[k];
      Interval old_out=v[op.out],old_a=v[op.a],old_b=op.b>=0?v[op.b]:Interval(0);
      v[op.out]&=image(op,v);
      if(v[op.out].is_empty()||!backward(op,v)||v[op.a].is_empty()||(op.b>=0&&v[op.b].is_empty())){total_visits+=visits;return false;}
      auto schedule=[&](int id){for(int dep:watch[id])if(!queued[dep]){queue.push_back(dep);queued[dep]=true;}};
      if(v[op.out]!=old_out)schedule(op.out);
      if(v[op.a]!=old_a)schedule(op.a);
      if(op.b>=0&&v[op.b]!=old_b)schedule(op.b);
    }
    // Stopping at the fixed visit cap retains all compatible extensions.
    total_visits+=visits;if(!queue.empty())cap_hits++;
    return true;
  }
};

struct PowerPort {int axis,y,v,upstream,weighted;int rotor[3],delta[3];};
class PowerProjection {
public:
  int shared[5];std::vector<PowerPort> ports;
  unsigned long long calls=0,solves=0,verified_updates=0,verified_empty=0;
  bool read(const char* path,const std::vector<int>& mapping){
    std::ifstream in(path);std::string tag;int count;in>>tag>>count;
    if(tag!="RISLEY_SHARED_POWER_V1"||count<1||count>400)return false;
    auto read_id=[&](){int original;in>>original;if(!in||original<0||original>=(int)mapping.size())throw std::runtime_error("Invalid power binding");return mapping[original];};
    for(int j=0;j<5;j++)shared[j]=read_id();
    for(int k=0;k<count;k++){
      PowerPort p;in>>p.axis;if(p.axis<0||p.axis>1)return false;
      p.y=read_id();p.v=read_id();p.upstream=read_id();p.weighted=read_id();
      for(int j=0;j<3;j++){p.rotor[j]=read_id();p.delta[j]=read_id();}ports.push_back(p);
    }
    return bool(in)&&!(in>>tag);
  }
  // For any row weights y, c*x >= inf((c-A^T*y)*X + sum support_lower(y_i,[l_i,u_i])).
  // Invalid numerical weights are simply set to zero. This remains a valid weak dual.
  double support(const Vector& c,const Vector& weights,const Matrix& A,const IntervalVector& ranges,const IntervalVector& box,int orientation=1){
    if(weights.size()!=A.nb_rows()||ranges.size()!=A.nb_rows())return -std::numeric_limits<double>::infinity();
    IntervalVector residual(5);for(int j=0;j<5;j++)residual[j]=Interval(c[j]);Interval value(0);
    for(int i=0;i<A.nb_rows();i++){
      double y=orientation*weights[i];if(!std::isfinite(y)||y==0)continue;
      double endpoint=y>0?ranges[i].lb():ranges[i].ub();if(!std::isfinite(endpoint))continue;
      value+=Interval(y)*Interval(endpoint);
      for(int j=0;j<5;j++)residual[j]-=Interval(y)*Interval(A[i][j]);
    }
    for(int j=0;j<5;j++)value+=residual[j]*box[j];return value.lb();
  }
  bool contract(std::vector<Interval>& values){
    calls++;IntervalVector box(5);int signs[3];
    for(int j=0;j<5;j++){box[j]=values[shared[j]];if(box[j].is_empty())return false;if(!std::isfinite(box[j].lb())||!std::isfinite(box[j].ub()))return true;}
    for(int j=0;j<3;j++){if(box[j].lb()>=0)signs[j]=1;else if(box[j].ub()<=0)signs[j]=-1;else return true;}
    try {
    LPSolver solver(5,2000,1.,1e-9);solver.set_sense(LPSolver::MINIMIZE);solver.set_bounds(box);
    for(const auto& p:ports){
      Interval lhs=values[p.y]*values[p.v]-values[p.upstream];lhs&=values[p.weighted];
      if(lhs.is_empty()){verified_empty++;return false;}
      Vector lower(5,0.),upper(5,0.);lower[3+p.axis]=1;upper[3+p.axis]=-1;
      for(int j=0;j<3;j++){
        Interval coefficient=values[p.rotor[j]]*(Interval(1)+values[p.delta[j]]);
        lower[j]=signs[j]>0?coefficient.lb():coefficient.ub();
        upper[j]=-(signs[j]>0?coefficient.ub():coefficient.lb());
      }
      solver.add_constraint(lower,LEQ,lhs.ub());solver.add_constraint(upper,LEQ,-lhs.lb());
    }
    Matrix A=solver.get_rows();IntervalVector ranges=solver.get_lhs_rhs();
    // Rows and original box stay fixed throughout this call. Later improvements
    // only intersect helpers; all dual bounds are valid over the original box.
    for(int j=0;j<5;j++)for(int sign:{1,-1}){
      Vector c(5,0.);c[j]=sign;solver.set_obj(c);solves++;
      auto status=solver.solve();
      if(status==LPSolver::OPTIMAL){
        double lo=support(c,solver.get_dual_sol(),A,ranges,box);
        if(!std::isfinite(lo))continue;
        Interval before=values[shared[j]];
        values[shared[j]]&=sign>0?Interval(lo,std::numeric_limits<double>::infinity()):Interval(-std::numeric_limits<double>::infinity(),-lo);
        if(values[shared[j]].is_empty()){verified_empty++;return false;}
        if(values[shared[j]]!=before)verified_updates++;
      }else if(status==LPSolver::INFEASIBLE){
        Vector zero(5,0.);Vector weights=solver.get_infeasible_dir();
        if(support(zero,weights,A,ranges,box)>0||support(zero,weights,A,ranges,box,-1)>0){verified_empty++;return false;}
        break;
      }
    }
    } catch(const LPException&) { /* Numerical proposal failed; retain every compatible point. */ }
    return true;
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
  const double split_weights[18]={1400,1400,1400,3,3,3,4,4,4,1,1,1,2,.3,4,4,.3,.3};
  std::string strategy=argc>8?argv[8]:"dag_hc4";if(strategy!="dag_hc4")return 20;
  int total_nodes=graph.bounds.size();
  std::cerr<<"persistent_graph_ready "<<elapsed(total)<<" nodes="<<total_nodes<<" operations="<<graph.ops.size()<<" visit_multiplier="<<slices<<"\n";
// COVER_LOOP_FROM_STRONG
  const int rounds=std::stoi(argv[3]);const double seconds=std::stod(argv[4]);
  const int max_boxes=argc>5?std::stoi(argv[5]):1;
  std::cout<<std::setprecision(17);auto run=Clock::now();

  using State=std::vector<Interval>;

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
  if(argc<14)return 48;PowerProjection power;if(!power.read(argv[13],mapping))return 49;
  auto propagate=[&](IntervalVector& box,State& values,int calls){
    if(!union_contract(box))return false;
    for(int j=0;j<18;j++)values[j]&=box[j];
    for(int r=0;r<calls;r++){
      if(!graph.contract_values(values,slices)){box.set_empty();return false;}
      if(!power.contract(values)){box.set_empty();return false;}
      if(!graph.contract_values(values,slices)){box.set_empty();return false;}
      for(int j=0;j<18;j++)box[j]&=values[j];
      if(box.is_empty()||!union_contract(box))return false;
      for(int j=0;j<18;j++)values[j]&=box[j];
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
    Cell cell=queue[pick];if(pick!=queue.size()-1)queue[pick]=queue.back();queue.pop_back();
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
    if(dimension<0){queue.push_back(cell);log<<",\"action\":\"unsplittable_frontier\"}\n";break;}
    double mid=cell.box[dimension].mid();IntervalVector left=cell.box,right=cell.box;
    left[dimension]=Interval(cell.box[dimension].lb(),mid);right[dimension]=Interval(mid,cell.box[dimension].ub());
    auto seed=std::make_shared<const State>(std::move(values));auto lid=next_id++,rid=next_id++;
    queue.push_back({rid,cell.id,right,volume_score(right),seed});queue.push_back({lid,cell.id,left,volume_score(left),seed});splits++;
    log<<",\"action\":\"split\",\"dimension\":"<<dimension<<",\"midpoint\":"<<mid<<",\"children\":["<<lid<<","<<rid<<"]}\n";log.flush();
  }
  std::cout<<"{\"mode\":\"cover\",\"helper_state_retained\":true,\"native_union_retained\":true,\"seconds\":"<<elapsed(run)<<",\"visited\":"<<visited<<",\"excluded\":"<<excluded
    <<",\"accuracy_covered\":"<<covered<<",\"splits\":"<<splits<<",\"frontier_count\":"<<queue.size()<<",\"next_id\":"<<next_id
    <<",\"complete_cover\":"<<(queue.empty()?"true":"false")<<",\"interval_node_visits\":"<<graph.total_visits<<",\"power_lp_calls\":"<<power.calls<<",\"power_lp_solves\":"<<power.solves<<",\"power_verified_updates\":"<<power.verified_updates<<",\"power_verified_empty\":"<<power.verified_empty<<",\"visit_cap_hits\":"<<graph.cap_hits<<",\"frontier\":[";
  for(size_t k=0;k<queue.size();k++){if(k)std::cout<<",";std::cout<<"{\"id\":"<<queue[k].id<<",\"box\":";box_json(std::cout,queue[k].box);std::cout<<"}";}
  std::cout<<"]}\n";
}
