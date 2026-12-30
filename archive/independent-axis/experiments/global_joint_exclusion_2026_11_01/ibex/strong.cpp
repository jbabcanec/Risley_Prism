#include "ibex_Function.h"
#include "ibex_CtcFwdBwd.h"
#include "ibex_Expr.h"
#include "ibex_ExprCopy.h"
#include "ibex_Ctc3BCid.h"
#include "ibex_CtcAcid.h"
#include "ibex_SystemFactory.h"
#include "ibex_LinearizerXTaylor.h"
#include "ibex_CtcPolytopeHull.h"
#include "ibex_IntervalVector.h"
#include <chrono>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>
using namespace ibex;
// t0 Y only: the trailer is regenerated from the source-bound record theorem.
// Ordinary signed interval products preserve negative positions/distances.
class ZeroTimeY {
public:
  Interval degree,band;double beam_lower,facecap,outcap[3],gainlo[3],gainhi[3];
  ZeroTimeY(std::istream& in){
    auto read=[&](){std::string s;in>>s;return std::stod(s);};
    double dl=read(),du=read(),yl=read(),yu=read();degree=Interval(dl,du);band=Interval(yl,yu);
    beam_lower=read();facecap=read();
    for(int j=0;j<3;j++){outcap[j]=read();gainlo[j]=read();gainhi[j]=read();}
    if(!in||degree.lb()<=0||degree.ub()>=.018||facecap>=.1||facecap<=0||beam_lower!=-1.25)throw std::runtime_error("invalid T0Y binding");
    for(int j=0;j<3;j++)if(outcap[j]<=0||outcap[j]>=.7||gainlo[j]<=0||gainlo[j]>1||gainhi[j]<1||gainhi[j]>=1.2)throw std::runtime_error("invalid T0Y bounds");
    // Validate a broader physical comparison cube using outward IBEX arithmetic.
    // It contains every rounded endpoint used below, including endpoint overshoot.
    Interval X(.7),S(.1),nl(1.3),nh(1.801),c=sqrt(1-sqr(S));
    Interval B=sqrt(sqr(nl)-sqr(X)),D=c*B-S*X;
    Interval q=X*c+S*sqrt(sqr(nh)-sqr(X));
    Interval E=sqrt(1-sqr(q)),forward=c*E-S*q;
    if(D.lb()<=0||q.ub()>=1||forward.lb()<=0)throw std::runtime_error("T0Y comparison cube not physical");
  }
  Interval sine(const Interval& a)const{
    return Interval(sin(Interval(a.lb())*degree).lb(),sin(Interval(a.ub())*degree).ub());
  }
  static Interval slope_point(double x){return Interval(x)/sqrt(1-sqr(Interval(x)));}
  static Interval slope(const Interval& x){return Interval(slope_point(x.lb()).lb(),slope_point(x.ub()).ub());}
  static Interval ray(double x,double s,double n){
    if(std::abs(x)>.7||std::abs(s)>.1||n<1.3||n>1.801)throw std::runtime_error("T0Y endpoint outside proved cube");
    Interval ix(x),is(s),in(n),c=sqrt(1-sqr(is)),B=sqrt(sqr(in)-sqr(ix));
    Interval q=ix*c+is*B;return q*c-is*sqrt(1-sqr(q));
  }
  static Interval glass_point(double x,double n){return Interval(x)/sqrt(sqr(Interval(n))-sqr(Interval(x)));}
  Interval enclose(const IntervalVector& b)const{
    Interval incoming=sine(b[15]);
    Interval tangent(tan(Interval(b[15].lb())*degree).lb(),tan(Interval(b[15].ub())*degree).ub());
    Interval position=b[17]+6*tangent;
    for(int j=0;j<3;j++){
      Interval face=sine(b[3+j])*sine(b[6+j]);face&=Interval(-facecap,facecap);
      if(face.is_empty())return Interval::EMPTY_SET;
      double nl=b[9+j].lb(),nh=b[9+j].ub();
      Interval low=ray(incoming.lb(),face.lb(),face.lb()>=0?nl:nh);
      Interval high=ray(incoming.ub(),face.ub(),face.ub()>=0?nh:nl);
      Interval outgoing(low.lb(),high.ub());outgoing&=Interval(-outcap[j],outcap[j]);
      if(outgoing.is_empty())return Interval::EMPTY_SET;
      Interval T=slope(outgoing);
      Interval glass(glass_point(incoming.lb(),incoming.lb()>=0?nh:nl).lb(),
                     glass_point(incoming.ub(),incoming.ub()>=0?nl:nh).ub());
      Interval m=slope(face),denominator=1-m*glass;
      if(denominator.lb()<=0)throw std::runtime_error("T0Y positive transfer denominator lost");
      Interval gain=(1-m*T)/denominator;gain&=Interval(gainlo[j],gainhi[j]);
      Interval sign=m*(glass-T);
      if(sign.ub()<=0)gain&=Interval(gainlo[j],1);
      if(sign.lb()>=0)gain&=Interval(1,gainhi[j]);
      if(gain.is_empty())return Interval::EMPTY_SET;
      position=gain*(position+3*glass)+b[j==2?12:13]*T;
      incoming=outgoing;
    }
    return position;
  }
  bool impossible(const IntervalVector& b)const{
    try{return (enclose(b)&band).is_empty();}
    catch(const std::runtime_error&){return false;} // a missing bound never excludes
  }
  void contract(IntervalVector& b,bool beam_only=false)const{
    if(b[15].ub()<=beam_lower){b.set_empty();return;}
    b[15]&=Interval(beam_lower,25);
    if(impossible(b)){b.set_empty();return;}
    const int variables[]={15,12,17,13,3,6,4,7,5,8,9,10,11};
    for(int j:variables){if(beam_only&&j!=15)break;for(int side=0;side<2;side++){
      double search_lo=b[j].lb(),search_hi=b[j].ub();
      for(int k=0;k<3&&search_lo<search_hi;k++){
        double mid=Interval(search_lo,search_hi).mid();
        if(mid<=search_lo||mid>=search_hi)break;
        IntervalVector test=b;test[j]=side==0?Interval(b[j].lb(),mid):Interval(mid,b[j].ub());
        if(impossible(test)){
          b[j]=side==0?Interval(mid,b[j].ub()):Interval(b[j].lb(),mid);
          if(side==0)search_lo=mid;else search_hi=mid;
        }else if(side==0)search_hi=mid;else search_lo=mid;
      }
    }}
  }
};
class Sequence : public Ctc {
  std::vector<CtcFwdBwd*>& items;
public:
  Sequence(std::vector<CtcFwdBwd*>& items):Ctc(18),items(items){}
  void contract(IntervalVector& b){for(auto c:items){c->contract(b);if(b.is_empty())break;}}
};
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
static double number(std::istream& s){std::string t;s>>t;return std::stod(t);}
static void box_json(std::ostream& out,const IntervalVector& b){
  out<<"[";for(int j=0;j<b.size();j++){if(j)out<<",";out<<"["<<b[j].lb()<<","<<b[j].ub()<<"]";}out<<"]";
}
int main(int argc,char**argv){
  if(argc<5){std::cerr<<"graph mode max_rounds seconds [max_boxes] [coverlog]\n";return 2;}
  auto total=Clock::now(); std::ifstream in(argv[1]);std::string tag,mode=argv[2];int n;
  in>>tag>>n;if(tag!="RISLEY_IBEX_DAG_V1"||n!=18)return 3;
  Variable theta(n);IntervalVector prior(n),candidate(n),target(n);std::vector<const ExprNode*> nodes;
  std::vector<std::string> names;std::vector<double> widths;
  for(int j=0;j<n;j++){
    std::string name;in>>tag>>name;double lo=number(in),hi=number(in),c=number(in),tl=number(in),th=number(in);
    if(tag!="P")return 4;prior[j]=Interval(lo,hi);candidate[j]=Interval(c);target[j]=Interval(tl,th);
    widths.push_back(hi-lo);names.push_back(name);nodes.push_back(&theta[j]);
  }
  int count;in>>tag>>count;if(tag!="CONSTANTS")return 5;
  for(int j=0;j<count;j++){int id;in>>tag>>id;double lo=number(in),hi=number(in);if(tag!="C"||id!=(int)nodes.size())return 6;nodes.push_back(&ExprConstant::new_scalar(Interval(lo,hi)));}
  in>>tag>>count;if(tag!="NODES")return 7;
  int first=nodes.size();IntervalVector ranges(count);Array<const ExprNode> result(count);
  for(int j=0;j<count;j++){
    int id,arity;std::string op;in>>tag>>id>>op>>arity;std::vector<int>a(arity);for(int&k:a)in>>k;
    double lo=number(in),hi=number(in);if(tag!="N"||id!=(int)nodes.size())return 8;
    const ExprNode* e=nullptr;
    if(op=="+"||op=="*"){e=nodes[a[0]];for(int k=1;k<arity;k++){if(op=="+")e=&(*e+*nodes[a[k]]);else e=&(*e * *nodes[a[k]]);}}
    else if(op=="-")e=&(*nodes[a[0]]-*nodes[a[1]]);
    else if(op=="/")e=&(*nodes[a[0]]/ *nodes[a[1]]);
    else if(op=="sqrt")e=&sqrt(*nodes[a[0]]);
    else if(op=="sin")e=&sin(*nodes[a[0]]);
    else if(op=="cos")e=&cos(*nodes[a[0]]);
    else if(op=="tan")e=&tan(*nodes[a[0]]);
    else if(op=="abs")e=&abs(*nodes[a[0]]);
    else return 9;
    nodes.push_back(e);result.set_ref(j,*e);ranges[j]=Interval(lo,hi);
  }
  int m;in>>tag>>m;std::vector<int> outputs(m);for(int&i:outputs)in>>i;
  if(tag!="OUTPUTS"||!in)return 10;
  ZeroTimeY* zero_time=nullptr;
  if(in>>tag){if(tag!="T0Y_V1")return 25;zero_time=new ZeroTimeY(in);if(in>>tag)return 26;}
  std::cerr<<"expression_graph_ready "<<elapsed(total)<<"\n";
  // A vector Function allocates data proportional to vector width as well as
  // DAG size. Bounded chunks avoid quadratic memory for the full record.
  // Every chunk uses the same native18 variables; all rows remain constraints.
  const int chunk=256;std::vector<Function*> fs;std::vector<CtcFwdBwd*> cs;
  int total_nodes=0;
  for(int start=0;start<count;start+=chunk){
    int size=std::min(chunk,count-start);Array<const ExprNode> part(size);IntervalVector bands(size);
    for(int j=0;j<size;j++){part.set_ref(j,*nodes[first+start+j]);bands[j]=ranges[start+j];}
    Variable* local=new Variable(18);Array<const ExprSymbol> old_args(1),new_args(1);
    old_args.set_ref(0,theta);new_args.set_ref(0,*local);ExprCopy copier;
    const ExprNode& copied=copier.copy(old_args,new_args,ExprVector::new_col(part));
    Function* fn=new Function(*local,copied);fs.push_back(fn);total_nodes+=fn->nb_nodes();
    cs.push_back(new CtcFwdBwd(*fn,bands));
  }
  int slices=argc>9?std::stoi(argv[9]):10;if(slices<2||slices>200)return 21;
  std::string queue_order=argc>10?argv[10]:"dfs";if(queue_order!="dfs"&&queue_order!="volume")return 22;
  std::string split_rule=argc>11?argv[11]:"width";if(split_rule!="width"&&split_rule!="physics")return 24;
  const double split_weights[18]={1,1,1,3,3,3,1,1,1,1,1,1,2,.3,4,4,.3,.3};
  Sequence hc4(cs);Ctc3BCid shaving(hc4,slices,1,18,1e-10);
  std::string strategy=argc>8?argv[8]:"3bcid";
  if(strategy!="3bcid"&&strategy!="3bcid_stateless"&&strategy!="hc4"&&strategy!="acid"&&strategy!="acid_stateless"&&strategy!="polytope"&&strategy!="hybrid"&&strategy!="firstpoint_then_hc4"&&strategy!="zero_time_then_hc4"&&strategy!="zero_time"&&strategy!="zero_time_beam"&&strategy!="zero_time_beam_then_hc4")return 20;
  bool t0_strategy=strategy=="zero_time_then_hc4"||strategy=="zero_time"||strategy=="zero_time_beam"||strategy=="zero_time_beam_then_hc4";
  if(t0_strategy&&!zero_time)return 27;
  std::vector<CtcFwdBwd*> first_cs;
  if(strategy=="firstpoint_then_hc4"){
    if(outputs.size()<2)return 23;
    int first_count=std::max(outputs[0],outputs[1])-first+1;
    for(int start=0;start<first_count;start+=chunk){
      int size=std::min(chunk,first_count-start);Array<const ExprNode> part(size);IntervalVector bands(size);
      for(int j=0;j<size;j++){part.set_ref(j,*nodes[first+start+j]);bands[j]=ranges[start+j];}
      Variable* local=new Variable(18);Array<const ExprSymbol> old_args(1),new_args(1);
      old_args.set_ref(0,theta);new_args.set_ref(0,*local);ExprCopy copier;
      const ExprNode& copied=copier.copy(old_args,new_args,ExprVector::new_col(part));
      Function* fn=new Function(*local,copied);first_cs.push_back(new CtcFwdBwd(*fn,bands));
    }
  }
  Sequence first_hc4(first_cs);
  System* system=nullptr;CtcAcid* acid=nullptr;CtcPolytopeHull* polytope=nullptr;
  if(strategy=="acid"||strategy=="acid_stateless"||strategy=="polytope"||strategy=="hybrid"){
    SystemFactory factory;factory.add_var(theta,prior);
    for(int id:outputs){
      const ExprNode& expression=*nodes[id];Interval band=ranges[id-first];
      factory.add_ctr(expression>=band.lb());factory.add_ctr(expression<=band.ub());
    }
    system=new System(factory);
    if(strategy=="acid")acid=new CtcAcid(*system,hc4,false,slices,1,1e-10);
    else if(strategy!="acid_stateless"){
      auto linearizer=new LinearizerXTaylor(*system,LinearizerXTaylor::RELAX,LinearizerXTaylor::INF,LinearizerXTaylor::HANSEN);
      polytope=new CtcPolytopeHull(*linearizer,100,1,1e-9);
    }
  }
  auto contract=[&](IntervalVector& b){
    if(t0_strategy){
      zero_time->contract(b,strategy=="zero_time_beam"||strategy=="zero_time_beam_then_hc4");
      if(!b.is_empty()&&(strategy=="zero_time_then_hc4"||strategy=="zero_time_beam_then_hc4"))hc4.contract(b);
      return;
    }
    if(strategy=="firstpoint_then_hc4"){
      first_hc4.contract(b);if(b.is_empty())return;
      Ctc3BCid one(first_hc4,slices,1,18,1e-10);one.contract(b);
      if(!b.is_empty())hc4.contract(b);return;
    }
    hc4.contract(b);if(b.is_empty())return;
    if(strategy=="3bcid"||strategy=="hybrid")shaving.contract(b);
    if(strategy=="3bcid_stateless"){Ctc3BCid one(hc4,slices,1,18,1e-10);one.contract(b);}
    if(strategy=="acid_stateless"){CtcAcid one(*system,hc4,false,slices,1,1e-10);one.contract(b);}
    if(!b.is_empty()&&acid)acid->contract(b);
    if(!b.is_empty()&&polytope)polytope->contract(b);
  };
  std::cerr<<"function_ready "<<elapsed(total)<<" nodes="<<total_nodes<<" chunks="<<fs.size()<<"\n";
  std::cerr<<"contractor_ready "<<elapsed(total)<<"\n";
  const int rounds=std::stoi(argv[3]);const double seconds=std::stod(argv[4]);
  const int max_boxes=argc>5?std::stoi(argv[5]):1;
  std::cout<<std::setprecision(17);auto run=Clock::now();
  if(mode=="replay"){
    if(argc<8)return 11;std::ifstream replay(argv[7]);int events;replay>>tag>>events;
    if(tag!="RISLEY_IBEX_REPLAY_V1"||events<0)return 12;
    std::cout<<"{\"mode\":\"replay\",\"events\":[";
    for(int k=0;k<events;k++){
      unsigned long long id;int calls;replay>>id>>calls;IntervalVector box(18);
      if(calls<0)return 13;
      for(int j=0;j<18;j++){double lo=number(replay),hi=number(replay);if(lo>hi)return 14;box[j]=Interval(lo,hi);}
      if(!replay)return 15;
      for(int j=0;j<calls&&!box.is_empty();j++)contract(box);
      if(k)std::cout<<",";std::cout<<"{\"id\":"<<id<<",\"empty\":"<<(box.is_empty()?"true":"false");
      if(!box.is_empty()){std::cout<<",\"contracted\":";box_json(std::cout,box);}std::cout<<"}";
    }
    std::cout<<"],\"seconds\":"<<elapsed(run)<<"}\n";return 0;
  }
  IntervalVector initial=mode=="point"?candidate:prior;
  if(mode=="point"){
    double max_rad=0;int nonoverlap=0;
    for(size_t k=0;k<fs.size();k++){
      auto evaluation=fs[k]->eval_vector(initial);
      for(int id:outputs){int j=id-first;if(j/(int)chunk!=(int)k)continue;max_rad=std::max(max_rad,evaluation[j%chunk].rad());if((evaluation[j%chunk]&ranges[j]).is_empty())nonoverlap++;}
    }
    std::cerr<<"point_evaluated "<<elapsed(run)<<"\n";
    for(int k=0;k<rounds&&!initial.is_empty()&&elapsed(run)<seconds;k++)contract(initial);
    std::cout<<"{\"mode\":\"point\",\"setup_seconds\":"<<elapsed(total)-elapsed(run)<<",\"seconds\":"<<elapsed(run)
      <<",\"empty\":"<<(initial.is_empty()?"true":"false")<<",\"max_output_interval_radius\":"<<max_rad
      <<",\"output_band_nonoverlap\":"<<nonoverlap<<",\"variables\":18,\"nodes\":"<<total_nodes<<",\"chunks\":"<<fs.size()<<"}\n";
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
    <<",\"frontier_count\":"<<queue.size()<<",\"next_id\":"<<next_id<<",\"complete_cover\":"<<(queue.empty()?"true":"false")<<",\"variables\":18,\"nodes\":"<<total_nodes<<",\"chunks\":"<<fs.size()<<",\"frontier\":[";
  for(size_t k=0;k<queue.size();k++){if(k)std::cout<<",";std::cout<<"{\"id\":"<<queue[k].id<<",\"box\":";box_json(std::cout,queue[k].box);std::cout<<"}";}std::cout<<"]}\n";
}
