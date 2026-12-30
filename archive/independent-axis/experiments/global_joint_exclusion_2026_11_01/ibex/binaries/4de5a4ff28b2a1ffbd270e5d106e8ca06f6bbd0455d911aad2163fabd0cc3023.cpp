// Actual-X comparison-chart derivative cover, trusted IBEX interval arithmetic.
// This proves at most one face partial. It does not assert temporal monotonicity.
#include "ibex.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace ibex;using I=Interval;using Box=std::array<I,7>;
struct Nonphysical{};
I checked(I v){if(v.is_empty())throw Nonphysical();return v;}
I meet(I a,const I&b){return checked(a&b);}
I root(const I&a){return checked(sqrt(a));}
double face_s,face_c;
struct Stage{I B,u,v,K,J,R,C,glass,A,T,W;};
Stage stage(I x,I u,I n,I floor,I gain,I vertical){
 I B=root(sqr(n)-sqr(x)),vin=root(1-sqr(x));
 I v=meet(root(1-sqr(u)),I(vertical.lb(),1));
 double upper=(root(sqr(n)-1+sqr(floor))-floor).ub();
 I L=meet(root(sqr(B-v)+sqr(u-x)),I((I(n.lb())-1).lb(),upper));
 I c=meet((B-v)/L,I(face_c,1)),s=meet((u-x)/L,I(-face_s,face_s));
 c=meet(c,root(1-sqr(s)));
 double qcap=root(1-sqr(floor)).ub();
 I q=meet((B*u-x*v)/L,I(-qcap,qcap));q=meet(q,c*x+s*B);
 I E=meet((B*v+x*u-1)/L,I(floor.lb(),1));E=meet(E,root(1-sqr(q)));E=meet(E,c*v-s*u);
 I D=meet((sqr(n)-B*v-x*u)/L,root(sqr(n)-sqr(q)));D=meet(D,E+L);D=meet(D,c*B-s*x);
 meet(c*q-s*E,u);meet(s*q+c*E,v);
 I qq=sqr(q),nn=sqr(n);
 I lo=(1-I(qq.ub()))/(I(nn.ub())-I(qq.ub()));
 I hi=(1-I(qq.lb()))/(I(nn.lb())-I(qq.lb()));
 I ratio=meet(I(lo.lb(),hi.ub()),sqr(E)/sqr(D));
 I W=sqr(B)*v*ratio;
 I K=meet(W/(vin*vin*vin),I(0,sqr(gain).ub())*v*v*v/(vin*vin*vin));
 I curvature=(sqr(n)-1)*(sqr(q)*v/(D*D*D)+c/(D*(D+E)));
 curvature=meet(curvature,I(0,(B/D).ub()));
 I J=-s*curvature,R=3*sqr(n)*v*ratio/B,C=B*(s*D+q*E*v)/sqr(D);
 I A=meet(B*E/(v*D),I(0,gain.ub()));
 return {B,u,v,K,J,R,C,x/B,A,u/v,W};
}
struct Result{int kind;double lower;}; // 0 unresolved,1 positive,2 nonphysical
Result enclose(const Box& b){try{
 I x=b[0],n1=b[4],n2=b[5],n3=b[6];
 Stage r1=stage(x,b[1],n1,I(0),I(41)/40,I(3)/5);
 Stage r2=stage(b[1],b[2],n2,I(1)/6,I(16)/15,I(7)/25);
 Stage r3=stage(b[2],b[3],n3,I(2)/5,I(6)/5,I(7)/20);
 I K32=meet(r3.K*r2.K,sqr(r2.A)*r3.W/(r1.v*r1.v*r1.v));
 I KR=meet(r3.K*r2.R,3*sqr(n2)*sqr(r2.A)*r3.W/(r2.B*r2.B*r2.B));
 I J32=r3.K*r2.J+r3.J*r2.A;
 I M2=r2.J*r1.A-r2.K*r1.C,L2=r2.K+r2.J*r1.T+1;
 I M=meet(r3.K*M2+r3.J*r2.A*r1.A,r1.A*J32-K32*r1.C);
 I L=meet(r3.K*L2+r3.J*(r2.A*r1.T+r2.T),K32+J32*r1.T+r3.K+r3.J*r2.T);
 I constant=3*J32*r2.glass+KR+3*r3.J*r3.glass+r3.R;
 I offset=6*x/root(1-sqr(x))+3*r1.glass;
 I lower=50-5*I(std::max(std::abs(M.lb()),std::abs(M.ub())))+I((M*offset).lb())
  +(L.lb()>=0?2:15)*I(L.lb())+I(constant.lb());
 if(lower.is_empty()||!std::isfinite(lower.lb()))return {0,-INFINITY};
 return {lower.lb()>0?1:0,lower.lb()};
 }catch(const Nonphysical&){return {2,0};}}
void boxout(std::ostream&o,const Box&b){o<<'[';for(int j=0;j<7;j++){if(j)o<<',';o<<'['<<b[j].lb()<<','<<b[j].ub()<<']';}o<<']';}
Box readbox(std::istream&in){Box b;for(int j=0;j<7;j++){std::string a,c;in>>a>>c;b[j]=I(std::stod(a),std::stod(c));}if(!in)throw std::runtime_error("truncated box");return b;}
const char*kind(int k){return k==1?"positive_derivative":k==2?"nonphysical":"unresolved";}
struct ProofCell{std::string path;Box box;};
int main(int argc,char**argv){
 if(argc<4)throw std::runtime_error("input cover|eval argument...");
 std::ifstream in(argv[1]);std::string header;in>>header;if(header!="FIRST_FACE_RAYS_V1")throw std::runtime_error("input format");
 Box initial=readbox(in);std::string s,c;in>>s>>c;face_s=std::stod(s);face_c=std::stod(c);
 if(!(face_s>0&&face_s<1&&face_c>0&&face_c<1))throw std::runtime_error("face caps");
 std::cout<<std::setprecision(17);std::string mode=argv[2];
 if(mode=="eval"){
  std::ifstream requests(argv[3]);size_t count;requests>>count;std::cout<<"[";
  for(size_t i=0;i<count;i++){Box b=readbox(requests);auto r=enclose(b);if(i)std::cout<<',';
   std::cout<<"{\"kind\":\""<<kind(r.kind)<<"\",\"lower\":";if(std::isfinite(r.lower))std::cout<<r.lower;else std::cout<<"null";std::cout<<'}';}
  std::cout<<"]\n";return 0;
 }
 if(mode!="cover"||argc!=7)throw std::runtime_error("cover seconds nodes log strategy");
 double seconds=std::stod(argv[3]);size_t maxnodes=std::stoull(argv[4]);std::ofstream log(argv[5]);log<<std::setprecision(17);
 std::string strategy=argv[6];if(strategy!="width"&&strategy!="ray_priority")throw std::runtime_error("strategy");
 std::array<double,7>w={1,1,1,1,1,1,1};if(strategy=="ray_priority")w={1,1,3,3,.25,.5,1};
 std::vector<ProofCell> stack{{"",initial}};size_t visited=0,positive=0,empty=0,splits=0;double minimum=INFINITY;
 auto started=std::chrono::steady_clock::now();
 while(!stack.empty()&&visited<maxnodes){
  if(visited%256==0&&std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()>=seconds)break;
  ProofCell cell=stack.back();stack.pop_back();auto r=enclose(cell.box);visited++;
  log<<"{\"path\":\""<<cell.path<<"\",\"kind\":\"";
  if(r.kind){log<<kind(r.kind)<<"\"";if(r.kind==1){positive++;minimum=std::min(minimum,r.lower);log<<",\"scaled_derivative_lower\":"<<r.lower;}else empty++;}
  else{
   int j=0;double score=-1;for(int d=0;d<7;d++){double z=w[d]*cell.box[d].diam()/initial[d].diam();if(z>score){score=z;j=d;}}
   double mid=cell.box[j].mid();if(!(cell.box[j].lb()<mid&&mid<cell.box[j].ub()))throw std::runtime_error("unsplittable unresolved cell");
   ProofCell left{cell.path+'0',cell.box},right{cell.path+'1',cell.box};left.box[j]=I(cell.box[j].lb(),mid);right.box[j]=I(mid,cell.box[j].ub());
   stack.push_back(right);stack.push_back(left);splits++;
   log<<"split\",\"dimension\":"<<j<<",\"midpoint\":"<<mid;
  }log<<"}\n";
 }
 log.flush();if(!log)throw std::runtime_error("cover log write failed");
 std::cout<<"{\"status\":\""<<(stack.empty()?"COMPLETE_FIRST_FACE_IBEX_COVER":"PARTIAL_FIRST_FACE_IBEX_COVER")
 <<"\",\"visited\":"<<visited<<",\"positive\":"<<positive<<",\"nonphysical\":"<<empty<<",\"split\":"<<splits
 <<",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<",\"minimum_positive_lower\":";
 if(std::isfinite(minimum))std::cout<<minimum;else std::cout<<"null";
 std::cout<<",\"root\":";boxout(std::cout,initial);std::cout<<",\"frontier\":[";
 for(size_t i=0;i<stack.size();i++){if(i)std::cout<<',';std::cout<<"{\"path\":\""<<stack[i].path<<"\",\"box\":";boxout(std::cout,stack[i].box);std::cout<<'}';}
 std::cout<<"],\"only_first_partial_proved\":"<<(stack.empty()?"true":"false")<<",\"global_recovery_proved\":false}\n";
}
