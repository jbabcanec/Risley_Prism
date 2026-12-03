// Output-conditioned first-face derivative upper-cover proposer.
// A completed tree still requires independent exact Python leaf replay.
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
I cube(const I&a){return a*a*a;}
double face_s,face_c,output_radius;
struct Stage{I B,u,v,K,J,R,C,glass,A,T,W,s,c,E,q,D;};
Stage stage(I x,I u,I n,I floor,I gain,I vertical,I lower_gain){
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
 I K=meet(W/cube(vin),I(0,sqr(gain).ub())*cube(v)/cube(vin));
 I curvature=(sqr(n)-1)*(sqr(q)*v/cube(D)+c/(D*(D+E)));
 curvature=meet(curvature,I(0,(B/D).ub()));
 I J=-s*curvature,R=3*sqr(n)*v*ratio/B,C=B*(s*D+q*E*v)/sqr(D);
 I A=meet(B*E/(v*D),I(lower_gain.lb(),gain.ub()));
 return {B,u,v,K,J,R,C,x/B,A,u/v,W,s,c,E,q,D};
}
I JA(const Stage&r,const I&n){
 I direct=r.J/(r.A*cube(r.v));
 I reduced=-r.s*(sqr(n)-1)*(sqr(r.q)/(r.B*r.E*r.v*sqr(r.D))
  +r.c/(r.B*r.E*sqr(r.v)*(r.D+r.E)));
 return meet(direct,reduced);
}
// The outward comparison face may exceed18deg by rounding. Check its
// whole expanded inverse cube explicitly before using monotonic endpoints.
I inverse_first_beam(I outgoing){
 I S(face_s),C=root(1-sqr(S)),U(.8),nlo(1.3),nhi(1.8);
 I elo=C*root(1-sqr(U))-S*U,Dlo=root(sqr(nlo)-1),Blo=C*Dlo-S;
 if(!(elo.lb()>.32&&Dlo.lb()>.83&&Blo.lb()>.4785))throw std::runtime_error("inverse first-ray comparison cube");
 auto endpoint=[&](double u,double sign){I s=I(sign)*S,v=root(1-sqr(I(u))),q=C*I(u)+s*v;
  I D=root(sqr(nhi)-sqr(q));return C*q-s*D;};
 I lo=endpoint(outgoing.lb(),1),hi=endpoint(outgoing.ub(),-1);
 return I(lo.lb(),hi.ub());
}
struct Result{int kind;double upper,lambda;}; // 0 unresolved,1 bounded,2 nonphysical,3 output infeasible
Result enclose(const Box&b){try{
 I x=b[0],n1=b[4],n2=b[5],n3=b[6];
 I u1=meet(b[1],I(-.8,.8));x=meet(x,inverse_first_beam(u1));
 Stage r1=stage(x,u1,n1,I(3)/10,I(41)/40,I(3)/5,I(59)/100);
 Stage r2=stage(u1,b[2],n2,I(1)/6,I(16)/15,I(7)/25,I(41)/100);
 Stage r3=stage(b[2],b[3],n3,I(2)/5,I(6)/5,I(7)/20,I(17)/25);
 I offset=6*x/root(1-sqr(x))+3*r1.glass;
 I a=r1.A*r2.A*r3.A,beta=r3.A*(r2.A*r1.T+r2.T),c=r3.T;
 I offsetY=a*offset+3*r3.A*r2.A*r2.glass+3*r3.A*r3.glass;
 I output=a*I(-5,5)+beta*I(2,15)+c*I(50,200)+offsetY;
 if(output.lb()>output_radius||output.ub()<-output_radius)return {3,0,0};
 // Necessary output strip contracts only the three affine geometry intervals.
 // Coefficients are interval enclosures; every actual same-ray extension remains.
 std::array<I,3> geometry{I(-5,5),I(2,15),I(50,200)},coefficients{a,beta,c};
 for(int pass=0;pass<2;pass++)for(int j=0;j<3;j++){
  if(coefficients[j].lb()<=0&&coefficients[j].ub()>=0)continue;
  I others=offsetY;
  for(int k=0;k<3;k++)if(k!=j)others+=coefficients[k]*geometry[k];
  geometry[j]=meet(geometry[j],(I(-output_radius,output_radius)-others)/coefficients[j]);
 }

 I gap1=meet(r1.D-r1.E,I((I(n1.lb())-1).lb(),root(sqr(n1)-1).ub()));
 I F0=r1.v*gap1/(r1.c*r1.E),factor=F0/(r2.A*r3.A*cube(r3.v));
 I fK32=F0*r2.A*r3.A/cube(r1.v),fK3=F0*r3.A/(r2.A*cube(r2.v));
 I JA2=JA(r2,n2),JA3=JA(r3,n3),fJ32=F0*(r3.A*JA2+JA3),fJ3=F0*JA3/r2.A;
 I fKR=meet(fK3*r2.R,F0*r3.A*3*sqr(n2)*r2.E/(sqr(r2.B)*r2.D*r2.v));
 I fR3=meet(factor*r3.R,F0*3*sqr(n3)*r3.E/(r2.A*sqr(r3.B)*r3.D*r3.v));
 I fM=r1.A*fJ32-fK32*r1.C,fL=fK32+fJ32*r1.T+fK3+fJ3*r2.T;
 std::vector<double> proposals{0};
 for(auto pair:std::array<std::pair<I,I>,3>{{{fM,a},{fL,beta},{factor,c}}}){
  double d=pair.second.mid();if(d!=0){double q=pair.first.mid()/d;if(std::isfinite(q))proposals.push_back(q);}}
 double best=INFINITY,chosen=0;
 for(double proposal:proposals){
  I lambda(proposal),CQ=fM-lambda*a,CJ=fJ32-lambda*r3.A*r2.A,C3=fJ3-lambda*r3.A;
  I gap=meet(fL-lambda*beta,fK32+CJ*r1.T+fK3+C3*r2.T);
  I remainder=CQ*offset+3*CJ*r2.glass+3*C3*r3.glass+fKR+fR3;
  I bound=CQ*geometry[0]+gap*geometry[1]+(factor-lambda*c)*geometry[2]+remainder+I(std::abs(proposal))*I(output_radius);
  if(!bound.is_empty()&&std::isfinite(bound.ub())&&bound.ub()<best){best=bound.ub();chosen=proposal;}
 }
 if(c.lb()>0||c.ub()<0){
  I rho=factor/c,CQ=fM-rho*a,CJ=fJ32-rho*r3.A*r2.A,C3=fJ3-rho*r3.A;
  I gap=fK32+CJ*r1.T+fK3+C3*r2.T;
  I remainder=CQ*offset+3*CJ*r2.glass+3*C3*r3.glass+fKR+fR3;
  I eliminated=CQ*geometry[0]+gap*geometry[1]+remainder+rho*I(-output_radius,output_radius);
  if(!eliminated.is_empty()&&std::isfinite(eliminated.ub())&&eliminated.ub()<best){best=eliminated.ub();chosen=0;}
 }
 return {best<=512?1:0,best,chosen};
 }catch(const Nonphysical&){return {2,0,0};}}
void boxout(std::ostream&o,const Box&b){o<<'[';for(int j=0;j<7;j++){if(j)o<<',';o<<'['<<b[j].lb()<<','<<b[j].ub()<<']';}o<<']';}
Box readbox(std::istream&in){Box b;for(int j=0;j<7;j++){std::string a,c;in>>a>>c;b[j]=I(std::stod(a),std::stod(c));}if(!in)throw std::runtime_error("truncated box");return b;}
const char*kind(int k){return k==1?"proved_upper":k==2?"nonphysical":k==3?"output_infeasible":"unresolved";}
struct ProofCell{std::string path;Box box;};
int main(int argc,char**argv){
 if(argc<4)throw std::runtime_error("input cover|eval argument...");
 std::ifstream in(argv[1]);std::string header;in>>header;if(header!="FIRST_FACE_UPPER_V6")throw std::runtime_error("input format");
 Box initial=readbox(in);std::string s,c,r;in>>s>>c>>r;face_s=std::stod(s);face_c=std::stod(c);output_radius=std::stod(r);
 if(!(face_s>0&&face_s<1&&face_c>0&&face_c<1&&output_radius>0&&std::isfinite(output_radius)))throw std::runtime_error("input caps");
 std::cout<<std::setprecision(17);std::string mode=argv[2];
 if(mode=="eval"){
  std::ifstream requests(argv[3]);size_t count;requests>>count;std::cout<<"[";
  for(size_t i=0;i<count;i++){Box b=readbox(requests);auto result=enclose(b);if(i)std::cout<<',';
   std::cout<<"{\"kind\":\""<<kind(result.kind)<<"\",\"upper\":";
   if(std::isfinite(result.upper))std::cout<<result.upper;else std::cout<<"null";
   std::cout<<",\"lambda\":"<<result.lambda<<'}';}
  std::cout<<"]\n";return 0;
 }
 if(mode!="cover"||argc!=7)throw std::runtime_error("cover seconds nodes log strategy");
 double seconds=std::stod(argv[3]);size_t maxnodes=std::stoull(argv[4]);std::ofstream log(argv[5]);log<<std::setprecision(17);
 std::string strategy=argv[6];if(strategy!="width"&&strategy!="ray_priority")throw std::runtime_error("strategy");
 std::array<double,7>w={1,1,1,1,1,1,1};if(strategy=="ray_priority")w={1,1,3,3,.25,.5,1};
 std::vector<ProofCell> stack{{"",initial}};size_t visited=0,bounded=0,empty=0,infeasible=0,splits=0;double maximum=-INFINITY;
 auto started=std::chrono::steady_clock::now();
 while(!stack.empty()&&visited<maxnodes){
  if(visited%256==0&&std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()>=seconds)break;
  ProofCell cell=stack.back();stack.pop_back();auto result=enclose(cell.box);visited++;
  log<<"{\"path\":\""<<cell.path<<"\",\"kind\":\"";
  if(result.kind){
   log<<kind(result.kind)<<"\"";
   if(result.kind==1){bounded++;maximum=std::max(maximum,result.upper);log<<",\"derivative_upper\":"<<result.upper<<",\"lambda\":"<<result.lambda;}
   else if(result.kind==2)empty++;else infeasible++;
  }else{
   int j=0;double score=-1;for(int d=0;d<7;d++){double z=w[d]*cell.box[d].diam()/initial[d].diam();if(z>score){score=z;j=d;}}
   double mid=cell.box[j].mid();if(!(cell.box[j].lb()<mid&&mid<cell.box[j].ub()))throw std::runtime_error("unsplittable unresolved cell");
   ProofCell left{cell.path+'0',cell.box},right{cell.path+'1',cell.box};left.box[j]=I(cell.box[j].lb(),mid);right.box[j]=I(mid,cell.box[j].ub());
   stack.push_back(right);stack.push_back(left);splits++;log<<"split\",\"dimension\":"<<j<<",\"midpoint\":"<<mid;
  }log<<"}\n";
 }
 log.flush();if(!log)throw std::runtime_error("cover log write failed");
 std::cout<<"{\"status\":\""<<(stack.empty()?"COMPLETE_FIRST_FACE_UPPER_IBEX_COVER":"PARTIAL_FIRST_FACE_UPPER_IBEX_COVER")
 <<"\",\"visited\":"<<visited<<",\"bounded\":"<<bounded<<",\"nonphysical\":"<<empty<<",\"output_infeasible\":"<<infeasible<<",\"split\":"<<splits
 <<",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<",\"maximum_proved_upper\":";
 if(std::isfinite(maximum))std::cout<<maximum;else std::cout<<"null";
 std::cout<<",\"root\":";boxout(std::cout,initial);std::cout<<",\"frontier\":[";
 for(size_t i=0;i<stack.size();i++){if(i)std::cout<<',';std::cout<<"{\"path\":\""<<stack[i].path<<"\",\"box\":";boxout(std::cout,stack[i].box);std::cout<<'}';}
 std::cout<<"],\"complete_exact_certificate_emitted\":false,\"global_recovery_proved\":false}\n";
}
