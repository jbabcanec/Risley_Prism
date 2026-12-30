// Shared-amplitude signed necessary rows on proved .0025Hz phase-eighth cells.
// Original amplitude bounds are contracted only by exact necessary inequalities.
// Runtime caps are bound externally to a verified optical certificate. No floating proof arithmetic.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
constexpr int M=1400,CATEGORIES=11200,BINS=5600;constexpr int64_t Q=int64_t(1)<<30;
struct Range{int64_t lo,hi;};using Row=std::array<int64_t,5>;
int64_t floor_div(int64_t a,int64_t b){int64_t q=a/b,r=a%b;return q-(r<0);}
int64_t ceil_div(int64_t a,int64_t b){int64_t q=a/b,r=a%b;return q+(r>0);}
int modulo(int64_t a){int r=int(a%32000);return r<0?r+32000:r;}
std::array<Range,32000> table;
Range sine(int64_t lo,int64_t hi){
 if(lo>hi)throw std::runtime_error("reversed phase interval");
 if(hi-lo>=32000)return {-Q,Q};
 Range a=table[modulo(lo)],b=table[modulo(hi)];Range r{std::min(a.lo,b.lo),std::max(a.hi,b.hi)};
 if(ceil_div(lo-8000,32000)<=floor_div(hi-8000,32000))r.hi=Q;
 if(ceil_div(lo-24000,32000)<=floor_div(hi-24000,32000))r.lo=-Q;
 return r;
}
Range rotor(int n,const Row&r,int phase,int width){
 int64_t a=(r[1]+r[2])*n+(-1600+200*phase),b=(r[1]+r[2])*(n+width)+(-1400+200*phase);
 if(r[0]==1){a+=8000;b+=8000;}
 Range A=sine(a,b),B=sine(std::min((r[1]-r[2])*n,(r[1]-r[2])*(n+width)),std::max((r[1]-r[2])*n,(r[1]-r[2])*(n+width)));
 std::array<int64_t,4> p{A.lo*B.lo,A.lo*B.hi,A.hi*B.lo,A.hi*B.hi};
 int64_t lo=*std::min_element(p.begin(),p.end()),hi=*std::max_element(p.begin(),p.end());
 return r[0]==0?Range{floor_div(-2*hi,Q),ceil_div(-2*lo,Q)}:Range{floor_div(2*lo,Q),ceil_div(2*hi,Q)};
}
void rotor_uppers(const Row&r,std::array<int64_t,CATEGORIES>&out,int phase,int width){
 for(int b=0;b<BINS;b++){
  Range d=rotor(b-2800,r,phase,width);
  for(int orthant=0;orthant<2;orthant++){
   int sign=int(r[3])*(orthant?1:-1);out[orthant*BINS+b]=sign==1?d.hi:-d.lo;
  }
 }
}
using Wide=__int128;
Wide floor_ratio(Wide a,Wide b){if(b<0){a=-a;b=-b;}return a/b-(a%b<0);}
Wide ceil_ratio(Wide a,Wide b){if(b<0){a=-a;b=-b;}return a/b+(a%b>0);}
template<class T>std::vector<T> read_all(const std::string&path){
 std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("input missing");
 auto bytes=f.tellg();if(bytes<0||uint64_t(bytes)%sizeof(T))throw std::runtime_error("input alignment");
 std::vector<T> values(size_t(bytes)/sizeof(T));f.seekg(0);f.read(reinterpret_cast<char*>(values.data()),bytes);
 if(!f)throw std::runtime_error("input truncated");return values;
}
struct State{uint64_t key;uint32_t phase;std::array<int64_t,3> lo,hi;};
std::array<unsigned,3> coordinates(uint64_t key){
 uint64_t oldkey=key/2;unsigned bit=unsigned(key%2);
 uint32_t parent=uint32_t(oldkey/64),child0=uint32_t((oldkey/8)%8),child1=uint32_t(oldkey%8);
 uint32_t pk=parent%M,ij=parent/M,pj=ij%M,pi=ij/M;
 std::array<unsigned,3> old{(pi/700)*2800+4*(pi%700)+2*(child0&1)+(child1&1),
  (pj/700)*2800+4*(pj%700)+2*((child0>>1)&1)+((child1>>1)&1),
  (pk/700)*2800+4*(pk%700)+2*((child0>>2)&1)+((child1>>2)&1)};
 std::array<unsigned,3> result;for(int j=0;j<3;j++)result[j]=(old[j]/2800)*5600+2*(old[j]%2800)+(j==0?bit:0);
 return result;
}
void event(std::ofstream&file,const State&s,uint32_t step,uint32_t kind,int64_t lo=0,int64_t hi=0){
 file.write(reinterpret_cast<const char*>(&s.key),8);file.write(reinterpret_cast<const char*>(&s.phase),4);
 file.write(reinterpret_cast<const char*>(&step),4);file.write(reinterpret_cast<const char*>(&kind),4);
 file.write(reinterpret_cast<const char*>(&lo),8);file.write(reinterpret_cast<const char*>(&hi),8);
}
int main(int argc,char**argv){
 if(argc!=15)throw std::runtime_error("labels sine32000 rows prefix seconds max_rows passes upper1 upper2 upper3 lower1 lower2 lower3 row_offset");
 std::array<int64_t,3> upper,lower;
 for(int j=0;j<3;j++){
  upper[j]=std::stoll(argv[8+j]);lower[j]=std::stoll(argv[11+j]);
  if(lower[j]<0||lower[j]>upper[j]||upper[j]>4096)throw std::runtime_error("partial bounds invalid");
 }
 uint32_t endian=1;if(*reinterpret_cast<unsigned char*>(&endian)!=1)throw std::runtime_error("little endian required");
 auto t=read_all<Range>(argv[2]);if(t.size()!=32000)throw std::runtime_error("32000 sine ranges required");
 for(size_t i=0;i<t.size();i++){if(t[i].lo< -Q||t[i].hi>Q||t[i].lo>t[i].hi)throw std::runtime_error("sine range invalid");table[i]=t[i];}
 auto rows=read_all<Row>(argv[3]);size_t row_offset=std::stoull(argv[14]);if(row_offset>=rows.size())throw std::runtime_error("Invalid cyclic row offset");
 for(const auto&r:rows)if(r[0]<0||r[0]>1||r[1]<=r[2]||r[2]<0||r[1]>=200||(r[3]!=-1&&r[3]!=1)||r[4]<=0)throw std::runtime_error("row invalid");
 auto raw=read_all<unsigned char>(argv[1]);if(raw.size()%60)throw std::runtime_error("inherited amplitude wire alignment");
 int64_t S=table[1600].hi;std::vector<State> states;states.reserve(raw.size()/60);
 for(size_t at=0;at<raw.size();at+=60){
  uint64_t key=0;uint32_t phase=0;for(unsigned k=0;k<8;k++)key|=uint64_t(raw[at+k])<<(8*k);
  for(unsigned k=0;k<4;k++)phase|=uint32_t(raw[at+8+k])<<(8*k);
  if(key>=uint64_t(128)*M*M*M||phase>=4096)throw std::runtime_error("input label outside domain");
  if(!states.empty()&&(key<states.back().key||(key==states.back().key&&phase<=states.back().phase)))throw std::runtime_error("labels must be sorted distinct");
  State inherited{key,phase,{0,0,0},{S,S,S}};
  for(int j=0;j<3;j++){
   std::memcpy(&inherited.lo[j],raw.data()+at+12+16*j,8);
   std::memcpy(&inherited.hi[j],raw.data()+at+20+16*j,8);
   if(inherited.lo[j]<0||inherited.lo[j]>inherited.hi[j]||inherited.hi[j]>S)throw std::runtime_error("Invalid inherited necessary amplitude bounds");
  }
  states.push_back(inherited);
 }
 const uint64_t initial=states.size();raw.clear();raw.shrink_to_fit();
 std::string prefix=argv[4];std::ofstream trace(prefix+".trace.bin",std::ios::binary),progress(prefix+".progress.jsonl");
 if(!trace||!progress)throw std::runtime_error("output unavailable");
 double seconds=std::stod(argv[5]);size_t limit=std::min(rows.size(),size_t(std::stoull(argv[6]))),passes=std::stoull(argv[7]);
 if(passes>8||limit*passes>=uint64_t(1)<<32)throw std::runtime_error("bounded step count required");
 auto started=std::chrono::steady_clock::now();std::array<std::array<std::array<int64_t,CATEGORIES>,16>,2> bounds;
 uint64_t updates=0,removed=0;size_t processed=0;bool stop=false;
 for(size_t pass=0;pass<passes&&!stop&&!states.empty();pass++){
  uint64_t initial_updates=updates,initial_removed=removed;
  for(size_t ri=0;ri<limit&&!states.empty();ri++){
   size_t row_index=(ri+row_offset)%rows.size();
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()>=seconds){stop=true;break;}
   for(int p=0;p<16;p++){rotor_uppers(rows[row_index],bounds[0][p],p,1);rotor_uppers(rows[row_index],bounds[1][p],p,2);}
   uint32_t step=uint32_t(pass*limit+ri);size_t kept=0;uint64_t before_updates=updates,before_removed=removed;
   Wide rhs=Wide(rows[row_index][4])*Q;
   for(State state:states){
    auto index=coordinates(state.key);std::array<int64_t,3> c;Wide support=0;
    for(int j=0;j<3;j++){
     int64_t h=bounds[j==0?0:1][(state.phase>>(4*j))&15][index[j]];c[j]=(h>=0?upper[j]:lower[j])*h;
     support+=Wide(c[j])*(c[j]>=0?state.hi[j]:state.lo[j]);
    }
    if(support<rhs){event(trace,state,step,3);removed++;continue;}
    for(int j=0;j<3;j++){
     if(c[j]==0)continue;
     Wide other=support-Wide(c[j])*(c[j]>0?state.hi[j]:state.lo[j]);
     if(c[j]>0){Wide value=floor_ratio(rhs-other,c[j]);if(value>state.lo[j]){
       if(value>state.hi[j])throw std::runtime_error("inconsistent lower contraction");
       state.lo[j]=int64_t(value);event(trace,state,step,uint32_t(j),state.lo[j],state.hi[j]);updates++;
     }}else{Wide value=ceil_ratio(rhs-other,c[j]);if(value<state.hi[j]){
       if(value<state.lo[j])throw std::runtime_error("inconsistent upper contraction");
       state.hi[j]=int64_t(value);event(trace,state,step,uint32_t(j),state.lo[j],state.hi[j]);updates++;
     }}
    }
    states[kept++]=state;
   }
   states.resize(kept);processed=step+1;
   progress<<"{\"step\":"<<step<<",\"row\":"<<row_index<<",\"updates\":"<<updates-before_updates<<",\"removed\":"<<removed-before_removed<<",\"remaining\":"<<states.size()<<"}\n";
  }
  if(updates==initial_updates&&removed==initial_removed)break;
 }
 trace.flush();progress.flush();if(!trace||!progress)throw std::runtime_error("trace output failed");
 std::ofstream out(prefix+".remaining.bin",std::ios::binary);uint64_t native=0;uint64_t last=0;
 for(const auto&s:states){
  if(native==0||s.key!=last){native++;last=s.key;}
  out.write(reinterpret_cast<const char*>(&s.key),8);out.write(reinterpret_cast<const char*>(&s.phase),4);
  for(int j=0;j<3;j++){out.write(reinterpret_cast<const char*>(&s.lo[j]),8);out.write(reinterpret_cast<const char*>(&s.hi[j]),8);}
 }
 out.flush();if(!out)throw std::runtime_error("survivor output failed");
 std::cout<<"{\"schema\":\"signed_shared_amplitude_integer_first_speed.v1\",\"input_phase_cells\":"<<initial<<",\"removed_phase_cells\":"<<removed
 <<",\"remaining_phase_cells\":"<<states.size()<<",\"remaining_native_cells\":"<<native<<",\"bound_updates\":"<<updates<<",\"processed_steps\":"<<processed
 <<",\"row_offset\":"<<row_offset<<",\"rows_per_pass\":"<<limit<<",\"requested_passes\":"<<passes<<",\"total_rows\":"<<rows.size()<<",\"upper_caps\":["<<upper[0]<<","<<upper[1]<<","<<upper[2]
 <<"],\"lower_caps\":["<<lower[0]<<","<<lower[1]<<","<<lower[2]<<"],\"initial_amplitude_global_envelope\":[0,"<<S
 <<"],\"integer_scale\":"<<Q<<",\"integer_support_bits\":128,\"inherited_necessary_amplitude_bounds\":true,\"all_untested_survivors_retained\":true,\"global_recovery_proved\":false,\"seconds\":"
 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"}\n";
}
