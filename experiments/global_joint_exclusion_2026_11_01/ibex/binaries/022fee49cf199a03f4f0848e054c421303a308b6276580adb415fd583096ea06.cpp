// Exact sparse half-speed refinement proposal of predecessor phase-mask cells.
// Every predecessor speed box is covered by8closed .005Hz children; no dense cube.
// Runtime caps are bound externally to a verified optical certificate. No floating proof arithmetic.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
constexpr int M=1400,CATEGORIES=2800,BINS=1400;constexpr int64_t Q=int64_t(1)<<30;
struct Range{int64_t lo,hi;};using Row=std::array<int64_t,5>;
int64_t floor_div(int64_t a,int64_t b){int64_t q=a/b,r=a%b;return q-(r<0);}
int64_t ceil_div(int64_t a,int64_t b){int64_t q=a/b,r=a%b;return q+(r>0);}
int modulo(int64_t a){int r=int(a%8000);return r<0?r+8000:r;}
std::array<Range,8000> table;
Range sine(int64_t lo,int64_t hi){
 if(lo>hi)throw std::runtime_error("reversed phase interval");
 if(hi-lo>=8000)return {-Q,Q};
 Range a=table[modulo(lo)],b=table[modulo(hi)];Range r{std::min(a.lo,b.lo),std::max(a.hi,b.hi)};
 if(ceil_div(lo-2000,8000)<=floor_div(hi-2000,8000))r.hi=Q;
 if(ceil_div(lo-6000,8000)<=floor_div(hi-6000,8000))r.lo=-Q;
 return r;
}
Range rotor(int n,const Row&r,int half){
 int64_t a=(r[1]+r[2])*n+(half?0:-400),b=(r[1]+r[2])*(n+1)+(half?400:0);
 if(r[0]==1){a+=2000;b+=2000;}
 Range A=sine(a,b),B=sine(std::min((r[1]-r[2])*n,(r[1]-r[2])*(n+1)),std::max((r[1]-r[2])*n,(r[1]-r[2])*(n+1)));
 std::array<int64_t,4> p{A.lo*B.lo,A.lo*B.hi,A.hi*B.lo,A.hi*B.hi};
 int64_t lo=*std::min_element(p.begin(),p.end()),hi=*std::max_element(p.begin(),p.end());
 return r[0]==0?Range{floor_div(-2*hi,Q),ceil_div(-2*lo,Q)}:Range{floor_div(2*lo,Q),ceil_div(2*hi,Q)};
}
void face_bounds(const Row&r,std::array<int64_t,CATEGORIES>&out,int half){
 int64_t S=table[400].hi;
 for(int b=0;b<BINS;b++){
  Range d=rotor(b-700,r,half);
  for(int orthant=0;orthant<2;orthant++){
   int sign=int(r[3])*(orthant?1:-1);int64_t upper=std::max(int64_t(0),sign==1?d.hi:-d.lo);
   out[orthant*BINS+b]=ceil_div(S*upper,Q);
  }
 }
}
template<class T>std::vector<T> read_all(const std::string&path){
 std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("input missing");
 auto bytes=f.tellg();if(bytes<0||uint64_t(bytes)%sizeof(T))throw std::runtime_error("input alignment");
 std::vector<T> values(size_t(bytes)/sizeof(T));f.seekg(0);f.read(reinterpret_cast<char*>(values.data()),bytes);
 if(!f)throw std::runtime_error("input truncated");return values;
}
struct ParentState{uint32_t key,mask;};
struct State{uint64_t key;uint32_t mask;};
static_assert(sizeof(ParentState)==8 && sizeof(Range)==16 && sizeof(Row)==40,
 "Input wire layouts require exact integer sizes; output fields are serialized separately");
int main(int argc,char**argv){
 if(argc!=10)throw std::runtime_error("parent_key_masks sine8000 rows output_prefix seconds max_rows cap1 cap2 cap3");
 std::array<int64_t,3> caps;for(int j=0;j<3;j++){caps[j]=std::stoll(argv[7+j]);if(caps[j]<=0||caps[j]>4096)throw std::runtime_error("caps must be positive integers <=4096");}
 uint32_t endian=1;if(*reinterpret_cast<unsigned char*>(&endian)!=1)throw std::runtime_error("little endian required");
 auto t=read_all<Range>(argv[2]);if(t.size()!=8000)throw std::runtime_error("8000 sine ranges required");
 for(size_t i=0;i<t.size();i++){if(t[i].lo< -Q||t[i].hi>Q||t[i].lo>t[i].hi)throw std::runtime_error("sine range invalid");table[i]=t[i];}
 auto rows=read_all<Row>(argv[3]);
 for(const auto&r:rows)if(r[0]<0||r[0]>1||r[1]<=r[2]||r[2]<0||r[1]>=200||(r[3]!=-1&&r[3]!=1)||r[4]<=0)throw std::runtime_error("row invalid");
 auto parents=read_all<ParentState>(argv[1]);uint64_t parent_phases=0;
 std::vector<State> remaining;remaining.reserve(8*parents.size());
 for(size_t p=0;p<parents.size();p++){
  const ParentState &v=parents[p];
  if(uint64_t(v.key)>=uint64_t(M)*M*M||(p&&v.key<=parents[p-1].key)||v.mask==0||v.mask>255)throw std::runtime_error("input parent key/mask outside domain or not distinct sorted");
  parent_phases+=__builtin_popcount(v.mask);
  for(unsigned child=0;child<8;child++)remaining.push_back({uint64_t(v.key)*8+child,v.mask});
 }
 uint64_t parent_native=parents.size(),original_native=remaining.size(),initial_phases=8*parent_phases,phase_remaining=initial_phases,removed_count=0;
 parents.clear();parents.shrink_to_fit();size_t processed=0;std::string prefix=argv[4];
 std::ofstream removed(prefix+".removed.bin",std::ios::binary),progress(prefix+".progress.jsonl");
 if(!removed||!progress)throw std::runtime_error("output unavailable");
 double seconds=std::stod(argv[5]);size_t limit=std::stoull(argv[6]);auto started=std::chrono::steady_clock::now();
 std::array<std::array<int64_t,CATEGORIES>,2> bounds;
 for(size_t ri=0;ri<rows.size()&&ri<limit&&!remaining.empty();ri++){
  if(std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()>=seconds)break;
  for(int half=0;half<2;half++)face_bounds(rows[ri],bounds[half],half);
  size_t kept=0;uint64_t before=removed_count;int64_t threshold=rows[ri][4];
  for(State state:remaining){
   uint32_t parent=uint32_t(state.key/8),child=uint32_t(state.key%8);
   uint32_t pk=parent%M,ij=parent/M,pj=ij%M,pi=ij/M,active=state.mask;
   uint32_t i=(pi/700)*1400+2*(pi%700)+(child&1),j=(pj/700)*1400+2*(pj%700)+((child>>1)&1),k=(pk/700)*1400+2*(pk%700)+((child>>2)&1);
   while(active){unsigned phase=__builtin_ctz(active);active&=active-1;
    int64_t upper=caps[0]*bounds[phase&1][i]+caps[1]*bounds[(phase>>1)&1][j]+caps[2]*bounds[(phase>>2)&1][k];
    if(upper<threshold){uint32_t witness[2]={phase,uint32_t(ri)};removed.write(reinterpret_cast<char*>(&state.key),8);removed.write(reinterpret_cast<char*>(witness),8);state.mask&=~(uint32_t(1)<<phase);removed_count++;phase_remaining--;}
   }
   if(state.mask)remaining[kept++]=state;
  }
  remaining.resize(kept);processed=ri+1;
  progress<<"{\"row\":"<<ri<<",\"removed_phase_cells\":"<<(removed_count-before)<<",\"remaining_phase_cells\":"<<phase_remaining<<",\"remaining_native_cells\":"<<kept<<"}\n";
 }
 removed.flush();progress.flush();if(!removed||!progress)throw std::runtime_error("witness output failed");
 std::ofstream survivors(prefix+".remaining.bin",std::ios::binary);
 for(const State&state:remaining){survivors.write(reinterpret_cast<const char*>(&state.key),8);survivors.write(reinterpret_cast<const char*>(&state.mask),4);}
 survivors.flush();if(!survivors)throw std::runtime_error("survivor output failed");
 std::cout<<"{\"schema\":\"directed_magnitude_integer_fine_speed_scan.v1\",\"input_native_cells\":"<<original_native
 <<",\"input_phase_cells\":"<<initial_phases<<",\"processed_rows\":"<<processed<<",\"total_rows\":"<<rows.size()
 <<",\"removed_phase_cells\":"<<removed_count<<",\"remaining_phase_cells\":"<<phase_remaining
 <<",\"remaining_native_cells\":"<<remaining.size()<<",\"fully_removed_native_cells\":"<<original_native-remaining.size()
 <<",\"input_parent_native_cells\":"<<parent_native<<",\"input_parent_phase_cells\":"<<parent_phases<<",\"closed_speed_children_per_parent\":8,\"fine_key_encoding\":\"parent_key*8+speed_child;childbits=N1,N2,N3\",\"caps\":["<<caps[0]<<","<<caps[1]<<","<<caps[2]<<"],\"predecessor_masks_preserved\":true,\"phase_half_count\":2,\"phase_cell_count_per_native\":8,\"phase_index_bit_order\":\"ay1,ay2,ay3;0=[-18,0],1=[0,18]\""
 <<",\"predicate_integer_only\":true,\"complete_processed_row_prefix\":true,\"all_untested_survivors_retained\":true,\"global_recovery_proved\":false,\"seconds\":"
 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"}\n";
}
