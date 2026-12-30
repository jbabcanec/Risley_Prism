// Exact sparse phase-eighth refinement on proved .0025Hz quarter-phase cells.
// Each surviving quarter-phase label has8closed phase-eighth children; speeds unchanged.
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
constexpr int M=1400,CATEGORIES=5600,BINS=2800;constexpr int64_t Q=int64_t(1)<<30;
struct Range{int64_t lo,hi;};using Row=std::array<int64_t,5>;
int64_t floor_div(int64_t a,int64_t b){int64_t q=a/b,r=a%b;return q-(r<0);}
int64_t ceil_div(int64_t a,int64_t b){int64_t q=a/b,r=a%b;return q+(r>0);}
int modulo(int64_t a){int r=int(a%16000);return r<0?r+16000:r;}
std::array<Range,16000> table;
Range sine(int64_t lo,int64_t hi){
 if(lo>hi)throw std::runtime_error("reversed phase interval");
 if(hi-lo>=16000)return {-Q,Q};
 Range a=table[modulo(lo)],b=table[modulo(hi)];Range r{std::min(a.lo,b.lo),std::max(a.hi,b.hi)};
 if(ceil_div(lo-4000,16000)<=floor_div(hi-4000,16000))r.hi=Q;
 if(ceil_div(lo-12000,16000)<=floor_div(hi-12000,16000))r.lo=-Q;
 return r;
}
Range rotor(int n,const Row&r,int quarter){
 int64_t a=(r[1]+r[2])*n+(-800+200*quarter),b=(r[1]+r[2])*(n+1)+(-600+200*quarter);
 if(r[0]==1){a+=4000;b+=4000;}
 Range A=sine(a,b),B=sine(std::min((r[1]-r[2])*n,(r[1]-r[2])*(n+1)),std::max((r[1]-r[2])*n,(r[1]-r[2])*(n+1)));
 std::array<int64_t,4> p{A.lo*B.lo,A.lo*B.hi,A.hi*B.lo,A.hi*B.hi};
 int64_t lo=*std::min_element(p.begin(),p.end()),hi=*std::max_element(p.begin(),p.end());
 return r[0]==0?Range{floor_div(-2*hi,Q),ceil_div(-2*lo,Q)}:Range{floor_div(2*lo,Q),ceil_div(2*hi,Q)};
}
void face_bounds(const Row&r,std::array<int64_t,CATEGORIES>&out,int quarter){
 int64_t S=table[800].hi;
 for(int b=0;b<BINS;b++){
  Range d=rotor(b-1400,r,quarter);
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
struct ParentState{uint64_t key,mask;};
struct State{uint64_t key;uint32_t phase;};
static_assert(sizeof(Range)==16 && sizeof(Row)==40 && sizeof(ParentState)==16,
 "Input wire layouts require exact integer sizes; output fields are serialized separately");
int main(int argc,char**argv){
 if(argc!=10)throw std::runtime_error("fine_key_quarter_masks sine16000 rows output_prefix seconds max_rows cap1 cap2 cap3");
 std::array<int64_t,3> caps;for(int j=0;j<3;j++){caps[j]=std::stoll(argv[7+j]);if(caps[j]<=0||caps[j]>4096)throw std::runtime_error("caps must be positive integers <=4096");}
 uint32_t endian=1;if(*reinterpret_cast<unsigned char*>(&endian)!=1)throw std::runtime_error("little endian required");
 auto t=read_all<Range>(argv[2]);if(t.size()!=16000)throw std::runtime_error("16000 sine ranges required");
 for(size_t i=0;i<t.size();i++){if(t[i].lo< -Q||t[i].hi>Q||t[i].lo>t[i].hi)throw std::runtime_error("sine range invalid");table[i]=t[i];}
 auto rows=read_all<Row>(argv[3]);
 for(const auto&r:rows)if(r[0]<0||r[0]>1||r[1]<=r[2]||r[2]<0||r[1]>=200||(r[3]!=-1&&r[3]!=1)||r[4]<=0)throw std::runtime_error("row invalid");
 auto packed=read_all<ParentState>(argv[1]);
 uint64_t parent_phases=0,parent_native=packed.size();std::vector<State> remaining;
 uint64_t previous=0;
 for(size_t p=0;p<packed.size();p++){
  uint64_t key=packed[p].key,mask=packed[p].mask;
  if(key>=uint64_t(64)*M*M*M||(p&&key<=previous)||mask==0)throw std::runtime_error("input depth2 key/mask outside domain or not distinct sorted");
  previous=key;parent_phases+=__builtin_popcountll(mask);
  for(unsigned phase=0;phase<512;phase++){
   unsigned quarter=((phase&7)/2)+4*(((phase>>3)&7)/2)+16*(((phase>>6)&7)/2);
   if(mask&(uint64_t(1)<<quarter))remaining.push_back({key,phase});
  }
 }
 uint64_t original_native=parent_native,native_remaining=parent_native,initial_phases=8*parent_phases,phase_remaining=initial_phases,removed_count=0;
 if(remaining.size()!=initial_phases)throw std::runtime_error("phase expansion count mismatch");
 packed.clear();packed.shrink_to_fit();size_t processed=0;std::string prefix=argv[4];
 std::ofstream removed(prefix+".removed.bin",std::ios::binary),progress(prefix+".progress.jsonl");
 if(!removed||!progress)throw std::runtime_error("output unavailable");
 double seconds=std::stod(argv[5]);size_t limit=std::stoull(argv[6]);auto started=std::chrono::steady_clock::now();
 std::array<std::array<int64_t,CATEGORIES>,8> bounds;
 for(size_t ri=0;ri<rows.size()&&ri<limit&&!remaining.empty();ri++){
  if(std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()>=seconds)break;
  for(int eighth=0;eighth<8;eighth++)face_bounds(rows[ri],bounds[eighth],eighth);
  size_t kept=0;uint64_t kept_native=0,before=removed_count;int64_t threshold=rows[ri][4];
  for(State state:remaining){
   uint32_t parent=uint32_t(state.key/64),child0=uint32_t((state.key/8)%8),child1=uint32_t(state.key%8);
   uint32_t pk=parent%M,ij=parent/M,pj=ij%M,pi=ij/M;
   uint32_t i=(pi/700)*2800+4*(pi%700)+2*(child0&1)+(child1&1);
   uint32_t j=(pj/700)*2800+4*(pj%700)+2*((child0>>1)&1)+((child1>>1)&1);
   uint32_t k=(pk/700)*2800+4*(pk%700)+2*((child0>>2)&1)+((child1>>2)&1);
   unsigned phase=state.phase;
   int64_t upper=caps[0]*bounds[phase&7][i]+caps[1]*bounds[(phase>>3)&7][j]+caps[2]*bounds[(phase>>6)&7][k];
   if(upper<threshold){
    uint32_t witness[2]={phase,uint32_t(ri)};removed.write(reinterpret_cast<char*>(&state.key),8);removed.write(reinterpret_cast<char*>(witness),8);removed_count++;phase_remaining--;
   }else{
    if(kept==0||remaining[kept-1].key!=state.key)kept_native++;
    remaining[kept++]=state;
   }
  }
  remaining.resize(kept);native_remaining=kept_native;processed=ri+1;
  if(remaining.size()!=phase_remaining)throw std::runtime_error("phase accounting mismatch");
  progress<<"{\"row\":"<<ri<<",\"removed_phase_cells\":"<<(removed_count-before)<<",\"remaining_phase_cells\":"<<phase_remaining<<",\"remaining_native_cells\":"<<native_remaining<<"}\n";
 }
 removed.flush();progress.flush();if(!removed||!progress)throw std::runtime_error("witness output failed");
 std::ofstream survivors(prefix+".remaining.bin",std::ios::binary);
 for(const State&state:remaining){survivors.write(reinterpret_cast<const char*>(&state.key),8);survivors.write(reinterpret_cast<const char*>(&state.phase),4);}
 survivors.flush();if(!survivors)throw std::runtime_error("survivor output failed");
 std::cout<<"{\"schema\":\"directed_magnitude_integer_phase_eighth_scan.v1\",\"input_native_cells\":"<<original_native
 <<",\"input_phase_cells\":"<<initial_phases<<",\"processed_rows\":"<<processed<<",\"total_rows\":"<<rows.size()
 <<",\"removed_phase_cells\":"<<removed_count<<",\"remaining_phase_cells\":"<<phase_remaining
 <<",\"remaining_native_cells\":"<<native_remaining<<",\"fully_removed_native_cells\":"<<original_native-native_remaining
 <<",\"input_parent_native_cells\":"<<parent_native<<",\"input_parent_phase_cells\":"<<parent_phases<<",\"closed_phase_children_per_parent_label\":8,\"speed_depth\":2,\"speed_width\":\"1/400\",\"fine_key_encoding\":\"root=key//64;child0=(key//8)%8;child1=key%8\",\"caps\":["<<caps[0]<<","<<caps[1]<<","<<caps[2]<<"],\"predecessor_phase_membership_preserved\":true,\"phase_eighth_count\":8,\"phase_cell_count_per_native\":512,\"phase_width_degrees\":\"9/2\",\"phase_index_bit_order\":\"p=p1+8*p2+64*p3;each coordinate [-18+4.5*p,-13.5+4.5*p]\""
 <<",\"predicate_integer_only\":true,\"complete_processed_row_prefix\":true,\"all_untested_survivors_retained\":true,\"global_recovery_proved\":false,\"seconds\":"
 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"}\n";
}
