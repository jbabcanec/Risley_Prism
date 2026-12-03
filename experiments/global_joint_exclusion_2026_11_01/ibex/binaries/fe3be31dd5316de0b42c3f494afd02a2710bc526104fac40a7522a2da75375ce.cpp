// Hypothetical caps only: no native exclusion is proved by this diagnostic.
// Exact fixed-point proposal scan. Optical and integer proof replay are external.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
constexpr int M=1400,BINS=700,WORDS=22;constexpr int64_t Q=int64_t(1)<<30;
struct Range{int64_t lo,hi;};using Row=std::array<int64_t,5>;
int64_t floor_div(int64_t a,int64_t b){int64_t q=a/b,r=a%b;return q-(r<0);}
int64_t ceil_div(int64_t a,int64_t b){int64_t q=a/b,r=a%b;return q+(r>0);}
int modulo(int64_t a){int r=int(a%4000);return r<0?r+4000:r;}
std::array<Range,4000> table;
Range sine(int64_t lo,int64_t hi){
 if(lo>hi)throw std::runtime_error("reversed phase interval");
 if(hi-lo>=4000)return {-Q,Q};
 Range a=table[modulo(lo)],b=table[modulo(hi)];Range r{std::min(a.lo,b.lo),std::max(a.hi,b.hi)};
 if(ceil_div(lo-1000,4000)<=floor_div(hi-1000,4000))r.hi=Q;
 if(ceil_div(lo-3000,4000)<=floor_div(hi-3000,4000))r.lo=-Q;
 return r;
}
Range rotor(int n,const Row&r){
 int64_t a=(r[1]+r[2])*n-200,b=(r[1]+r[2])*(n+1)+200;
 if(r[0]==1){a+=1000;b+=1000;}
 Range A=sine(a,b),B=sine(std::min((r[1]-r[2])*n,(r[1]-r[2])*(n+1)),std::max((r[1]-r[2])*n,(r[1]-r[2])*(n+1)));
 std::array<int64_t,4> p{A.lo*B.lo,A.lo*B.hi,A.hi*B.lo,A.hi*B.hi};
 int64_t lo=*std::min_element(p.begin(),p.end()),hi=*std::max_element(p.begin(),p.end());
 return r[0]==0?Range{floor_div(-2*hi,Q),ceil_div(-2*lo,Q)}:Range{floor_div(2*lo,Q),ceil_div(2*hi,Q)};
}
void face_bounds(const Row&r,std::array<int64_t,M>&out){
 int64_t S=table[200].hi;
 for(int b=0;b<BINS;b++){
  Range d=rotor(b-350,r);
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
int main(int argc,char**argv){
 if(argc!=10)throw std::runtime_error("cube sine rows output_prefix seconds max_rows");
 uint32_t endian=1;if(*reinterpret_cast<unsigned char*>(&endian)!=1)throw std::runtime_error("little endian required");
 int64_t cap1=std::stoll(argv[7]),cap2=std::stoll(argv[8]),cap3=std::stoll(argv[9]);
 if(cap1<0||cap2<0||cap3<0||std::max({cap1,cap2,cap3})>4096)throw std::runtime_error("hypothetical caps outside safe arithmetic bound");
 auto t=read_all<Range>(argv[2]);if(t.size()!=4000)throw std::runtime_error("4000 sine ranges required");
 for(size_t i=0;i<t.size();i++){if(t[i].lo< -Q||t[i].hi>Q||t[i].lo>t[i].hi)throw std::runtime_error("sine range invalid");table[i]=t[i];}
 auto rows=read_all<Row>(argv[3]);
 for(const auto&r:rows)if(r[0]<0||r[0]>1||r[1]<=r[2]||r[2]<0||r[1]>=200||(r[3]!=-1&&r[3]!=1)||r[4]<=0)throw std::runtime_error("row invalid");
 auto remaining=read_all<uint32_t>(argv[1]);
 for(size_t p=0;p<remaining.size();p++)if(uint64_t(remaining[p])>=uint64_t(M)*M*M||(p&&remaining[p]<=remaining[p-1]))throw std::runtime_error("invalid input keys");
 size_t original=remaining.size(),processed=0,removed_count=0;std::string prefix=argv[4];
 std::ofstream removed(prefix+".removed.bin",std::ios::binary),progress(prefix+".progress.jsonl");
 if(!removed||!progress)throw std::runtime_error("output unavailable");
 double seconds=std::stod(argv[5]);size_t limit=std::stoull(argv[6]);auto started=std::chrono::steady_clock::now();
 std::array<int64_t,M> bounds;
 for(size_t ri=0;ri<rows.size()&&ri<limit&&!remaining.empty();ri++){
  if(std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()>=seconds)break;
  face_bounds(rows[ri],bounds);size_t kept=0,before=remaining.size();int64_t threshold=rows[ri][4];
  for(uint32_t key:remaining){
   uint32_t k=key%M,ij=key/M,j=ij%M,i=ij/M;
   int64_t upper=cap1*bounds[i]+cap2*bounds[j]+cap3*bounds[k];
   if(upper<threshold){uint32_t witness[2]={key,uint32_t(ri)};removed.write(reinterpret_cast<char*>(witness),8);removed_count++;}
   else remaining[kept++]=key;
  }
  remaining.resize(kept);processed=ri+1;
  progress<<"{\"row\":"<<ri<<",\"removed\":"<<(before-kept)<<",\"remaining\":"<<kept<<"}\n";
 }
 removed.flush();progress.flush();if(!removed||!progress)throw std::runtime_error("witness output failed");
 std::ofstream survivors(prefix+".remaining.bin",std::ios::binary);survivors.write(reinterpret_cast<char*>(remaining.data()),remaining.size()*4);survivors.flush();
 if(!survivors)throw std::runtime_error("survivor output failed");
 std::cout<<"{\"schema\":\"HYPOTHETICAL_CAPS_NO_PROOF.v1\",\"original_retained\":"<<original
 <<",\"processed_rows\":"<<processed<<",\"total_rows\":"<<rows.size()<<",\"removed\":"<<removed_count
 <<",\"remaining\":"<<remaining.size()<<",\"predicate_integer_only\":true,\"complete_processed_row_prefix\":true"
 <<",\"all_untested_survivors_retained\":true,\"global_recovery_proved\":false,\"seconds\":"
 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"}\n";
}
