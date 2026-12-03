// Conditional pair-order cube union. Exact unsigned bit operations only.
// The face-monotonicity hypothesis is NOT established by this program.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){
 if(argc!=4)throw std::runtime_error("input output seconds");
 std::ifstream in(argv[1],std::ios::binary);uint32_t M,P;
 in.read((char*)&M,4);in.read((char*)&P,4);
 if(!in||M>2048||M<2||P>100000)throw std::runtime_error("header");
 size_t W=(M+63)/64;std::vector<uint64_t> cube(size_t(M)*M*W),mask(W);
 std::vector<unsigned> ids;size_t done=0;auto start=std::chrono::steady_clock::now();
 double seconds=std::stod(argv[3]);
 for(size_t p=0;p<P;p++){
  in.read((char*)mask.data(),W*8);if(!in)throw std::runtime_error("input truncated");
  if(M%64 && (mask.back()>>(M%64)))throw std::runtime_error("padding bits");
  ids.clear();for(size_t w=0;w<W;w++){uint64_t b=mask[w];while(b){unsigned t=__builtin_ctzll(b);ids.push_back(w*64+t);b&=b-1;}}
  // Exclusion is symmetric in the three (wedge-sign, speed-bin) choices.
  for(size_t ii=0;ii<ids.size();ii++)for(size_t jj=ii;jj<ids.size();jj++){
   auto out=cube.data()+(size_t(ids[ii])*M+ids[jj])*W;
   for(size_t w=0;w<W;w++)out[w]|=mask[w];
  }
  done=p+1;
  if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=seconds)break;
 }
 for(size_t i=0;i<M;i++)for(size_t j=0;j<i;j++)
  std::copy_n(cube.data()+(j*M+i)*W,W,cube.data()+(i*M+j)*W);
 std::ofstream out(argv[2],std::ios::binary);out.write((char*)&M,4);uint32_t d=done;out.write((char*)&d,4);
 out.write((char*)cube.data(),cube.size()*8);if(!out)throw std::runtime_error("output write");
 std::cout<<"{\"processed_pair_rows\":"<<done<<",\"total_pair_rows\":"<<P
 <<",\"complete\":"<<(done==P?"true":"false")<<",\"seconds\":"
 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"}\n";
}
