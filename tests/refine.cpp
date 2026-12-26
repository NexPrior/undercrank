#include "../src/resident.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace undercrank;
using namespace undercrank::detail;

int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("usage: test-refine checkpoint fixture");
    Checkpoint ck(argv[1]);
    ck.validate_pruned_h3();
    Stream stream;
    BlockWorkspace ws(129,1,stream);
    Buffer<float> tmp(129*D);
    bool ok=true;
    for (std::string name:{"text","random","long"}) {
        int rows=name=="long" ? 129 : 7;
        auto load=[&](const std::string& stage,std::size_t count) {
            auto path=std::filesystem::path(argv[2])/(name+"-"+stage+".ref");
            std::vector<float> values(count);
            std::ifstream file(path,std::ios::binary);
            if (std::filesystem::file_size(path)!=count*4 ||
                !file.read(reinterpret_cast<char*>(values.data()),count*4))
                throw std::runtime_error("invalid fixture: "+path.string());
            return values;
        };
        auto text=load("input",rows*5120);
        refine(ck,ws,text,rows,tmp.data(),[&](const char* key,const BF* data,std::size_t size) {
            auto expected=load(key,size);
            std::vector<BF> actual(size);
            check_cuda(cudaMemcpyAsync(actual.data(),data,size*sizeof(BF),cudaMemcpyDeviceToHost,stream),"trace");
            stream.sync();
            double peak=0,error=0,energy=0;
            std::size_t unequal=0;
            for (std::size_t i=0;i<size;++i) {
                double a=float(actual[i]),b=expected[i];
                unequal+=a!=b;
                peak=std::max(peak,std::abs(a-b));
                error+=(a-b)*(a-b);
                energy+=b*b;
            }
            double rel=std::sqrt(error/energy);
            std::cout<<name<<" "<<key<<" unequal="<<unequal<<" max_abs="<<peak<<" rel_l2="<<rel<<'\n';
            ok &= rel<=.03;
        });
    }
    return !ok;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
