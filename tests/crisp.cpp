#include <undercrank/video.hpp>
#include <iostream>
#include <fstream>
#include <cmath>
using namespace undercrank;
int main(int argc,char** argv) try {
    if (argc!=4) throw std::invalid_argument("test-crisp decoder vae-dir output-dir");
    for (auto g:{VideoGrid{7,4,4},VideoGrid{7,10,18}}) {
        std::vector<float> latent(g.frames*g.height*g.width*24);
        for (std::size_t i=0;i<latent.size();++i) latent[i]=float(int(i*73%1019)-509)/512.f;
        auto y=decode_crisp(argv[1],argv[2],g,latent);
        if (y.size()!=std::size_t(g.height*g.width*256*22*3)) throw std::runtime_error("bad output length");
        double sum=0;
        for (float x:y) {
            if (!(x>=0 && x<=1)) throw std::runtime_error("out of range");
            sum+=x;
        }
        std::cout<<"width="<<g.width<<" mean="<<sum/y.size()<<std::endl;
        std::ofstream f(std::filesystem::path(argv[3])/("output"+std::to_string(g.width)+".actual"),std::ios::binary);
        if (!f.write(reinterpret_cast<const char*>(y.data()),y.size()*4)) throw std::runtime_error("write failed");
    }
} catch(const std::exception& e){
    std::cerr<<e.what()<<'\n';
    return 1;
}
