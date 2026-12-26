#include "../src/attention.cuh"
#include "../src/sdpa.cuh"
#include "../src/sage.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <random>
using namespace undercrank;
using namespace undercrank::detail;

int main(int argc,char** argv) try {
    int n=argc>=2 ? std::stoi(argv[1]) : 383;
    if (argc>3 || (argc==3 && n>1024)) throw std::invalid_argument("trace supports up to 1024 rows");
    if (n<1 || n>32768) throw std::invalid_argument("bad attention length");
    Stream s;
    std::size_t count=std::size_t(n)*A;
    Buffer<BF> qkv(count*3),y(count);
    std::mt19937 gen(2001);
    std::normal_distribution<float> normal;
    std::vector<BF> input(std::min<std::size_t>(count*3,1<<20));
    for (auto& a:input) a=BF(normal(gen));
    for (std::size_t offset=0;offset<3*count;offset+=input.size())
        check_cuda(cudaMemcpyAsync(qkv.data()+offset,input.data(),std::min(input.size(),3*count-offset)*sizeof(BF),
                                    cudaMemcpyHostToDevice,s),"input");
    auto run=[&](std::string name,auto fn) {
        Event start(true),end(true);
        std::array<float,7> samples;
        for (int i=-3;i<7;++i) {
            start.record(s);
            fn();
            end.record(s);
            end.sync();
            if (i>=0) samples[i]=end.since(start);
        }
        std::sort(samples.begin(),samples.end());
        std::cout<<name<<" rows="<<n<<" median_ms="<<samples[3]<<" min_ms="<<samples[0]<<" max_ms="<<samples[6]<<std::endl;
        std::vector<BF> data(count);
        check_cuda(cudaMemcpy(data.data(),y.data(),y.bytes(),cudaMemcpyDeviceToHost),"result");
        return data;
    };
    auto ref=run("native",[&]{attention(qkv.data(),y.data(),n,H,s);});
    DensePlan plan(n,qkv.data(),y.data(),s);
    auto result=run("cudnn",[&]{plan.run();});
    double diff=0,energy=0;
    for (std::size_t i=0;i<count;++i) {
        double a=float(ref[i]),d=a-float(result[i]);
        diff+=d*d;
        energy+=a*a;
    }
    double rel=std::sqrt(diff/energy);
    std::cout<<"rel_l2="<<rel<<std::endl;
    if (!(rel<.01)) return 1;
#ifdef UC_SAGE
    SagePlan sage(n);
    auto compressed=run("sage",[&]{sage.run(qkv.data(),y.data(),s);});
    diff=0;
    for (std::size_t i=0;i<count;++i) {
        double d=float(ref[i])-float(compressed[i]);
        diff+=d*d;
    }
    rel=std::sqrt(diff/energy);
    std::cout<<"sage_rel_l2="<<rel<<std::endl;
    if (argc==3) {
        auto save=[&](const char* name,const auto& device) {
            std::vector<char> data(device.size()*sizeof(*device.data()));
            check_cuda(cudaMemcpy(data.data(),device.data(),data.size(),cudaMemcpyDeviceToHost),"trace");
            std::ofstream file(std::filesystem::path(argv[2])/name,std::ios::binary);
            if (!file.write(data.data(),data.size())) throw std::runtime_error("trace write failed");
        };
        save("input",qkv);
        save("output",y);
        save("q",sage.q);
        save("k",sage.k);
        save("v",sage.v);
        save("qs",sage.qs);
        save("ks",sage.ks);
        save("vs",sage.vs);
    }
    return !(rel<.08);
#endif
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
