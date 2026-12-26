#include "../src/video_ffn.cuh"
#include <iostream>
#include <vector>
#include <cmath>

using namespace undercrank;
using namespace undercrank::detail;

int main() try {
    Stream s;
    Matmul mm(s);
    constexpr int rows=17;
    VideoFFN ffn(rows);
    int count=VideoFFN::padded(rows);
    Buffer<BF> x(rows*2048),wide(count*16384),temp(rows*8192),y(count*2048+1);
    Buffer<BF> a(16384),b(2048);
    auto clear=[&](auto& v) {check_cuda(cudaMemsetAsync(v.data(),0,v.bytes(),s),"clear");};
    clear(a); clear(b); clear(y);
    std::vector<BF> input(x.size(),BF(1.f));
    check_cuda(cudaMemcpyAsync(x.data(),input.data(),x.bytes(),cudaMemcpyHostToDevice,s),"input");
    const BF one(1.f),negative(-1.f);
    auto put=[&](BF* dst,const BF& value){
        check_cuda(cudaMemcpyAsync(dst,&value,sizeof(BF),cudaMemcpyHostToDevice,s),"coefficient");
    };
    put(y.data()+count*2048,one);
    int uploads=0;
    auto load=[&](const std::string&,BF* dst,int in,int out) {
        ++uploads;
        check_cuda(cudaMemsetAsync(dst,0,in*out*sizeof(BF),s),"zero weight");
        put(dst,one);
        if (in==2048) put(dst+8192*in,negative);
    };
    for (int n:{17,1,16,15}) for (bool first:{true,false}) {
        ffn.run(mm,"up","down",load,a.data(),b.data(),x.data(),wide.data(),temp.data(),y.data(),n,first);
        std::vector<BF> host(y.size());
        check_cuda(cudaMemcpyAsync(host.data(),y.data(),y.bytes(),cudaMemcpyDeviceToHost,s),"output");
        s.sync();
        const float expected=first ? -.731059f : -.268941f;
        for (int i=0;i<n*2048;i++)
            if (!(std::abs(float(host[i])-(i%2048 ? 0.f : expected))<.01f))
                throw std::runtime_error("FFN gate or scale mismatch");
        if (float(host.back())!=1 || uploads!=2) throw std::runtime_error("FFN padding or cache");
    }
    for (int bad:{-1,0,INT_MAX}) {
        try { VideoFFN::padded(bad); return 1; } catch (const std::length_error&) {}
    }
} catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
