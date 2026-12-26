#include "../src/block.cuh"
#include "../src/graph.cuh"
#include <array>
#include <iostream>
using namespace undercrank;
using namespace undercrank::detail;

template<class T> Buffer<T> upload(const std::vector<T>& data) {
    Buffer<T> out(data.size());
    check_cuda(cudaMemcpy(out.data(),data.data(),out.bytes(),cudaMemcpyHostToDevice),"test upload");
    return out;
}

int main() try {
    Stream s;
    BlockWorkspace ws(1,4,s);
    // Cancellation makes the difference between split dots and a single
    // accumulation visible even after BF16 conversion.
    std::vector<float> w(2*D*8),t(4*8,1.f);
    w[0]=1.e8f;
    w[4]=-1.e8f;
    w[5]=1.f;
    // The second output distinguishes a fused multiply-add from rounding
    // the product before adding it to the accumulator.
    w[8]=-1.f;
    w[9]=1.f+0x1p-13f;
    for(int i=0;i<4;++i) t[8*i+1]=1.f-0x1p-13f;
    auto times=upload(t), weights=upload(w), bias=upload(std::vector<float>(2*D));
    auto norm=upload(std::vector<BF>(D,BF(1.f))), x=upload(std::vector<BF>(D,BF(0.f)));
    auto indices=upload(std::vector<int>{0});
    std::array<Graph,4> graphs;
    for(int count:{1,2,3,4,2,1}) {
        BlockInputs in{nullptr,indices.data(),times.data(),nullptr,count};
        graphs[count-1].run(s,[&]{
            ws.output_norm(x.data(),1,norm.data(),in,weights.data(),bias.data());
        });
        std::vector<BF> result(count*2*D);
        check_cuda(cudaMemcpyAsync(result.data(),ws.mod.data(),result.size()*sizeof(BF),
                                   cudaMemcpyDeviceToHost,s),"modulation readback");
        s.sync();
        for(int j=0;j<count;++j) {
            if(float(result[j*2*D])!=(count==1 ? 0.f : 1.f) ||
               float(result[j*2*D+1])!=(count==1 ? -0x1p-26f : 0.f))
                throw std::runtime_error("modulation reduction order");
        }
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
