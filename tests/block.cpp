#include "../src/block.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>

using namespace undercrank;
using namespace undercrank::detail;
template<class T> Buffer<T> upload(const std::vector<T>& src) {
    Buffer<T> result(src.size());
    check_cuda(cudaMemcpy(result.data(),src.data(),result.bytes(),cudaMemcpyHostToDevice),"test upload");
    return result;
}

int main(int argc,char** argv) try {
    if (argc != 5 && argc != 6) throw std::invalid_argument("usage: test-block checkpoint layer rows directory");
    int id = std::stoi(argv[2]), n = std::stoi(argv[3]);
    if (id < 0 || id >= 50 || n < 1 || n > (argc==6 ? 32768 : 512)) throw std::invalid_argument("invalid test shape");
    Checkpoint ck(argv[1]);
    ck.validate_pruned_h3();
    Stream stream;
    BlockWeights w(ck,id,stream);
    BlockWorkspace workspace(n,4,stream);
    bool perf=argc==6;
    if (perf) {
        std::string mode=argv[5];
        if (mode=="experimental" || mode=="fast") {
            workspace.enable_sage();
            const auto& plan=*workspace.sage;
            std::cout<<"sage_borrowed_bytes="<<plan.q.size()+plan.k.size()+plan.v.size()-plan.owned.size()
                     <<" sage_extra_qkv_bytes="<<plan.owned.size()<<'\n';
            workspace.fp8_fc2=mode=="experimental";
        } else if (mode=="balanced") workspace.dense=std::make_unique<DensePlan>(n,workspace.wide.data(),workspace.temp.data(),stream);
        else if (mode!="reference") throw std::invalid_argument("invalid mode");
        workspace.fuse=mode!="reference";
        std::cout<<"mode="<<mode<<std::endl;
    }
    std::vector<BF> host(n*D);
    std::vector<int> indices(n);
    std::vector<Position> positions(n);
    for (int i=0;i<n*D;++i) host[i] = BF((i*73LL%1019-509)/256.f);
    for (int i=0;i<n;++i) {
        indices[i]=i%12;
        positions[i]={float(i/16),float(i/4%4),float(i%4)};
    }
    auto x = upload(host);
    auto initial = upload(host);
    auto ids = upload(indices);
    auto pos = upload(positions);
    auto freq = upload(as_float(ck.at("rope.inv_freq")));
    auto times = upload(time_vectors(ck,std::array{0.f,.12345f,.75f,1.f}));
    BlockInputs in{pos.data(),ids.data(),times.data(),freq.data(),4};
    auto trace = [&](const char* name,const BF* values,std::size_t count) {
        std::vector<BF> cpu(count);
        check_cuda(cudaMemcpyAsync(cpu.data(),values,count*sizeof(BF),cudaMemcpyDeviceToHost,stream),"trace");
        stream.sync();
        std::vector<float> fp(cpu.begin(),cpu.end());
        std::ofstream file(std::filesystem::path(argv[4])/(std::string(name)+".actual"),std::ios::binary);
        file.write(reinterpret_cast<const char*>(fp.data()),count*sizeof(float));
        if (!file) throw std::runtime_error("failed to save block trace");
    };
    if (!perf) workspace.forward(w,x.data(),n,in,trace);
    Event start(true),stop(true);
    std::array<float,9> samples{};
    auto measure = [&] {
        check_cuda(cudaMemcpyAsync(x.data(),initial.data(),x.bytes(),cudaMemcpyDeviceToDevice,stream),"reset");
        start.record(stream);
        workspace.forward(w,x.data(),n,in);
        stop.record(stream);
        stop.sync();
        return stop.since(start);
    };
    float warm_ms = 0.f;
    for (int i=0; i<2048 && (i<3 || warm_ms<500.f); ++i) {
        const auto ms = measure();
        if (i==0 || i==2 || i==16 || i==64 || i==256)
            std::cout << "warmup=" << i << " ms=" << ms << '\n';
        warm_ms += ms;
    }
    using namespace std::chrono;
    Event first(true),last(true);
    auto wall=system_clock::now();
    auto monotonic=steady_clock::now();
    first.record(stream);
    for (auto& sample : samples) sample = measure();
    last.record(stream);
    last.sync();
    auto steady_ms=duration<double,std::milli>(steady_clock::now()-monotonic).count();
    auto wall_ms=duration<double,std::milli>(system_clock::now()-wall).count();
    std::cout<<"sequence_gpu_ms="<<last.since(first)<<" steady_ms="<<steady_ms
             <<" wall_ms="<<wall_ms<<'\n';
    std::sort(samples.begin(),samples.end());
    std::cout << "layer=" << id << " rows=" << n << " median_ms=" << samples[4]
              << " min_ms=" << samples.front() << " max_ms=" << samples.back() << '\n';
    std::vector<std::unique_ptr<Event>> marks;
    for (int i=0; i<11; ++i) marks.emplace_back(std::make_unique<Event>(true));
    std::vector<const char*> labels;
    labels.reserve(10);
    check_cuda(cudaMemcpyAsync(x.data(),initial.data(),x.bytes(),cudaMemcpyDeviceToDevice,stream),"reset");
    marks.front()->record(stream);
    workspace.forward(w,x.data(),n,in,[&](const char* label,const BF*,std::size_t) {
        labels.push_back(label);
        marks.at(labels.size())->record(stream);
    });
    stream.sync();
    std::cout << "diagnostic_ms (q/k include trace copies)";
    for (std::size_t i=0; i<labels.size(); ++i)
        std::cout << ' ' << labels[i] << '=' << marks[i+1]->since(*marks[i]);
    std::cout << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
