#include "../src/block.cuh"
#include <undercrank/schedule.hpp>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace undercrank;
using namespace undercrank::detail;
namespace fs=std::filesystem;

std::vector<BF> load(const fs::path& file,std::size_t n) {
    std::vector<float> data(n);
    std::ifstream in(file,std::ios::binary);
    if (fs::file_size(file)!=n*4 || !in.read(reinterpret_cast<char*>(data.data()),n*4))
        throw std::runtime_error("bad hidden state fixture: "+file.string());
    return {data.begin(),data.end()};
}

template<class T> Buffer<T> upload(const std::vector<T>& host) {
    Buffer<T> data(host.size());
    check_cuda(cudaMemcpy(data.data(),host.data(),data.bytes(),cudaMemcpyHostToDevice),"test upload");
    return data;
}

int main(int argc,char** argv) try {
    if (argc<3 || (argc>5 && argc!=7)) throw std::invalid_argument("usage: test-replay checkpoint fixture [text|grid|experimental|second] [projection-traces [attention-layer outdir]]");
    std::string mode=argc>=4 ? argv[3] : "text";
    const bool second=mode=="second";
    if (second && argc<5) throw std::invalid_argument("second update requires projection traces");
    if (!second && mode!="grid" && mode!="experimental" && mode!="text") throw std::invalid_argument("bad replay mode");
    bool grid=mode!="text";
    Checkpoint ck(argv[1]);
    ck.validate_pruned_h3();
    fs::path root(argv[2]);
    auto p=pack(grid ? Geometry{5,16,16,28}:Geometry{2,4,6,4},std::vector<int>(7,1));
    auto pos=upload(p.positions);
    if (grid) for (int row:p.audio) p.tags[row]+=3;
    auto ids=upload(p.tags);
    auto freq=upload(as_float(ck.at("rope.inv_freq")));
    std::vector<float> times{0.f};
    const int step=second ? 1 : 2;
    if (grid) times={schedule(3,12)[step].time(),schedule(3,3)[step].time()};
    auto time=upload(time_vectors(ck,times));
    BlockInputs inputs{pos.data(),ids.data(),time.data(),freq.data(),int(times.size())};
    Stream stream;
    BlockWorkspace workspace(p.rows(),int(times.size()),stream);
    if (mode=="experimental" || second) {
        workspace.enable_sage();
        workspace.fp8_fc2=workspace.fuse=true;
    }
    if (argc>=5) {
        int capture=argc==7 ? std::stoi(argv[5]) : -1;
        fs::path traces(argv[4]);
        Buffer<BF> x(std::size_t(p.rows())*D);
        bool valid=true;
        std::string prefix=grid ? "2-block":"0-block";
        for (int i=second?1:0;i<(second?25:50);++i) {
            if (grid && !second && i!=0 && i!=24 && i!=47 && i!=48) continue;
            std::vector<BF> hidden;
            if (second && i>1) {
                auto file=traces/(std::to_string(i-1)+"-output.ref");
                hidden.resize(x.size());
                if (!std::ifstream(file,std::ios::binary).read(reinterpret_cast<char*>(hidden.data()),x.bytes()))
                    throw std::runtime_error("bad hidden state: "+file.string());
            } else hidden=load(root/(second ? "1-block0.ref":i ? prefix+std::to_string(i-1)+".ref":"input.ref"),x.size());
            check_cuda(cudaMemcpyAsync(x.data(),hidden.data(),x.bytes(),cudaMemcpyHostToDevice,stream),"input");
            BlockWeights layer(ck,i,stream);
            workspace.forward(layer,x.data(),p.rows(),inputs,[&](const char* key,const BF* values,std::size_t count) {
                if (capture==i && workspace.sage && std::string_view(key)=="attention") {
                    auto dump=[&](const char* name,const void* ptr,std::size_t bytes) {
                        std::vector<char> data(bytes);
                        check_cuda(cudaMemcpyAsync(data.data(),ptr,bytes,cudaMemcpyDeviceToHost,stream),"capture");
                        stream.sync();
                        std::ofstream out(fs::path(argv[6])/name,std::ios::binary);
                        if (!out.write(data.data(),bytes)) throw std::runtime_error("attention capture failed");
                    };
                    auto& sage=*workspace.sage;
                    dump("input",workspace.wide.data(),3*count*sizeof(BF));
                    dump("output",values,count*sizeof(BF));
                    auto save=[&](const char* name,const auto& v){dump(name,v.data(),v.size()*sizeof(*v.data()));};
                    save("q",sage.q);save("k",sage.k);save("v",sage.v);
                    save("qs",sage.qs);save("ks",sage.ks);save("vs",sage.vs);save("mean",sage.mean);
                }
                auto file=traces/(std::to_string(i)+"-"+key+".ref");
                if (std::string_view(key)=="q" || std::string_view(key)=="k") return;
                std::vector<BF> expected(count),actual(count);
                if (fs::file_size(file)!=count*2 ||
                    !std::ifstream(file,std::ios::binary).read(reinterpret_cast<char*>(expected.data()),count*2))
                    throw std::runtime_error("bad trace: "+file.string());
                check_cuda(cudaMemcpyAsync(actual.data(),values,count*2,cudaMemcpyDeviceToHost,stream),"trace");
                stream.sync();
                std::size_t mismatches=0;
                double energy=0,error=0;
                for (std::size_t j=0;j<count;++j) {
                    double a=float(expected[j]),b=float(actual[j]);
                    mismatches+=a!=b;
                    energy+=a*a;
                    error+=(a-b)*(a-b);
                }
                double rel=std::sqrt(error/energy);
                valid &= rel<=.05;
                std::cout<<i<<" "<<key<<" unequal="<<mismatches<<" rel_l2="<<rel<<std::endl;
            });
        }
        return !valid;
    }
    auto previous=load(root/"input.ref",p.rows()*D);
    std::vector<BF> host(previous.size());
    Buffer<BF> x(previous.size());
    BlockWeights weights(ck,0,stream);
    double worst=0;
    for (int i=0;i<50;++i) {
        if (i) weights.load(ck,i,stream);
        check_cuda(cudaMemcpyAsync(x.data(),previous.data(),x.bytes(),cudaMemcpyHostToDevice,stream),"input");
        workspace.forward(weights,x.data(),p.rows(),inputs);
        check_cuda(cudaMemcpyAsync(host.data(),x.data(),x.bytes(),cudaMemcpyDeviceToHost,stream),"output");
        stream.sync();
        previous=load(root/((grid ? "2-block":"0-block")+std::to_string(i)+".ref"),x.size());
        double sq=0,energy=0,peak=0;
        for (std::size_t j=0;j<host.size();++j) {
            double expected=float(previous[j]);
            double delta=float(host[j])-expected;
            peak=std::max(peak,std::abs(delta));
            sq+=delta*delta;
            energy+=expected*expected;
        }
        auto rel=std::sqrt(sq/energy);
        if (!std::isfinite(rel)) throw std::runtime_error("invalid replay");
        std::cout<<"layer="<<i<<" max_abs="<<peak<<" rel_l2="<<rel<<'\n';
        worst=std::max(worst,rel);
    }
    std::cout<<"one_slot_worst_rel_l2="<<worst<<'\n';
    return worst>.05;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
