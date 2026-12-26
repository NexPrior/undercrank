#include "../src/adapter.cuh"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace undercrank;
using namespace undercrank::detail;

namespace {
void check(bool ok) { if (!ok) throw std::runtime_error("adapter test failed"); }
template<class F> void reject(F f) {
    try { f(); } catch (const std::invalid_argument&) {return;}
    throw std::runtime_error("invalid LoRA accepted");
}
struct Sample {
    char path[64]="/tmp/uc-adapter-XXXXXX";
    Sample() {
        int fd=mkstemp(path);
        if (fd<0) throw std::runtime_error("test file");
        close(fd);
    }
    ~Sample(){unlink(path);}
    // A sparse file tests the full index without materializing any tensors.
    void full_index(bool mixed) {
        nlohmann::json header;
        header["__metadata__"]={{"alpha","8.0"},{"key_format","minimax-h3-diffusers"}};
        std::size_t bytes=0;
        for (int i=0;i<52;++i) {
            auto prefix=(i<50 ? "transformer_blocks." : "token_refiner.refiner_blocks.")+
                        std::to_string(i%50)+".";
            auto pair=[&](std::string key,int in,int out) {
                int rank=mixed && i==49 ? 64 : 128;
                auto add=[&](std::string side,int r,int c) {
                    auto start=bytes;
                    bytes+=2ull*r*c;
                    header[prefix+key+".lora_"+side+".default.weight"]={
                        {"dtype","BF16"},{"shape",{r,c}},{"data_offsets",{start,bytes}}};
                };
                add("A",rank,in);
                add("B",out,rank);
            };
            for (auto name:{"attn.to_q","attn.to_k","attn.to_v"}) pair(name,D,A);
            pair("attn.to_out.0",A,D);
            pair("ff.net.0.proj",D,2*F);
            pair("ff.net.2",F,D);
        }
        auto index=header.dump();
        std::uint64_t n=index.size();
        std::ofstream file(path,std::ios::binary);
        file.write(reinterpret_cast<const char*>(&n),8);
        file<<index;
        file.close();
        check(bool(file));
        std::filesystem::resize_file(path,8+n+bytes);
    }
    void save(bool invalid=false,std::string baked="",std::string title="synthetic TURBO") {
        nlohmann::json h;
        h["__metadata__"]={{"alpha","1"},{"modelspec.title",title},{"lora_baked",baked}};
        std::vector<BF> data;
        auto matrix=[&](std::string name,int out,int in) {
            auto start=data.size();
            data.resize(start+std::size_t(out)*in);
            h[name+".default.weight"]={{"dtype","BF16"},{"shape",{out,in}},
                                       {"data_offsets",{2*start,2*data.size()}}};
            return data.data()+start;
        };
        for (auto name:{"transformer_blocks.4.attn.to_k","token_refiner.refiner_blocks.1.ff.net.0.proj"}) {
            bool ff=std::string(name).find("ff.net")!=std::string::npos;
            std::string key=std::string(name)+".lora_";
            auto a=matrix(key+"A",2,invalid ? D-1 : D);
            a[0]=1.f;
            a[D+1]=1.f;
            auto b=matrix(key+"B",ff?2*F:A,2);
            b[0]=2.f;
            if (ff) b[2*F+1]=4.f;
        }
        std::ofstream f(path,std::ios::binary);
        auto header=h.dump();
        std::uint64_t n=header.size();
        f.write(reinterpret_cast<const char*>(&n),8);
        f<<header;
        f.write(reinterpret_cast<const char*>(data.data()),2*data.size());
        check(bool(f));
    }
};
}
int main() try {
    Sample file;
    Adapter a{file.path,AdapterKind::ordinary,.5f};
    Adapter turbo{a.path,AdapterKind::ref_turbo_v11};
    file.full_index(false);
    check(inspect_adapter(turbo).projections==312);
    reject([&]{inspect_adapter(a);});
    check(inspect_adapter({a.path,AdapterKind::confirmed_ordinary}).projections==312);
    file.full_index(true);
    check(inspect_adapter(a).projections==312);
    reject([&]{inspect_adapter(turbo);});
    for (auto flag:{"false","0"," OFF "}) {
        file.save(false,flag,"non-turbo");
        check(!has_baked_turbo(Checkpoint(file.path)));
    }
    for (auto flag:{"true","1","model_turbo_fusion.safetensors"}) {
        file.save(false,flag,"");
        check(has_baked_turbo(Checkpoint(file.path)));
    }
    file.save(false,"false"); reject([&]{has_baked_turbo(Checkpoint(file.path));});
    file.save(false,"unknown",""); reject([&]{has_baked_turbo(Checkpoint(file.path));});
    file.save(true);
    reject([&]{inspect_adapter(a);});
    file.save();
    check(has_baked_turbo(Checkpoint(file.path)));
    check(inspect_adapter(a).projections==2);
    reject([&]{inspect_adapter(turbo);});
    std::vector<Adapter> active{a,{file.path,AdapterKind::ordinary,0.f}};
    remove_disabled(active);
    check(active.size()==1 && active.front().strength==a.strength);
    Stream s;
    reject([&]{Adapters duplicate(std::array{turbo},true,3,s);});
    reject([&]{Adapters pair(std::array{a,a},false,3,s);});
    Adapters set(std::array{a},false,3,s);
    Matmul m(s);
    std::vector<BF> in(3*D);
    for (int i=0;i<3;++i) {in[i*D]=float(2*i+2);in[i*D+1]=float(3*i+4);}
    Buffer<BF> x(in.size());
    check_cuda(cudaMemcpyAsync(x.data(),in.data(),x.bytes(),cudaMemcpyHostToDevice,s),"input");
    for (int matrix:{0,2}) {
        int width=matrix ? 2*F : 3*A;
        std::vector<BF> out(3*width,BF(1.f));
        Buffer<BF> y(out.size());
        check_cuda(cudaMemcpyAsync(y.data(),out.data(),y.bytes(),cudaMemcpyHostToDevice,s),"initial");
        set.apply(m,matrix?51:4,matrix,x.data(),y.data(),3,width);
        check_cuda(cudaMemcpyAsync(out.data(),y.data(),y.bytes(),cudaMemcpyDeviceToHost,s),"output");
        s.sync();
        for (int i=0;i<3;++i) for (int j=0;j<width;++j) {
            int delta=(j==(matrix?F:A)) ? i+1 : (matrix && j==0 ? 3*i+4 : 0);
            check(float(out[i*width+j])==1+delta);
        }
    }
    // Keep both adapters' intermediate values live across unequal FC1 tiles.
    Sample other;
    other.save();
    Adapters pair(std::array{a,Adapter{other.path,AdapterKind::ordinary,1.f}},false,3,s);
    std::vector<BF> out(3*2*F,BF(1.f));
    Buffer<BF> y(out.size());
    check_cuda(cudaMemcpyAsync(y.data(),out.data(),y.bytes(),cudaMemcpyHostToDevice,s),"initial FC1");
    pair.prepare_fc1(m,51,x.data(),3);
    pair.add_fc1(m,51,y.data(),3,0,2,2*F);
    pair.add_fc1(m,51,y.data()+4*F,3,2,1,2*F);
    check_cuda(cudaMemcpyAsync(out.data(),y.data(),y.bytes(),cudaMemcpyDeviceToHost,s),"tiled FC1");
    s.sync();
    for (int i=0;i<3;++i) for (int j=0;j<2*F;++j) {
        int delta=j==F ? i+1 : j==0 ? 3*i+4 : 0;
        check(float(out[i*2*F+j])==1+3*delta);
    }
    std::cout<<"adapter: low rank, K slice, refiner FC1 order, alpha, strength and validation passed\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
