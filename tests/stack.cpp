#include <undercrank/denoise.hpp>
#include <fstream>
#include <iostream>
#include <cmath>
#include <chrono>

using namespace undercrank;
namespace fs=std::filesystem;
std::vector<float> load(const fs::path& path,std::size_t count) {
    if (fs::file_size(path)!=count*sizeof(float)) throw std::runtime_error("unexpected input size");
    std::vector<float> values(count);
    std::ifstream input(path,std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(values.data()),count*sizeof(float)))
        throw std::runtime_error("input read failed");
    return values;
}
int main(int argc,char** argv) try {
    if (argc!=8) throw std::invalid_argument("usage: test-stack checkpoint steps blocks fixtures trace variant mode");
    DenoiseOptions opts;
    opts.steps=std::stoi(argv[2]);
    opts.max_device_blocks=std::stoi(argv[3]);
    if (opts.steps<1 || opts.steps>4) throw std::invalid_argument("test only accepts 1..4 steps");
    fs::path fixture(argv[4]),dir(argv[5]);
    auto p=pack(std::string_view(argv[6])=="grid" ? Geometry{5,16,16,28} : Geometry{2,4,6,4},std::vector<int>(7,1));
    auto text=load(fixture/"text.ref",7*5120);
    auto video=load(fixture/"video.ref",p.video.size()*96);
    auto audio=load(fixture/"audio.ref",p.audio.size()*32);
    auto positions=load(fixture/"positions.ref",3*p.rows());
    for (int i=0;i<p.rows();++i) {
        auto r=p.positions[i];
        if (r.t!=positions[i*3] || r.h!=positions[i*3+1] || r.w!=positions[i*3+2])
            throw std::runtime_error("rotary grid mismatch");
    }
    Checkpoint ck(argv[1]);
    std::string mode=argv[7];
    const bool trace=mode=="trace" || mode.ends_with("-trace");
    if (mode.ends_with("-trace")) mode.resize(mode.size()-6);
    opts.mode=Mode::quality;
    if (mode=="cudnn") opts.attention=Attention::cudnn;
    else if (mode=="experimental" || mode=="fast") {
        opts.mode=Mode::fast;
        opts.fast_sparse=false;
        if (mode=="experimental") opts.fp8_fc2=Toggle::on;
    } else if (mode=="trace") {
        opts.attention=Attention::native;
        opts.fusion=opts.graphs=opts.prefetch=Toggle::off;
    } else if (mode!="quality") throw std::invalid_argument("unknown test variant");
    auto start=std::chrono::steady_clock::now();
    opts.on_step=[&](int step) {
        auto now=std::chrono::steady_clock::now();
        std::cout<<"step="<<step<<" elapsed_ms="<<std::chrono::duration<double,std::milli>(now-start).count()<<std::endl;
        start=now;
    };
    Observer save=[&](int step,const std::string& name,std::span<const float> values) {
        for (auto f : values) if (!std::isfinite(f)) throw std::runtime_error("nonfinite "+name);
        std::ofstream out(dir/(std::to_string(step)+"-"+name+".actual"),std::ios::binary);
        if (!out.write(reinterpret_cast<const char*>(values.data()),values.size_bytes()))
            throw std::runtime_error("trace write failed");
    };
    auto stats=denoise(ck,p,text,video,audio,opts,trace ? save : Observer{});
    if (!trace) {
        save(opts.steps-1,"video",video);
        save(opts.steps-1,"audio",audio);
        if (stats.layers.resident==50 && opts.steps>=3 && stats.graph_launches+int(stats.pipelined_upload)!=opts.steps)
            throw std::runtime_error("missing graph replay");
        if (opts.max_device_blocks<50 && opts.max_device_blocks>=2 && !stats.pinned_bytes)
            throw std::runtime_error("missing prefetch");
    }
    auto last=std::to_string(opts.steps-1);
    if (video!=load(dir/(last+"-video.actual"),video.size()) || audio!=load(dir/(last+"-audio.actual"),audio.size()))
        throw std::runtime_error("output differs from last update");
    std::cout<<"rows="<<p.rows()<<" steps="<<opts.steps<<" resident="<<stats.layers.resident
             <<" streamed="<<stats.layers.streamed<<" slots="<<stats.layers.slots
             <<" attention="<<int(stats.attention)<<" graph_launches="<<stats.graph_launches<<" pinned_bytes="<<stats.pinned_bytes<<" fp8_fc2="<<stats.fp8_fc2
             <<" aligned_block_upload_bytes="<<stats.uploaded_bytes<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
