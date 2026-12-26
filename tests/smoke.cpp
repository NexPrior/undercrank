#include <undercrank/generate.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <chrono>

using namespace undercrank;
int main(int argc,char** argv) try {
    if (argc!=6 && argc!=7) throw std::invalid_argument("usage: test-smoke tokenizer text dit vae audio-vae");
    Models m{argv[1],argv[2],argv[3],argv[4],argv[5]};
    Request r{"A blue cube on a white table. Silent scene.",22,128,128,151215,{}};
    r.denoise.steps=3;
    std::vector<std::uint8_t> first,last;
    std::vector<float> sound;
    std::vector<MediaReference> refs;
    bool cache=argc==7 && std::string(argv[6])=="cache";
    r.denoise.mode=Mode::quality;
    r.denoise.attention=Attention::native;
    if (argc==7 && (std::string(argv[6])=="refs" || std::string(argv[6])=="turbo")) {
        m.task=Task::ref2va;
        first.resize(256*256*3);
        last.resize(22*64*64*3);
        sound.resize(2*3979);
        for (std::size_t i=0;i<first.size();++i) first[i]=i*13%251;
        for (std::size_t i=0;i<last.size();++i) last[i]=(i*7+i/64)%239;
        for (std::size_t i=0;i<sound.size();++i) sound[i]=float(int(i*17%131)-65)/130;
        refs={{ReferenceKind::image,1,256,256,first},
              {ReferenceKind::audio,0,0,0,{},sound},
              {ReferenceKind::video,22,64,64,last}};
        r.references=refs;
    } else if (argc==7 && !cache) {
        std::string mode(argv[6]);
        if (mode!="first" && mode!="last" && mode!="both") throw std::invalid_argument("bad anchor type");
        r.height=r.width=256;
        first.resize(256*256*3);
        last.resize(first.size());
        for (std::size_t i=0;i<first.size();++i) {
            first[i]=i*13%251;
            last[i]=255-first[i];
        }
        if (mode!="last") r.first=first;
        if (mode!="first") r.last=last;
    }
    Session session(m);
    bool cancelled=false;
    try {
        session.run(r,[](Stage,int,int){return false;});
    } catch (const Cancelled&) { cancelled=true; }
    if (!cancelled) throw std::runtime_error("cancellation was ignored");
    int steps=0;
    auto start=std::chrono::steady_clock::now();
    auto result=session.run(r,[&](Stage stage,int step,int) {
        auto now=std::chrono::steady_clock::now();
        if (stage==Stage::denoise && step) ++steps;
        std::cout<<"stage="<<int(stage)<<" step="<<step<<" elapsed_ms="
                 <<std::chrono::duration<double,std::milli>(now-start).count()<<std::endl;
        return true;
    });
    if (steps!=3 || result.rgb.size()!=std::size_t(22*r.height*r.width*3) || result.pcm.size()!=2*37*800)
        throw std::runtime_error("unexpected duration or step count");
    if (cache) {
        if (result.stats.reused_conditions || result.stats.reused_layers) throw std::runtime_error("unexpected cache hit");
        ++r.seed;
        auto again=session.run(r);
        if (!again.stats.reused_conditions || !again.stats.reused_layers || again.stats.uploaded_bytes ||
            result.rgb==again.rgb || result.pcm==again.pcm)
            throw std::runtime_error("cache mismatch or stale output");
        std::cout<<"conditions_reused=1 main_stack_upload_bytes="<<again.stats.uploaded_bytes
                 <<" free_after_load="<<again.stats.free_after_load<<std::endl;
        bool stop=false;
        try { session.run(r,[](Stage stage,int step,int){return !(stage==Stage::denoise && step==1);}); }
        catch (const Cancelled&) {stop=true;}
        if (!stop) throw std::runtime_error("mid-step cancellation ignored");
        session.clear();
        std::cout<<"cancelled_after_step=1 cache_cleared=1"<<std::endl;
    }
    auto [lo,hi]=std::minmax_element(result.rgb.begin(),result.rgb.end());
    if (*lo==*hi) throw std::runtime_error("constant RGB output");
    auto count=result.pcm.size()/2;
    if (std::equal(result.pcm.begin(),result.pcm.begin()+count,result.pcm.begin()+count))
        throw std::runtime_error("duplicate channels");
    std::cout<<"frames="<<r.frames<<" rgb_bytes="<<result.rgb.size()<<" range="<<int(*lo)<<","<<int(*hi)
             <<" samples_per_channel="<<count<<" seconds_delta="<<double(count)/32000-r.frames/24.
             <<" resident="<<result.stats.layers.resident<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
