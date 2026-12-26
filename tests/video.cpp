#include "../src/video_rgb.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <cmath>
using namespace undercrank;
int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("usage: test-video vae-dir output");
    for (auto g : {VideoGrid{7,4,4},VideoGrid{12,6,6}}) {
        std::vector<float> z(g.frames*g.height*g.width*24);
        for (int i=0;i<int(z.size());++i) z[i]=float(i*73%1019-509)/512.f;
        auto y=decode_video(argv[1],g,z,{4,1});
        for (float f:y) if (!std::isfinite(f)) throw std::runtime_error("nonfinite video");
        std::cout<<"latent_frames="<<g.frames<<" frames="<<decoded_frames(g.frames)<<" elements="<<y.size()<<'\n';
        auto reduced=decode_video(argv[1],g,z,{4,1},true);
        std::vector<std::uint8_t> rgb;
        VideoDecodeStats info;
        if (!detail::decode_rgb(argv[1],g,z,{4,1},rgb,false,&info) || std::string_view(info.path)!="gpu_rgb" ||
            info.workspace_bytes!=detail::rgb_workspace_bytes(g,{4,1}) || info.cudnn_attention || info.ffn_tiles!=1 || rgb.size()!=reduced.size())
            throw std::runtime_error("unexpected RGB shape");
        std::vector<std::uint8_t> pipelined;
        if (info.parallel_weights || !detail::decode_rgb(argv[1],g,z,{4,1},pipelined,false,&info,true) ||
            !info.parallel_weights || pipelined!=rgb)
            throw std::runtime_error("pipelined decoder mismatch");
        constexpr float mean[]={.485f,.456f,.406f},sd[]={.229f,.224f,.225f};
        for (std::size_t i=0;i<rgb.size();++i) {
            float value=std::clamp(reduced[i]*sd[i%3]+mean[i%3],0.f,1.f);
            if (rgb[i]!=std::nearbyint(value*255.f)) throw std::runtime_error("RGB mismatch at "+std::to_string(i));
        }
        std::cout<<"identical RGB bytes="<<rgb.size()<<std::endl;
        double sq=0,energy=0;
        for (std::size_t i=0;i<y.size();++i) {
            double d=double(y[i])-reduced[i];
            sq+=d*d;
            energy+=double(y[i])*y[i];
        }
        auto rel=std::sqrt(sq/energy);
        std::cout<<"bf16_rel_l2="<<rel<<std::endl;
        if (!(rel<.1)) throw std::runtime_error("excessive decoder error");
        std::ofstream out(std::filesystem::path(argv[2])/("decode"+std::to_string(g.frames)+".actual"),std::ios::binary);
        if (!out.write(reinterpret_cast<const char*>(y.data()),y.size()*4))
            throw std::runtime_error("video trace write failed");
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
