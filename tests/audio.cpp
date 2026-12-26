#include <undercrank/audio.hpp>
#include <fstream>
#include <iostream>
#include <cmath>

using namespace undercrank;
int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("usage: test-audio audio-weights directory");
    Checkpoint ck(argv[1]);
    std::vector<float> x(2*5*32);
    for (int i=0;i<int(x.size());++i) x[i]=float(i*37%97-48)/256.f;
    auto y=decode_audio(ck,x);
    if (y.size()!=8000) throw std::runtime_error("stereo length mismatch");
    for (float f:y) if (!std::isfinite(f)) throw std::runtime_error("nonfinite audio output");
    for (int c=0;c<2;++c) {
        std::ofstream out(std::filesystem::path(argv[2])/("channel"+std::to_string(c)+".actual"),std::ios::binary);
        if (!out.write(reinterpret_cast<const char*>(y.data()+c*4000),4000*4))
            throw std::runtime_error("audio trace write failed");
    }
    std::vector<float> samples(2*3979);
    for (int i=0;i<int(samples.size());++i) samples[i]=float(i*37%257-128)/256.f;
    auto mean=encode_audio(ck,samples);
    if (mean.size()!=2*5*32) throw std::runtime_error("audio padding mismatch");
    std::ofstream out(std::filesystem::path(argv[2])/"mean.actual",std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(mean.data()),mean.size()*4))
        throw std::runtime_error("audio mean write failed");
    std::cout<<"stereo elements="<<y.size()<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
