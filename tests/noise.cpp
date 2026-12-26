#include "../src/noise.cuh"
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace undercrank::detail;
int main(int argc,char** argv) try {
    if (argc!=2) throw std::invalid_argument("usage: test-noise output");
    Noise rng{151215};
    for (auto n : {24*7*8*8, 2*37*32, 24*52*36*64, 2*292*32}) {
        auto x=rng.draw(n);
        std::ofstream file(std::filesystem::path(argv[1])/(std::to_string(n)+".actual"),std::ios::binary);
        if (!file.write(reinterpret_cast<char*>(x.data()),n*4)) throw std::runtime_error("trace write");
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
