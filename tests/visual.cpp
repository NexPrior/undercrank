#include <undercrank/video.hpp>
#include <fstream>
#include <iostream>
using namespace undercrank;
int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("usage: test-visual directory output");
    for (auto g:{VideoGrid{1,96,96}, VideoGrid{5,32,32}}) {
        std::vector<std::uint8_t> pixels(g.frames*g.height*g.width*3);
        for (int i=0;i<int(pixels.size());++i) pixels[i]=i*13%251;
        auto y=encode_video(argv[1],g,pixels,{4,1});
        std::ofstream out(std::filesystem::path(argv[2])/("encode"+std::to_string(g.frames)+".actual"),std::ios::binary);
        if (!out.write(reinterpret_cast<char*>(y.data()),y.size()*4)) throw std::runtime_error("visual write failed");
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
