#include <undercrank/vision.hpp>
#include <undercrank/tokenizer.hpp>
#include <fstream>
#include <iterator>
#include <iostream>

using namespace undercrank;
int main(int argc,char** argv) try {
    if (argc!=5) throw std::invalid_argument("usage: test-vision checkpoint tokenizer token-ids output");
    Tokenizer tokenizer(argv[2]);
    auto ids=tokenizer.encode("<Picture 1>: ");
    ids.push_back(151652);
    ids.insert(ids.end(),64,151655);
    ids.push_back(151653);
    auto prompt=tokenizer.encode("Blue.");
    ids.insert(ids.end(),prompt.begin(),prompt.end());
    std::ifstream file(argv[3]);
    std::vector<int> expected(std::istream_iterator<int>{file},std::istream_iterator<int>{});
    if (ids!=expected) throw std::runtime_error("presentation token mismatch");
    Checkpoint ck(argv[1]);
    std::vector<std::uint8_t> pixels(256*256*3);
    for (int i=0;i<int(pixels.size());++i) pixels[i]=i*13%251;
    auto save=[&](std::string name,std::span<const float> values) {
        std::ofstream out(std::filesystem::path(argv[4])/(name+".actual"),std::ios::binary);
        if (!out.write(reinterpret_cast<const char*>(values.data()),values.size_bytes()))
            throw std::runtime_error("vision trace write failed");
    };
    auto features=encode_vision(ck,256,256,pixels,save);
    for (int i=0;i<3;++i) save("deep"+std::to_string(i),features.deep[i]);
    save("pool",features.pooled);
    save("layer50",encode_condition(ck,ids,{&features,1}));
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
