#include <undercrank/text.hpp>
#include <undercrank/tokenizer.hpp>
#include <fstream>
#include <iostream>
#include <iterator>
#include <cmath>

using namespace undercrank;
int main(int argc,char** argv) try {
    if (argc!=5) throw std::invalid_argument("usage: test-text checkpoint tokenizer token-ids output");
    Tokenizer tokenizer(argv[2]);
    const auto ids=tokenizer.encode("A blue cube on a white table.");
    std::ifstream file(argv[3]);
    std::vector<int> expected(std::istream_iterator<int>{file},std::istream_iterator<int>{});
    if (expected!=ids || ids.empty()) throw std::runtime_error("token mismatch");
    Checkpoint ck(argv[1]);
    auto text=encode_text(ck,ids,[&](int layer,std::span<const float> values) {
        std::ofstream out(std::filesystem::path(argv[4])/("layer"+std::to_string(layer)+".actual"),std::ios::binary);
        for (float x:values) if (!std::isfinite(x)) throw std::runtime_error("nonfinite text output");
        if (!out.write(reinterpret_cast<const char*>(values.data()),values.size_bytes()))
            throw std::runtime_error("text trace write failed");
    });
    if (text.size()!=ids.size()*5120) throw std::runtime_error("unexpected text size");
    std::cout<<"text tokens="<<ids.size()<<" floats="<<text.size()<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
