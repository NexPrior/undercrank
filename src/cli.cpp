#include <undercrank/weights.hpp>
#include <iostream>
#include <string_view>
#include <undercrank/tokenizer.hpp>

int generate_command(const char* input,const char* output);
int main(int argc, char** argv) try {
    if (argc==2 && std::string_view(argv[1])=="--version") {
        std::cout<<"undercrank "<<UC_VERSION<<'\n';
        return 0;
    }
    if (argc==4 && std::string_view(argv[1])=="generate") return generate_command(argv[2],argv[3]);
    if (argc>=4 && std::string_view(argv[1])=="tokenize") {
        const undercrank::Tokenizer tokenizer(argv[2]);
        for (int i=3;i<argc;++i) {
            auto ids=tokenizer.encode(argv[i]);
            for (std::size_t j=0;j<ids.size();++j) std::cout<<(j ? " " : "")<<ids[j];
            std::cout<<'\n';
        }
        return 0;
    }
    if (argc != 3 || std::string_view(argv[1]) != "inspect") {
        const bool help=argc==2 && (std::string_view(argv[1])=="--help" || std::string_view(argv[1])=="-h");
        (help ? std::cout : std::cerr)
            << "usage: undercrank generate REQUEST.json NEW_DIRECTORY\n"
               "       undercrank inspect FILE.safetensors|DIRECTORY\n"
               "       undercrank tokenize tokenizer.json TEXT...\n"
               "       undercrank --help | --version\n"
               "REQUEST.json requires mode: quality or fast\n";
        return help ? 0 : 2;
    }
    const undercrank::Checkpoint weights(argv[2]);
    const bool pruned = weights.tensors().contains("adaln_t_table");
    if (pruned || weights.original_dit()) weights.validate_h3();
    std::size_t fp8 = 0, full = 0, convrot = 0, rows = 0, tensor = 0, bytes = 0;
    for (const auto& [key, t] : weights.tensors()) {
        bytes += t.data.size();
        fp8 += t.quant == undercrank::Quant::fp8;
        full += t.quant == undercrank::Quant::fp8_weight_only;
        convrot += t.quant == undercrank::Quant::int8_convrot;
        rows += t.quant == undercrank::Quant::int8_row;
        tensor += t.quant == undercrank::Quant::int8_tensor;
    }
    std::cout << argv[2] << " type=" << (pruned ? "h3-pruned" : weights.original_dit() ? "h3-original" :
              weights.original_text() ? "h3-text-original" : "safetensors")
              << " tensors=" << weights.tensors().size() << " payload=" << bytes
              << " fp8=" << fp8 << " fp8_weight_only=" << full << " convrot=" << convrot
              << " int8_row=" << rows << " int8_tensor=" << tensor << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
