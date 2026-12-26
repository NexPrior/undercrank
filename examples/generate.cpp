#include <undercrank/device.hpp>
#include <undercrank/generate.hpp>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    namespace uc = undercrank;
    if (argc == 2 && std::string_view(argv[1]) == "--device") {
        std::cout << uc::device_info().name << '\n';
        return 0;
    }
    if (argc != 6) {
        std::cerr << "usage: uc-cpp TOKENIZER TEXT FL2VA VIDEO_VAE AUDIO_VAE\n";
        return 2;
    }
    uc::Session session({argv[1], argv[2], argv[3], argv[4], argv[5]});
    uc::Request request{};
    request.prompt = "A blue cube rolling across a white table.";
    request.frames = 124;
    request.width = 768;
    request.height = 448;
    request.seed = 42;
    request.denoise.mode = uc::Mode::quality;
    request.denoise.attention = uc::Attention::native;
    auto result = session.run(request, [](uc::Stage stage, int step, int total) {
        if (stage == uc::Stage::denoise) std::cerr << step << '/' << total << '\n';
        return true;
    });
    std::cout << result.rgb.size() << " RGB bytes, " << result.pcm.size() / 2
              << " samples/channel\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
