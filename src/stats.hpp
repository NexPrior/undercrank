#pragma once
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <cmath>
namespace undercrank::detail {
struct Standardization {
    std::vector<float> mean,stdev;
    Standardization(const std::filesystem::path& path,std::size_t channels) {
        auto config=nlohmann::json::parse(std::ifstream(path/"config.json"));
        mean=config.at("latents_mean").get<std::vector<float>>();
        stdev=config.at("latents_std").get<std::vector<float>>();
        if (mean.size()!=channels || stdev.size()!=channels)
            throw std::invalid_argument("incorrect VAE statistics");
        for (std::size_t i=0;i<channels;++i)
            if (!std::isfinite(mean[i]) || !std::isfinite(stdev[i]) || !(stdev[i]>0))
                throw std::invalid_argument("invalid VAE statistics");
    }
    float restore(int c,float value) const { return value*stdev[c]+mean[c]; }
};

}
